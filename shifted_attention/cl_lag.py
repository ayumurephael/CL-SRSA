"""Exact window-wide routing over other channels and all signed patch lags.

Projection layout is [batch, head, slot, channel, patch, feature]. All spectra,
route logits, normalizers and aligned trajectories use at least FP32.
"""
import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _slices(size, tile):
    for start in range(0, size, tile):
        yield slice(start, min(start + tile, size))


def _geometry(mask, extent, dtype):
    b, n, p = mask.shape
    length = 1 << (2 * p - 2).bit_length()
    bins = torch.arange(length, device=mask.device)
    lag = torch.where(bins < p, bins, bins - length)
    extent = extent.to(device=mask.device)
    inside = torch.arange(p, device=mask.device)[None, :] < extent[:, None]
    visible = mask & inside[:, None, :]
    fm = torch.fft.rfft(visible.to(dtype), n=length)
    return length, lag, inside, visible, fm


def _vector_spectrum(x, length):
    # The transform axis is contiguous; matrix axes end up contiguous for
    # batched complex GEMMs. Input [..., N, P, D], output [..., F, N, D].
    spectrum = torch.fft.rfft(x.transpose(-2, -1).contiguous(), n=length)
    return spectrum.movedim(-1, -3).contiguous()


def _route_spectra(q, k, salience, visible, length, dtype):
    mask = visible[:, None, None]
    pi = F.softplus(salience.to(dtype).masked_fill(~mask, 0)).masked_fill(~mask, 0)
    def transform(x):
        x = x.to(dtype).masked_fill(~mask[..., None], 0)
        return _vector_spectrum(x * pi[..., None], length)
    return transform(q), transform(k), torch.fft.rfft(pi, n=length)


def _support(fm_i, fm_j, i_ids, j_ids, lag, extent, length, check_masks=None):
    count = torch.fft.irfft(fm_i[:, :, None] * fm_j[:, None].conj(), n=length)
    if check_masks is not None and ((count - count.round()).abs() >= .25).any():
        # Diagnostic path only: repeat from the original masks instead of
        # casting a spectrum that already accumulated FP32 rounding error.
        ai, aj = (torch.fft.rfft(m.double(), n=length) for m in check_masks)
        count = torch.fft.irfft(ai[:, :, None] * aj[:, None].conj(), n=length)
        if ((count - count.round()).abs() >= .25).any():
            raise ArithmeticError("FFT overlap count cannot be reliably rounded")
    max_count = (extent[:, None] - lag.abs()).clamp_min(0)
    count = torch.minimum(count.round().clamp_min(0), max_count[:, None, None, :])
    return count, (count > 0) & (i_ids[:, None] != j_ids)[..., None]


def _score(fq, fk, fpi, fpj, eps, penalty, valid, scale, length):
    # [B,H,K,F,I,D] @ [B,H,K,F,D,J] -> [B,H,K,I,J,lag]
    corr = torch.fft.irfft((fq @ fk.mH).movedim(-3, -1).contiguous(), n=length)
    mass = torch.fft.irfft(fpi.unsqueeze(-2) * fpj.unsqueeze(-3).conj(), n=length)
    score = corr * scale / (mass.clamp_min(0) + eps[None, :, :, None, None, None])
    return (score - penalty[:, :, :, None, None, :]).masked_fill(~valid[:, None, None], -torch.inf)


def _lag_cost(theta_pos, theta_neg, lag, extent, dtype):
    slope_plus = F.softplus(theta_pos.to(dtype))
    slope_minus = F.softplus(theta_neg.to(dtype))
    cost = slope_plus[..., None] * lag.clamp_min(0) + slope_minus[..., None] * (-lag).clamp_min(0)
    return cost[None] / extent.clamp_min(1).to(dtype)[:, None, None, None]


def _safe_origin(score):
    maxval = score.detach().amax((-2, -1))
    return torch.where(torch.isfinite(maxval), maxval, 0.)


def _reduce_edges(fq, fk, fpi, fpj, eps, cost, valid, values, origin, scale, length, online=False):
    score = _score(fq, fk, fpi, fpj, eps, cost, valid, scale, length)
    # If there is a single donor tile, its maximum already is the global one.
    if origin is None:
        maximum = score.detach().amax((-2, -1))
        origin = torch.where(torch.isfinite(maximum), maximum, 0.)
    weight = (score - origin[..., None, None]).exp()
    spectrum = torch.fft.rfft(weight.contiguous()).movedim(-1, -3)
    # Combine slots and receivers into the GEMM row axis so the donor spectrum
    # [B,H,F,J,2e+2] is shared across slots without broadcasting a copy.
    b, h, k, freq, i, j = spectrum.shape
    matrix = spectrum.transpose(2, 3).reshape(b, h, freq, k*i, j)
    product = (matrix @ values).unflatten(-2, (k, i)).transpose(2, 3)
    if online:
        return weight.sum((-2, -1)), product, maximum
    return weight.sum((-2, -1)), product


@torch.no_grad()
def cached_geometry(mask, extent, dtype):
    length, lag, inside, visible, fm = _geometry(mask, extent, dtype)
    b,n,_ = visible.shape
    support = None
    if b*n*n*length <= 64*1024**2 and n > 1:
        # The boolean eligibility is common to all head groups and blocks in
        # this view. Compute in stripes to bound the temporary complex spectra.
        support = torch.empty((b,n,n,length),device=mask.device,dtype=torch.bool)
        ids = torch.arange(n,device=mask.device)
        for i in _slices(n,8):
            _, allowed = _support(fm[:,i],fm,ids[i],ids,lag,extent,length)
            support[:,i] = allowed
    return length,lag,inside,visible,fm,support


def _align_group(rq, rk, logits, key, value, theta_eps, theta_pos, theta_neg,
                 visible, inside, fm, extent, lag, length, itile, jtile, remat, support=None, online=False):
    b,h,k,n,p,d = rq.shape
    dtype = fm.real.dtype
    fq, fk, fp = _route_spectra(rq, rk, logits, visible, length, dtype)
    live = visible[:, None].expand(-1,h,-1,-1)
    missing = inside[:, None, None] & ~live
    kv = torch.cat((key, value), dim=-1).to(dtype).masked_fill(~live[..., None], 0)
    fv = _vector_spectrum(torch.cat((kv, live[...,None], missing[...,None]), -1), length)
    eps = .05 + F.softplus(theta_eps.to(dtype))
    cost = _lag_cost(theta_pos, theta_neg, lag, extent, dtype)
    ids = torch.arange(n, device=rq.device)
    scale = 1 / math.sqrt(d)
    result, eligible = [], []
    for i in _slices(n, itile):
        # Boolean count geometry does not depend on the parameters/heads.
        # Only cache the current receiver stripe, not a dense full edge cube.
        donor_tiles = []
        for j in _slices(n, jtile):
            if support is None:
                _, valid = _support(fm[:,i], fm[:,j], ids[i], ids[j], lag, extent, length)
            else:
                valid = support[:,i,j]
            donor_tiles.append((j, valid))
        fqi = fq[...,i,:]
        fpi = fp[...,i,:]
        origin = None
        if len(donor_tiles) > 1 and not online:
            with torch.no_grad():
                for j, valid in donor_tiles:
                    score = _score(fqi, fk[...,j,:], fpi, fp[...,j,:], eps, cost, valid, scale, length)
                    maximum = score.amax((-2, -1))
                    origin = maximum if origin is None else torch.maximum(origin, maximum)
                origin = torch.where(torch.isfinite(origin), origin, 0.)
        den = numerator = previous = None
        for j, valid in donor_tiles:
            args = (fqi, fk[...,j,:], fpi, fp[...,j,:], eps, cost, valid,
                    fv[...,j,:], origin, scale, length, online)
            if remat and torch.is_grad_enabled():
                parts = checkpoint(_reduce_edges, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                parts = _reduce_edges(*args)
            delta, product = parts[:2]
            if online:
                maximum = parts[2]
                if previous is not None:
                    merged = torch.maximum(previous,maximum)
                    shift = torch.where(torch.isfinite(merged),merged,0.)
                    a,c = (previous-shift).exp(),(maximum-shift).exp()
                    # Normalizers [B,H,K,I], complex spectra [B,H,K,F,I,D].
                    den,delta = den*a,delta*c
                    numerator,product = numerator*a.unsqueeze(3).unsqueeze(-1),product*c.unsqueeze(3).unsqueeze(-1)
                    maximum = merged
                previous = maximum
            den = delta if den is None else den + delta
            numerator = product if numerator is None else numerator + product
        # [B,H,K,F,I,2e+2] -> [B,H,I,K,P,2e+2]. Convolution uses no conjugate.
        raw = torch.fft.irfft(numerator.movedim(3,-1).contiguous(), n=length)[...,:p].transpose(-2,-1)
        safe_den = torch.where(den > 0, den, 1.)
        raw = raw / safe_den[..., None, None]
        live_mass, missing_mass = raw[..., -2:].clamp(0, 1).unbind(-1)
        use = (den > 0)[..., None] & inside[:,None,None,None,:] & (live_mass > 1.e-5)
        normalized = raw[..., :-2] / (1. - missing_mass).clamp_min(1.e-5)[..., None]
        result.append(normalized.masked_fill(~use[..., None], 0).transpose(2,3))
        eligible.append(use.transpose(2,3))
    return torch.cat(result,dim=2), torch.cat(eligible,dim=2)


def align_lagged_slots(rq, rk, salience_logits, key, value, source_visible,
                       patch_extent, theta_eps, theta_pos, theta_neg, *,
                       head_tile=1, receiver_tile=8, donor_tile=16, rematerialize=True,
                       geometry=None, online=False):
    """Compute aligned K,V [B,H,N,K,P,e] and boolean eligibility [B,H,N,K,P].

    `patch_extent` counts structural grid positions (including interior holes).
    `source_visible` is the view-specific cleaned observation mask. Scalar
    parameters are unconstrained raw [H,K] tensors. Empty rows return zeros.
    """
    b,h,k,n,p,_ = rq.shape
    if min(head_tile, receiver_tile, donor_tile) < 1:
        raise ValueError("CL-SRSA FFT tile sizes must be positive")
    dtype = torch.float64 if rq.dtype == torch.float64 else torch.float32
    if not p or n < 2:
        zero = sum(t.reshape(-1)[:0].sum().to(dtype) for t in
                   (rq,rk,salience_logits,key,value,theta_eps,theta_pos,theta_neg))
        y = torch.zeros((b,h,n,k,p,key.shape[-1]), device=rq.device, dtype=dtype) + zero
        return y, y, torch.zeros(y.shape[:-1], device=y.device, dtype=torch.bool)
    with torch.autocast(device_type=rq.device.type, enabled=False):
        extent = patch_extent.to(rq.device)
        length, lag, inside, visible, fm, support = (geometry if geometry is not None
            else (*_geometry(source_visible, extent, dtype),None))
        mixed, masks = [], []
        for g in _slices(h, head_tile):
            args = (rq[:,g],rk[:,g],salience_logits[:,g],key[:,g],value[:,g],
                    theta_eps[g],theta_pos[g],theta_neg[g],visible,inside,fm,extent,
                    lag,length,receiver_tile,donor_tile,rematerialize,support,online)
            if rematerialize and torch.is_grad_enabled() and head_tile < h:
                # Recompute spectra per head group on backward, so forward
                # need not retain the spectra of every head in every layer.
                reduced, mask = checkpoint(_align_group, *args, use_reentrant=False,
                                           preserve_rng_state=False)
            else:
                reduced, mask = _align_group(*args)
            mixed.append(reduced)
            masks.append(mask)
        aligned_key, aligned_value = torch.cat(mixed, dim=1).chunk(2, dim=-1)
        return aligned_key, aligned_value, torch.cat(masks, dim=1)


@torch.no_grad()
def diagnostic_lag_weights(rq, rk, salience_logits, source_visible, patch_extent,
                           theta_eps, theta_pos, theta_neg):
    """Dense, detached diagnostic on selected windows only; signed lags ascend."""
    b,h,k,n,p,d = rq.shape
    dtype = torch.float64 if rq.dtype == torch.float64 else torch.float32
    if p == 0:
        joint = rq.new_zeros((b,h,k,n,n,0), dtype=dtype)
        pairs = source_visible.new_zeros((b,n,n))
        return {"lags": torch.arange(0, device=rq.device),
                "support_count": source_visible.new_zeros((b,n,n,0), dtype=torch.long),
                "joint_weights": joint, "weights": joint.sum(-1),
                "conditional_lag_weights": joint, "pair_valid": pairs,
                "candidate_count": pairs.sum(-1)}
    extent = patch_extent.to(rq.device)
    with torch.autocast(device_type=rq.device.type, enabled=False):
        length, lag, _, visible, fm = _geometry(source_visible, extent, dtype)
        fq, fk, fp = _route_spectra(rq, rk, salience_logits, visible, length, dtype)
        ids = torch.arange(n, device=rq.device)
        count, valid = _support(fm, fm, ids, ids, lag, extent, length, (visible, visible))
        eps = .05 + F.softplus(theta_eps.to(dtype))
        cost = _lag_cost(theta_pos, theta_neg, lag, extent, dtype)
        score = _score(fq, fk, fp, fp, eps, cost, valid, d**-.5, length)
        signed = torch.arange(1-p, p, device=rq.device)
        order = signed.remainder(length)
        score = score.index_select(-1, order)
        weights = (score - _safe_origin(score)[...,None,None]).exp()
        den = weights.sum((-2,-1), keepdim=True)
        joint = weights / torch.where(den > 0, den, 1.)
        marginal = joint.sum(-1)
        pair_valid = valid.any(-1)
        return {"lags": signed, "support_count": count.index_select(-1,order).to(torch.long),
                "joint_weights": joint, "weights": marginal,
                "conditional_lag_weights": joint / torch.where(marginal>0,marginal,1.)[...,None],
                "pair_valid": pair_valid, "candidate_count": pair_valid.sum(-1)}
