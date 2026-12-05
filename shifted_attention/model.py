"""Dual-stream Convolutional Lag-Aligned SRSA for RCA and TSAD."""
import math

from dataclasses import replace

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .attention import MultiHeadAttention, StateLinear, masked_rows
from .config import ModelConfig
from .cl_channel import ConvolutionalLagAttention
from .cl_lag import cached_geometry


class CorrectedProjection(nn.Module):
    """An affine map plus an initially zero learned nonlinear correction."""
    def __init__(self, in_features, out_features, linear_only=False):
        super().__init__()
        self.skip = StateLinear(in_features, out_features)
        self.hidden = None if linear_only else StateLinear(in_features, out_features)
        self.correction = None if linear_only else StateLinear(out_features, out_features)

    def forward(self, x):
        base = self.skip(x)
        if self.correction is None:
            return base
        return base + self.correction(F.gelu(self.hidden(x)))


def feed_forward(dim, bias=True):
    return nn.Sequential(StateLinear(dim, dim * 4, bias=bias), nn.GELU(),
                         StateLinear(dim * 4, dim, bias=bias))


def patch_positions(time, row_valid, patch_width, dim):
    # FP64 subtraction before reduction prevents loss of precision at large epochs.
    clock = time.double()
    # Pair consecutive real timestamps even across structural holes; never use
    # the clock stored in a padded/invalid row as the sample's origin.
    ids = torch.arange(clock.size(1), device=clock.device).expand_as(clock)
    latest = torch.where(row_valid, ids, -1).cummax(-1).values
    previous = latest[:, :-1]
    delta = clock[:, 1:] - clock.gather(1,previous.clamp_min(0))
    good = row_valid[:,1:] & (previous >= 0) & (delta > 0)
    if clock.shape[1] == 1:
        step = torch.ones_like(clock[:, 0])
    else:
        ordered = torch.sort(torch.where(good, delta, torch.inf), dim=-1).values
        count = good.sum(dim=-1, keepdim=True)
        lo = ordered.gather(1, ((count - 1).clamp_min(0) // 2))
        hi = ordered.gather(1, (count // 2))
        step = torch.where(count > 0, (lo + hi) / 2, 1.0).squeeze(1)
    first = torch.where(row_valid,ids,clock.size(1)).amin(-1,keepdim=True)
    origin = clock.gather(-1, first.clamp_max(clock.size(1)-1))
    relative = torch.where(row_valid, clock - origin, 0.0)
    patch_time = relative.unflatten(-1, (-1, patch_width)).sum(dim=-1)
    n = row_valid.unflatten(-1, (-1, patch_width)).sum(dim=-1).clamp_min(1)
    pos = patch_time / (n * patch_width * step[:, None])
    k = torch.arange(0, dim, 2, device=time.device, dtype=torch.float64)
    phase = pos[:, :, None] * torch.exp(k * (-math.log(10000.0) / dim))
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)


class DualStreamBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        s = cfg.stream_width
        self.time_norm = nn.LayerNorm(s)
        self.time_attention = MultiHeadAttention(s, cfg.temporal_heads)
        self.channel_norm = nn.LayerNorm(s)
        self.channel_attention = ConvolutionalLagAttention(cfg)
        self.t_ff_norm = nn.LayerNorm(s)
        self.c_ff_norm = nn.LayerNorm(s, bias=False)
        self.t_ff = feed_forward(s)
        self.c_ff = feed_forward(s, bias=False)

    def forward(self, temporal, relational, query_valid, source_visible, patch_extent, geometry=None, rematerialize=None):
        time_input = self.time_norm(temporal).flatten(0, 1)
        query = query_valid.flatten(0, 1)
        source = source_visible.flatten(0, 1)
        context = self.time_attention(time_input, time_input, source, query)
        a = masked_rows(temporal + context.reshape_as(temporal), query_valid)
        z = masked_rows(self.channel_norm(a), query_valid)
        evidence = self.channel_attention(z, relational, query_valid, source_visible, patch_extent,
                                          geometry=geometry, rematerialize=rematerialize)
        b = masked_rows(relational + evidence, query_valid)
        temporal = masked_rows(a + self.t_ff(self.t_ff_norm(a)), query_valid)
        relational = masked_rows(b + self.c_ff(self.c_ff_norm(b)), query_valid)
        return temporal, relational


class SeedPool(nn.Module):
    """Shared learned seeds; the whole residual path vanishes on empty sets."""
    def __init__(self, dim, heads, seeds, source_chunk=None):
        super().__init__()
        self.seeds = nn.Parameter(torch.empty(seeds, dim))
        nn.init.normal_(self.seeds, std=0.02)
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.ff_norm = nn.LayerNorm(dim)
        self.attention = MultiHeadAttention(dim, heads)
        self.ff = feed_forward(dim)
        self.source_chunk = source_chunk

    def forward(self, memory, valid):
        seed = self.seeds.unsqueeze(0).expand(memory.shape[0], -1, -1)
        # Match residual dtype to the surrounding features under mixed precision.
        seed = seed.to(memory.dtype)
        query_ok = valid.any(dim=-1, keepdim=True).expand(-1, seed.shape[1])
        a = seed + self.attention(self.q_norm(seed), self.kv_norm(memory), valid,
                                  query_ok, self.source_chunk)
        return masked_rows(a + self.ff(self.ff_norm(a)), query_ok)


class CLSRSA(nn.Module):
    def __init__(self, config=None, *, execution_profile="recipe", activation_extra_gib=0):
        super().__init__()
        self.config = cfg = config or ModelConfig()
        if execution_profile not in ("recipe","cl-fast-v1") or activation_extra_gib < 0:
            raise ValueError("Invalid CL execution profile or activation budget")
        self.fast = execution_profile == "cl-fast-v1"
        self.activation_extra_gib = activation_extra_gib
        w, s, d = cfg.patch_width, cfg.stream_width, cfg.final_width
        self.tokenizer = CorrectedProjection(3*w, s)
        self.blocks = nn.ModuleList(DualStreamBlock(cfg) for _ in range(cfg.blocks))
        self.t_final = nn.LayerNorm(s)
        self.c_final = nn.LayerNorm(s, bias=False)
        self.root_pool = SeedPool(d, cfg.readout_heads, cfg.root_seeds)
        self.root_compress = CorrectedProjection(cfg.root_seeds*d, d)
        self.root_norm = nn.LayerNorm(d)
        self.root_self = MultiHeadAttention(d, cfg.readout_heads)
        self.root_score = nn.Sequential(nn.LayerNorm(d), StateLinear(d, 1))
        self.unpatch = StateLinear(d, w*d)
        self.point_pool = SeedPool(d, cfg.readout_heads, cfg.point_seeds, cfg.source_chunk_size)
        self.point_compress = CorrectedProjection(cfg.point_seeds*d, d)
        self.point_score = nn.Sequential(nn.LayerNorm(d), StateLinear(d, 1))
        if cfg.aux_reconstruction:
            self.mask_embedding = nn.Parameter(torch.empty(s))
            nn.init.normal_(self.mask_embedding,std=.02)
            self.reconstructor = nn.Sequential(StateLinear(d,d), nn.GELU(), StateLinear(d,d),
                                              nn.GELU(), StateLinear(d,1))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, CorrectedProjection) and m.correction is not None:
                nn.init.zeros_(m.correction.weight)
                nn.init.zeros_(m.correction.bias)
            if isinstance(m, ConvolutionalLagAttention):
                m.fast = self.fast
                nn.init.zeros_(m.salience.weight)

    def remove_reconstruction_head(self):
        """Convert a strictly loaded training model into the clean diagnostic model."""
        if self.config.aux_reconstruction:
            del self.mask_embedding, self.reconstructor
            self.config = replace(self.config, aux_reconstruction=False)
        return self

    def decay_parameter_groups(self, weight_decay):
        """Decoupled decay applies only to affine projection/FFN weights."""
        decay_ids = {id(m.weight) for m in self.modules() if isinstance(m, nn.Linear)}
        return [
            {"params": [p for p in self.parameters() if p.requires_grad and id(p) in decay_ids],
             "weight_decay": weight_decay},
            {"params": [p for p in self.parameters() if p.requires_grad and id(p) not in decay_ids],
             "weight_decay": 0.0},
        ]

    def tokenize(self, values, observed, time, channel_valid, row_valid=None):
        return self._tokenize_with_positions(values,observed,time,channel_valid,row_valid)[:3]

    def _tokenize_with_positions(self, values, observed, time, channel_valid, row_valid=None):
        if values.ndim != 3 or min(values.shape) < 1 or observed.shape != values.shape:
            raise ValueError("Expected nonempty values and observed tensors [batch,time,channel].")
        b, t, c = values.shape
        if time.shape != (b,t) or channel_valid.shape != (b,c):
            raise ValueError("Time and channel masks must match observation axes.")
        if row_valid is None:
            row_valid = torch.ones((b, t), dtype=torch.bool, device=values.device)
        if row_valid.shape != (b,t):
            raise ValueError("row_valid must have shape [batch,time].")
        w = self.config.patch_width
        pad = (-t) % w
        rows = F.pad(row_valid.bool(), (0,pad))
        obs = observed.bool() & channel_valid.bool()[:, None, :] & row_valid.bool()[:, :, None] & values.isfinite()
        clean = torch.where(obs, values, 0.0)
        x_patch = F.pad(clean.transpose(1, 2), (0,pad)).unflatten(-1, (-1,w))
        observed_padded = F.pad(obs.transpose(1, 2), (0,pad))
        obs_patch = observed_padded.unflatten(-1, (-1,w))
        valid = obs_patch.any(dim=-1)
        row_patch = rows.unflatten(-1, (-1,w))[:,None].expand_as(obs_patch)
        patch_input = torch.cat((x_patch, obs_patch.to(clean.dtype), row_patch.to(clean.dtype)), dim=-1)
        z = self.tokenizer(patch_input)
        pos = patch_positions(F.pad(time, (0,pad)), rows, w, z.shape[-1])
        return masked_rows(z + pos[:, None].to(z.dtype), valid), valid, observed_padded, pos

    def _run(self, fn, *args, rematerialize):
        if rematerialize and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False,preserve_rng_state=not self.fast)
        return fn(*args)

    def physical_patch_extent(self, row_valid):
        """Span through the final real row, including unobserved tail patches."""
        w = self.config.patch_width
        row_numbers = torch.arange(1,row_valid.shape[1]+1,device=row_valid.device)
        lengths = torch.where(row_valid,row_numbers,0).amax(-1)
        return (lengths + w - 1) // w

    def encode(self, tokens, query_valid, source_visible, patch_extent):
        temporal, relational = tokens, torch.zeros_like(tokens)
        geometry = None
        remat = self.config.checkpoint_blocks
        if self.fast:
            b,n,p = query_valid.shape
            if n>1:
                geometry = cached_geometry(source_visible,patch_extent,
                    torch.float64 if tokens.dtype==torch.float64 else torch.float32)
            # CL edge activations are quadratic in N, and the FFT may pad P to
            # the next power of two. Only retain complete graphs for small shapes.
            if self.activation_extra_gib >= 2 and b*n*p<=1024 and b*n*n*p<=32768 and p<=256:
                remat = False
        for block in self.blocks:
            temporal, relational = self._run(block, temporal, relational, query_valid, source_visible, patch_extent,
                                              geometry,remat,rematerialize=remat)
        return masked_rows(torch.cat((self.t_final(temporal), self.c_final(relational)), dim=-1), query_valid)

    def _encode_clean(self, values, observed, time, channel_valid, row_valid):
        rows = torch.ones_like(time,dtype=torch.bool) if row_valid is None else row_valid.bool()
        tokens, valid, observed_pad = self.tokenize(values, observed, time, channel_valid, rows)
        extent = self.physical_patch_extent(rows)
        encoded = self.encode(tokens,valid,valid,extent)
        return encoded, tokens, valid, observed_pad, rows, extent

    def root_only(self, values, observed, time, channel_valid, row_valid=None):
        """Efficient native root logits and evidence masks for trailing-window RCA."""
        encoded, _, valid, _, _, _ = self._encode_clean(values,observed,time,channel_valid,row_valid)
        return self.root_head(encoded,valid)

    def root_head(self, encoded, valid):
        b, c, p, d = encoded.shape
        present = valid.any(dim=-1)
        pooled = self.root_pool(encoded.reshape(b*c, p, d), valid.reshape(b*c, p))
        u = masked_rows(self.root_compress(pooled.reshape(b,c,-1)), present)
        z = self.root_norm(u)
        summary = u + self.root_self(z,z,present,present,self.config.source_chunk_size)
        logits = self.root_score(summary).squeeze(-1)
        return torch.where(present, logits, 0.0), present

    def _point_chunk(self, encoded, observed):
        b,c,p,d = encoded.shape
        w = self.config.patch_width
        projected = self.unpatch(encoded)
        points = projected.reshape(b,c,p,w,d)
        features = points.reshape(b,c,p*w,d).transpose(1,2).reshape(b*p*w,c,d)
        valid = observed.transpose(1,2).reshape(b*p*w,c)
        pooled = self.point_pool(features, valid)
        summarised = self.point_compress(pooled.flatten(1))
        logits = self.point_score(summarised).reshape(b,p*w)
        return torch.where(valid.any(-1).reshape(b,p*w), logits, 0.0)

    def _reconstruction_sum(self,tokens,valid,selected,values,observed_pad,time,row_valid,patch_extent,pos=None):
        if selected.shape != valid.shape or selected.dtype != torch.bool:
            raise ValueError("reconstruction mask must be boolean [B,C,P]")
        selected = selected & valid
        w, d = self.config.patch_width, self.config.final_width
        pad = (-values.shape[1]) % w
        if pos is None:
            pos = patch_positions(F.pad(time,(0,pad)),F.pad(row_valid,(0,pad)),w,tokens.shape[-1])
        masked = (pos[:,None].to(tokens.dtype) + self.mask_embedding.to(tokens.dtype))
        memory = self.encode(torch.where(selected[...,None],masked,tokens), valid, valid & ~selected, patch_extent)[selected]
        observed = observed_pad.unflatten(-1,(-1,w))[selected]
        target = F.pad(values.transpose(1,2),(0,pad)).unflatten(-1,(-1,w))[selected]
        def reconstruct(x,y,measured):
            patch = self.unpatch(x)
            points = patch.reshape(-1,w,d)
            prediction = self.reconstructor(points).squeeze(-1).float()
            residual = prediction - torch.where(measured,y,0.0).float()
            return torch.where(measured,residual.square(),0.).sum()
        stride = self.config.patch_chunk_size * valid.shape[1]
        # A zero-length slice still connects all auxiliary parameters to DDP.
        terms = [self._run(reconstruct,memory[i:i+stride],target[i:i+stride],observed[i:i+stride],
                           rematerialize=self.config.checkpoint_decoder)
                 for i in range(0,max(1,len(memory)),stride)]
        return torch.stack(terms).sum()

    def forward(self, values, observed, time, channel_valid, row_valid=None, reconstruction_mask=None, *,
                reconstruction_only=False):
        """Return logits and validity. Invalid logits are neutral placeholders.

        For scores use where(valid, sigmoid(logits), 0), preserving all benchmark
        rows and eligible candidates. time is the physical clock, not a row index.
        """
        rows = torch.ones_like(time,dtype=torch.bool) if row_valid is None else row_valid.bool()
        tokens,valid,observed_pad,pos = self._tokenize_with_positions(values,observed,time,channel_valid,rows)
        patch_extent = self.physical_patch_extent(rows)
        cached_pos = pos if self.fast and not time.requires_grad else None
        if reconstruction_only:
            if reconstruction_mask is None or not self.config.aux_reconstruction:
                raise ValueError("Reconstruction view requires its mask and decoder")
            return {"reconstruction_sse": self._reconstruction_sum(tokens,valid,reconstruction_mask,values,
                observed_pad,time,rows,patch_extent,cached_pos)}
        encoded = self.encode(tokens,valid,valid,patch_extent)
        root_logits, root_valid = self.root_head(encoded, valid)
        w, chunk = self.config.patch_width, self.config.patch_chunk_size
        point_scores = []
        for start in range(0, encoded.shape[2], chunk):
            stop = min(start + chunk, encoded.shape[2])
            point_scores.append(self._run(self._point_chunk, encoded[:,:,start:stop],
                                          observed_pad[:,:,start*w:stop*w],
                                          rematerialize=self.config.checkpoint_decoder))
        t = values.shape[1]
        output = {"root_logits": root_logits, "root_valid": root_valid,
                "anomaly_logits": torch.cat(point_scores, dim=-1)[:, :t],
                "anomaly_valid": observed_pad.any(dim=1)[:, :t]}
        if reconstruction_mask is not None:
            if not self.config.aux_reconstruction:
                raise ValueError("the reconstruction control must be enabled in ModelConfig")
            output["reconstruction_sse"] = self._reconstruction_sum(
                tokens, valid, reconstruction_mask, values, observed_pad, time, rows, patch_extent,cached_pos)
        return output


# The platform's existing training and benchmark adapters import this name.
SRSA = ShiftedAttentionModel = CLSRSA
