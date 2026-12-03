"""Opt-in CL-SRSA source, lag and availability probes for small fixed windows."""
import torch
from torch.nn import functional as F


def _summary(values):
    x = values.flatten().double()
    return {"count":x.numel(), "mean":x.mean().item() if x.numel() else None,
            "min":x.min().item() if x.numel() else None, "max":x.max().item() if x.numel() else None}


def _report(layer, inputs, include_weights):
    z, _, query, source, extent = inputs
    routes = layer.route_weights(z, source, extent)
    joint = routes["joint_weights"]   # [B,H,K,I,J,2P-1]
    marginal = routes["weights"]
    row_ok = marginal.sum(-1) > 0
    conditional = routes["conditional_lag_weights"]
    p = source.size(-1)
    domain = torch.arange(p,device=z.device)[None,:] < extent[:,None]
    live = joint.new_zeros((*joint.shape[:4],p))
    miss = torch.zeros_like(live)
    for offset in range(1-p,p):
        v = slice(max(0,offset),min(p,p+offset))
        j = slice(max(0,-offset),min(p,p-offset))
        w = joint[...,p-1+offset]
        visible = source[:,:,j]
        missing = domain[:,None,j] & ~visible
        live[...,v] += torch.einsum("bhkij,bjv->bhkiv", w,visible.to(w.dtype))
        miss[...,v] += torch.einsum("bhkij,bjv->bhkiv", w,missing.to(w.dtype))
    active = row_ok[...,None] & domain[:,None,None,None,:]
    out = 1-live-miss
    entropy = -torch.special.xlogy(marginal,marginal).sum(-1)
    lag_entropy = -torch.special.xlogy(conditional,conditional).sum(-1)
    data = {"query_count":int(query.sum()), "eligible_receivers":int(row_ok.sum()),
            "candidate_count":_summary(routes["candidate_count"]),
            "joint_row_sum":_summary(joint.sum((-1,-2))[row_ok]),
            "source_marginal_entropy_nats":_summary(entropy[row_ok]),
            "conditional_lag_entropy_nats":_summary(lag_entropy[marginal>0]),
            "live_mass":_summary(live[active]),"missing_mass":_summary(miss[active]),
            "out_of_window_mass":_summary(out[active]),
            "live_fraction":_summary((live[active]>1e-5).float()),
            "shrinkage":(.05+F.softplus(layer.theta_eps)).tolist(),
            "positive_slope":F.softplus(layer.theta_pos).tolist(),
            "negative_slope":F.softplus(layer.theta_neg).tolist()}
    if include_weights:
        for name in ("joint_weights","weights","lags","support_count","conditional_lag_weights"):
            data[name] = routes[name].cpu().tolist()
    return data


@torch.inference_mode()
def probe_batch(model, batch, layers=None, *, include_weights=False):
    ids = list(range(len(model.blocks))) if layers is None else list(layers)
    if not ids or len(set(ids))!=len(ids) or any(i<0 or i>=len(model.blocks) for i in ids):
        raise ValueError("Select distinct valid zero-based encoder layers")
    handles, results = [], {}
    def hook_for(index):
        def collect(module,args):
            results[str(index)] = _report(module,args,include_weights)
        return collect
    try:
        for i in ids:
            handles.append(model.blocks[i].channel_attention.register_forward_pre_hook(hook_for(i)))
        model(*(batch[k] for k in ("values","observed","time","channel_valid","row_valid")))
    finally:
        for hook in handles:
            hook.remove()
    return {"view":"clean","weight_axes":"batch,head,slot,receiver,donor,receiver_minus_donor_lag",
            "layers":results}
