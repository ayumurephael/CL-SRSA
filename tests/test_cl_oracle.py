"""Independent time-domain specification for both CL-SRSA routing and readout.

Project and compare all inputs and learned parameters, including gradients through
the *global* denominator. Tiny fixtures intentionally span several donor tiles.
"""
import math

import pytest
import torch
from torch.nn import functional as F

from shifted_attention.cl_lag import align_lagged_slots, cached_geometry


DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


@pytest.fixture(scope="module", autouse=True)
def precise_matrix_products():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def direct_slots(rq, rk, salience_logits, key, value, visible, extent, theta_eps,
                 theta_pos, theta_neg):
    """Literal O(P^2) signed shifting: no frequencies, tiles or production helpers."""
    b, h, k, n, p, d = rq.shape
    lags = torch.arange(1-p, p, device=rq.device)
    t = torch.arange(p, device=rq.device)
    clock = t[None, :] - lags[:, None]                        # [lag,time]
    inside = (clock >= 0)[None] & (clock[None] < extent[:, None, None])
    receive_grid = t[None, :] < extent[:, None]
    safe = clock.clamp(0, p-1)
    observed = visible & receive_grid[:, None, :]
    donor = observed[:, :, safe] & inside[:, None, :, :]       # [B,J,lag,time]
    pi = F.softplus(salience_logits) * observed[:, None, None]
    shifted_pi = pi[..., safe] * inside[:, None, None, None]
    q = rq * pi.unsqueeze(-1)
    kshift = rk[..., safe, :] * shifted_pi.unsqueeze(-1)
    corr = torch.einsum("bhkitd,bhkjltd->bhkijl", q, kshift)
    weight = torch.einsum("bhkit,bhkjlt->bhkijl", pi, shifted_pi)
    count = (observed[:, :, None, None, :] & donor[:, None, :, :, :]).sum(-1)
    eligible = (count > 0) & ~torch.eye(n, dtype=torch.bool, device=rq.device)[None, :, :, None]
    eps = .05 + F.softplus(theta_eps)
    penalty = (F.softplus(theta_pos)[..., None] * lags.clamp_min(0)
               + F.softplus(theta_neg)[..., None] * (-lags).clamp_min(0))
    scores = corr / ((eps[None, :, :, None, None, None] + weight) * math.sqrt(d))
    scores = scores - penalty[None, :, :, None, None, :] / extent.clamp_min(1)[:, None, None, None, None, None]
    eligible = eligible[:, None, None]
    scores = scores.masked_fill(~eligible, -torch.inf)
    any_donor = eligible.any(dim=(-2, -1), keepdim=True)
    scores = torch.where(any_donor, scores, 0.)
    kernel = scores.flatten(-2).softmax(-1).reshape_as(scores) * eligible
    x = torch.cat((key, value), dim=-1)[..., safe, :] * donor[:, None, :, :, :, None]
    summed = torch.einsum("bhkijl,bhjltd->bhkitd", kernel, x)
    live_mass = torch.einsum("bhkijl,bjlt->bhkit", kernel, donor.to(rq.dtype))
    missed = inside[:, None, :, :] & ~donor
    missing_mass = torch.einsum("bhkijl,bjlt->bhkit", kernel, missed.to(rq.dtype))
    live = (live_mass > 1.e-5) & receive_grid[:, None, None, None, :]
    slots = torch.where(live[..., None], summed / (1-missing_mass).clamp_min(1.e-5)[..., None], 0)
    sk, sv = slots.transpose(2, 3).split([key.shape[-1], value.shape[-1]], dim=-1)
    return sk, sv, live.transpose(2, 3)


def make_case(dtype, device, n=4, p=5):
    torch.manual_seed(17231)
    b, h, k = 3, 2, 2
    def draw(*shape):
        return torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    features = [draw(b,h,k,n,p,3), draw(b,h,k,n,p,3), draw(b,h,k,n,p),
                draw(b,h,n,p,2), draw(b,h,n,p,2)]
    theta = [draw(h,k) for _ in range(3)]
    extent = torch.tensor([p, max(1,p-2), 0], device=device)
    m = torch.rand(b,n,p, device=device) > .27
    m &= torch.arange(p, device=device)[None,None] < extent[:,None,None]
    m[0,0,0] = True
    if n > 2:
        m[0,-1] = False
        m[0,1,p-1] = True
    # Same underlying inputs but independent eager/autograd branches.
    return (*features, m, extent, *theta)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("dtype,n,p,remat", [
    (torch.float64,4,5,True), (torch.float32,4,6,True), (torch.float64,4,1,False),
    (torch.float64,1,3,True), (torch.float64,2,2,False),
])
def test_all_projected_inputs_and_scales_against_direct(device, dtype, n, p, remat, fast):
    args = make_case(dtype, device, n, p)
    leaves = [x for x in args if x.requires_grad]
    expected = direct_slots(*args)
    actual = align_lagged_slots(*args, head_tile=1, receiver_tile=2,
                                donor_tile=2, rematerialize=remat, online=fast,
                                geometry=cached_geometry(args[5], args[6], dtype) if fast else None)
    torch.testing.assert_close(actual[2], expected[2])
    grad_weights = [torch.randn_like(x) for x in expected[:2]]
    atol = 4.e-5 if dtype is torch.float32 else 1.e-9
    def vjp(outputs):
        obj = sum((out * v).sum() for out,v in zip(outputs, grad_weights))
        return torch.autograd.grad(obj, leaves, allow_unused=True)
    for out, gold in zip(actual[:2], expected[:2]):
        torch.testing.assert_close(out, gold, rtol=atol, atol=atol)
    # An optimized single-channel path may bypass score projections.
    for g, ref, leaf in zip(vjp(actual), vjp(expected), leaves):
        zero = torch.zeros_like(leaf)
        torch.testing.assert_close(zero if g is None else g, zero if ref is None else ref,
                                   rtol=atol, atol=atol)


def direct_attention(layer, z, prior, query, visible, extent):
    b,n,p,_ = z.shape
    h,k,d = layer.heads,layer.slots,layer.route_dim
    def heads(projected):
        return projected.reshape(b,n,p,h,-1).permute(0,3,1,2,4)
    def routes(projected):
        return projected.reshape(b,n,p,h,k,d).permute(0,3,4,1,2,5)
    q, key = heads(layer.q_proj(z)), heads(layer.k_proj(z))
    value = heads(layer.v_proj(torch.cat([z,layer.value_norm(prior)], dim=-1)))
    salience = layer.salience(z).reshape(b,n,p,h,k).permute(0,3,4,1,2)
    sk,sv,live = direct_slots(routes(layer.route_q(z)), routes(layer.route_k(z)),
                              salience, key, value, visible, extent,
                              layer.theta_eps, layer.theta_pos, layer.theta_neg)
    score = torch.einsum("bhipd,bhikvd->bhipkv", q, sk) / math.sqrt(q.shape[-1])
    t = torch.arange(p,device=z.device)
    radius = (layer.lag_bias.shape[-1]-1)//2
    index = (t[:,None]-t[None,:]).clamp(-radius,radius)+radius
    score = score + layer.lag_bias[:,index][None,:,None,:,None,:]
    ok = live.unsqueeze(3)
    score = score.masked_fill(~ok, -torch.inf)
    score = torch.where(ok.any(dim=(-2,-1), keepdim=True),score,0.)
    weights = score.flatten(-2).softmax(-1).reshape_as(score) * ok
    y = torch.einsum("bhipkv,bhikvd->bhipd",weights,sv).permute(0,2,3,1,4).flatten(-2)
    return layer.out_proj(y*layer.gate_proj(z).sigmoid()) * query.unsqueeze(-1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_attention_projection_gate_and_all_parameter_vjps(dtype,device):
    from shifted_attention.cl_channel import ConvolutionalLagAttention
    from shifted_attention.config import ModelConfig
    torch.manual_seed(38058)
    cfg = ModelConfig.fixture()
    layer = ConvolutionalLagAttention(cfg).to(device=device,dtype=dtype)
    # Nonzero and asymmetric biases expose axis reversals and pre/post gating mistakes.
    with torch.no_grad():
        layer.lag_bias.normal_()
        layer.salience.weight.normal_(std=.15)
    z,c = [torch.randn(2,4,5,cfg.stream_width,device=device,dtype=dtype,requires_grad=True)
           for _ in range(2)]
    _,_,_,_,_,visible,extent,*_ = make_case(dtype,device)
    visible,extent = visible[:2],extent[:2]
    query = visible.clone()
    query[0,1,1] = True
    expected = direct_attention(layer,z,c,query,visible,extent)
    actual = layer(z,c,query,visible,extent)
    tol = 8.e-5 if dtype is torch.float32 else 1.e-9
    torch.testing.assert_close(actual, expected, atol=tol,rtol=tol)
    probe = torch.randn_like(actual)
    names = dict(layer.named_parameters(), temporal_input=z, relational_input=c)
    for name, produced, gold in zip(names,
            torch.autograd.grad(actual, list(names.values()), probe),
            torch.autograd.grad(expected, list(names.values()), probe)):
        torch.testing.assert_close(produced, gold, atol=tol,rtol=tol, msg=lambda m: name+"\n"+m)


def test_uniform_limit_and_signed_pulse_with_no_simultaneous_observations():
    from shifted_attention.cl_lag import diagnostic_lag_weights
    dtype = torch.float64
    n,p = 3,5
    z = torch.zeros(1,1,1,n,p,1,dtype=dtype)
    value = torch.arange(n*p,dtype=dtype).reshape(1,1,n,p,1)
    all_live = torch.ones(1,n,p,dtype=torch.bool)
    extent = torch.tensor([p])
    eps = torch.zeros(1,1,dtype=dtype)
    flat = torch.full_like(eps,-torch.inf)   # Exact constant score.
    _, aligned, valid = align_lagged_slots(z,z,z[...,0],value,value,all_live,extent,
                                           eps,flat,flat,donor_tile=1)
    expected = torch.stack([value[:,:,torch.arange(n)!=i].sum(dim=(2,3))
                            for i in range(n)],dim=2)/((n-1)*(2*p-1))
    torch.testing.assert_close(aligned,expected[:,:,:,None,None,:].expand_as(aligned))
    assert valid.all()
    sparse = torch.zeros_like(all_live)
    sparse[0,0,4]=True      # receiver responds three blocks after donor
    sparse[0,1,1]=True
    diagnostic = diagnostic_lag_weights(z,z,z[...,0],sparse,extent,eps,flat,flat)
    w = diagnostic["joint_weights"][0,0,0,0]
    assert torch.equal(w.nonzero(),torch.tensor([[1,3+p-1]])) and w.sum()==1
    _, aligned, valid = align_lagged_slots(z,z,z[...,0],value,value,sparse,extent,eps,flat,flat)
    assert valid[0,0,0,0].tolist()==[False,False,False,False,True]
    torch.testing.assert_close(aligned[0,0,0,0,4],value[0,0,1,1])


@pytest.mark.parametrize("n,all_missing",[(1,False),(4,True)])
def test_empty_donor_zero_gradient_ddp(n,all_missing):
    from shifted_attention.cl_channel import ConvolutionalLagAttention
    from shifted_attention.config import ModelConfig
    layer = ConvolutionalLagAttention(ModelConfig.fixture())
    z,c = [torch.randn(2,n,4,16,requires_grad=True) for _ in range(2)]
    known = torch.full(z.shape[:3],not all_missing)
    out = layer(z,c,known,known,torch.tensor([4,4]))
    assert out.count_nonzero()==0
    out.sum().backward()
    for tensor in (*layer.parameters(), z, c):
        assert tensor.grad is not None and tensor.grad.count_nonzero()==0


@pytest.mark.parametrize("device", DEVICES)
def test_bf16_dual_view_with_tiled_second_stage_gradients(device):
    from dataclasses import replace
    from shifted_attention.config import ModelConfig
    from shifted_attention.model import CLSRSA
    cfg = replace(ModelConfig.fixture(),source_chunk_size=2,time_chunk_size=3)
    model = CLSRSA(cfg).to(device)
    x = torch.randn(2,23,3,device=device)
    obs = torch.rand_like(x) > .15
    inputs = (x,obs,torch.arange(23,dtype=torch.double,device=device).expand(2,-1),obs.any(1))
    masked = torch.zeros(2,3,3,dtype=torch.bool,device=device)
    masked[0,0,0] = True
    with torch.autocast(device,dtype=torch.bfloat16):
        out = model(*inputs,reconstruction_mask=masked)
        objective = sum(out[k].float().mean() for k in ("anomaly_logits","root_logits","reconstruction_sse"))
    objective.backward()
    assert torch.isfinite(objective)
    for name,param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name


@pytest.mark.parametrize("device", DEVICES)
def test_bf16_fused_readout_uses_native_bias_dtype(device, monkeypatch):
    from shifted_attention.cl_channel import ConvolutionalLagAttention
    from shifted_attention.config import ModelConfig
    module = ConvolutionalLagAttention(ModelConfig()).to(device)
    q = torch.randn(4, 8, 32, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(4, 8, 64, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    live = torch.ones(k.shape[:-1], device=device, dtype=torch.bool)
    native = F.scaled_dot_product_attention
    def check(query, key, value, *, attn_mask, dropout_p):
        assert attn_mask.dtype == query.dtype
        return native(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p)
    monkeypatch.setattr(F, "scaled_dot_product_attention", check)
    module._match(q, k, v, live).sum().backward()
    for t in (q, k, v, module.lag_bias):
        assert t.grad is not None and t.grad.isfinite().all()
