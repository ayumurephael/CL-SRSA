"""Architecture-level contracts for the deployed and pretraining models."""
from dataclasses import asdict, replace

import pytest
import torch
from torch.nn import functional as F

from shifted_attention.config import ModelConfig
from shifted_attention.model import SRSA
from shifted_attention.evaluation.inference import Predictor


def inputs():
    torch.manual_seed(72)
    x = torch.randn(2, 19, 3)
    obs = torch.rand_like(x) > .24
    obs[1,:,2] = False
    obs[0,1] = False
    return x, obs, torch.arange(19, dtype=torch.double).expand(2,-1), obs.any(1)


def test_production_parameter_counts_and_training_only_weights():
    with torch.device("meta"):
        model = SRSA()
    assert len(model.blocks) == 8 and len({id(b) for b in model.blocks}) == 8
    assert sum(p.numel() for p in model.blocks[0].channel_attention.parameters()) == 659896
    assert sum(p.numel() for p in model.parameters()) == 29542083
    assert sum(p.numel() for p in model.remove_reconstruction_head().parameters()) == 29016002


@pytest.mark.parametrize("budget",[0,6])
def test_fast_split_views_match_native_full_gradient(budget):
    cfg=replace(ModelConfig.fixture(), blocks=2, lag_donor_tile=1, lag_receiver_tile=1,
                checkpoint_blocks=True, checkpoint_decoder=True, source_chunk_size=2,time_chunk_size=1)
    native=SRSA(cfg).train()
    fast=SRSA(cfg,execution_profile="cl-fast-v1",activation_extra_gib=budget).train()
    fast.load_state_dict(native.state_dict(),strict=True)
    x,obs,time,active=inputs()
    _,valid,_=native.tokenize(x,obs,time,active)
    masked=torch.zeros_like(valid)
    masked[:,:,1]=valid[:,:,1]
    truth=native(x,obs,time,active,reconstruction_mask=masked)
    clean=fast(x,obs,time,active)
    recon=fast(x,obs,time,active,reconstruction_mask=masked,reconstruction_only=True)
    assert set(recon)=={"reconstruction_sse"}
    for key in truth:
        torch.testing.assert_close((recon|clean)[key],truth[key],atol=2e-5,rtol=2e-5)
    def score(output):
        return output["anomaly_logits"].square().mean()+output["root_logits"].square().mean()
    (score(truth)+truth["reconstruction_sse"]/100).backward()
    score(clean).backward()
    (recon["reconstruction_sse"]/100).backward()
    for (name,a),(other,b) in zip(native.named_parameters(),fast.named_parameters(),strict=True):
        assert name==other and a.grad is not None and b.grad is not None
        torch.testing.assert_close(a.grad,b.grad,atol=3e-5,rtol=2e-4,msg=name)


def test_channel_set_equivariance_padding_and_missing_point():
    model = SRSA(ModelConfig.fixture()).eval()
    x, obs, time, active = inputs()
    y = model(x, obs, time, active)
    order = [1,2,0]
    perm = model(x[:,:,order], obs[:,:,order], time, active[:,order])
    torch.testing.assert_close(y["root_logits"][:,order],perm["root_logits"])
    torch.testing.assert_close(y["anomaly_logits"],perm["anomaly_logits"])
    assert not y["anomaly_valid"][0,1] and not y["root_valid"][1,2]
    # Append arbitrary values under missing channels/rows. Their clock may be invalid.
    xp = F.pad(x, (0,1,0,8), value=float("nan"))
    op = F.pad(obs,(0,1,0,8),value=False)
    tp = F.pad(time,(0,8),value=float("nan"))
    rows = torch.arange(27).expand(2,-1) < 19
    padded = model(xp,op,tp,F.pad(active,(0,1)),rows)
    torch.testing.assert_close(padded["root_logits"][:,:3], y["root_logits"],atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(padded["anomaly_logits"][:,:19],y["anomaly_logits"],atol=1e-5,rtol=1e-5)


def test_no_relation_for_single_channel_but_own_time_readout_is_live():
    model = SRSA(ModelConfig.fixture()).eval()
    x, obs, time, active = inputs()
    tokens, q, _ = model.tokenize(x[:,:,:1],obs[:,:,:1],time,active[:,:1])
    h = model.encode(tokens,q,q,model.physical_patch_extent(torch.ones_like(time,dtype=torch.bool)))
    assert h[...,model.config.stream_width:].count_nonzero()==0
    assert h[...,:model.config.stream_width].abs().max()>0
    for block in model.blocks:
        assert block.channel_attention.out_proj.bias is None


def test_masked_view_cannot_copy_hidden_values_and_has_distinct_supervision():
    model = SRSA(ModelConfig.fixture()).eval()
    x, obs, time, active = inputs()
    _, q, _ = model.tokenize(x,obs,time,active)
    mask = torch.zeros_like(q)
    mask[0,0,1] = True
    predictions = []
    handle = model.reconstructor.register_forward_hook(
        lambda m,args,out: predictions.append(out.detach().clone()))
    clean = model(x,obs,time,active)
    original = model(x,obs,time,active,reconstruction_mask=mask)
    changed_x = x.clone()
    changed_x[0,8:16,0] += 100
    changed = model(changed_x,obs,time,active,reconstruction_mask=mask)
    handle.remove()
    torch.testing.assert_close(clean["root_logits"], original["root_logits"])
    torch.testing.assert_close(clean["anomaly_logits"], original["anomaly_logits"])
    torch.testing.assert_close(predictions[0],predictions[1],rtol=0,atol=0)
    assert changed["reconstruction_sse"]>original["reconstruction_sse"]
    original["reconstruction_sse"].backward()
    assert model.unpatch.weight.grad.abs().sum()>0
    assert model.tokenizer.skip.weight.grad.abs().sum()>0
    assert model.point_pool.seeds.grad is None and model.root_pool.seeds.grad is None


def test_strict_checkpoint_and_inference(tmp_path):
    cfg = ModelConfig.fixture()
    x, obs, time, active = inputs()
    model = SRSA(cfg).eval()
    old = model(x,obs,time,active)
    file = tmp_path/"good.pt"
    bundle = {"model_config":asdict(cfg),"model":model.state_dict()}
    torch.save(bundle,file)
    predictor = Predictor(file, "cpu")
    assert not predictor.model.config.aux_reconstruction
    new = predictor.model(x,obs,time,active)
    torch.testing.assert_close(old["anomaly_logits"],new["anomaly_logits"])
    del bundle["model_config"]["architecture_id"]
    torch.save(bundle,file)
    with pytest.raises(ValueError,match="architecture"):
        Predictor(file,"cpu")


def test_dual_view_uses_last_real_row_and_all_projection_gradients():
    cfg = replace(ModelConfig.fixture(), blocks=2, lag_receiver_tile=2, lag_donor_tile=1,
                  time_chunk_size=2,source_chunk_size=2,checkpoint_blocks=True)
    model = SRSA(cfg)
    x,obs,time,active = inputs()
    x[0,1,1] = float("inf")
    obs[0,1,1] = True
    rows = torch.ones_like(time,dtype=torch.bool)
    rows[0,8:16] = False       # An interior hole occupies its time position.
    rows[1,11:] = False
    obs[0,16:] = False         # A fully missing real tail still occupies a position.
    expected_extent = torch.tensor([3,2])
    assert torch.equal(model.physical_patch_extent(rows),expected_extent)
    seen = []
    hook = model.blocks[0].channel_attention.register_forward_pre_hook(
        lambda module,args: seen.append(args[-1].detach().clone()))
    mask = torch.zeros(2,3,3,dtype=torch.bool)
    mask[1,1,0] = True
    out = model(x, obs, time, active, rows, mask)
    hook.remove()
    assert len(seen) == 2 and all(torch.equal(x,expected_extent) for x in seen)
    assert not out["anomaly_valid"][0,1]
    objective = out["root_logits"].sum() + out["anomaly_logits"].sum() + out["reconstruction_sse"]
    objective.backward()
    for name,param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    with torch.no_grad():
        layer = model.blocks[0].channel_attention
        assert layer.salience.weight.count_nonzero() == 0
        for scale in (.05+F.softplus(layer.theta_eps), F.softplus(layer.theta_pos), F.softplus(layer.theta_neg)):
            torch.testing.assert_close(scale, torch.ones_like(scale))
        decay, no_decay = model.decay_parameter_groups(.1)
        assert id(layer.salience.weight) in {id(x) for x in decay["params"]}
        assert {id(x) for x in [layer.theta_eps,layer.theta_pos,layer.theta_neg,layer.lag_bias]}.issubset(
            {id(x) for x in no_decay["params"]})
