from dataclasses import replace
import numpy as np
import torch

from shifted_attention.config import ModelConfig
from shifted_attention.model import SRSA
from shifted_attention.mechanism import probe_batch
from shifted_attention.precision import check_precision
from shifted_attention.profiling import forward_flops,profile
from shifted_attention.resources import ResourceMeter


def test_probe_eligible_denominators_and_lag_mass():
    torch.manual_seed(13)
    model = SRSA(ModelConfig.fixture()).double().eval()
    layer = model.blocks[0].channel_attention
    z,c = [torch.randn(1,4,5,16,dtype=torch.double) for _ in range(2)]
    vis = torch.tensor([[[1,1,1,0,0],[1,1,0,1,0],[0,1,0,1,0],[0,0,0,0,1]]],dtype=torch.bool)
    extent = torch.tensor([5])
    d = layer.route_weights(z,vis,extent)
    joint = d["joint_weights"]
    # Even channels without simultaneous observations can match at nonzero lag.
    assert d["candidate_count"].tolist() == [[3,3,3,3]]
    torch.testing.assert_close(joint.sum(dim=(-1,-2)), torch.ones_like(joint[...,0,0]))
    torch.testing.assert_close(joint.sum(-1),d["weights"])
    torch.testing.assert_close(d["conditional_lag_weights"]*d["weights"][...,None],joint)
    assert joint.diagonal(dim1=3,dim2=4).count_nonzero()==0
    assert d["lags"].tolist()==list(range(-4,5))
    assert d["support_count"][0,3,0].tolist()==[0,0,0,0,0,0,1,1,1]
    empty = layer.route_weights(z[:,:1],vis[:,:1],extent)["joint_weights"]
    assert empty.count_nonzero()==0 and not joint.requires_grad


def test_precision_and_live_model_hook():
    model=SRSA(ModelConfig.fixture())
    result=check_precision(model,"cpu",draws=1)
    assert sum(result["mask_mismatches"].values())==0
    assert result["errors"]["fp32_vs_fp64"]["relation_output"]["maximum"]<1e-5
    x=torch.randn(2,17,3)
    batch=dict(values=x,observed=torch.ones_like(x,dtype=torch.bool),
               time=torch.arange(17,dtype=torch.float64).expand(2,-1),
               channel_valid=torch.ones(2,3,dtype=torch.bool),
               row_valid=torch.ones(2,17,dtype=torch.bool))
    data=probe_batch(model.eval(),batch,[0])
    report = data["layers"]["0"]
    assert report["source_marginal_entropy_nats"]["count"]==2*3*2*2
    assert abs(report["joint_row_sum"]["min"]-1) < 1e-5
    assert abs(sum(report[key]["mean"] for key in ("live_mass","missing_mass","out_of_window_mass"))-1) < 1e-5
    assert not model.blocks[0].channel_attention._forward_pre_hooks


class MockDataset:
    table=np.array([(3,b"af")],dtype=[("n","i8"),("id","S2")])

    def __getitem__(self, i):
        x=torch.randn(49,3)
        return dict(values=x,observed=torch.ones_like(x,dtype=torch.bool),time=torch.arange(49).double(),
                    channel_valid=torch.ones(3,dtype=torch.bool),Y=torch.ones(49,dtype=torch.bool),
                    Y_known=torch.ones(49,dtype=torch.bool),R=torch.full((3,),False),
                    R_known=torch.ones(3,dtype=torch.bool),E=torch.ones(3,dtype=torch.bool),index=i)


def test_accounting_matches_real_forward_and_encoder_for_empty_reconstruction():
    torch.manual_seed(3)
    cfg=ModelConfig.fixture()
    model=SRSA(cfg)
    row,=profile(MockDataset(),model,[3],1,0,torch.device("cpu"))
    a=forward_flops(cfg,1,49,3,row["masked_patches"])
    assert row["joint_forward_gemm_flops"]==a["joint"]
    assert row["auxiliary_encoder_gemm_flops"]==a["encoder"]
    assert row["auxiliary_decoder_gemm_flops"]==row["masked_patches"]*cfg.patch_width*(6*cfg.final_width**2+2*cfg.final_width)
    assert forward_flops(cfg,1,49,3,0)["auxiliary"]==a["encoder"]
    assert forward_flops(replace(cfg,aux_reconstruction=False),1,49,3,0)["auxiliary"]==0
    wider = replace(cfg,route_slots=cfg.route_slots+1)
    assert forward_flops(wider,1,49,3,0)["total"]>a["total"]
    meter=ResourceMeter(torch.device("cpu"))
    meter.train()
    meter.count_forwards([{"values":torch.empty(1,49,3)}],cfg,[row["masked_patches"]])
    meter.pause_train()
    assert meter.report()["joint_forward_gemm_flops"]==a["joint"]
