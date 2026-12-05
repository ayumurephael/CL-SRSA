"""CL-SRSA relation increment: align donor clocks, then attend across slot/time."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .attention import StateLinear, accumulation_dtype, bf16_autocast, masked_rows
from .cl_lag import align_lagged_slots
from .lag_vjp import read_lag


class ConvolutionalLagAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        s, h, k = config.stream_width, config.relation_heads, config.route_slots
        self.config = config
        self.fast = False
        self.heads, self.slots, self.head_dim = h, k, s // h
        self.route_dim, self.radius = config.route_dim, config.lag_radius
        self.q_proj = StateLinear(s, s, bias=False)
        self.k_proj = StateLinear(s, s, bias=False)
        self.v_proj = StateLinear(2*s, s, bias=False)
        self.value_norm = nn.LayerNorm(s, bias=False)
        self.gate_proj = StateLinear(s, s, bias=False)
        self.out_proj = StateLinear(s, s, bias=False)
        self.route_q = StateLinear(s, h*k*self.route_dim, bias=False)
        self.route_k = StateLinear(s, h*k*self.route_dim, bias=False)
        self.salience = StateLinear(s, h*k, bias=False)
        self.theta_eps = nn.Parameter(torch.full((h,k), math.log(math.expm1(.95))))
        self.theta_pos = nn.Parameter(torch.full((h,k), math.log(math.expm1(1.0))))
        self.theta_neg = nn.Parameter(torch.full((h,k), math.log(math.expm1(1.0))))
        self.lag_bias = nn.Parameter(torch.zeros(h, 2*self.radius+1))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(self.salience.weight)

    def _routes(self, z):
        def pack(layer):
            return layer(z).unflatten(-1, (self.heads,self.slots,self.route_dim)).permute(0,3,4,1,2,5)
        salience = self.salience(z).unflatten(-1, (self.heads,self.slots)).permute(0,3,4,1,2)
        return pack(self.route_q), pack(self.route_k), salience

    @torch.no_grad()
    def route_weights(self, z, source_visible, patch_extent):
        """Dense diagnostics for small fixtures; never called by ordinary forward."""
        from .cl_lag import diagnostic_lag_weights
        return diagnostic_lag_weights(*self._routes(z), source_visible, patch_extent,
                                      self.theta_eps, self.theta_pos, self.theta_neg)

    def _match(self, query, key, value, live):
        # [B*I,H,P,e] queries, [B*I,H,KP,e] aligned donors, head-specific support.
        p, kp = query.shape[-2], key.shape[-2]
        indices = torch.arange(p, device=query.device)
        donor_time = indices.repeat(self.slots)
        live = live.unsqueeze(-2)
        nonempty = live.any(-1, keepdim=True)
        size = max(512,self.config.source_chunk_size) if self.fast else self.config.source_chunk_size
        output = []
        query_tile = max(256,self.config.time_chunk_size) if self.fast else self.config.time_chunk_size
        for start in range(0,p,query_tile):
            t = slice(start,min(start+query_tile,p))
            q = query[:,:,t]
            def bias(a,b):
                lag = indices[t,None] - donor_time[None,a:b]
                offset = lag.clamp(-self.radius,self.radius)+self.radius
                return read_lag(self.lag_bias,offset) if self.fast else self.lag_bias[:,offset]
            if kp <= self.config.source_chunk_size:
                # SDPA can safely evaluate an empty row on dummy keys, then discard it.
                mask = bias(0,kp).unsqueeze(0).masked_fill(~(live | ~nonempty), -torch.inf)
                out = F.scaled_dot_product_attention(q,key,value,attn_mask=mask.to(q.dtype),dropout_p=0.)
                output.append(torch.where(nonempty,out,0.).to(accumulation_dtype(q)))
                continue
            # One global softmax over both axes, even when the source is tiled.
            dtype = accumulation_dtype(q)
            maximum = torch.full((*q.shape[:-1],1),-torch.inf,dtype=dtype,device=q.device)
            denominator = torch.zeros_like(maximum)
            numerator = torch.zeros_like(q, dtype=dtype)
            for a in range(0,kp,size):
                b = min(a+size,kp)
                score = (q @ key[:,:,a:b].transpose(-2,-1)).to(dtype) * self.head_dim**-.5
                score = (score + bias(a,b)).masked_fill(~live[...,a:b],-torch.inf)
                new_max = torch.maximum(maximum, score.detach().amax(-1,keepdim=True))
                origin = torch.where(torch.isfinite(new_max),new_max,0.)
                old_mass = (maximum-origin).exp()
                weight = (score-origin).exp()
                denominator = denominator*old_mass + weight.sum(-1,keepdim=True)
                numerator = numerator*old_mass + weight @ value[:,:,a:b].to(dtype)
                maximum = new_max
            output.append(numerator / torch.where(denominator > 0,denominator,1.))
        return torch.cat(output,-2)

    def forward(self, z, c_prev, query_valid, source_visible, patch_extent, geometry=None, rematerialize=None):
        b,n,p,s = z.shape
        if c_prev.shape != z.shape or query_valid.shape != (b,n,p) or source_visible.shape != (b,n,p):
            raise ValueError("Expected [B,N,P,s] streams and [B,N,P] masks")
        if query_valid.dtype != torch.bool or source_visible.dtype != torch.bool:
            raise ValueError("Query and source masks must be boolean")
        if patch_extent.shape != (b,) or patch_extent.dtype not in (torch.int32,torch.int64):
            raise ValueError("patch_extent must contain one integer physical span per sample")
        if n == 1:
            # DDP must see zero gradients for this entire branch on single-channel windows.
            zero = z.flatten()[:0].sum() + c_prev.flatten()[:0].sum()
            for parameter in self.parameters():
                zero = zero + parameter.reshape(-1)[:0].sum()
            return torch.zeros_like(z) + zero
        def heads(x):
            return x.unflatten(-1,(self.heads,self.head_dim)).permute(0,3,1,2,4)
        q, key = heads(self.q_proj(z)), heads(self.k_proj(z))
        value = heads(self.v_proj(torch.cat((z,self.value_norm(c_prev)),dim=-1)))
        rq, rk, salience = self._routes(z)
        cfg = self.config
        head,receiver,donor = cfg.lag_head_tile,cfg.lag_receiver_tile,cfg.lag_donor_tile
        if self.fast:
            # Bound head-group spectra and the [H,K,I,J,2P] edge stripe separately.
            freq = (1 << (2*p-2).bit_length())//2+1
            head = max(1,min(self.heads, 2**23//(b*n*freq*(2*self.route_dim+2*self.head_dim+2))))
            receiver = min(n,32)
            donor = min(n, max(4,2**22//(b*head*self.slots*receiver*(2*freq))))
        ka, va, live = align_lagged_slots(
            rq,rk,salience,key,value,source_visible,patch_extent,self.theta_eps,self.theta_pos,self.theta_neg,
            head_tile=head,receiver_tile=receiver,donor_tile=donor,geometry=geometry,online=self.fast,
            rematerialize=(cfg.checkpoint_blocks if rematerialize is None else rematerialize)
                          and self.training and torch.is_grad_enabled())
        dtype = torch.bfloat16 if bf16_autocast(z) else z.dtype
        chunks = []
        with torch.autocast(device_type=z.device.type, enabled=False):
            chunk = min(64,max(1,2**25//(b*self.heads*self.slots*p*p))) if self.fast else cfg.channel_chunk_size
            for start in range(0,n,chunk):
                i = slice(start,min(start+chunk,n))
                def pack(x):
                    return x[:,:,i].transpose(1,2).flatten(0,1)
                queries = pack(q).to(dtype)
                keys = pack(ka).flatten(2,3).to(dtype)
                values = pack(va).flatten(2,3).to(dtype)
                available = pack(live).flatten(2,3)
                # The full receiver set can have billions of slot/time scores.
                # A block checkpoint alone materializes all receiver stripes
                # during its backward replay. Free each stripe after its VJP.
                if self.fast and rematerialize and torch.is_grad_enabled() and b*n*self.heads*self.slots*p*p>2**25:
                    y = checkpoint(self._match,queries,keys,values,available,
                                   use_reentrant=False,preserve_rng_state=False)
                else:
                    y = self._match(queries,keys,values,available)
                chunks.append(y.transpose(1,2).reshape(b,-1,p,s))
        evidence = torch.cat(chunks,dim=1) * self.gate_proj(z).sigmoid()
        return masked_rows(self.out_proj(evidence),query_valid)
