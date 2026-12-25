"""Forward-only optimization for fixed-shape vision attention.
Installation only affects this private frozen model instance. No source or weights are modified.
"""
import types
import torch
import triton
import triton.language as tl
from torch.nn import functional as F

@triton.jit
def _rotate(QKV, OUT, COS, SIN, N:tl.constexpr, D:tl.constexpr):
    # Two warps of heads for one token's Q or K. Both inputs read before any writes.
    i=tl.program_id(0)
    r=tl.arange(0,D)
    base=(i//2)*(D*3)+(i%2)*D
    pos=((i//2)%N)*64+(r%64)
    a=tl.load(QKV+base+r).to(tl.float32)
    b=tl.load(QKV+base+(r ^ 1)).to(tl.float32)
    c=tl.load(COS+pos)
    s=tl.load(SIN+pos)
    # Autocast computes both products in BF16, separately rounded before addition.
    u=(a*c.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    v=(b*s.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT+i*D+r, u+v)

def table(layer,device):
    assert layer.n_registers==0 and not layer.has_cls_first and layer.use_sdpa
    assert (layer.d_dim,layer.h_dim,layer.w_dim,layer.head_dim,layer.num_heads)==(20,20,20,64,16)
    t,h,w=layer.separate_positions(torch.arange(2016,device=device),24,42)
    if layer.interpolate_rope:
        h=h*(layer.pretrained_grid_size-1)/23
        w=w*(layer.pretrained_grid_size-1)/41
    omega=torch.arange(10,dtype=torch.bfloat16,device=device)
    omega/=10.
    omega=1./10000**omega
    freq=torch.cat([torch.einsum('..., f -> ... f',p,omega) for p in (t,h,w)],dim=-1)
    assert freq.dtype==torch.bfloat16, freq.dtype
    freq=F.pad(freq,(0,2))
    c=freq.cos().repeat_interleave(2,dim=-1)
    s=freq.sin().repeat_interleave(2,dim=-1)
    s[:,::2].neg_()
    return c.contiguous(),s.contiguous()

def fast_forward(self,x,mask=None,T=None,H_patches=None,W_patches=None,return_attn=False):
    assert not self.training and not torch.is_grad_enabled() and mask is None
    assert (T,H_patches,W_patches)==(2,24,42)
    b,n,d=x.shape
    assert (n,d)==(2016,1024)
    qkv=self.qkv(x)
    assert qkv.is_contiguous() and qkv.dtype==torch.bfloat16
    qk=torch.empty((b,n,2,16,64),device=x.device,dtype=qkv.dtype)
    _rotate[(b*n*2,)](qkv,qk,*self._grid3,N=2016,D=1024,num_warps=4,enable_fp_fusion=False)
    q,k=qk.permute(2,0,3,1,4).unbind(0)
    v=qkv.view(b,n,3,16,64)[:,:,2].transpose(1,2)
    out=F.scaled_dot_product_attention(q,k,v,dropout_p=self.proj_drop_prob,is_causal=self.is_causal)
    return self.proj_drop(self.proj(out.transpose(1,2).reshape(b,n,d))),None

def install(net):
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    layers=net.vit_encoder.image_encoder.blocks
    assert len(layers)==24
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        a=layers[0].attn
        c,s=table(a,net.cam_embed.device)
        for block in layers:
            layer=block.attn
            assert layer.__class__==a.__class__ and layer.proj_drop_prob==0. and not layer.is_causal
            assert layer.interpolate_rope==a.interpolate_rope and layer.grid_size==a.grid_size
            layer._grid3=(c,s)
            layer.forward=types.MethodType(fast_forward,layer)

