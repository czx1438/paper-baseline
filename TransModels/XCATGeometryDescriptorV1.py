"""Zero-initialized multi-scale, multi-time geometry adapters for frozen PET-LDM features."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

PAIR_CHANNELS=(128,192,320,448)

def groups(c):
    for g in (8,4,2,1):
        if c%g==0:return g

def projection(out_channels,in_channels,seed):
    gen=torch.Generator(device="cpu").manual_seed(int(seed))
    q,_=torch.linalg.qr(torch.randn(in_channels,out_channels,generator=gen),mode="reduced")
    return q.T.contiguous().view(out_channels,in_channels,1,1)

class ScaleAdapter(nn.Module):
    def __init__(self,cin,cout,hidden,seed,residual_scale=.2):
        super().__init__(); self.cin=cin; self.scale=float(residual_scale)
        self.register_buffer("projection",projection(cout,cin,seed))
        self.delta=nn.Sequential(nn.Conv2d(cin,hidden,1,bias=False),nn.GroupNorm(groups(hidden),hidden),nn.GELU(),
            nn.Conv2d(hidden,hidden,3,padding=1,groups=groups(hidden),bias=False),nn.GroupNorm(groups(hidden),hidden),nn.GELU(),nn.Conv2d(hidden,cout,1))
        nn.init.zeros_(self.delta[-1].weight); nn.init.zeros_(self.delta[-1].bias)
    def forward(self,x):
        base=F.normalize(F.conv2d(x,self.projection),dim=1,eps=1e-6)
        adapted=F.normalize(base+self.scale*torch.tanh(self.delta(x)),dim=1,eps=1e-6)
        return base,adapted

def split_score(score):
    if score.ndim!=4 or score.shape[1]%4:raise ValueError("score must split into movingA,movingB,fixedA,fixedB")
    ma,mb,fa,fb=torch.chunk(score,4,dim=1)
    return torch.cat((ma,mb),1),torch.cat((fa,fb),1)

class XCATGeometryDescriptorV1(nn.Module):
    """Shared Siamese adapter; noisy-time contributions are exactly zero at initialization."""
    def __init__(self,pair_channels=PAIR_CHANNELS,descriptor_channels=(32,48,64,96),hidden_channels=(32,48,64,96),num_times=3,residual_scale=.2,seed=1729):
        super().__init__(); self.pair_channels=tuple(pair_channels);self.descriptor_channels=tuple(descriptor_channels);self.hidden_channels=tuple(hidden_channels);self.num_times=int(num_times);self.residual_scale=float(residual_scale);self.seed=int(seed)
        if not(len(self.pair_channels)==len(self.descriptor_channels)==len(self.hidden_channels)==4):raise ValueError("four scales required")
        if self.num_times<1:raise ValueError("num_times must be positive")
        self.scales=nn.ModuleList([ScaleAdapter(self.pair_channels[i],self.descriptor_channels[i],self.hidden_channels[i],self.seed+i,self.residual_scale) for i in range(4)])
        self.time_residual=nn.Parameter(torch.zeros(4,max(self.num_times-1,0)))
    def config(self):return {"pair_channels":self.pair_channels,"descriptor_channels":self.descriptor_channels,"hidden_channels":self.hidden_channels,"num_times":self.num_times,"residual_scale":self.residual_scale,"seed":self.seed}
    def forward(self,scores_by_time):
        if len(scores_by_time)!=self.num_times or any(len(x)!=4 for x in scores_by_time):raise ValueError("expected [time][4 scales]")
        outputs=[]
        for scale,adapter in enumerate(self.scales):
            moving=[];fixed=[];base_m=base_f=None
            for time_scores in scores_by_time:
                m,f=split_score(time_scores[scale]);bm,am=adapter(m);bf,af=adapter(f)
                if base_m is None:base_m,base_f=bm,bf
                moving.append(am);fixed.append(af)
            fused_m=moving[0];fused_f=fixed[0]
            weights=[]
            for t in range(1,self.num_times):
                weight=torch.tanh(self.time_residual[scale,t-1]);weights.append(weight)
                fused_m=fused_m+weight*(moving[t]-moving[0]);fused_f=fused_f+weight*(fixed[t]-fixed[0])
            outputs.append({"moving_base":base_m,"fixed_base":base_f,"moving_single":moving[0],"fixed_single":fixed[0],
                "moving_fused":F.normalize(fused_m,dim=1,eps=1e-6),"fixed_fused":F.normalize(fused_f,dim=1,eps=1e-6),
                "time_weights":torch.stack(weights) if weights else fused_m.new_zeros(0)})
        return outputs

class ImageDescriptorV1(nn.Module):
    def __init__(self,channels=(32,48,64,96)):
        super().__init__();self.channels=tuple(channels)
        self.heads=nn.ModuleList([nn.Sequential(nn.Conv2d(1,c,5,padding=2,bias=False),nn.GroupNorm(groups(c),c),nn.GELU(),nn.Conv2d(c,c,3,padding=1,bias=False),nn.GroupNorm(groups(c),c),nn.GELU(),nn.Conv2d(c,c,1,bias=False)) for c in channels])
    def forward(self,moving,fixed,sizes):
        out=[]
        for head,size in zip(self.heads,sizes):
            m=head(F.interpolate(moving,size=size,mode="bilinear",align_corners=True));f=head(F.interpolate(fixed,size=size,mode="bilinear",align_corners=True))
            out.append((F.normalize(m,dim=1,eps=1e-6),F.normalize(f,dim=1,eps=1e-6)))
        return out

def parameter_count(model):return int(sum(x.numel() for x in model.parameters() if x.requires_grad))
