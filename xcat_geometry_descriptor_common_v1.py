"""Shared, audited protocol for XCAT geometry-descriptor training and Stage A1."""
from __future__ import annotations
import hashlib, json, math, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, gaussian_filter

VERSION="XCATGeometryDescriptorStageA1V1.0"
TRAIN_PATIENTS=(0,1,3,5); VAL_PATIENTS=(2,); LOCKED_TEST_PATIENTS=(4,)
RADII=(4,4,3,2)

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

def seed_all(seed):
    random.seed(int(seed));np.random.seed(int(seed));torch.manual_seed(int(seed))

def assert_split(patients,role):
    values=set(map(int,patients))
    if values & set(LOCKED_TEST_PATIENTS):raise RuntimeError("patient 4 is locked and must not be read before final testing")
    allowed=set(TRAIN_PATIENTS if role=="train" else VAL_PATIENTS)
    if not values<=allowed:raise RuntimeError(f"invalid {role} patients: {sorted(values)}")

def load_ldm(config_path,checkpoint_path,device):
    from omegaconf import OmegaConf
    from ldm.util import instantiate_from_config
    model=instantiate_from_config(OmegaConf.load(config_path).model)
    payload=torch.load(checkpoint_path,map_location="cpu")
    state=payload.get("state_dict",payload)
    missing,unexpected=model.load_state_dict(state,strict=False)
    model.to(device).eval()
    for p in model.parameters():p.requires_grad_(False)
    print(f"[LDM] frozen missing={len(missing)} unexpected={len(unexpected)}")
    return model

def deterministic_noise_like(x,seed):
    g=torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(x.shape,generator=g,dtype=torch.float32).to(x.device,x.dtype)

@torch.no_grad()
def encode(ldm,image):
    # Infer the VQ encoder contract instead of assuming that PET was packed
    # as RGB.  The audited XCAT VQ model is single-channel; some older SEY
    # configurations used three repeated channels.
    expected=int(ldm.first_stage_model.encoder.conv_in.in_channels)
    actual=int(image.shape[1])
    if actual!=expected:
        if actual==1 and expected>1:
            image=image.repeat(1,expected,1,1)
        else:
            raise RuntimeError(f"VQ encoder expects {expected} channels, got {actual}")
    return ldm.get_first_stage_encoding(ldm.encode_first_stage(image)).detach()

@torch.no_grad()
def extract_scores_from_latents(ldm,moving_latent,fixed_latent,timesteps,seed):
    results=[]
    for order,item in enumerate(timesteps):
        t=torch.full((moving_latent.shape[0],),int(item["timestep"]),device=moving_latent.device,dtype=torch.long)
        noise=torch.zeros_like(moving_latent) if item["clean"] else deterministic_noise_like(moving_latent,int(seed)+1009*order)
        mo=ldm.apply_model(ldm.q_sample(moving_latent,t,noise=noise),t,cond=None,return_ids=True)[1][0]
        fo=ldm.apply_model(ldm.q_sample(fixed_latent,t,noise=noise),t,cond=None,return_ids=True)[1][0]
        results.append((torch.cat((mo[0],mo[2],fo[0],fo[2]),1),torch.cat((mo[3],mo[5],fo[3],fo[5]),1),torch.cat((mo[6],mo[8],fo[6],fo[8]),1),torch.cat((mo[9],mo[11],fo[9],fo[11]),1)))
    return results

@torch.no_grad()
def extract_scores(ldm,moving,fixed,timesteps,seed):
    return extract_scores_from_latents(ldm,encode(ldm,moving),encode(ldm,fixed),timesteps,seed)

def select_timesteps(alphas_cumprod,target_snrs=(math.inf,150.,50.)):
    a=torch.as_tensor(alphas_cumprod).detach().float().cpu().clamp(1e-8,1-1e-8); table=a/(1-a)
    out=[];used=set()
    for target in target_snrs:
        clean=math.isinf(float(target));t=0 if clean else int((table.log()-math.log(float(target))).abs().argmin())
        if t in used:continue
        used.add(t);out.append({"clean":clean,"timestep":t,"target_snr":None if clean else float(target),"realized_snr":float(table[t])})
    if len(out)<2:raise RuntimeError("SNR targets collapse to fewer than two timesteps")
    return out

def offset_lattice(radius,device,dtype):
    y=torch.arange(-radius,radius+1,device=device,dtype=dtype);x=torch.arange(-radius,radius+1,device=device,dtype=dtype)
    yy,xx=torch.meshgrid(y,x,indexing="ij");return torch.stack((yy.flatten(),xx.flatten()),1)

def local_cost(moving,fixed,radius,temperature=.07):
    b,c,h,w=fixed.shape;k=2*radius+1
    patches=F.unfold(moving,kernel_size=k,padding=radius).view(b,c,k*k,h,w)
    logits=(patches*fixed[:,:,None]).sum(1)/float(temperature)
    probability=logits.softmax(1); lattice=offset_lattice(radius,logits.device,logits.dtype)
    offset=torch.einsum("bkhw,kd->bdhw",probability,lattice)
    entropy=-(probability*probability.clamp_min(1e-8).log()).sum(1)
    top=probability.topk(2,dim=1).values;margin=top[:,0]-top[:,1]
    return {"logits":logits,"probability":probability,"offset":offset,"entropy":entropy,"margin":margin,"peak":top[:,0],"lattice":lattice}

def target_at_scale(displacement,size):
    out=F.interpolate(displacement,size=size,mode="bilinear",align_corners=True).clone()
    out[:,0]*=max(size[0]-1,1)/2.;out[:,1]*=max(size[1]-1,1)/2.;return out

def weighted_correspondence_loss(cost,target,weight,radius):
    valid=(target[:,0].abs()<=radius+.49)&(target[:,1].abs()<=radius+.49)&(weight[:,0]>0)
    if not valid.any():return cost["offset"].sum()*0.,{"valid":0}
    w=weight[:,0][valid];w=w/w.sum().clamp_min(1e-6)
    epe=(cost["offset"]-target).square().sum(1).sqrt()
    regression=(epe[valid]*w).sum()
    delta=cost["lattice"][None,:,None,None]-target[:,None].permute(0,1,3,4,2)
    nearest=delta.square().sum(-1).argmin(1)
    ce=F.cross_entropy(cost["logits"],nearest,reduction="none")
    return regression+.15*(ce[valid]*w).sum(),{"valid":int(valid.sum()),"epe":float(epe[valid].mean().detach())}

def region_weights(heart,liver,foreground):
    heart=np.asarray(heart,bool);liver=np.asarray(liver,bool);fg=np.asarray(foreground,bool)
    boundary=binary_dilation(heart,iterations=5)^binary_erosion(heart,iterations=5)
    core=heart&~boundary
    context=(distance_transform_edt(~(heart|liver))<=20)&~heart
    weights=np.zeros(heart.shape,np.float32);weights[fg]=.15;weights[context&fg]=.35;weights[core]=.7;weights[boundary]=1.
    return weights,{"heart_boundary":boundary,"heart_core":core,"context":context&fg,"other_foreground":fg&~(boundary|core|context)}

def appearance_view(image,seed):
    rng=np.random.default_rng(int(seed));x=np.asarray(image,np.float32)
    lo,hi=float(x.min()),float(x.max());z=np.clip((x-lo)/max(hi-lo,1e-6),0,1)
    z=np.power(z,float(rng.uniform(.92,1.08)))*float(rng.uniform(.94,1.06))
    yy,xx=np.mgrid[-1:1:complex(z.shape[0]),-1:1:complex(z.shape[1])]
    z*=1+float(rng.uniform(-.04,.04))*yy+float(rng.uniform(-.03,.03))*xx
    z=gaussian_filter(z,float(rng.uniform(0,.65)))
    sigma=.006+.012*np.sqrt(np.clip(z,0,1));z+=rng.normal(0,1,z.shape).astype(np.float32)*sigma
    return np.clip(z,0,1).astype(np.float32)

def tensor_image(value,device):return torch.from_numpy(np.asarray(value,np.float32))[None,None].to(device)

def descriptor_metrics(pred,target,valid):
    e=(pred-target).square().sum(1).sqrt();v=valid[:,0]>0
    if not v.any():return {"pixels":0}
    x=e[v]
    return {"pixels":int(v.sum()),"epe_mean":float(x.mean()),"epe_median":float(x.median()),"epe_p95":float(torch.quantile(x,.95)),"pck1":float((x<=1).float().mean()),"pck2":float((x<=2).float().mean()),"pck4":float((x<=4).float().mean())}

def save_json(path,payload):Path(path).write_text(json.dumps(payload,indent=2),encoding="utf-8")
