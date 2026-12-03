import numpy as np
import math
import torch
from torch import nn
from torch.nn import functional as F
WALLS = ("inner", "outer")

class Block(nn.Module):
    def __init__(self,width,dilation):
        super().__init__();self.d=dilation;self.norm=nn.GroupNorm(8,width);self.film=nn.Linear(width*2,width*2)
        self.depth=nn.Conv2d(width,width,3,groups=width,dilation=dilation);self.mix=nn.Sequential(nn.Conv2d(width,width*2,1),nn.SiLU(),nn.Conv2d(width*2,width,1))
    def forward(self,x,embedding,periodic):
        scale,bias=self.film(embedding).chunk(2,-1);h=self.norm(x)*(1+scale[:,:,None,None])+bias[:,:,None,None];h=F.silu(h)
        h=F.pad(h,(self.d,self.d,0,0),mode='circular' if periodic else 'constant');h=F.pad(h,(0,0,self.d,self.d),mode='replicate')
        return x+self.mix(F.silu(self.depth(h)))/math.sqrt(6)


class Denoiser(nn.Module):
    def __init__(self,streams,width=48,preconditioned=False):
        super().__init__();self.keys=list(streams);self.width=width;self.preconditioned=preconditioned
        self.stem=nn.Conv2d(15,width,1);self.time=nn.Sequential(nn.Linear(128,width*2),nn.SiLU(),nn.Linear(width*2,width*2))
        self.condition=nn.Sequential(nn.Linear(3,width*2),nn.SiLU(),nn.Linear(width*2,width*2))
        self.context=nn.ModuleList([nn.Linear(width,width*2) for _ in range(6)])
        self.blocks=nn.ModuleList([Block(width,d) for d in [1,2,4,8,4,1]])
        self.out=nn.Sequential(nn.GroupNorm(8,width),nn.SiLU(),nn.Conv2d(width,3,1));nn.init.zeros_(self.out[-1].weight);nn.init.zeros_(self.out[-1].bias)
        for key,item in streams.items():
            self.register_buffer(key+'_features',item['features'].clone());self.register_buffer(key+'_mask',item['mask'].clone())
        self.periodic={k:a['periodic'] for k,a in streams.items()}
    def forward(self,z,t,d):
        freq=torch.exp(-math.log(10000)*torch.arange(64,device=t.device)/63);a=t.float()[:,None]*freq
        embedding=self.time(torch.cat([a.sin(),a.cos()],-1))+self.condition(d);h={};batch=len(t)
        for key in self.keys:
            feat=getattr(self,key+'_features')[None].expand(batch,-1,-1,-1);mask=getattr(self,key+'_mask')[None].expand(batch,-1,-1,-1)
            h[key]=self.stem(torch.cat([z[key]*mask,feat,mask],1))
        for block,exchange in zip(self.blocks,self.context):
            context=torch.stack([x.mean((-2,-1)) for x in h.values()],0).mean(0);e=embedding+exchange(context)
            h={key:block(x,e,self.periodic[key]) for key,x in h.items()}
        out={key:self.out(x)*getattr(self,key+'_mask') for key,x in h.items()}
        if self.preconditioned:
            a,b=schedule(t.device);skip=a[t,None,None,None]**2;scale=b[t,None,None,None]
            out={key:(skip*z[key]+scale*out[key])*getattr(self,key+'_mask') for key in out}
        return out


def schedule(device='cuda',dtype=torch.float32):
    ab=torch.cumprod(1-torch.linspace(.0001,.02,1000,device=device,dtype=dtype),0);return ab.sqrt(),(1-ab).sqrt()


def surface_loss(pred,truth,weights):
    return sum((((pred[w]-truth[w])**2).sum(-1)*weights[w]).sum((-2,-1))/weights[w].sum((-2,-1)) for w in WALLS).mean()/2


def parameter_loss(pred,target,streams):
    return sum(((pred[k]-target[k])**2*streams[k]['mask']).sum() for k in pred)/sum(streams[k]['mask'].sum()*len(pred[k]) for k in pred)


@torch.no_grad()
def sample(model,streams,condition,seed):
    a,b=schedule(condition.device);g=torch.Generator(device=condition.device).manual_seed(seed)
    x={k:torch.randn((len(condition),*s['mask'].shape),generator=g,device=condition.device)*s['mask'] for k,s in streams.items()};initial={k:v.clone() for k,v in x.items()};steps=torch.linspace(999,0,50,device=condition.device).long()
    for j,t in enumerate(steps):
        clean=model(x,t.expand(len(condition)),condition)
        if j==len(steps)-1:x=clean;break
        nxt=steps[j+1];x={k:(a[nxt]*clean[k]+b[nxt]*(x[k]-a[t]*clean[k])/b[t])*streams[k]['mask'] for k in x}
    return x,initial
