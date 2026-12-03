import numpy as np
import torch
from scipy.spatial import cKDTree

def segment_triangle(a,b,t,tol=1e-8):
    e1=t[:,1]-t[:,0]; e2=t[:,2]-t[:,0]; d=b-a
    h=np.cross(d,e2); det=np.einsum('ij,ij->i',e1,h)
    good=np.abs(det)>1e-12
    inv=np.divide(1.,det,out=np.zeros_like(det),where=good)
    q0=a-t[:,0]; u=inv*np.einsum('ij,ij->i',q0,h)
    q=np.cross(q0,e1); v=inv*np.einsum('ij,ij->i',d,q)
    z=inv*np.einsum('ij,ij->i',e2,q)
    hit=good&(u>tol)&(v>tol)&(u+v<1-tol)&(z>tol)&(z<1-tol)
    return hit,a+z[:,None]*d

def vertices(surface):
    return torch.cat([surface[:,:-1].reshape(-1,3),surface[0,:-1].mean(0)[None],surface[-1,:-1].mean(0)[None]])


def nearest(p,tri,k=8):
    centers=tri.detach().mean(1).cpu().numpy()
    _,ids=cKDTree(centers).query(p.detach().cpu().numpy(),k=min(k,len(tri)))
    if ids.ndim==1:ids=ids[:,None]
    t=tri[torch.as_tensor(ids,device=tri.device)];a,b,c=t.unbind(-2)
    ab=b-a;ac=c-a;ap=p[:,None]-a
    aa=(ab*ab).sum(-1);bb=(ab*ac).sum(-1);cc=(ac*ac).sum(-1);den=(aa*cc-bb*bb).clamp_min(1e-20)
    u=(cc*(ap*ab).sum(-1)-bb*(ap*ac).sum(-1))/den
    v=(aa*(ap*ac).sum(-1)-bb*(ap*ab).sum(-1))/den
    q=a+u[...,None]*ab+v[...,None]*ac
    ds=((p[:,None]-q)**2).sum(-1)
    candidates=[q];distances=[torch.where((u>=0)&(v>=0)&(u+v<=1),ds,torch.full_like(ds,float('inf')))]
    for x,y in [(a,b),(b,c),(c,a)]:
        e=y-x;f=(((p[:,None]-x)*e).sum(-1)/(e*e).sum(-1).clamp_min(1e-20)).clamp(0,1)
        qe=x+f[...,None]*e;candidates.append(qe);distances.append(((p[:,None]-qe)**2).sum(-1))
    allq=torch.stack(candidates,-2).reshape(len(p),-1,3);alld=torch.stack(distances,-1).reshape(len(p),-1)
    choice=alld.detach().argmin(1);q=allq[torch.arange(len(p),device=p.device),choice]
    chosen=t[torch.arange(len(p),device=p.device),choice//4]
    normal=torch.linalg.cross(chosen[:,1]-chosen[:,0],chosen[:,2]-chosen[:,0]);normal=normal/normal.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    distance=(p-q).norm(dim=-1);signed=((p-q)*normal).sum(-1)
    return distance,signed


def outward(tri):

    vol=(tri[:,0]*torch.linalg.cross(tri[:,1],tri[:,2])).sum().detach()/6
    return 1. if float(vol)>=0 else -1.
