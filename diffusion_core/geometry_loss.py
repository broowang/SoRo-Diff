
import numpy as np
import torch
from scipy.spatial import cKDTree
from .geometry_primitives import nearest, vertices, outward
from . import geometry_primitives as geometry
from .topology import mesh as cap_mesh
WALLS = ("inner", "outer")

def loss_topology(surface):
    p=surface.detach().cpu().numpy().copy()

    for j in [0,-1]:
        bound=8*np.finfo(p.dtype).eps*max(1.,float(np.max(np.abs(p[j,:,2]))))
        if np.ptp(p[j,:,2])>bound:raise ValueError('Endpoint nonplanarity exceeds dtype roundoff bound')
        p[j,:,2]=p[j,0,2]
    return cap_mesh(p)[1]


def end_penalty(surface,truth):
    losses=[]
    for j in [0,-1]:
        p=surface[j,:-1,:2];q=truth[j,:-1,:2];b=p.roll(-1,0);n=len(p)
        cross=lambda a,b:a[...,0]*b[...,1]-a[...,1]*b[...,0]
        area=cross(p,b).sum()/2;reference=cross(q,q.roll(-1,0)).sum().abs()/2
        losses.append(torch.relu(.05-area.abs()/reference.clamp_min(1e-8)).square())
        da=cross((b-p)[:,None],p[None]-p[:,None]);db=cross((b-p)[:,None],b[None]-p[:,None])
        hit=((da*db<0)&(da.T*db.T<0)).detach();idx=torch.arange(n,device=p.device)
        hit &= (idx[:,None]<idx[None]) & ((idx[:,None]-idx[None]).abs()!=1) & ((idx[:,None]-idx[None]).abs()!=n-1)
        losses.append(torch.relu(-da*db)[hit].mean() if hit.any() else p.sum()*0)
    return torch.stack(losses).mean()


def crossing_sample(verts,faces,rng,nquery=128):
    ts=verts[faces];a=ts.detach().cpu().numpy();cent=a.mean(1);r=np.linalg.norm(a-cent[:,None],axis=-1).max(1)
    chosen=rng.choice(len(a),min(nquery,len(a)),replace=False);pairs=[]

    bins=np.floor(np.log2(np.maximum(r,1e-8))).astype(int)
    for binid in np.unique(bins):
        candidates=np.flatnonzero(bins==binid);tree=cKDTree(cent[candidates])
        near=tree.query_ball_point(cent[chosen],r[chosen]+r[candidates].max()+1e-9)
        if not sum(map(len,near)):continue
        ia=np.repeat(chosen,[len(x) for x in near]);ib=candidates[np.concatenate(near).astype(int)]
        keep=(ia!=ib)&(~np.any(faces[ia,:,None]==faces[ib,None,:],axis=(1,2)))
        ia,ib=ia[keep],ib[keep]
        keep=np.all(a[ia].max(1)>=a[ib].min(1),axis=1)&np.all(a[ib].max(1)>=a[ia].min(1),axis=1)
        ia,ib=ia[keep],ib[keep]
        for e in range(3):
            for left,right in [(ia,ib),(ib,ia)]:
                hit,_=geometry.segment_triangle(a[left,e],a[left,(e+1)%3],a[right])
                pairs.extend(zip(left[hit].tolist(),right[hit].tolist(),[e]*int(hit.sum())))
    if not pairs:return verts.sum()*0
    ids=torch.as_tensor(pairs,device=verts.device);left=ts[ids[:,0]];right=ts[ids[:,1]];e=ids[:,2];ar=torch.arange(len(ids),device=verts.device)
    n=torch.linalg.cross(right[:,1]-right[:,0],right[:,2]-right[:,0]);n=n/n.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    da=((left[ar,e]-right[:,0])*n).sum(-1);db=((left[ar,(e+1)%3]-right[:,0])*n).sum(-1)
    return torch.relu(-da*db).mean()


def terms(points,truth,t_min,rng):
    assert t_min>0;vs={w:vertices(points[w]) for w in WALLS};fs={};invalid=0
    for w in WALLS:
        try:fs[w]=loss_topology(points[w])
        except (ValueError,AssertionError):

            fs[w]=loss_topology(truth[w]);invalid+=1
    tris={w:vs[w][fs[w]] for w in WALLS};wall=[];pen=[];deg=[];fold=[];end=[]
    for first,second,sign in [('inner','outer',1.),('outer','inner',-1.)]:
        active=np.unique(fs[first]);count=min(256,len(active));query=rng.choice(active,count,replace=False)
        width=points[first].shape[1]-1
        endpoint=np.r_[np.arange(width),np.arange((points[first].shape[0]-1)*width,points[first].shape[0]*width)]
        query=np.unique(np.r_[query,endpoint[::3]])
        dist,signed=nearest(vs[first][query],tris[second]);oriented=signed*outward(tris[second])
        wall.append(torch.relu(t_min-dist).square().mean());pen.append(torch.relu(sign*oriented).square().mean())
    for w in WALLS:
        tri=tris[w];ref=vertices(truth[w].detach())[fs[w]]
        reference=torch.linalg.cross(ref[:,1]-ref[:,0],ref[:,2]-ref[:,0]).norm(dim=-1).clamp_min(1e-12)
        cur=torch.linalg.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]).norm(dim=-1)
        deg.append(torch.relu(.05-cur/reference).square().mean());fold.append(crossing_sample(vs[w],fs[w],rng));end.append(end_penalty(points[w],truth[w]))
    mean=lambda x:torch.stack(x).mean()
    geom=mean(pen)+mean(deg)+mean(fold)+mean(end)+invalid
    return {'wall':mean(wall),'geom':geom,'penetration':mean(pen),'degeneracy':mean(deg),'fold':mean(fold),'end':mean(end),'invalid_end_topologies':invalid}
