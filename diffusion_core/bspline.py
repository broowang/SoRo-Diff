import json
from pathlib import Path
import numpy as np
import torch
WALLS = ('inner', 'outer')
_META = json.loads((Path(__file__).resolve().parents[1] / 'configs/native_bspline_metadata.json').read_text(encoding='utf-8'))['walls']
def spec(wall):
    return _META[wall]

def basis_matrix(knots: np.ndarray, degree: int, parameters: np.ndarray) -> np.ndarray:
    u = parameters.reshape(-1, 1)
    left = knots[:-1].reshape(1, -1)
    right = knots[1:].reshape(1, -1)
    values = ((u >= left) & (u < right)).astype(np.float64)
    endpoint = np.isclose(parameters, knots[-1])
    if endpoint.any():
        values[endpoint] = 0.0
        values[endpoint, -1] = 1.0
    for active_degree in range(1, degree + 1):
        width = knots.size - active_degree - 1
        current = np.zeros((parameters.size, width), dtype=np.float64)
        for index in range(width):
            left_den = knots[index + active_degree] - knots[index]
            right_den = knots[index + active_degree + 1] - knots[index + 1]
            if abs(left_den) > 0:
                current[:, index] += (parameters - knots[index]) / left_den * values[:, index]
            if abs(right_den) > 0:
                current[:, index] += (knots[index + active_degree + 1] - parameters) / right_den * values[:, index + 1]
        values = current
    if endpoint.any():
        values[endpoint] = 0.0
        values[endpoint, -1] = 1.0
    return values

def bsplines(wall, u, v):
    s = spec(wall)
    bu = basis_matrix(np.array(s['knots_0']), 3, u)
    bv0 = basis_matrix(np.array(s['knots_1']), 3, v)
    nc = s['size'][1]
    bv = np.zeros((len(v), nc))
    for j in range(bv0.shape[1]):
        bv[:, j % nc] += bv0[:, j]
    return bu, bv


def original(cp, wall, u, v):
    bu, bv = bsplines(wall, u, v)
    return np.einsum('ui,vj,...ijc->...uvc', bu, bv, cp, optimize=True)

class Representation:
    def __init__(self, stats, data=None):
        self.stats = {w: {k: stats[w+'_'+k] for k in ('mask','fixed','mean','scale')} for w in WALLS}
        self.data = data if data is not None else {w: s['fixed'][None] for w,s in self.stats.items()}
    def encode(self,controls):
        return {w:np.moveaxis((controls[w]-s['mean'])/s['scale']*s['mask'],-1,-3) for w,s in self.stats.items()}

    def restore(self,z):
        return {w:np.where(s['mask'],np.moveaxis(z[w],-3,-1)*s['scale']+s['mean'],s['fixed']) for w,s in self.stats.items()}

    def torch_decoder(self,u,v,device='cpu',dtype=torch.float32):
        items={w:{k:torch.as_tensor(x,device=device,dtype=dtype) for k,x in {**s,'bu':bsplines(w,u,v)[0],'bv':bsplines(w,u,v)[1]}.items()} for w,s in self.stats.items()}
        def decode(z,controls=False):
            out={}
            for w,s in items.items():
                cp=z[w].movedim(-3,-1)*s['scale']+s['mean'];cp=cp*s['mask']+s['fixed']*(1-s['mask'])
                out[w]=cp if controls else torch.einsum('ui,...ijc,vj->...uvc',s['bu'],cp,s['bv'])
            return out
        return decode

    def network_arrays(self):
        z=self.encode(self.data);result={}
        for w,a in self.stats.items():
            n,m=spec(w)['size'];u,v=np.meshgrid(np.linspace(0,1,n),np.arange(m)/m,indexing='ij')
            pos=np.stack([u,np.sin(2*np.pi*v),np.cos(2*np.pi*v)],axis=0)
            result[w]={'z':z[w].astype('float32'),'mask':np.moveaxis(a['mask'],-1,0).astype('float32'),
                       'features':np.concatenate([pos,np.moveaxis(a['mean'],-1,0)/80,np.moveaxis(a['scale'],-1,0)/10],axis=0).astype('float32'),
                       'periodic':True}
        return result
