
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from diffusion_core.model import Denoiser, sample, schedule
from diffusion_core.bspline import Representation, WALLS
from diffusion_core.runtime import arrays, sha

@torch.no_grad()
def draw(model, streams, condition, initial):
    a,b=schedule(condition.device)
    steps=torch.linspace(999,0,50,device=condition.device).long()
    x={w:torch.as_tensor(initial[w],device=condition.device).clone() for w in streams}
    for w in x:
        if x[w].ndim==3: x[w]=x[w][None]
        if tuple(x[w].shape)!=(1,*streams[w]['mask'].shape): raise ValueError('Noise shape: '+w)
        if x[w].dtype!=torch.float32 or not torch.isfinite(x[w]).all(): raise ValueError('Noise must be finite float32')
        if torch.any(x[w]*(1-streams[w]['mask'])): raise ValueError('Noise is nonzero at fixed coordinates')
    for j,t in enumerate(steps):
        clean=model(x,t.expand(1),condition)
        if j==49: return clean
        nxt=steps[j+1]
        x={w:(a[nxt]*clean[w]+b[nxt]*(x[w]-a[t]*clean[w])/b[t])*streams[w]['mask'] for w in x}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--normalizer', required=True, type=Path)
    p.add_argument('--target', required=True, nargs=3, type=float, metavar=('UX','UY','UZ'))
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--noise', type=Path, help='Saved inner/outer float32 arrays; use for exact-input comparisons')
    p.add_argument('--seed', type=int, default=306400)
    p.add_argument('--weights', choices=['ema','model'], default='ema', help='Use model for physics fine-tuning checkpoints')
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    args=p.parse_args()
    if not np.isfinite(args.target).all(): p.error('Target must be finite, in mm.')
    if args.output.exists(): p.error('Output already exists; refusing to overwrite.')
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    stats=arrays(args.normalizer); rep=Representation(stats)
    streams={w:{k:torch.as_tensor(v,device=args.device,dtype=torch.float32) if isinstance(v,np.ndarray) else v
                for k,v in s.items()} for w,s in rep.network_arrays().items()}

    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if state.get('normalizer_and_mask_sha256') not in (None,sha(args.normalizer)):
        p.error('Checkpoint normalizer hash does not match.')
    if args.weights not in state: p.error('Missing weight key: '+args.weights+' (check --weights)')
    model=Denoiser(streams).to(args.device)
    for w in WALLS:
        for k in ('features','mask'):
            if not torch.equal(state[args.weights][w+'_'+k].cpu(),streams[w][k].cpu()):
                p.error('Checkpoint features/mask do not match normalizer: '+w)
    model.load_state_dict(state[args.weights]); model.eval()
    condition=torch.tensor((np.asarray(args.target)-stats['d_mean'])/stats['d_scale'],device=args.device,dtype=torch.float32)[None]
    with torch.no_grad():
        if args.noise:
            initial=arrays(args.noise); z=draw(model,streams,condition,initial)
        else:
            z,ni=sample(model,streams,condition,args.seed)
            initial={w:v.cpu().numpy() for w,v in ni.items()}
    z={w:v[0].cpu().numpy() for w,v in z.items()}
    controls=rep.restore(z)
    if not all(np.isfinite(v).all() for v in controls.values()): raise ValueError('Nonfinite output')
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output/'controls.npz',**{w+'_control_points':v for w,v in controls.items()})
    np.savez_compressed(args.output/'raw_generation.npz',**{'z_'+w:v for w,v in z.items()},**{'initial_'+w:v for w,v in initial.items()})
    record={'target_mm':args.target,'checkpoint_step':state.get('step'),'weight_key':args.weights,
            'checkpoint_sha256':sha(args.checkpoint),'normalizer_sha256':sha(args.normalizer),
            'noise_sha256':sha(args.noise) if args.noise else None,'seed':None if args.noise else args.seed,
            'DDIM_steps':50,'eta':0,'post_generation_repair':False,'geometry_status':'not_checked',
            'FE_status':'not_run','actual_displacement':None,'tip_error_mm':None}
    (args.output/'generation.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(str(args.output.resolve()))

if __name__=='__main__': main()
