from .runtime import *
from .data import Adapter
import copy, gc, math, random, time
import torch

def save_pt(path, state):
    path = writable(path)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(state, tmp)
    os.replace(tmp, path)


def setup():
    torch.set_num_threads(2)
    torch.manual_seed(306); np.random.seed(306); random.seed(306)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False


def rng_state(generators, geometry):
    return {'generators': {k:g.get_state() for k,g in generators.items()},
            'geometry':copy.deepcopy(geometry.bit_generator.state),
            'torch_cpu':torch.get_rng_state(), 'torch_cuda':torch.cuda.get_rng_state_all(),
            'numpy':np.random.get_state(), 'python':random.getstate()}


def restore_rng(r, generators, geometry):
    for k,s in r['generators'].items():generators[k].set_state(s.cpu())
    geometry.bit_generator.state = r['geometry']
    torch.set_rng_state(r['torch_cpu'].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in r['torch_cuda']])
    np.random.set_state(r['numpy']); random.setstate(r['python'])


@torch.no_grad()
def monitor(model, data, step):
    model.eval()
    noise = arrays(RUN/'frozen/monitor_noise.npz')
    ids = torch.tensor(data.monitor, device='cuda')
    per_case = []

    for tv in [0,100,500,900,999]:
        for repeat in range(2):
            for j,i in enumerate(data.monitor):
                n = {w:torch.tensor(noise[f't{tv}_r{repeat}_{w}'][j:j+1],device='cuda') for w in WALLS}
                _, lp, ls = data.forward_terms(model,ids[j:j+1],torch.tensor([tv],device='cuda'),n)
                assert torch.isfinite(lp) and torch.isfinite(ls)
                per_case.append({'sample_id':data.ids[i],'t':tv,'repeat':repeat,
                                 'L_param':float(lp),'L_surface_mm2':float(ls),'surface_RMS_mm':math.sqrt(float(ls))})
    by_t=[]
    for tv in [0,100,500,900,999]:
        group=[r for r in per_case if r['t']==tv]
        p=float(np.mean([r['L_param'] for r in group]));s=float(np.mean([r['L_surface_mm2'] for r in group]))
        by_t.append({'t':tv,'count':len(group),'L_param':p,'L_surface_mm2':s,'surface_RMS_mm':math.sqrt(s),'score':p+.1*s})
    p=float(np.mean([r['L_param'] for r in per_case]));s=float(np.mean([r['L_surface_mm2'] for r in per_case]))
    result={'created':now(),'step':step,'count':80,'L_param':p,'L_surface_mm2':s,'surface_RMS_mm':math.sqrt(s),
            'score':p+.1*s,'by_t':by_t,'per_case':per_case,'independent_geometry_checked':False,'DDIM_candidates':0}
    write(RUN/f'monitor/step_{step:06d}.json',result)
    return result


def train():
    binding = verify()
    config=read(RUN/'config.json')
    if resources()['available_RAM_GiB'] < config['startup_RAM_GiB']:
        stage('waiting_for_RAM', resource=resources());return False
    setup()
    from .model import Denoiser
    from .geometry_loss import terms as geometry_terms
    data=Adapter()
    model=Denoiser(data.streams).cuda()
    ema=copy.deepcopy(model).eval()
    opt=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    generators={k:torch.Generator(device='cuda').manual_seed(v) for k,v in config['rng_seeds'].items() if k!='geometry'}
    geometry=np.random.default_rng(config['rng_seeds']['geometry'])
    step=0;best=None;elapsed=0.;micro=8;run_id=now().replace(':','').replace('.','')
    lp=RUN/'training/last.pt'
    if lp.exists():
        state=torch.load(lp,map_location='cpu',weights_only=False)
        assert state['binding_sha256']==binding and state['config_sha256']==sha(RUN/'config.json')
        model.load_state_dict(state['model']);ema.load_state_dict(state['ema']);opt.load_state_dict(state['optimizer'])
        step=state['step'];best=state['best'];elapsed=state['active_seconds'];micro=state['microbatch']
        restore_rng(state['rng'],generators,geometry)
        append(RUN/'training/resumes.jsonl',{'time':now(),'resume_step':step,'checkpoint_sha256':sha(lp),'run_id':run_id})
        del state
    started=time.monotonic();trainids=torch.tensor(data.train,device='cuda')

    def checkpoint(reason, intermediate=False):
        s={'model':model.state_dict(),'ema':ema.state_dict(),'optimizer':opt.state_dict(),
           'step':step,'exposures':step*8,'active_seconds':elapsed+time.monotonic()-started,
           'best':best,'microbatch':micro,'rng':rng_state(generators,geometry),
           'binding_sha256':binding,'config_sha256':sha(RUN/'config.json'),'created':now(),'reason':reason,
           'manifest_sha256':{k:sha(DATA/k) for k in ['train100_manifest.json','val12_manifest.json']},
           'normalizer_and_mask_sha256':sha(DATA/'normalizer_and_masks.npz')}
        save_pt(lp,s)
        if intermediate:save_pt(RUN/f'training/checkpoint_{step:06d}.pt',s)

    if step==0 and not lp.exists():
        checkpoint('fresh initialization, zero updates')
        write(RUN/'training/initialization.json',{'created':now(),'seed':306,'old_weights_loaded':False,
             'parameters':sum(p.numel() for p in model.parameters()),'initial_state_sha256':sha(lp),
             'effective_batch':8,'source':str(Path(__file__))})
    def evaluate_and_select():
        nonlocal best
        result=monitor(ema,data,step)
        if best is None or result['score'] < best['score']:
            best={k:result[k] for k in ('step','score','L_param','L_surface_mm2','surface_RMS_mm')}
            save_pt(RUN/'training/selected_EMA.pt',{'ema':ema.state_dict(),'step':step,'selection':best,
               'binding_sha256':binding,'config_sha256':sha(RUN/'config.json'),
               'normalizer_and_mask_sha256':sha(DATA/'normalizer_and_masks.npz')})
        write(RUN/'training/selection.json',{'best':best,'rule':config['selection'],'latest_step':step})
        model.train()


    if step and step%1000==0:
        evaluate_and_select()
        checkpoint('resumed monitor reconciled',step in config['required_intermediate_steps'])
    stage('training',step=step,exposures=step*8,resources=resources())
    model.train()
    while step < config['max_updates']:
        if (RUN/'STOP_REQUESTED').exists() or resources()['available_RAM_GiB'] < config['runtime_RAM_reserve_GiB']:
            checkpoint('user stop or RAM reserve')
            stage('paused',step=step,exposures=step*8,resource=resources(),reason='STOP_REQUESTED or RAM reserve')
            return False
        ids=trainids[torch.randint(len(trainids),(8,),device='cuda',generator=generators['index'])]
        t=torch.randint(1000,(8,),device='cuda',generator=generators['time'])
        noise=data.noise(8,generators['noise'])
        before_geometry=copy.deepcopy(geometry.bit_generator.state)
        while True:
            geometry.bit_generator.state=copy.deepcopy(before_geometry)
            member=int(geometry.integers(8))
            opt.zero_grad(set_to_none=True)
            raw={'param':0.,'surface':0.}
            pred=p=s=loss=geo=points=truth=None
            try:
                for start in range(0,8,micro):
                    stop=min(8,start+micro)
                    pred,p,s=data.forward_terms(model,ids[start:stop],t[start:stop],{w:n[start:stop] for w,n in noise.items()})
                    factor=(stop-start)/8
                    loss=(p+.1*s)*factor
                    raw['param']+=float(p.detach())*factor;raw['surface']+=float(s.detach())*factor
                    if start <= member < stop:
                        j=member-start
                        points={w:v[0] for w,v in data.geo_decoder({w:x[j:j+1] for w,x in pred.items()}).items()}
                        truth={w:data.geo_truth[w][ids[member]] for w in WALLS}
                        geo=geometry_terms(points,truth,config['t_min_mm'],geometry)
                        loss=loss+config['loss_weights']['wall']*geo['wall']+config['loss_weights']['geom']*geo['geom']
                        raw.update({k:float(v.detach()) if torch.is_tensor(v) else v for k,v in geo.items()})
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                    loss.backward()
                    del pred,p,s,loss
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
                break
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)

                pred=p=s=loss=geo=points=truth=None
                gc.collect();torch.cuda.empty_cache()
                append(RUN/'training/OOM_events.jsonl',{'time':now(),'step_before_update':step,'microbatch':micro,'resource':resources()})
                if micro==1:raise
                micro=max(1,micro//2)
        opt.step()
        with torch.no_grad():
            for ep,mp in zip(ema.parameters(),model.parameters()):ep.lerp_(mp,.001)
        step+=1
        weighted={'param':raw['param'],'surface':.1*raw['surface'],'wall':.1*raw['wall'],'geom':config['loss_weights']['geom']*raw['geom']}
        record={'time':now(),'run_id':run_id,'step':step,'exposures':8*step,'sample_ids':[data.ids[i] for i in ids.tolist()],
                'geometry_member':member,'raw':raw,'weighted':weighted,'total':sum(weighted.values()),
                'gradient_norm_before_clip':float(norm),'microbatch':micro,'active_seconds':elapsed+time.monotonic()-started}
        append(RUN/'training/updates.jsonl',record)
        if step==1:
            write(RUN/'training/first_batch_check.json',{'passed':True,'finite_forward_losses':True,'finite_backward_gradients':True,**record})
            print('FIRST_BATCH_PASSED',json.dumps(record),flush=True)
        if step%1000==0:
            checkpoint('before monitor')
            evaluate_and_select()
        if step%100==0:
            checkpoint('fixed update budget' if step==config['max_updates'] else 'periodic',step in config['required_intermediate_steps'])
            resource=resources();append(RUN/'training/resources.jsonl',resource)
            stage('training',step=step,exposures=step*8,best=best,active_seconds=elapsed+time.monotonic()-started,resources=resource)
            print('UPDATE',step,'LOSS',record['total'],'SECONDS',record['active_seconds'],flush=True)
    checkpoint('configured update budget reached', True)
    verify()
    write(RUN/'training/completion.json',{'completed':now(),'updates':step,'exposures':step*8,
          'stop_reason':'configured_update_budget','best':best,'active_seconds':elapsed+time.monotonic()-started,
          'binding_sha256':binding,'selected_checkpoint_sha256':sha(RUN/'training/selected_EMA.pt'),
          'generation_executed':False})
    stage('training_complete',step=step,exposures=step*8,best=best)
    return True
