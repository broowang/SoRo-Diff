import argparse
from pathlib import Path
import shutil
import os
from diffusion_core import runtime as rt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--monitor-noise', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--config', type=Path, default=Path(__file__).parent/'configs/train100.json')
    a=p.parse_args()
    import torch
    if os.name != 'nt':
        p.error('The preserved training memory guard and file lock require Windows. Generation is platform-independent.')
    if not torch.cuda.is_available():
        p.error('The preserved training loop requires CUDA; no CPU fallback changes the historical RNG streams.')
    a.data=a.data.resolve(); a.output=a.output.resolve()
    project=Path(__file__).resolve().parent
    if a.output == project or a.output == a.data or a.data.is_relative_to(a.output):
        p.error('Output must be a separate run directory, not the source or data root.')
    cfg=rt.read(a.config)
    if cfg['max_updates'] < 1000 or cfg['max_updates'] % 1000:
        p.error('max_updates must be a positive multiple of 1000 (fixed monitor cadence).')
    files=[a.data/f for f in ('controls_and_conditions.npz','normalizer_and_masks.npz','split.json',
           'source_references.json','surface_supervision.npz','train100_manifest.json','val12_manifest.json')]
    files.append(a.monitor_noise.resolve())
    for f in files:
        if not f.is_file(): p.error('Missing external input: '+str(f))
    rt.configure(a.data,a.output)
    with rt.exclusive():
        binding=a.output/'bindings.json'
        if binding.exists():
            if rt.read(a.output/'config.json') != cfg: p.error('Resume config differs from saved config.')
            if rt.read(binding)['data_directory'] != str(a.data): p.error('Resume data directory differs.')
            if rt.sha(a.monitor_noise) != rt.sha(a.output/'frozen/monitor_noise.npz'): p.error('Monitor noise differs.')
            rt.verify()
        else:
            if (a.output/'training').exists(): p.error('Existing training output has no binding; refusing initialization.')
            rt.write(a.output/'config.json',cfg)
            shutil.copyfile(a.monitor_noise,rt.writable(a.output/'frozen/monitor_noise.npz'))
            files += list((project/'diffusion_core').glob('*.py'))+[Path(__file__).resolve(),
                     project/'configs/native_bspline_metadata.json',a.output/'config.json',a.output/'frozen/monitor_noise.npz']
            rt.write(binding,{'data_directory':str(a.data),'files':{str(f):rt.sha(f) for f in files}})
        from diffusion_core.training import train
        train()

if __name__=='__main__': main()
