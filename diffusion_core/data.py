import numpy as np
from .runtime import arrays, read
WALLS = ("inner", "outer")

class Adapter:
    def __init__(self, device='cuda'):
        import torch
        from .bspline import Representation

        from .model import schedule
        from .bspline import original, spec
        from .runtime import DATA
        self.device = device
        self.raw = arrays(DATA / 'controls_and_conditions.npz')
        self.stats = arrays(DATA / 'normalizer_and_masks.npz')
        self.split = read(DATA / 'split.json')
        self.ids = self.raw['sample_ids'].tolist()
        self.train = [self.ids.index(x) for x in self.split['train']]
        self.monitor = [self.ids.index(x) for x in self.split['monitor']]
        assert len(self.train) == 100 and len(self.monitor) == 8
        assert self.stats['train_sample_ids'].tolist() == self.split['train']
        self.rep = Representation.__new__(Representation)
        self.rep.stats = {w: {k: self.stats[w + '_' + k] for k in ('mask', 'fixed', 'mean', 'scale')} for w in WALLS}
        self.rep.data = self.raw
        self.rep.training_indices = self.train
        self.rep.diagnostic_only = False
        refs = read(DATA / 'source_references.json')
        for w in WALLS:
            metadata = refs[0]['metadata'][w]
            for key in ('size', 'knots_0', 'knots_1'):
                assert np.array_equal(metadata[key], spec(w)[key]), (w, key)
            assert all(r['metadata'][w] == metadata for r in refs)
        streams = self.rep.network_arrays()
        self.streams = {w: {k: torch.as_tensor(v, device=device, dtype=torch.float32)
                         if isinstance(v, np.ndarray) else v for k, v in s.items()} for w, s in streams.items()}
        assert sum(int(s['mask'].sum()) for s in self.streams.values()) == 16128
        self.dmean, self.dscale = self.stats['d_mean'], self.stats['d_scale']
        self.condition = torch.as_tensor((self.raw['d_FE'] - self.dmean) / self.dscale, dtype=torch.float32, device=device)
        self.a, self.b = schedule(device)
        sup = arrays(DATA / 'surface_supervision.npz')
        assert np.array_equal(sup['u'], np.linspace(0, 1, 65)) and np.array_equal(sup['v'], np.linspace(0, 1, 73))
        self.decoder = self.rep.torch_decoder(sup['u'], sup['v'], device)
        self.truth = {w: torch.as_tensor(sup[w + '_surface'], dtype=torch.float32, device=device) for w in WALLS}
        self.weights = {w: torch.as_tensor(sup[w + '_weights'], dtype=torch.float32, device=device) for w in WALLS}
        u, v = np.linspace(0, 1, 145), np.linspace(0, 1, 97)
        self.geo_decoder = self.rep.torch_decoder(u, v, device)
        self.geo_truth = {w: torch.as_tensor(original(self.raw[w], w, u, v), dtype=torch.float32, device=device) for w in WALLS}

    def noise(self, count, generator):
        import torch
        return {w: torch.randn((count, *s['mask'].shape), generator=generator, device=self.device) * s['mask'] for w, s in self.streams.items()}

    def forward_terms(self, model, ids, t, noise):
        from .model import parameter_loss, surface_loss
        z = {w: s['z'][ids] for w, s in self.streams.items()}
        xt = {w: (self.a[t, None, None, None] * z[w] + self.b[t, None, None, None] * noise[w]) * s['mask'] for w, s in self.streams.items()}
        pred = model(xt, t, self.condition[ids])
        lp = parameter_loss(pred, z, self.streams)
        ls = surface_loss(self.decoder(pred), {w: self.truth[w][ids] for w in WALLS}, {w: self.weights[w][ids] for w in WALLS})
        return pred, lp, ls
