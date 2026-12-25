""" labmouse (closed-loop work, 2026-12-23): training-only look-ahead targets. Besides the next frame, the model's hidden
state predicts where the mouse will be, and how far from its partner, some frames ahead. The head is not part of the
model: model files, rollouts and evaluations are unchanged.

config['lookahead'] (null = off; written by the project's training/make_lookahead_bins.py):
    kind            'movement' (default, below) 'engaged' (whether the pair stays together: mousellm/engaged.py) or 'intent' (mousellm/intent.py)
    horizons        frames ahead, e.g. [5, 15, 30]
    weight          w in loss = main loss + w * n * cross-entropy, n the frames the main loss sums over; the cross-entropy is
                    averaged over the valid frames of each target, then over targets
    edges           per target (per horizon: forward, side, turn, partner), the inner bin edges
    entropy         per target, the entropy (nats) of its bins in the sample the edges come from: what predicting the
                    average distribution scores
Targets at frame t for horizon h, from the stored poses (x, y in cm, angle in rad; the mouse faces angle + pi / 2, as in the fly
code), so exact and without input noise:
    forward, side   the mouse's displacement from t to t + h along and across (to the left of) its heading at t
    turn            its heading change, wrapped to (-pi, pi]
    partner         its distance to the partner at t + h
A target is valid if both frames are in the same unbroken stretch for both mice and marked usable (useoutputmask) for this
mouse at t and for both at t + h. Frames past the end of the training window are used as targets, never as inputs.

This file does not build the cached datasets, so it is not in flyllm.prepare.DATASET_SOURCE_FILES.
"""
import numpy as np
import torch

NAMES = ('forward', 'side', 'turn', 'partner')
INVALID = -1


def target_names(horizons) -> list[str]:
    return [f'{n}_{h}' for h in horizons for n in NAMES]


def kind_of(spec: dict):
    """ (names of the targets, their Targets class) of config['lookahead']. """
    kind = spec.get('kind', 'movement')
    if kind == 'engaged':
        from mousellm import engaged
        return engaged.target_names(spec['horizons']), engaged.Targets
    if kind == 'intent':                                        # targets come with the inputs (mousellm.intent.IntentDataset)
        return ['leave'], None
    assert kind == 'movement', f'unknown look-ahead kind {kind!r}'
    return target_names(spec['horizons']), Targets


def base(dataset):
    """ The apf.dataset.Dataset parts of dataset. """
    return list(getattr(dataset, 'parts', None) or [dataset])


class Targets:
    """ Look-ahead values and bins of one apf.dataset.Dataset of two mice. """

    def __init__(self, dataset, horizons, edges=None):
        self.pose = dataset.metadata['labels']['velocity']['velocity']                 # (mice, frames, features): x, y, heading, ...
        assert self.pose.shape[0] == 2, 'look-ahead targets are defined for a pair'
        self.horizons, self.edges = [int(h) for h in horizons], edges
        n = self.pose.shape[1]
        self.video = dataset.frame_videoidx
        self.use = np.ones((n, 2), bool) if dataset.useoutputmask is None else dataset.useoutputmask
        self.starts = np.cumsum(np.asarray(dataset.isstart).any(1))                   # stretches unbroken for both mice

    def values(self, start: int, duration: int, agent: int) -> tuple[np.ndarray, np.ndarray]:
        """ -> values, valid: (duration, 4 * horizons) """
        n = self.pose.shape[1]
        end = min(n, start + duration + max(self.horizons))
        p = np.asarray(self.pose[:, start:end, :3], dtype=np.float64)
        me, other = p[agent], p[1 - agent]
        use, seg = np.asarray(self.use[start:end]), self.starts[start:end]
        video = None if self.video is None else np.asarray(self.video[start:end])
        out = np.full((duration, 4 * len(self.horizons)), np.nan)
        ok = np.zeros(out.shape, bool)
        for i, h in enumerate(self.horizons):
            m = min(duration, end - start - h)
            if m <= 0:
                continue
            a, b = slice(0, m), slice(h, h + m)
            d, c, s = me[b, :2] - me[a, :2], np.cos(me[a, 2] + np.pi / 2), np.sin(me[a, 2] + np.pi / 2)
            turn = me[b, 2] - me[a, 2]
            v = np.stack([d[:, 0] * c + d[:, 1] * s, d[:, 1] * c - d[:, 0] * s, np.arctan2(np.sin(turn), np.cos(turn)),
                          np.linalg.norm(me[b, :2] - other[b, :2], axis=1)], 1)
            good = use[a, agent] & use[b].all(1) & (seg[a] == seg[b])
            if video is not None:
                good &= video[a] == video[b]
            out[:m, 4 * i:4 * i + 4] = v
            ok[:m, 4 * i:4 * i + 4] = good[:, None] & np.isfinite(v)
        return out, ok

    def bins(self, start: int, duration: int, agent: int) -> np.ndarray:
        v, ok = self.values(start, duration, agent)
        out = np.full(v.shape, INVALID, np.int64)
        for j, e in enumerate(self.edges):
            out[ok[:, j], j] = np.searchsorted(e, v[ok[:, j], j], side='right')
        return out


class LookaheadDataset(torch.utils.data.Dataset):
    """ dataset (apf.dataset.Dataset or ShardedDataset) with 'lookahead', (frames, targets) bins or INVALID, in every item.
    Everything else is dataset's. """

    def __init__(self, dataset, spec: dict):
        self.dataset = dataset
        edges = [np.asarray(e, float) for e in spec['edges']]
        names, cls = kind_of(spec)
        assert len(edges) == len(names)
        self.targets = {id(p): cls(p, spec['horizons'], edges) for p in base(dataset)}

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        part = self.dataset
        if hasattr(part, 'parts'):
            part = part.parts[int(np.searchsorted(part.offsets, idx, side='right') - 1)]
        m = item['metadata']
        item['lookahead'] = self.targets[id(part)].bins(int(m['start_frame']), int(m['duration']), int(m['agent_id']))
        return item

    def chunk_counts_by_start_offset(self):
        from apf.training import chunk_counts_by_start_offset
        return chunk_counts_by_start_offset(self.dataset)

    def __getattr__(self, name):
        if name in ('dataset', 'targets') or name.startswith('__'):
            raise AttributeError(name)
        return getattr(self.dataset, name)


class Lookahead:
    """ The head, its optimizer and its loss, for apf.training.train. Its own optimizer keeps the model's optimizer state,
    and so the model files, as they are without it. """

    def __init__(self, spec: dict, d_model: int, device, optimizer_args: dict, num_training_steps: int, seed: int = 0):
        from apf.training import WarmupLinearLR
        self.spec, self.names, self.weight = spec, kind_of(spec)[0], float(spec['weight'])
        self.n_bins = [len(e) + 1 for e in spec['edges']]
        self.k = max(self.n_bins)
        with torch.random.fork_rng(devices=[device] if torch.device(device).type == 'cuda' else []):       # the model's random draws stay as without a head
            torch.manual_seed(seed)
            self.head = torch.nn.Linear(d_model, len(self.names) * self.k).to(device)
        self.optimizer = torch.optim.AdamW(self.head.parameters(), **(optimizer_args or {}))
        self.scheduler = WarmupLinearLR(self.optimizer, 0, num_training_steps)
        # slots past a target's bins are never predicted
        self.off = torch.tensor([[b >= n for b in range(self.k)] for n in self.n_bins], device=device)
        self.hidden = None

    def forward(self, model, call):
        """ call() (a forward pass of model), keeping the decoder's input. """
        handle = model.decoder.register_forward_pre_hook(lambda m, x: setattr(self, 'hidden', x[0]))
        try:
            return call()
        finally:
            handle.remove()

    def loss(self, bins: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ bins (batch, frames, targets) of the last forward pass -> mean cross-entropy, per target (nan if none valid) """
        h, self.hidden = self.hidden, None
        with torch.autocast(device_type=h.device.type, enabled=False):
            logits = self.head(h.float()).unflatten(-1, (len(self.names), self.k)).masked_fill(self.off, -1e9)
            bins = bins.to(h.device)
            ce = torch.nn.functional.cross_entropy(logits.reshape(-1, self.k), bins.reshape(-1), ignore_index=INVALID, reduction='none')
            ce, ok = ce.view(bins.shape), bins != INVALID
            n = ok.sum((0, 1))
            each = ce.sum((0, 1)) / n
        return ce.sum((0, 1)).div(n.clamp(min=1)).sum() / (n > 0).sum().clamp(min=1), each.detach()

    def step(self, ok: bool, max_grad_norm: float):
        """ After the model's backward pass: updates the head (ok) or drops its gradient; keeps the schedule aligned. """
        if ok:
            g = torch.nn.utils.clip_grad_norm_(self.head.parameters(), max_grad_norm)
            if torch.isfinite(g).item():
                self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad()

    def evaluate(self, model, dataloader, mask, device, autocast_dtype, max_batches: int = 60) -> dict:
        """ Cross-entropy per target on the first batches of dataloader. """
        was = model.training
        model.eval()
        tot, n = torch.zeros(len(self.names), device=device), torch.zeros(len(self.names), device=device)
        with torch.no_grad():
            for i, ex in enumerate(dataloader):
                if i == max_batches:
                    break
                with torch.autocast(device_type=torch.device(device).type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                    self.forward(model, lambda: model(ex['input'].to(device), mask=mask, is_causal=True))
                each = self.loss(ex['lookahead'])[1]
                c = (ex['lookahead'] != INVALID).sum((0, 1)).to(device)
                tot, n = tot + torch.nan_to_num(each) * c, n + c
        model.train(was)
        return dict(zip(self.names, (tot / n).tolist()))

    @staticmethod
    def file(modelfile: str) -> str:
        """ Beside the model file; not .pth, so that nothing takes it for a model. """
        return modelfile[:-len('.pth')] + '.lookahead.pt'

    def save(self, modelfile: str):
        torch.save({'spec': self.spec, 'head': self.head.state_dict(), 'optimizer': self.optimizer.state_dict(),
                    'scheduler': self.scheduler.state_dict()}, self.file(modelfile))

    def load(self, modelfile: str):
        s = torch.load(self.file(modelfile), map_location='cpu', weights_only=False)
        assert s['spec']['edges'] == self.spec['edges'], 'the restart file has other look-ahead bins'
        self.head.load_state_dict(s['head'])
        self.optimizer.load_state_dict(s['optimizer'])
        self.scheduler.load_state_dict(s['scheduler'])
