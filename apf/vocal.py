""" Calls as a model input and a model output (labmouse; the vocal_forecasting project's docs/VOCAL_IO_STUDY.md).

The cached pose datasets hold no calls.  Calls come from a sidecar file per data file, `<stem>_usv.npz` (the
project's `python -m vfvocal calls`: per-frame arrays on the data file's time axis), and are joined to a window
when it is loaded (VocalDataset).  Nothing here, and no file the dataset cache key covers, is changed by turning
calls on, so the pose caches are used as they are.

config['vocal'] (absent or null: no calls anywhere):
    sidecar_dir   folder of the <stem>_usv.npz files                                              (required)
    inputs        channels of the 'vocal' input group, in order (CHANNELS)                        ['onset', 'active']
    coding        the mouse's own calls as an output: 'onset+dur', 'onset', 'state3', or null     'onset+dur'
    aux           further outputs, trained and never sampled: 'pair', 'soon15', 'soon60'           []
    weight        weight of the vocal loss beside the pose loss                                    1.0
    shuffle       null: each session's own calls; 'transplant': the calls of another session of the same
                  pairing; 'half': its own calls half a session away (controls)                    null
    zero_init     start the vocal input embedding at zero (a pose-only checkpoint then predicts as before)  true

Time: input frame t carries the calls of frame t; the labels at t are about frame t + 1, as the movement labels.
"""
from __future__ import annotations

import logging
import os

import numpy as np
import torch

LOG = logging.getLogger(__name__)

LOOK = 300                                     # frames of history a channel may use (10 s at 30 Hz)
TRACES = {'trace3': 3., 'trace15': 15., 'trace60': 60., 'trace300': 300.}
CHANNELS = ['onset', 'active',                 # a call of the pair starts / is in progress in this frame
            'own_onset', 'own_active',         # ... of this mouse
            'other_onset', 'other_active',     # ... of the partner or without an emitter
            'since',                           # log time since the pair's last call ended, 0 (now) to 1 (>= LOOK)
            *TRACES,                           # decaying sums of the pair's past onsets (time constant in frames)
            'sex_own', 'sex_partner']          # 1 = male
DUR_EDGES = np.array([1, 2, 3, 4, 7])          # frames spanned -> class: 1, 2, 3, 4-6, >= 7
HEADS = {'onset': 2, 'dur': len(DUR_EDGES), 'state': 3, 'pair': 2, 'soon15': 2, 'soon60': 2}
DEFAULTS = {'inputs': ['onset', 'active'], 'coding': 'onset+dur', 'aux': [], 'weight': 1.0, 'shuffle': None,
            'zero_init': True}


def spec(config: dict | None) -> dict | None:
    """ config['vocal'] with the defaults filled in and checked, or None when calls are off. """
    v = (config or {}).get('vocal')
    if not v:
        return None
    unknown = set(v) - set(DEFAULTS) - {'sidecar_dir'}
    assert not unknown, f'unknown vocal settings {sorted(unknown)}'
    out = {**DEFAULTS, **v}
    assert out.get('sidecar_dir'), "config['vocal'] needs sidecar_dir"
    bad = [c for c in out['inputs'] if c not in CHANNELS]
    assert not bad, f'unknown vocal input channels {bad}; known: {CHANNELS}'
    assert out['coding'] in ('onset+dur', 'onset', 'state3', None), f"unknown vocal coding {out['coding']}"
    assert all(a in ('pair', 'soon15', 'soon60') for a in out['aux']), f"unknown vocal aux outputs {out['aux']}"
    assert out['shuffle'] in (None, 'transplant', 'half'), f"unknown vocal shuffle {out['shuffle']}"
    return out


def head_layout(v: dict) -> list[tuple[str, int, int]]:
    """ The vocal head's logits: (name, first logit, number of classes), in order. """
    names = {'onset+dur': ['onset', 'dur'], 'onset': ['onset'], 'state3': ['state'], None: []}[v['coding']]
    names += list(v['aux'])
    out, i = [], 0
    for n in names:
        out.append((n, i, HEADS[n]))
        i += HEADS[n]
    return out


def n_logits(v: dict) -> int:
    return sum(n for _, _, n in head_layout(v))


def duration_class(span) -> np.ndarray:
    """ Frames spanned (>= 1) -> duration class 0 .. 4. """
    return np.clip(np.searchsorted(DUR_EDGES, span, side='right') - 1, 0, len(DUR_EDGES) - 1)


def duration_frames(cls: int, rng: np.random.Generator) -> int:
    """ A duration class -> frames spanned (4-6 uniform; >= 7 as 7 + geometric with mean 3, capped at 30). """
    if cls <= 2:
        return int(cls) + 1
    if cls == 3:
        return int(rng.integers(4, 7))
    return int(min(7 + rng.geometric(1 / 3.) - 1, 30))


def channels(names: list[str], on: np.ndarray, act: np.ndarray, lo: int, s: int, e: int, agent: int,
             sex: tuple = (0, 0)) -> np.ndarray:
    """ The input channels of frames [s, e) for one mouse, (e - s, len(names)) float32.

    on, act: (T, 3) call onsets / calls in progress per frame for mouse 0, mouse 1 and calls without an emitter.
    lo: the first frame history may use (the session's start; at most LOOK frames before s are read).
    Every channel of frame t depends on frames <= t only. """
    lo = max(lo, s - LOOK)
    o, a = on[lo:e].astype(bool), act[lo:e].astype(bool)
    pair_on, pair_act = o.any(1), a.any(1)
    k = s - lo
    cols = []
    need_since = 'since' in names
    if need_since:
        idx = np.arange(len(pair_act))
        last = np.maximum.accumulate(np.where(pair_act, idx, -LOOK - 1))
        since = np.log1p(np.minimum(idx - last, LOOK)) / np.log1p(LOOK)
    for n in names:
        if n == 'onset':
            c = pair_on
        elif n == 'active':
            c = pair_act
        elif n == 'own_onset':
            c = o[:, agent]
        elif n == 'own_active':
            c = a[:, agent]
        elif n == 'other_onset':
            c = o[:, 1 - agent] | o[:, 2]
        elif n == 'other_active':
            c = a[:, 1 - agent] | a[:, 2]
        elif n == 'since':
            c = since
        elif n in TRACES:
            decay = np.exp(-1. / TRACES[n])
            c = np.zeros(len(pair_on), np.float64)
            acc = 0.
            for i, x in enumerate(pair_on):                    # at most LOOK + window frames
                acc = acc * decay + x
                c[i] = acc
            c = c * (1 - decay)
        elif n == 'sex_own':
            c = np.full(len(pair_on), sex[agent])
        elif n == 'sex_partner':
            c = np.full(len(pair_on), sex[1 - agent])
        else:
            raise KeyError(n)
        cols.append(np.asarray(c, np.float32)[k:])
    return np.stack(cols, axis=1) if cols else np.zeros((e - s, 0), np.float32)


def labels(v: dict, on: np.ndarray, act: np.ndarray, span: np.ndarray, has: np.ndarray, hi: int, s: int, e: int,
           agent: int) -> dict:
    """ Labels and masks of frames [s, e) for one mouse: 'vocal_y_<head>' int64 and 'vocal_m_<head>' bool, each
    (e - s,).  The label of frame t is about frame t + 1; hi is the session's end (exclusive), past which nothing
    is scored.  A frame whose next frame starts a call without an emitter is not scored for the own-call heads. """
    n = e - s
    nxt = np.arange(s + 1, e + 1)
    ok = (nxt < hi) & has[s:e]
    j = np.minimum(nxt, len(on) - 1)
    own_on, un_on = on[j, agent] > 0, on[j, 2] > 0
    out = {}
    for name, _, _ in head_layout(v):
        if name == 'onset':
            y, m = own_on, ok & ~un_on
        elif name == 'dur':
            y, m = duration_class(np.maximum(span[j, agent], 1)), ok & ~un_on & own_on
        elif name == 'state':
            y = np.where(own_on, 1, np.where(act[j, agent], 2, 0))
            m = ok & ~un_on & ~act[j, 2]
        elif name == 'pair':
            y, m = on[j].any(1), ok
        else:                                                  # soon15, soon60: an own onset within the next K frames
            K = int(name[4:])
            lo_ = min(s + 1, len(on))                          # sums over the window's own frames only: a sum over
            seg = on[lo_:min(e + K + 1, len(on))]              # the whole file per window made loading 10x slower
            c_own = np.concatenate([[0], np.cumsum(seg[:, agent] > 0)])
            c_un = np.concatenate([[0], np.cumsum(seg[:, 2] > 0)])
            a = np.minimum(nxt, len(on)) - lo_
            b = np.minimum(nxt + K, len(on)) - lo_
            y = (c_own[b] - c_own[a]) > 0
            m = ok & (nxt + K <= hi) & (y | ((c_un[b] - c_un[a]) == 0))
        out[f'vocal_y_{name}'] = np.asarray(y, np.int64).reshape(n)
        out[f'vocal_m_{name}'] = np.asarray(m, bool).reshape(n)
    return out


class Part:
    """ One dataset's calls on that dataset's time axis (the data file's frames, twice over when the dataset was
    flip-augmented: the mirrored copy keeps its session's calls). """

    def __init__(self, frame_videoidx: np.ndarray, sidecar: str, sessions_csv: str | None, v: dict):
        with np.load(sidecar) as z:
            vid = z['videoidx'].astype(np.int64)
            on = np.concatenate([z['onset'], z['onset_un'][:, None]], axis=1).astype(np.uint8)
            act = np.concatenate([z['active'], z['active_un'][:, None]], axis=1).astype(bool)
            span = z['span'].astype(np.uint8)
            has = z['has_summary'].astype(bool)
        T, Td = len(vid), len(frame_videoidx)
        assert Td in (T, 2 * T) and np.array_equal(np.asarray(frame_videoidx[:T], np.int64), vid), \
            f'{sidecar} does not match the dataset frames ({T} sidecar frames, {Td} dataset frames)'
        change = np.flatnonzero(np.diff(vid)) + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [T]])
        run0 = np.repeat(starts, ends - starts)
        run1 = np.repeat(ends, ends - starts)
        sex = np.zeros((T, 2), np.uint8)
        pairing = {}
        if sessions_csv is not None and os.path.exists(sessions_csv):
            import pandas as pd
            s = pd.read_csv(sessions_csv)
            for r in s.itertuples():
                m = (int(r.sex_0 == 'male'), int(r.sex_1 == 'male'))
                pairing[int(r.videoidx)] = m
            for a_, b_ in zip(starts, ends):
                sex[a_:b_] = pairing.get(int(vid[a_]), (0, 0))
        elif any(c.startswith('sex_') for c in v['inputs']):
            raise FileNotFoundError(f'the sex channels need {sessions_csv}')
        if v['shuffle']:
            src = np.arange(T)
            rng = np.random.default_rng(0)
            for i, (a_, b_) in enumerate(zip(starts, ends)):
                n = b_ - a_
                if v['shuffle'] == 'half':
                    src[a_:b_] = a_ + (np.arange(n) + n // 2) % n
                else:                                          # another session with the same sexes, if there is one
                    same = [k for k in range(len(starts)) if k != i and
                            pairing.get(int(vid[starts[k]])) == pairing.get(int(vid[a_]))]
                    k = same[rng.integers(len(same))] if same else (i + 1) % len(starts)
                    src[a_:b_] = starts[k] + np.arange(n) % (ends[k] - starts[k])
            on, act, span, has = on[src], act[src], span[src], has[src]
        rep = Td // T
        self.T = T
        self.on, self.act, self.span, self.has = on, act, span, has
        self.run0, self.run1, self.sex, self.rep = run0, run1, sex, rep
        self.v = v

    def chunk(self, start: int, duration: int, agent: int) -> tuple[np.ndarray, dict]:
        """ (input channels, labels) of a dataset window. """
        s = int(start) % self.T
        e = s + int(duration)
        assert e <= self.T, 'a window runs past the data file'
        x = channels(self.v['inputs'], self.on, self.act, int(self.run0[s]), s, e, int(agent),
                     tuple(int(k) for k in self.sex[s]))
        y = labels(self.v, self.on, self.act, self.span, self.has, int(self.run1[s]), s, e, int(agent))
        return x, y


class VocalDataset(torch.utils.data.Dataset):
    """ A Dataset or ShardedDataset with the vocal input group appended to every item's 'input' and the vocal
    labels and masks added to the item.  Everything else is the wrapped dataset's. """

    def __init__(self, base, stems: list[str], config: dict):
        self.base = base
        self.v = spec(config)
        parts = base.parts if hasattr(base, 'parts') else [base]
        assert len(parts) == len(stems), f'{len(parts)} dataset parts, {len(stems)} data files'
        self.vparts = []
        for p, stem in zip(parts, stems):
            assert getattr(p, 'frame_videoidx', None) is not None, 'the dataset has no frame_videoidx'
            name = os.path.splitext(os.path.basename(stem))[0]
            self.vparts.append(Part(p.frame_videoidx, os.path.join(self.v['sidecar_dir'], f'{name}_usv.npz'),
                                    os.path.join(config.get('datadir', ''), f'{name}_sessions.csv'), self.v))
        idx, szs = base.get_input_shapes()
        self.n_in = len(self.v['inputs'])
        self.d_input = base.d_input + self.n_in
        self.input_idx, self.input_szs = type(idx)(idx), type(szs)(szs)
        if self.n_in:
            self.input_idx['vocal'] = [base.d_input, self.d_input]
            self.input_szs['vocal'] = (self.n_in,)

    def get_input_shapes(self):
        return self.input_idx, self.input_szs

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        b = self.base
        if hasattr(b, 'parts'):
            k = int(np.searchsorted(b.offsets, idx, side='right') - 1)
            item = b.parts[k][int(b.index[k][1][idx - b.offsets[k]])]
        else:
            k, item = 0, b[idx]
        md = item['metadata']
        x, y = self.vparts[k].chunk(md['start_frame'], md['duration'], md['agent_id'])
        if self.n_in:
            item['input'] = np.concatenate([np.asarray(item['input'], np.float32), x], axis=-1)
        item.update(y)
        return item

    def chunk_counts_by_start_offset(self) -> np.ndarray:
        """ As the wrapped dataset's (apf.training.chunk_counts_by_start_offset looks for this method on the class:
        without it a wrapped ShardedDataset would be counted as its first part alone, and the learning rate
        schedule laid out over too few steps). """
        from apf.training import chunk_counts_by_start_offset
        return chunk_counts_by_start_offset(self.base)

    def __getattr__(self, name):
        if name in ('base', 'v', 'vparts') or name.startswith('__'):
            raise AttributeError(name)
        return getattr(self.base, name)


def wrap(dataset, stems: list[str], config: dict):
    """ dataset with calls joined (VocalDataset) when config['vocal'] is set, else dataset itself. """
    if spec(config) is None:
        return dataset
    out = VocalDataset(dataset, stems, config)
    LOG.info(f"Vocal: inputs {out.v['inputs']}, outputs {[h[0] for h in head_layout(out.v)]}, "
             f"weight {out.v['weight']}, shuffle {out.v['shuffle']}; {len(stems)} data file(s)")
    return out


def criterion(example: dict, logits: torch.Tensor, v: dict) -> tuple[torch.Tensor, dict]:
    """ The vocal loss of a batch and its parts.

    Each head is a cross-entropy summed over its scored frames.  The total is their sum divided by the scored
    frames of the first head and multiplied by the batch's used frames: per frame, the negative log-likelihood of
    the mouse's next-frame call (onset, and its duration where one starts), on the pose loss's scale.  Returns
    (loss, {head: (sum of nats, frames scored)}). """
    use = example.get('useoutputmask')
    n_used = int(use.sum()) if use is not None else int(np.prod(logits.shape[:2]))
    total = logits.new_zeros(())
    parts, n_ref = {}, None
    for name, i, k in head_layout(v):
        m = example[f'vocal_m_{name}'].to(device=logits.device)
        if use is not None:
            m = m & use.to(device=logits.device)
        y = example[f'vocal_y_{name}'].to(device=logits.device)
        n = int(m.sum())
        s = torch.nn.functional.cross_entropy(logits[..., i:i + k][m], y[m], reduction='sum') if n else \
            logits.new_zeros(())
        parts[name] = (s.detach(), n)
        if n_ref is None:
            n_ref = max(n, 1)
        total = total + s
    return total / (n_ref or 1) * n_used, parts


def load_weights(model: torch.nn.Module, path: str, device) -> None:
    """ Start model from the weights of a checkpoint without calls (config 'init_weights_from'): every tensor of
    the checkpoint must fit the model; only the vocal input embedding and the vocal head may be missing. """
    state = torch.load(path, map_location=device, weights_only=False)['model']
    res = model.load_state_dict(state, strict=False)
    extra = [k for k in res.missing_keys if not (k.startswith('vocal_head.') or k.startswith('encoder.encoder_dict.vocal.'))]
    assert not res.unexpected_keys and not extra, \
        f'{path} does not fit the model: unexpected {res.unexpected_keys}, missing {extra}'
    LOG.info(f'Initial weights from {path}; new: {sorted(res.missing_keys)}')


def sample(logits: np.ndarray, v: dict, rng: np.random.Generator, temperature: float = 1.0) -> tuple[bool, int]:
    """ One mouse's next-frame call from the head's logits of one frame: (a call starts, frames it spans; 0 when
    the coding has no duration: 'onset' gives 1, 'state3' gives the state 0 / 1 / 2 as the second value). """
    def draw(z):
        z = np.asarray(z, np.float64) / temperature
        p = np.exp(z - z.max())
        return int(rng.choice(len(p), p=p / p.sum()))
    lay = {n: (i, k) for n, i, k in head_layout(v)}
    if v['coding'] == 'state3':
        i, k = lay['state']
        st = draw(logits[i:i + k])
        return st == 1, st
    i, k = lay['onset']
    if not draw(logits[i:i + k]):
        return False, 0
    if 'dur' not in lay:
        return True, 1
    i, k = lay['dur']
    return True, duration_frames(draw(logits[i:i + k]), rng)
