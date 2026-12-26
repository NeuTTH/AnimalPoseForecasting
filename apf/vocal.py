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
    content       what the call is, as further outputs at the frame a call of the mouse starts: a list of
                  {code, classes, weight}. `code` names a content code of the sidecar (its c_<code> array, 1-based,
                  0 = the call has none: e.g. ridge3, cat12, grid5 / grid8 / grid16 for the cell of the QLVM torus
                  point, squeak, loud4); `classes` its number of classes; `weight` (0.2) the weight of its
                  cross-entropy beside the pose loss, apart from `weight`. Scored only at onsets whose call has
                  the code.                                                                        []
    pose_inputs   false: every other input group (movement, pose, senses) is zero in every frame, so the model
                  sees the call inputs only: a call-only sequence model (the baseline without pose). The
                  model then has no encoders for those groups (since vocal-v8; before, it did not learn)   true
    pose_weight   weight of the pose loss in training (0 with pose_inputs false: only calls are learned)   1.0
    mem_start     what the slow call memory (below) holds before a session's first frame, calls per second  0.0
A channel 'heard:<code>:<classes>' in `inputs` is the code of the call in progress in the pair (the sidecar's
p_<code>), one-hot, whoever calls: `classes` columns, all 0 when no call is in progress or it has no code.
A channel 'mem:<seconds>' is a slow call memory: the pair's recent call rate, an exponentially decaying mean with that
time constant over the whole session so far, as log(1 + calls per minute).  It reaches further back than the frames the
model sees, and than LOOK.  It counts the calls with a known caller, of either mouse, and does not say who called: those
are the calls the model is trained to make, so in a rollout, where every call is a sampled one, it keeps its meaning.
In a data file cut from longer recordings (its sidecar has `src_frame`) the memory of the full recording is read from
the sidecar (mem_<seconds>, started at 0, and mem_age: excerpt_memory).

Time: input frame t carries the calls of frame t; the labels at t are about frame t + 1, as the movement labels.

Closed-loop rollouts (apf.simulation.simulate(vocal=Sim(part))): the calls are real during the burn-in, then each
simulated mouse's next-frame call is sampled from the vocal head and fed back to both mice's inputs (Sim).
"""
from __future__ import annotations

import logging
import os

import numpy as np
import torch

LOG = logging.getLogger(__name__)

FPS = 30.
LOOK = 300                                     # frames of history a channel may use (10 s at 30 Hz); not 'mem'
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
            'zero_init': True, 'content': [], 'pose_inputs': True, 'pose_weight': 1.0,
            'mem_start': 0.}


def heard(name: str) -> tuple[str, int] | None:
    """ ('code', classes) of a 'heard:<code>:<classes>' channel name, else None. """
    parts = name.split(':')
    return (parts[1], int(parts[2])) if len(parts) == 3 and parts[0] == 'heard' else None


def memory(name: str) -> float | None:
    """ The time constant (s) of a 'mem:<seconds>' channel name, else None. """
    parts = name.split(':')
    return float(parts[1]) if len(parts) == 2 and parts[0] == 'mem' else None


def memory_step(rate, started, tau: float):
    """ The memory (calls per second) one frame on: rate after the frame before, started: whether a call with a known
    caller starts in this frame. """
    d = np.exp(-1. / (FPS * tau))
    return rate * d + (1. - d) * FPS * started


def memory_series(started: np.ndarray, starts, ends, tau: float, start: float = 0.) -> np.ndarray:
    """ (T,) the memory after every frame (that frame's call included), begun at `start` before each session's first
    frame. started: (T,) bool; starts, ends: the sessions' first frames and ends. """
    from scipy.signal import lfilter
    d = np.exp(-1. / (FPS * tau))
    out = np.empty(len(started), np.float64)
    for a, b in zip(starts, ends):
        out[a:b] = lfilter([(1. - d) * FPS], [1., -d], started[a:b].astype(np.float64), zi=[d * start])[0]
    return out


def excerpt_memory(onset: np.ndarray, videoidx: np.ndarray, taus) -> dict:
    """ What the sidecar of a data file cut from this one must carry for the memory channels, per frame of this file:
    {'mem_<seconds>': the memory begun at 0, 'mem_age': frames since the session's first frame}.  onset: (T, 2). """
    change = np.flatnonzero(np.diff(videoidx)) + 1
    starts, ends = np.concatenate([[0], change]), np.concatenate([change, [len(videoidx)]])
    on = np.asarray(onset)[:, :2].astype(bool).any(1)
    out = {f'mem_{tau:g}': memory_series(on, starts, ends, tau) for tau in taus}
    out['mem_age'] = np.arange(len(videoidx)) - np.repeat(starts, ends - starts)
    return out


def n_channels(v: dict) -> int:
    """ Columns of the 'vocal' input group. """
    return sum(heard(c)[1] if heard(c) else 1 for c in v['inputs'])


def spec(config: dict | None) -> dict | None:
    """ config['vocal'] with the defaults filled in and checked, or None when calls are off. """
    v = (config or {}).get('vocal')
    if not v:
        return None
    unknown = set(v) - set(DEFAULTS) - {'sidecar_dir'}
    assert not unknown, f'unknown vocal settings {sorted(unknown)}'
    out = {**DEFAULTS, **v}
    assert out.get('sidecar_dir'), "config['vocal'] needs sidecar_dir"
    bad = [c for c in out['inputs'] if c not in CHANNELS and not heard(c) and not memory(c)]
    assert not bad, f'unknown vocal input channels {bad}; known: {CHANNELS}'
    assert out['coding'] in ('onset+dur', 'onset', 'state3', None), f"unknown vocal coding {out['coding']}"
    assert all(a in ('pair', 'soon15', 'soon60') for a in out['aux']), f"unknown vocal aux outputs {out['aux']}"
    assert out['shuffle'] in (None, 'transplant', 'half'), f"unknown vocal shuffle {out['shuffle']}"
    out['pose_inputs'], out['pose_weight'] = bool(out['pose_inputs']), float(out['pose_weight'])
    assert out['pose_weight'] >= 0, 'pose_weight must not be negative'
    out['mem_start'] = float(out['mem_start'])
    assert out['mem_start'] >= 0, 'mem_start must not be negative'
    content = []
    for c in out['content'] or []:
        assert set(c) <= {'code', 'classes', 'weight'} and 'code' in c and int(c.get('classes', 0)) > 1, \
            f'a content output needs code and classes (and may have weight): {c}'
        content.append({'code': str(c['code']), 'classes': int(c['classes']), 'weight': float(c.get('weight', 0.2))})
    assert not content or out['coding'], 'content outputs need a coding of the call itself'
    out['content'] = content
    return out


def head_layout(v: dict) -> list[tuple[str, int, int]]:
    """ The vocal head's logits: (name, first logit, number of classes), in order: the coding of the call, the
    auxiliary outputs, then one 'c:<code>' per content output. """
    names = {'onset+dur': ['onset', 'dur'], 'onset': ['onset'], 'state3': ['state'], None: []}[v['coding']]
    names = [(n, HEADS[n]) for n in names + list(v['aux'])] + [(f"c:{c['code']}", c['classes']) for c in v['content']]
    out, i = [], 0
    for n, k in names:
        out.append((n, i, k))
        i += k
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
             sex: tuple = (0, 0), prog: dict | None = None, mem: dict | None = None) -> np.ndarray:
    """ The input channels of frames [s, e) for one mouse, (e - s, len(names)) float32.

    on, act: (T, 3) call onsets / calls in progress per frame for mouse 0, mouse 1 and calls without an emitter.
    lo: the first frame history may use (the session's start; at most LOOK frames before s are read).
    prog: for 'heard:<code>:<classes>' channels, {code: (T,) the code of the call in progress in each frame}.
    mem: for 'mem:<seconds>' channels, {channel name: (T,) the memory after each frame, calls per second}.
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
        if heard(n):
            code, K = heard(n)
            x = np.asarray(prog[code][lo:e], np.int64)
            oh = np.zeros((len(x), K), np.float32)
            ok = (x > 0) & (x <= K)
            oh[np.flatnonzero(ok), x[ok] - 1] = 1
            cols.extend(oh[k:].T)
            continue
        if memory(n):
            c = np.log1p(60. * mem[n][lo:e])
        elif n == 'onset':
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
    return np.stack(cols, axis=1).astype(np.float32) if cols else np.zeros((e - s, 0), np.float32)


def labels(v: dict, on: np.ndarray, act: np.ndarray, span: np.ndarray, has: np.ndarray, hi: int, s: int, e: int,
           agent: int, codes: dict | None = None) -> dict:
    """ Labels and masks of frames [s, e) for one mouse: 'vocal_y_<head>' int64 and 'vocal_m_<head>' bool, each
    (e - s,).  The label of frame t is about frame t + 1; hi is the session's end (exclusive), past which nothing
    is scored.  A frame whose next frame starts a call without an emitter is not scored for the own-call heads.
    codes: for content outputs, {code: (T, 3) the code of the call starting in each frame per mouse (and without an
    emitter), 1-based, 0 = none}; a content head is scored where the mouse starts a call that has the code. """
    n = e - s
    nxt = np.arange(s + 1, e + 1)
    ok = (nxt < hi) & has[s:e]
    j = np.minimum(nxt, len(on) - 1)
    own_on, un_on = on[j, agent] > 0, on[j, 2] > 0
    out = {}
    for name, _, _ in head_layout(v):
        if name.startswith('c:'):
            c = np.asarray(codes[name[2:]][j, agent], np.int64)
            y, m = np.maximum(c - 1, 0), ok & ~un_on & own_on & (c > 0)
        elif name == 'onset':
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
            need_c = [c['code'] for c in v['content']]
            need_p = [heard(n)[0] for n in v['inputs'] if heard(n)]
            missing = [k for k in [f'c_{c}' for c in need_c] + [f'p_{c}' for c in need_p] if k not in z.files]
            assert not missing, f'{sidecar} has no {missing}: build it with content codes (vfvocal calls --qlvm)'
            codes = {c: z[f'c_{c}'] for c in need_c}
            prog = {c: z[f'p_{c}'] for c in need_p}
            mems = [n for n in v['inputs'] if memory(n)]
            cut = 'src_frame' in z.files                       # a file cut from longer recordings: see the module docstring
            if mems and cut:
                missing = [k for k in ['mem_age'] + [f'mem_{memory(n):g}' for n in mems] if k not in z.files]
                assert not missing, f'{sidecar} is cut from longer recordings and has no {missing} (excerpt_memory)'
                assert not v['shuffle'], 'no call memory for shuffled calls of a file cut from longer recordings'
                mem = {n: z[f'mem_{memory(n):g}'] + v['mem_start'] * np.exp(-(z['mem_age'] + 1.) / (FPS * memory(n)))
                       for n in mems}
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
            codes, prog = {c: x[src] for c, x in codes.items()}, {c: x[src] for c, x in prog.items()}
        if mems and not cut:                                   # after a shuffle: the memory of the calls it hears
            mem = {n: memory_series(on[:, :2].any(1), starts, ends, memory(n), v['mem_start']) for n in mems}
        rep = Td // T
        self.T = T
        self.on, self.act, self.span, self.has = on, act, span, has
        self.codes, self.prog = codes, prog
        self.mem = {n: mem[n].astype(np.float32) for n in mems}
        self.run0, self.run1, self.sex, self.rep = run0, run1, sex, rep
        self.v = v

    def chunk(self, start: int, duration: int, agent: int) -> tuple[np.ndarray, dict]:
        """ (input channels, labels) of a dataset window. """
        s = int(start) % self.T
        e = s + int(duration)
        assert e <= self.T, 'a window runs past the data file'
        x = channels(self.v['inputs'], self.on, self.act, int(self.run0[s]), s, e, int(agent),
                     tuple(int(k) for k in self.sex[s]), self.prog, self.mem)
        y = labels(self.v, self.on, self.act, self.span, self.has, int(self.run1[s]), s, e, int(agent), self.codes)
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
        self.n_in = n_channels(self.v)
        self.d_input = base.d_input + self.n_in
        self.input_idx, self.input_szs = type(idx)(idx), type(szs)(szs)
        if self.n_in:
            self.input_idx['vocal'] = [base.d_input, self.d_input]
            self.input_szs['vocal'] = (self.n_in,)
        if not self.v['pose_inputs']:
            # no encoders for the zeroed groups: their batch normalisation has no variance to divide by, and its
            # exploding gradients, through the clipping of the total norm, stop the rest of the model from learning
            assert self.n_in, 'pose_inputs false needs call inputs'
            self.input_idx = type(idx)(vocal=self.input_idx['vocal'])
            self.input_szs = type(szs)(vocal=self.input_szs['vocal'])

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
        if not self.v['pose_inputs']:                          # the call-only baseline: no movement, pose or senses
            item['input'] = np.zeros_like(np.asarray(item['input'], np.float32))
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


class Sim:
    """ The calls of one closed-loop rollout (apf.simulation.simulate(vocal=Sim(...))).

    The burn-in has the real calls.  From then on every simulated mouse's next-frame call is sampled from the
    model's vocal head, and what is sampled fills the call inputs of both mice.  A mouse that is not simulated (a
    replayed partner) keeps its real calls; calls without an emitter stop at the end of the burn-in (a call in
    progress there runs to its real end).  With coding null nothing is sampled: the inputs carry the replayed
    mice's calls only.  donor: {agent: start frame of another window}, for a replayed mouse whose track is swapped
    for the same slot of that window from the end of the burn-in on (a partner swap): it then brings that window's
    calls, their content and its sex with it.  One Sim per rollout: `calls` then lists every sampled call as [agent, onset, frames spanned]
    (onset: frame of the data file), `content[code]` its sampled content codes (1-based) in the same order. """

    def __init__(self, part: Part, seed: int = 0, temperature: float = 1.0, donor: dict | None = None):
        self.part, self.v = part, part.v
        self.donor = {int(a): int(d) for a, d in (donor or {}).items()}
        self.rng = np.random.default_rng(seed)
        self.temperature = float(temperature)
        self.n_in = n_channels(self.v)
        self.ccodes = [c['code'] for c in self.v['content']]
        self.hcodes = [heard(n)[0] for n in self.v['inputs'] if heard(n)]
        self.calls, self.content, self.orphans = [], {c: [] for c in self.ccodes}, 0

    def start(self, start_frame: int, track_len: int, burn_in: int, agent_ids) -> np.ndarray:
        """ Sets the rollout up; returns the burn-in's input channels, (len(agent_ids), burn_in, n_in). """
        p = self.part
        s = int(start_frame) % p.T
        assert s + track_len <= p.T, 'a rollout runs past the data file'
        self.s, self.agents = s, [int(a) for a in agent_ids]
        self.off = max(int(p.run0[s]), s - LOOK)
        self.lo = int(p.run0[s]) - self.off
        self.sex = tuple(int(k) for k in p.sex[s])
        e, b0 = s + track_len, s + burn_in - self.off
        self.on, self.act = p.on[self.off:e].copy(), p.act[self.off:e].copy()
        self.prog = {c: p.prog[c][self.off:e].copy() for c in self.hcodes}
        self.mem = {n: x[self.off:e].copy() for n, x in p.mem.items()}
        for x in self.mem.values():                                # after the burn-in: carried on by step
            x[b0:] = np.nan
        assert not set(self.donor) & set(self.agents), 'a simulated mouse cannot be swapped'
        cleared = self.agents + [2] + list(self.donor)             # the future of these is not this window's
        keep = np.zeros(e - self.off, bool)                        # frames whose real call in progress stays
        for a in range(3):
            if a not in cleared:
                keep[b0:] |= self.act[b0:, a]
                continue
            self.on[b0:, a] = 0
            self.act[b0:, a] = False
            f = s + burn_in                                        # a real call still running goes on
            while f < e and p.act[f, a] and p.act[f - 1, a] and not p.on[f, a]:
                self.act[f - self.off, a] = True
                keep[f - self.off] = True
                f += 1
        for c in self.hcodes:                                      # ... and is heard as what it was
            self.prog[c][b0:] = np.where(keep[b0:], self.prog[c][b0:], 0)
        sex = list(self.sex)
        for a, d0 in self.donor.items():                           # a swapped mouse: the other window's calls and sex
            d0 = d0 % p.T
            src = slice(d0 + burn_in, d0 + track_len)
            assert d0 + track_len <= p.T, 'the donor window runs past the data file'
            self.on[b0:, a], self.act[b0:, a] = p.on[src, a], self.act[b0:, a] | p.act[src, a]
            for c in self.hcodes:
                self.prog[c][b0:] = np.where(p.act[src, a], p.prog[c][src], self.prog[c][b0:])
            sex[a] = int(p.sex[d0, a])
        self.sex_sim = tuple(sex)                                  # the sexes from the end of the burn-in on
        self.last, self.cur = {}, {}
        return np.stack([channels(self.v['inputs'], self.on, self.act, self.lo, s - self.off, b0, a, self.sex,
                                  self.prog, self.mem) for a in self.agents])

    def step(self, curr_frame: int, logits: np.ndarray | None) -> np.ndarray:
        """ Samples the simulated mice's calls of frame curr_frame (counted from the rollout's start) from the vocal
        head's logits of the frame before, (len(agent_ids), n_logits), and returns that frame's input channels,
        (len(agent_ids), n_in). logits None: nothing is sampled. """
        v, f = self.v, self.s + int(curr_frame)
        g = f - self.off
        if v['coding'] is not None and logits is not None:
            for q, a in enumerate(self.agents):
                starts_call, span = sample(logits[q], v, self.rng, self.temperature)
                if v['coding'] == 'state3':
                    running = bool(self.act[g - 1, a])
                    is_on, is_act = False, False
                    if span == 1:
                        self.calls.append([a, f, 1])
                        self.last[a] = len(self.calls) - 1
                        is_on = is_act = True
                    elif span == 2 and running:                    # a "continues" with no call running is silence
                        j = self.last.get(a)
                        if j is not None and self.calls[j][1] + self.calls[j][2] == f:
                            self.calls[j][2] += 1                  # a sampled call goes on; a real one is not listed
                        is_act = True
                    self.orphans += int(span == 2 and not is_act)
                    if is_on:
                        self.on[g, a] = 1
                    if is_act:
                        self.act[g, a] = True
                    frames = slice(g, g + 1) if is_act else None
                else:
                    is_on = starts_call
                    if is_on:
                        self.on[g, a] = 1
                        self.act[g:g + span, a] = True
                        self.calls.append([a, f, span])
                    frames = slice(g, g + span) if is_on else None
                if is_on and self.ccodes:                          # what the call is
                    drawn = sample_content(logits[q], v, self.rng, self.temperature)
                    for c in self.ccodes:
                        self.content[c].append(drawn[c])
                    self.cur[a] = drawn
                if frames is not None and a in self.cur:           # both mice hear it while it lasts
                    for c in self.hcodes:
                        self.prog[c][frames] = self.cur[a].get(c, 0)
        for n, x in self.mem.items():                              # the calls of this frame, sampled and replayed
            assert np.isfinite(x[g - 1]), 'a rollout steps through every frame in order'
            x[g] = memory_step(x[g - 1], self.on[g, :2].any(), memory(n))
        return np.concatenate([channels(v['inputs'], self.on, self.act, self.lo, g, g + 1, a, self.sex_sim, self.prog,
                                        self.mem) for a in self.agents])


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

    Each head is a cross-entropy summed over its scored frames.  The loss is the sum of the heads of the call's
    coding and of the auxiliary outputs, divided by the scored frames of the first head and multiplied by the
    batch's used frames: per frame, the negative log-likelihood of the mouse's next-frame call (onset, and its
    duration where one starts), on the pose loss's scale.  The content heads ('c:<code>') are not in it: see
    content_loss.  Returns (loss, {head: (sum of nats, frames scored)}), the content heads included in the dict. """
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
        parts[name] = (s, n)
        if n_ref is None:
            n_ref = max(n, 1)
        if not name.startswith('c:'):
            total = total + s
    parts['_scale'] = n_used / (n_ref or 1)
    return total / (n_ref or 1) * n_used, parts


def content_loss(parts: dict, v: dict) -> torch.Tensor | float:
    """ The content outputs' loss of a batch, from criterion's parts: each content head's summed cross-entropy times
    its own weight, on the same per-frame scale as criterion's loss (so a weight is comparable with `weight`).
    To be added to the training loss as it is. """
    total = 0.
    for c in v['content']:
        total = total + c['weight'] * parts[f"c:{c['code']}"][0] * parts['_scale']
    return total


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


def sample_content(logits: np.ndarray, v: dict, rng: np.random.Generator, temperature: float = 1.0) -> dict:
    """ The content of a call that starts, drawn from the head's logits of one frame: {code: class, 1-based}. """
    out = {}
    for name, i, k in head_layout(v):
        if name.startswith('c:'):
            z = np.asarray(logits[i:i + k], np.float64) / temperature
            p = np.exp(z - z.max())
            out[name[2:]] = int(rng.choice(k, p=p / p.sum())) + 1
    return out
