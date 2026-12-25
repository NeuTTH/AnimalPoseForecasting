""" labmouse (hill climb on how long interactions last, 2026-12-25): an input group 'memory', what the pair has done lately, reaching back beyond the
context window. Four numbers per frame, the same for both mice, from the distance of the Trunks up to that frame only:
    together    how long the pair has been together (0 when it is not), log(1 + s) / log(1 + CAP)
    since       how long since it last was (0 while it is; 1 = CAP or longer, or never), the same scale
    share10     share of the last 10 s with the Trunks < ON cm apart (of the frames there are, after the start of a stretch)
    share60     the same, 60 s
Together: from the first frame < ON cm until more than GAP frames in a row at >= OFF cm (vfeval/episodes.py's rule, as it is known at the time).

config['engagement_memory'] (absent, null or false: off). The cached datasets are not changed: the numbers are joined to a window when it is loaded
(MemoryDataset), computed once per data file from the stored poses. The embedding's weights start at zero (apf.models). In a rollout they come from the
simulated poses (Online).
"""
import numpy as np
import torch

from mousellm.engaged import GAP, OFF, ON

FPS = 30
CAP = 120.
WINDOWS = (10, 60)
N = 2 + len(WINDOWS)


def scale(frames) -> np.ndarray:
    return np.log1p(np.minimum(np.asarray(frames, float) / FPS, CAP)) / np.log1p(CAP)


def counts(d: np.ndarray, stretch: np.ndarray):
    """ d (T,), stretch (T,) non-decreasing number of the unbroken stretch -> per frame: frames together so far, frames since the last time
    together (inf: never in this stretch), first frame of the stretch. """
    T = len(d)
    idx = np.arange(T)
    first = idx[np.r_[True, np.diff(stretch) != 0]]
    last = np.r_[first[1:], T] - 1
    k = np.searchsorted(first, idx, side='right') - 1
    begin = first[k]
    near, hit = d < OFF, d < ON
    n = np.flatnonzero(near)
    on, off = np.full(T, -1, np.int64), np.full(T, -1, np.int64)                         # first / last frame of the time together, at its first frame
    if len(n):
        new = np.r_[True, (np.diff(n) > GAP + 1) | (np.diff(stretch[n]) != 0)]
        a, b = n[new], n[np.r_[np.flatnonzero(new)[1:] - 1, len(n) - 1]]
        h = np.minimum.accumulate(np.where(hit, idx, T)[::-1])[::-1][a]
        ok = h <= b
        s, e = h[ok], np.minimum(b[ok] + GAP, last[k[b[ok]]])
        on[s], off[s] = s, e
    on, off = np.maximum.accumulate(on), np.maximum.accumulate(off)
    here = on >= begin                                                                   # it began in this stretch
    inside = here & (idx <= off)
    return np.where(inside, idx - on + 1, 0), np.where(inside, 0., np.where(here, idx - off, np.inf)), begin


def channels(d: np.ndarray, stretch: np.ndarray) -> np.ndarray:
    """ (T, N) float32 """
    tog, since, begin = counts(d, stretch)
    c = np.concatenate([[0], np.cumsum(d < ON)])
    idx = np.arange(len(d))
    out = [scale(tog), scale(since)]
    for w in WINDOWS:
        a = np.maximum(begin, idx - w * FPS + 1)
        out.append((c[idx + 1] - c[a]) / (idx + 1 - a))
    return np.stack(out, 1).astype(np.float32)


def distance(pose, isstart, videoidx):
    """ pose (2, T, features from x, y) -> d (T,), stretch (T,), a frame without a distance being a stretch of its own """
    T = pose.shape[1]
    d = np.empty(T)
    for a in range(0, T, 1 << 20):
        q = np.asarray(pose[:, a:a + (1 << 20), :2], np.float64)
        d[a:a + (1 << 20)] = np.linalg.norm(q[0] - q[1], axis=-1)
    brk = np.asarray(isstart).any(1).copy()
    if videoidx is not None:
        brk[1:] |= np.diff(np.asarray(videoidx).reshape(-1)) != 0
    bad = ~np.isfinite(d)
    return np.where(bad, np.inf, d), np.cumsum(brk | bad | np.r_[False, bad[:-1]])


class Online:
    """ The same numbers frame by frame for n pairs at once, from their recorded history on. """

    def __init__(self, history: list):
        """ history: per pair the distances (T_i,) of its unbroken stretch up to now. """
        n = len(history)
        self.tog, self.since, self.away = np.zeros(n, np.int64), np.full(n, np.inf), np.zeros(n, np.int64)
        self.keep = max(WINDOWS) * FPS
        self.close, self.seen = np.zeros((n, self.keep), bool), np.zeros(n, np.int64)          # close: the last frames, the newest last
        for i, h in enumerate(history):
            h = np.asarray(h, float)
            if not len(h):
                continue
            t, s, _ = counts(h, np.zeros(len(h), int))
            self.tog[i], self.since[i] = t[-1], s[-1]
            far = np.flatnonzero(h < OFF)
            self.away[i] = len(h) - 1 - far[-1] if len(far) else len(h)
            q = (h < ON)[-self.keep:]
            self.close[i, self.keep - len(q):], self.seen[i] = q, len(h)

    def step(self, d) -> np.ndarray:
        """ d (n,) the new frame's distances -> (n, N) its numbers """
        d = np.where(np.isfinite(d), d, np.inf)
        self.away = np.where(d < OFF, 0, self.away + 1)
        on = ((self.tog > 0) & (self.away <= GAP)) | (d < ON)
        self.tog, self.since = np.where(on, self.tog + 1, 0), np.where(on, 0., self.since + 1)
        self.close = np.concatenate([self.close[:, 1:], (d < ON)[:, None]], 1)
        self.seen += 1
        return np.stack([scale(self.tog), scale(self.since)] + [self.close[:, -w * FPS:].sum(1) / np.minimum(self.seen, w * FPS) for w in WINDOWS], 1).astype(np.float32)


class MemoryDataset(torch.utils.data.Dataset):
    """ An apf.dataset.Dataset or ShardedDataset with the input group 'memory' appended to every item's 'input'. Everything else is the wrapped dataset's. """

    def __init__(self, dataset):
        self.dataset = dataset
        parts = dataset.parts if hasattr(dataset, 'parts') else [dataset]
        self.memory = [channels(*distance(p.metadata['labels']['velocity']['velocity'], p.isstart, p.frame_videoidx)) for p in parts]
        idx, szs = dataset.get_input_shapes()
        self.input_idx, self.input_szs = type(idx)(idx), type(szs)(szs)
        self.d_input = dataset.d_input + N
        self.input_idx['memory'], self.input_szs['memory'] = [dataset.d_input, self.d_input], (N,)

    def get_input_shapes(self):
        return self.input_idx, self.input_szs

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        k = int(np.searchsorted(self.dataset.offsets, idx, side='right') - 1) if hasattr(self.dataset, 'parts') else 0
        s, n = int(item['metadata']['start_frame']), len(item['input'])
        item['input'] = np.concatenate([np.asarray(item['input'], np.float32), self.memory[k][s:s + n]], -1)
        return item

    def chunk_counts_by_start_offset(self):
        from apf.training import chunk_counts_by_start_offset
        return chunk_counts_by_start_offset(self.dataset)

    def __getattr__(self, name):
        if name in ('dataset', 'memory') or name.startswith('__'):
            raise AttributeError(name)
        return getattr(self.dataset, name)


def wrap(dataset, config: dict):
    return MemoryDataset(dataset) if config.get('engagement_memory') else dataset
