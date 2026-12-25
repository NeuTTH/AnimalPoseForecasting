""" labmouse (hill climb on how long interactions last, 2026-12-25): training-only targets about staying together, for the head of
mousellm.lookahead. config['lookahead'] with kind 'engaged':
    horizons        frames ahead, e.g. [60, 150, 300]
    weight          as in mousellm.lookahead
    edges           per target (per horizon: still, share), the inner bin edges: [0.5] for still (no, yes)
    entropy         per target, the entropy (nats) of its bins in the training data
Targets at frame t, for a pair in an episode at t (else none), the same for both mice:
    still_h         the same episode is still going at t + h
    share_h         share of the frames t + 1 .. t + h with the Trunks < ON cm apart
An episode (the project's vfeval/episodes.py): it begins at the first frame with the Trunks < ON cm apart and ends at the last frame
< OFF cm before more than GAP frames at or beyond it. Computed once per unbroken stretch from the stored poses (exact, no input
noise). Valid if the stretch reaches t + h + GAP + 1, where the end of an episode is known, and frame t is marked usable for this mouse.
"""
import numpy as np

from mousellm.lookahead import INVALID, base

NAMES = ('still', 'share')
ON, OFF, GAP = 10., 15., 30


def target_names(horizons) -> list[str]:
    return [f'{n}_{h}' for h in horizons for n in NAMES]


def episode_ends(d: np.ndarray, stretch: np.ndarray) -> np.ndarray:
    """ d (T,) distance (nan: unusable), stretch (T,) non-decreasing number of the unbroken stretch -> (T,) the last frame of the
    episode each frame is in, -1 outside episodes. """
    T = len(d)
    idx = np.arange(T)
    near, hit = d < OFF, d < ON
    n = np.flatnonzero(near)
    end = np.full(T, -1, np.int64)
    if not len(n):
        return end
    # near frames linked over gaps of at most GAP frames, within a stretch, form groups; an episode is a group from its first hit on
    new = np.r_[True, (np.diff(n) > GAP + 1) | (np.diff(stretch[n]) != 0)]
    first, last = n[new], n[np.r_[np.flatnonzero(new)[1:] - 1, len(n) - 1]]
    nexthit = np.minimum.accumulate(np.where(hit, idx, T)[::-1])[::-1]
    a = nexthit[first]
    for i in np.flatnonzero(a <= last):
        end[a[i]:last[i] + 1] = last[i]
    return end


class Targets:
    """ Values and bins of one apf.dataset.Dataset of two mice. """

    def __init__(self, dataset, horizons, edges=None):
        pose = dataset.metadata['labels']['velocity']['velocity']                     # (mice, frames, features): x, y, ...
        assert pose.shape[0] == 2, 'defined for a pair'
        self.horizons, self.edges = [int(h) for h in horizons], edges
        self.T = T = pose.shape[1]
        d = np.empty(T)
        for a in range(0, T, 1 << 20):
            q = np.asarray(pose[:, a:a + (1 << 20), :2], np.float64)
            d[a:a + (1 << 20)] = np.linalg.norm(q[0] - q[1], axis=-1)
        brk = np.asarray(dataset.isstart).any(1).copy()
        if dataset.frame_videoidx is not None:
            brk[1:] |= np.diff(np.asarray(dataset.frame_videoidx).reshape(-1)) != 0
        bad = ~np.isfinite(d)
        brk |= bad | np.r_[False, bad[:-1]]
        stretch = np.cumsum(brk)
        self.use = np.ones((T, 2), bool) if dataset.useoutputmask is None else dataset.useoutputmask
        self.end = episode_ends(d, stretch)
        last = np.flatnonzero(np.r_[np.diff(stretch) != 0, True])
        self.stop = last[np.searchsorted(last, np.arange(T))]                          # last frame of each frame's stretch
        self.close = np.concatenate([[0], np.cumsum(d < ON)])

    def values(self, start: int, duration: int, agent: int) -> tuple[np.ndarray, np.ndarray]:
        """ -> values, valid: (duration, 2 * horizons) """
        t = np.arange(start, min(start + duration, self.T))
        out = np.full((duration, 2 * len(self.horizons)), np.nan)
        ok = np.zeros(out.shape, bool)
        end, stop, use = self.end[t], self.stop[t], np.asarray(self.use[start:start + len(t), agent], bool)
        for i, h in enumerate(self.horizons):
            v = (end >= 0) & use & (t + h + GAP + 1 <= stop)
            u = np.minimum(t + h, self.T - 1)
            out[:len(t), 2 * i] = end >= t + h
            out[:len(t), 2 * i + 1] = (self.close[u + 1] - self.close[t + 1]) / h
            ok[:len(t), 2 * i:2 * i + 2] = v[:, None]
        return out, ok

    def bins(self, start: int, duration: int, agent: int) -> np.ndarray:
        v, ok = self.values(start, duration, agent)
        out = np.full(v.shape, INVALID, np.int64)
        for j, e in enumerate(self.edges):
            out[ok[:, j], j] = np.searchsorted(e, v[ok[:, j], j], side='right')
        return out


def entropies(dataset, spec: dict, step: int = 30) -> tuple[list, list]:
    """ Per target: the entropy (nats) and the shares of its bins, over every step-th frame of all parts. """
    n = [np.zeros(len(e) + 1) for e in spec['edges']]
    for p in base(dataset):
        b = Targets(p, spec['horizons'], [np.asarray(e, float) for e in spec['edges']]).bins(0, p.isstart.shape[0], 0)[::step]
        for j in range(len(n)):
            n[j] += np.bincount(b[b[:, j] >= 0, j], minlength=len(n[j]))
    q = [k / k.sum() for k in n]
    return [float(-(k[k > 0] * np.log(k[k > 0])).sum()) for k in q], [k.round(4).tolist() for k in q]
