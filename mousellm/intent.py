""" labmouse (hill climb on how long interactions last, 2026-12-25): an intention to stay or to leave, as an input and as something the model predicts.

While a pair is together (mousellm/memory.py: from the first frame with the Trunks < ON cm until more than GAP frames at >= OFF cm) each mouse has an intention, drawn when
they come together and again every HOLD frames, and kept in between. Leave: this mouse ends the time together within HOLD frames of the draw, i.e. the last frame < OFF cm comes by
then and this mouse makes the larger movement away in the 1 s around it. Stay: everything else, also when the partner leaves.

config['intent'] true, with config['lookahead'] of kind 'intent' (the head that predicts it; mousellm.lookahead):
- input group 'intent' (CHANNELS): stay, leave, frames since the draw / HOLD. All zero when apart, in the frame of the draw, and where the intention is unknown. The embedding's weights
  start at zero (apf.models). Joined when a window is loaded; the cached datasets are not changed.
- target 'leave' (0 stay, 1 leave) for the head, only at frames whose own inputs hold no running intention: the frames of a draw and unknown stretches.
- In half of the training windows the intention is unknown up to a random frame, and drawn there if the pair is together: what a rollout looks like, whose real history carries none.
In a rollout (Online) the head's prediction in the frame of a draw is sampled, and kept.
"""
import numpy as np
import torch

from mousellm.engaged import GAP, OFF, ON
from mousellm.lookahead import INVALID
from mousellm import memory

HOLD = 150
CHANNELS = ('stay', 'leave', 'age')
N = len(CHANNELS)
AROUND = 15                                                     # who leaves: movement from AROUND frames before to AROUND after the last frame together


class Episodes:
    """ The times together of one apf.dataset.Dataset of two mice, and who ended them. """

    def __init__(self, xy, isstart, videoidx):
        """ xy (2, T, 2 or more: x, y, ...) """
        d, st = memory.distance(xy, isstart, videoidx)
        tog = memory.counts(d, st)[0]
        self.T = T = len(d)
        self.s = np.flatnonzero(tog == 1)                                                    # first frame
        self.n = np.flatnonzero((tog > 0) & np.r_[tog[1:] <= 1, True])                       # last frame of the time together as known at the time
        assert len(self.s) == len(self.n) and (self.n >= self.s).all()
        last = np.flatnonzero(np.r_[np.diff(st) != 0, True])
        cut = np.isin(self.n, last)                                                          # the recording stops first: the end is not known
        near = np.maximum.accumulate(np.where(d < OFF, np.arange(T), -1))
        self.e = near[self.n] if len(self.n) else self.n                                     # last frame < OFF
        self.who = np.full(len(self.s), -1)
        for i in np.flatnonzero(~cut):
            a, b = max(self.e[i] - AROUND, self.s[i]), min(self.e[i] + AROUND, T - 1)
            p, q = np.asarray(xy[:, a, :2], float), np.asarray(xy[:, b, :2], float)
            u = p[1] - p[0]
            u = u / max(np.linalg.norm(u), 1e-9)
            self.who[i] = 0 if -(q[0] - p[0]) @ u >= (q[1] - p[1]) @ u else 1

    def leaves(self, i: int, t, mouse: int):
        """ In episode i: does mouse leave within HOLD frames of frame(s) t? 0, 1, or INVALID where the recording stops too early. """
        t = np.asarray(t)
        if self.who[i] < 0:
            return np.where(self.e[i] >= t + HOLD, 0, INVALID)
        return ((self.e[i] <= t + HOLD) & (self.who[i] == mouse)).astype(int)

    def window(self, start: int, duration: int, mouse: int, known_from: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """ (channels (duration, N), target (duration,)) of frames start.. for one mouse; before frame known_from (absolute) the intention is unknown. """
        x, y = np.zeros((duration, N), np.float32), np.full(duration, INVALID, np.int64)
        stop = min(start + duration, self.T)
        for i in range(np.searchsorted(self.n, start), np.searchsorted(self.s, stop)):
            s, n = int(self.s[i]), int(self.n[i])
            f = np.arange(max(s, start), min(n + 1, stop, known_from))
            if len(f):
                y[f - start] = self.leaves(i, f, mouse)
            a = max(s, known_from)
            for t in range(a + max(0, (start - a) // HOLD) * HOLD, min(n + 1, stop), HOLD):
                v = int(self.leaves(i, t, mouse))
                if v == INVALID:
                    continue
                if t >= start:
                    y[t - start] = v
                f = np.arange(max(t + 1, start), min(t + HOLD, n + 1, stop))
                x[f - start, v] = 1
                x[f - start, 2] = (f - t) / HOLD
        return x, y


class IntentDataset(torch.utils.data.Dataset):
    """ An apf.dataset.Dataset or ShardedDataset with the input group 'intent' appended to every item's 'input', and 'lookahead' (frames, 1), the head's target.
    train: the random unknown stretches are drawn anew every time (torch's generator, seeded per worker); else they are fixed per window. """

    def __init__(self, dataset, train: bool):
        self.dataset, self.train = dataset, train
        parts = dataset.parts if hasattr(dataset, 'parts') else [dataset]
        self.episodes = [Episodes(p.metadata['labels']['velocity']['velocity'], p.isstart, p.frame_videoidx) for p in parts]
        idx, szs = dataset.get_input_shapes()
        self.input_idx, self.input_szs = type(idx)(idx), type(szs)(szs)
        self.d_input = dataset.d_input + N
        self.input_idx['intent'], self.input_szs['intent'] = [dataset.d_input, self.d_input], (N,)

    def get_input_shapes(self):
        return self.input_idx, self.input_szs

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        k = int(np.searchsorted(self.dataset.offsets, idx, side='right') - 1) if hasattr(self.dataset, 'parts') else 0
        m, n = item['metadata'], len(item['input'])
        s, a = int(m['start_frame']), int(m['agent_id'])
        u = torch.rand(2).numpy() if self.train else np.random.default_rng([s, a]).random(2)
        x, y = self.episodes[k].window(s, n, a, s + int(u[1] * n) if u[0] < .5 else 0)
        use = self.dataset.parts[k].useoutputmask if hasattr(self.dataset, 'parts') else self.dataset.useoutputmask
        if use is not None:
            y[~np.asarray(use[s:s + n, a], bool)] = INVALID
        item['input'] = np.concatenate([np.asarray(item['input'], np.float32), x], -1)
        item['lookahead'] = y[:, None]
        return item

    def chunk_counts_by_start_offset(self):
        from apf.training import chunk_counts_by_start_offset
        return chunk_counts_by_start_offset(self.dataset)

    def __getattr__(self, name):
        if name in ('dataset', 'episodes') or name.startswith('__'):
            raise AttributeError(name)
        return getattr(self.dataset, name)


class Online:
    """ The intentions of n pairs in a rollout, from the last real frame on: drawn there if the pair is together. """

    def __init__(self, history: list):
        """ history: per pair the distances of its unbroken stretch up to the last real frame. """
        self.state = memory.Online(history)
        self.draw = self.state.tog > 0                          # this frame is a frame of a draw
        self.age = np.zeros(len(history), int)
        self.value = np.zeros((len(history), 2), int)

    def step(self, d, leave) -> np.ndarray:
        """ d (n,) the new frame's distances; leave (n, 2) 0 / 1, what each mouse draws if the frame before was one of a draw -> (n, 2, N) the new frame's inputs """
        self.value = np.where(self.draw[:, None], leave, self.value)
        self.state.step(d)
        tog = self.state.tog
        self.age = np.where(self.draw, 1, self.age + 1)
        self.draw = (tog == 1) | ((tog > 1) & (self.age >= HOLD))
        show = (tog > 0) & ~self.draw
        out = np.zeros((len(tog), 2, N), np.float32)
        out[..., 0], out[..., 1] = show[:, None] & (self.value == 0), show[:, None] & (self.value == 1)
        out[..., 2] = np.where(show, self.age / HOLD, 0)[:, None]
        return out


def share(dataset, step: int = 1) -> tuple[float, int]:
    """ The share of leaving at the draws of a dataset with known intentions from the start: (share, draws). """
    y = []
    for ep in dataset.episodes:
        for i in range(len(ep.s)):
            t = np.arange(ep.s[i], ep.n[i] + 1, HOLD)
            y += [ep.leaves(i, t, m) for m in (0, 1)]
    y = np.concatenate(y)
    y = y[y >= 0]
    return float(y.mean()), len(y)
