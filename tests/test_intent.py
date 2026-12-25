""" labmouse: the intention to stay or leave (mousellm/intent.py). """
import types

import testing_utils  # noqa: F401  (first: puts this checkout on sys.path)
import numpy as np
import torch

from mousellm import intent as I
from mousellm.lookahead import INVALID, Lookahead
from test_engaged import walk

H = I.HOLD


def pair(n, seed):
    """ Two mice whose distance is walk(); mouse 0 or 1 does the moving, changing every 200 frames. """
    d = walk(n, seed)
    who = np.random.default_rng(seed).integers(0, 2, n // 200 + 1).repeat(200)[:n]
    x = np.zeros((2, n, 4))
    x[1, 0, 0] = d[0]
    for t in range(1, n):
        x[:, t] = x[:, t - 1]
        x[who[t], t, 0] += (d[t] - d[t - 1]) * (1 if who[t] else -1)
    return x


def episodes(x, video=None):
    return I.Episodes(x, np.zeros((x.shape[1], 2), bool), np.zeros(x.shape[1], int) if video is None else video)


def test_who_leaves_and_when():
    x = np.zeros((2, 900, 2))
    x[1, :, 0] = 5
    x[0, 400:460, 0] = np.linspace(0, -60, 60)                    # mouse 0 walks off at frame 400
    x[0, 460:, 0] = -60
    E = episodes(x)
    d = np.linalg.norm(x[0] - x[1], axis=-1)
    e = np.flatnonzero(d < 15)[-1]
    assert (E.s, E.n, E.e, E.who) == (0, e + I.GAP, e, 0)
    c, y = E.window(0, 900, 0)
    z, w = E.window(0, 900, 1)
    draws = np.arange(0, e + I.GAP + 1, H)
    assert np.array_equal(np.flatnonzero(y != INVALID), draws) and np.array_equal(y[draws], (draws >= e - H).astype(int)) and not w[draws].any()
    assert not c[draws].any() and not c[e + I.GAP + 1:].any()
    f = np.setdiff1d(np.arange(1, e + I.GAP + 1), draws)
    assert np.array_equal(c[f, 1], (f // H * H >= e - H).astype(float)) and np.allclose(c[f, :2].sum(1), 1) and np.allclose(c[f, 2], (f % H) / H)
    assert (z[f, 0] == 1).all()                                   # the partner's leaving is not this mouse's intention


def test_the_head_never_sees_a_running_intention_and_windows_agree():
    n = 0
    for seed in range(12):
        E = episodes(pair(3000, seed))
        whole = [E.window(0, 3000, m) for m in (0, 1)]
        for m, (x, y) in enumerate(whole):
            assert not x[y != INVALID].any()
            for s in (100, 777, 2100):
                a, b = E.window(s, 256, m)
                assert np.array_equal(a, x[s:s + 256]) and np.array_equal(b, y[s:s + 256])
                u, v = E.window(s, 256, m, s + 90)
                assert not u[:91].any() and not u[v != INVALID].any()
                n += (v[:90] >= 0).sum()
            assert set(np.unique(x[:, :2])) == {0., 1.}
    assert n > 200


def test_no_input_depends_on_what_comes_later_than_it_may():
    """ Before frame t everything is fixed by the track up to t + HOLD + the time an end needs to be known. """
    some = 0
    for seed in range(12):
        x = pair(3000, seed)
        for t in (900, 1500, 2200):
            z = x.copy()
            k = t + H + I.GAP + I.AROUND + 1
            z[:, k:] += np.random.default_rng(seed).normal(size=(2, 1, 4)) * 30
            for m in (0, 1):
                a, b = episodes(x).window(0, t, m), episodes(z).window(0, t, m)
                assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
                some += a[0].any()
            z = x.copy()
            z[:, t:] += 50.                                         # unknown up to t: nothing of the future at all
            z[1, t:] += 40.
            assert np.array_equal(episodes(x).window(t - 256, 256, 0, t)[0], episodes(z).window(t - 256, 256, 0, t)[0])
    assert some > 20


def test_a_rollout_makes_the_inputs_of_training():
    """ Fed with the true answers, Online shows from a hand-off on what a training window shows that is unknown up to it. """
    drawn = 0
    for seed in range(12):
        x = pair(3000, seed)
        E = episodes(x)
        d = np.linalg.norm(x[0, :, :2] - x[1, :, :2], axis=-1)
        for c in (300, 1100, 1501):
            want = [E.window(0, 2600, m, c) for m in (0, 1)]
            o = I.Online([d[:c + 1]])
            for t in range(c + 1, 2600):
                was = bool(o.draw[0])
                leave = np.array([[w[1][t - 1] for w in want]])
                if was:
                    assert (leave >= 0).all()
                    drawn += 1
                got = o.step(d[t:t + 1], np.maximum(leave, 0))[0]
                assert np.allclose(got, [w[0][t] for w in want]), (seed, c, t)
    assert drawn > 100


def test_dataset_and_head():
    x = pair(2000, 4)
    p = dict(metadata={'labels': {'velocity': {'velocity': x}}}, frame_videoidx=np.zeros(2000, int), useoutputmask=np.ones((2000, 2), bool), isstart=np.zeros((2000, 2), bool))
    p['useoutputmask'][:, 1] = False

    class D(types.SimpleNamespace):
        d_input = 5

        def get_input_shapes(self):
            return {'pose': [0, 5]}, {'pose': (5,)}

        def __getitem__(self, i):
            return {'input': np.ones((256, 5), np.float32), 'metadata': {'start_frame': 100 * (i // 2), 'duration': 256, 'agent_id': i % 2}}
    v = I.IntentDataset(D(**p), train=False)
    assert all(np.array_equal(v[i]['input'], v[i]['input']) for i in range(10)) and v.d_input == 8 and v.input_idx['intent'] == [5, 8]
    t = I.IntentDataset(D(**p), train=True)
    torch.manual_seed(0)
    assert len({t[8]['input'].tobytes() for _ in range(20)}) > 3
    assert all((t[2 * i + 1]['lookahead'] == INVALID).all() for i in range(8)) and any((t[2 * i]['lookahead'] >= 0).any() for i in range(8))
    h = Lookahead({'kind': 'intent', 'horizons': [H], 'weight': .1, 'edges': [[.5]], 'entropy': [.5]}, 8, 'cpu', {'lr': 1e-2}, 10)
    assert h.names == ['leave'] and h.n_bins == [2]
    y = np.stack([v[i]['lookahead'] for i in range(8)])
    h.hidden = torch.randn(8, 256, 8, requires_grad=True)
    loss, _ = h.loss(torch.from_numpy(y))
    loss.backward()
    assert torch.isfinite(loss)
