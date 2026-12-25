""" labmouse: the training-only targets about staying together (mousellm/engaged.py). """
import types

import testing_utils  # noqa: F401  (first: puts this checkout on sys.path)
import numpy as np
import torch

from mousellm import engaged as G
from mousellm.lookahead import INVALID, Lookahead, LookaheadDataset


def reference(d):
    """ In an episode per frame of one stretch, frame by frame as the project's vfeval.episodes.together. """
    state, away, S = False, 0, np.zeros(len(d), bool)
    for t, x in enumerate(d):
        away = 0 if x < G.OFF else away + 1
        state = (state and away <= G.GAP) or x < G.ON
        S[t] = state
    keep = False
    for t in range(len(d) - 1, -1, -1):
        keep = S[t] and (d[t] < G.OFF or keep)
        S[t] = keep
    return S


def walk(n, seed):
    r = np.random.default_rng(seed)
    x = np.zeros(n)
    x[0] = 12
    for t in range(1, n):
        x[t] = abs(x[t - 1] + .06 * (12 - x[t - 1]) + r.normal() * 1.6)
    return x


def part(d, **kw):
    n = len(d)
    pose = np.zeros((2, n, 4))
    pose[1, :, 0] = d
    k = dict(metadata={'labels': {'velocity': {'velocity': pose}}}, frame_videoidx=np.zeros(n, int),
             useoutputmask=np.ones((n, 2), bool), isstart=np.zeros((n, 2), bool))
    return types.SimpleNamespace(**{**k, **kw})


def test_episodes_match_the_frame_by_frame_rule():
    some = 0
    for s in range(20):
        d = np.concatenate([walk(700, s), walk(500, 100 + s)])
        st = np.r_[np.zeros(700, int), np.ones(500, int)]
        got = G.episode_ends(d, st) >= 0
        want = np.concatenate([reference(d[:700]), reference(d[700:])])
        assert np.array_equal(got, want)
        some += (np.diff(want.astype(int)) != 0).sum()
    assert some > 40


def test_values_by_hand_and_valid_frames():
    d = walk(1500, 3)
    use = np.ones((1500, 2), bool)
    use[200, 1] = False
    vid = np.r_[np.zeros(1000, int), np.ones(500, int)]
    T = G.Targets(part(d, useoutputmask=use, frame_videoidx=vid), [60, 150])
    v, ok = T.values(0, 1500, 1)
    S = np.concatenate([reference(d[:1000]), reference(d[1000:])])
    assert not ok[200].any() and T.values(0, 1500, 0)[1][200].any() == S[200]
    n = 0
    for t in range(1500):
        lim = 1000 if t < 1000 else 1500
        for i, h in enumerate((60, 150)):
            valid = S[t] and use[t, 1] and t + h + G.GAP + 1 < lim
            assert ok[t, 2 * i] == ok[t, 2 * i + 1] == valid
            if valid:
                assert v[t, 2 * i] == S[t:t + h + 1].all() and np.isclose(v[t, 2 * i + 1], (d[t + 1:t + h + 1] < G.ON).mean())
                n += 1
    assert n > 300


def test_an_unusable_pose_breaks_the_stretch():
    d = np.full(400, 5.)
    d[200] = np.nan
    v, ok = G.Targets(part(d), [60]).values(0, 400, 0)
    assert ok[:109, 0].all() and not ok[109:201].any() and ok[201:400 - 91, 0].all() and not ok[400 - 91:].any()
    assert (v[ok[:, 0], 0] == 1).all()


def test_the_dataset_and_the_head_take_them():
    d = part(walk(600, 1))
    spec = {'kind': 'engaged', 'horizons': [60, 150], 'weight': .1, 'edges': [[.5], [.05, .35, .65, .95]] * 2, 'entropy': [0] * 4}

    class D(types.SimpleNamespace):
        def __getitem__(self, i):
            return {'metadata': {'start_frame': 100 * i, 'duration': 100, 'agent_id': 0}}
    b = LookaheadDataset(D(**d.__dict__), spec)[1]['lookahead']
    assert b.shape == (100, 4) and set(np.unique(b[:, 0])) <= {INVALID, 0, 1} and b[:, 1].max() <= 4
    h = Lookahead(spec, 8, 'cpu', {'lr': 1e-2}, 10)
    assert h.names == ['still_60', 'share_60', 'still_150', 'share_150'] and h.n_bins == [2, 5, 2, 5]
    h.hidden = torch.randn(1, 100, 8, requires_grad=True)
    loss, each = h.loss(torch.from_numpy(b)[None])
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(each).all()
