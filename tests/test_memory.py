""" labmouse: the input group 'memory' (mousellm/memory.py). """
import types

import testing_utils  # noqa: F401  (first: puts this checkout on sys.path)
import numpy as np
import pytest

from mousellm import memory as M
from mousellm.engaged import GAP, OFF, ON
from test_engaged import part, walk


def by_hand(d):
    """ Frame by frame, one stretch. """
    tog, since, away, out = 0, np.inf, 0, []
    for t, x in enumerate(d):
        away = 0 if x < OFF else away + 1
        on = (tog > 0 and away <= GAP) or x < ON
        tog, since = (tog + 1, 0) if on else (0, since + 1)
        out.append([M.scale(tog), M.scale(since)] + [(d[max(0, t + 1 - w * 30):t + 1] < ON).mean() for w in M.WINDOWS])
    return np.array(out)


@pytest.mark.parametrize('seed', range(6))
def test_channels_are_the_frame_by_frame_rule_in_every_stretch(seed):
    a, b = walk(2500, seed), walk(900, 50 + seed)
    got = M.channels(np.r_[a, b], np.r_[np.zeros(2500, int), np.ones(900, int)])
    assert np.allclose(got, np.r_[by_hand(a), by_hand(b)], atol=1e-6) and got.min() >= 0 and got.max() <= 1
    assert got[:, 0].std() > .05 and got[:, 1].std() > .02


def test_no_frame_sees_the_future():
    d = walk(1500, 9)
    e = d.copy()
    e[1000:] = 3.
    st = np.zeros(1500, int)
    assert np.array_equal(M.channels(d, st)[:1000], M.channels(e, st)[:1000]) and not np.array_equal(M.channels(d, st), M.channels(e, st))


def test_online_continues_the_recorded_history():
    d = [walk(3000, s) for s in range(8)]
    cut = [1, 40, 300, 900, 1700, 1900, 2300, 2700]
    o = M.Online([x[:c] for x, c in zip(d, cut)])
    want = [M.channels(x, np.zeros(3000, int)) for x in d]
    for j in range(300):
        got = o.step(np.array([x[c + j] for x, c in zip(d, cut)]))
        assert np.allclose(got, [w[c + j] for w, c in zip(want, cut)], atol=1e-6)


def test_the_dataset_appends_them_and_breaks_at_unusable_frames():
    d = walk(600, 2)
    d[250] = np.nan
    p = part(d)

    class D(types.SimpleNamespace):
        d_input = 5

        def get_input_shapes(self):
            return {'pose': [0, 5]}, {'pose': (5,)}

        def __getitem__(self, i):
            return {'input': np.ones((100, 5), np.float32), 'metadata': {'start_frame': 100 * i, 'duration': 100, 'agent_id': 1}}
    w = M.MemoryDataset(D(**p.__dict__))
    x = w[3]['input']
    assert x.shape == (100, 9) and w.d_input == 9 and w.input_idx['memory'] == [5, 9] and w.get_input_shapes()[1]['memory'] == (4,)
    assert np.allclose(x[:, 5:], by_hand(d[251:])[49:149], atol=1e-6) and np.isfinite(w.memory[0]).all()
    assert M.wrap(p, {}) is p
