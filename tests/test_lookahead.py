""" labmouse: the training-only look-ahead targets (mousellm/lookahead.py). """
import types

import testing_utils  # noqa: F401  (first: puts this checkout on sys.path)
import numpy as np
import torch

from mousellm.lookahead import INVALID, Lookahead, LookaheadDataset, Targets, target_names


def poses(n=80, seed=0):
    """ Two mice moving at random; x, y, heading, one more feature. """
    r = np.random.default_rng(seed)
    return np.concatenate([np.cumsum(r.normal(size=(2, n, 2)), 1), np.cumsum(r.normal(size=(2, n, 1)), 1), r.normal(size=(2, n, 1))], -1)


def part(pose, **kw):
    n = pose.shape[1]
    d = dict(metadata={'labels': {'velocity': {'velocity': pose}}}, frame_videoidx=np.zeros(n, int),
             useoutputmask=np.ones((n, 2), bool), isstart=np.zeros((n, 2), bool))
    return types.SimpleNamespace(**{**d, **kw})


def test_values_match_the_definition_past_the_window():
    p = poses()
    v, ok = Targets(part(p), [5, 15]).values(20, 40, 1)
    for t in (0, 13, 39):
        for i, h in enumerate((5, 15)):
            a, b, o = p[1, 20 + t], p[1, 20 + t + h], p[0, 20 + t + h]
            z = (b[0] - a[0] + 1j * (b[1] - a[1])) * np.exp(-1j * (a[2] + np.pi / 2))
            assert np.allclose(v[t, 4 * i:4 * i + 4], [z.real, z.imag, np.angle(np.exp(1j * (b[2] - a[2]))), np.hypot(*(b[:2] - o[:2]))])
    assert ok.all()                                     # t + h reaches frame 74, past the window's end at 60


def test_invalid_frames():
    n, p = 80, poses()
    use, isstart, video = np.ones((n, 2), bool), np.zeros((n, 2), bool), np.zeros(n, int)
    use[10, 0] = False                                  # the partner's frame 10
    use[20, 1] = False                                  # the mouse's own frame 20
    isstart[40, 0] = True                               # a break in the partner's track
    video[60:] = 1
    ok = Targets(part(p, useoutputmask=use, isstart=isstart, frame_videoidx=video), [5]).values(0, n, 1)[1]
    assert (ok == ok[:, :1]).all()
    bad = {5, 15, 20, *range(35, 40), *range(55, 60), *range(75, 80)}
    assert set(np.nonzero(~ok[:, 0])[0]) == bad


class Parts:
    """ Two datasets as one, like apf.dataset.ShardedDataset. """

    def __init__(self):
        self.parts = [Chunks(poses(seed=1)), Chunks(poses(seed=2))]
        self.offsets = np.array([0, 4, 8])

    def __len__(self):
        return 8

    def __getitem__(self, i):
        return self.parts[i // 4][i % 4]


class Chunks:
    def __init__(self, pose):
        self.__dict__.update(part(pose).__dict__)

    def __getitem__(self, i):
        return {'input': np.zeros((16, 3), np.float32), 'metadata': {'start_frame': 16 * i, 'duration': 16, 'agent_id': i % 2}}


def test_dataset_takes_the_targets_of_the_right_part():
    edges = [[-1., 0., 1.]] * 4
    d = Parts()
    w = LookaheadDataset(d, {'horizons': [5], 'edges': edges})
    for i in range(8):
        got = w[i]['lookahead']
        assert np.array_equal(got, Targets(d.parts[i // 4], [5], edges).bins(16 * (i % 4), 16, i % 2)) and got.shape == (16, 4)
    assert not np.array_equal(w[0]['lookahead'], w[4]['lookahead'])
    assert len(w) == 8 and w.offsets is d.offsets


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.d_model, self.body, self.decoder = 8, torch.nn.Linear(3, 8), torch.nn.Linear(8, 2)

    def forward(self, x):
        return self.decoder(torch.tanh(self.body(x)))


def test_head_reaches_the_model_and_leaves_its_state_alone(tmp_path):
    torch.manual_seed(0)
    net, spec = Net(), {'horizons': [5], 'weight': .1, 'edges': [[0.], [-1., 1.], [0.], [0., 1., 2.]], 'entropy': [0] * 4}
    keys, before = list(net.state_dict()), torch.random.get_rng_state()
    a = Lookahead(spec, 8, 'cpu', {'lr': 1e-2}, 100)
    assert torch.equal(before, torch.random.get_rng_state())                 # the model's random numbers are not touched
    x = torch.randn(4, 16, 3)
    out = a.forward(net, lambda: net(x))
    assert torch.equal(out, net(x)) and list(net.state_dict()) == keys and not net.decoder._forward_pre_hooks
    bins = torch.stack([torch.randint(0, n, (4, 16)) for n in a.n_bins], -1)
    bins[0, :, 1] = INVALID
    bins[:, :, 2] = INVALID
    h = torch.tanh(net.body(x))
    want = []
    for j in (0, 1, 3):
        lg = a.head(h)[..., j * a.k:j * a.k + a.n_bins[j]]
        ok = bins[..., j] >= 0
        want.append(torch.nn.functional.cross_entropy(lg[ok], bins[..., j][ok]))
    loss, each = a.loss(bins)
    assert torch.allclose(loss, torch.stack(want).mean()) and torch.isnan(each[2]) and torch.allclose(each[[0, 1, 3]], torch.stack(want))
    loss.backward()
    assert net.body.weight.grad.abs().sum() > 0 and net.decoder.weight.grad is None and torch.isfinite(a.head.weight.grad).all()
    w = a.head.weight.clone()
    a.step(False, 1.)
    assert torch.equal(w, a.head.weight)
    a.forward(net, lambda: net(x))
    a.loss(bins)[0].backward()
    a.step(True, 1.)
    assert not torch.equal(w, a.head.weight)
    f = str(tmp_path / 'm_epoch1.pth')
    a.save(f)
    b = Lookahead(spec, 8, 'cpu', {'lr': 1e-2}, 100, seed=1)
    b.load(f)
    assert torch.equal(a.head.weight, b.head.weight) and b.scheduler.last_epoch == 2 and target_names([5])[3] == 'partner_5'
