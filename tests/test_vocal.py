"""Checks of apf/vocal.py: calls joined to dataset windows as an input group and as labels, the vocal loss and
head, and starting from a model trained without calls.

Run from the repository root with
    python -m pytest tests/test_vocal.py
or without pytest as
    python tests/test_vocal.py
No data, trained model or GPU is needed.
"""
import os
import tempfile
from collections import OrderedDict

import testing_utils  # puts this checkout first on sys.path; must precede the imports below

import numpy as np
import torch

from apf import vocal
from apf.models import TransformerModel

T, L = 400, 16


def make_arrays(seed=0):
    """Two sessions of 200 frames with a few calls: on, act (T, 3), span (T, 2), has (T,)."""
    rng = np.random.default_rng(seed)
    on = np.zeros((T, 3), np.uint8)
    act = np.zeros((T, 3), bool)
    span = np.zeros((T, 2), np.uint8)
    for start in sorted(rng.choice(np.arange(5, T - 12), 40, replace=False)):
        c, n = int(rng.integers(3)), int(rng.integers(1, 9))
        if act[start:start + n].any() or start // 200 != (start + n) // 200:
            continue
        on[start, c] = 1
        act[start:start + n, c] = True
        if c < 2:
            span[start, c] = n
    return on, act, span, np.ones(T, bool)


def write_sidecar(folder, stem='file'):
    on, act, span, has = make_arrays()
    vid = np.repeat([3, 7], 200)
    np.savez(os.path.join(folder, f'{stem}_usv.npz'), videoidx=vid, onset=on[:, :2], onset_un=on[:, 2],
             span=span, span_un=np.zeros(T, np.uint8), active=act[:, :2], active_un=act[:, 2], has_summary=has)
    with open(os.path.join(folder, f'{stem}_sessions.csv'), 'w') as f:
        f.write('videoidx,sex_0,sex_1\n3,male,female\n7,female,female\n')
    return on, act, span, vid


class FakeDataset:
    """What VocalDataset needs of an apf Dataset: items with metadata, frame_videoidx, input shapes."""
    d_input = 5

    def __init__(self, vid, flip=True):
        self.frame_videoidx = np.concatenate([vid, vid]) if flip else vid
        self.items = [(s, a) for s in (0, 100, 184, 200, 350, T + 20) for a in (0, 1)]

    def get_input_shapes(self):
        return OrderedDict(pose=[0, 5]), OrderedDict(pose=(5,))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        s, a = self.items[i]
        return {'input': np.zeros((L, 5), np.float32),
                'metadata': {'start_frame': s, 'duration': L, 'agent_id': a}}


def test_spec_defaults_and_checks():
    assert vocal.spec({}) is None and vocal.spec({'vocal': None}) is None
    v = vocal.spec({'vocal': {'sidecar_dir': 'x'}})
    assert v['inputs'] == ['onset', 'active'] and v['coding'] == 'onset+dur' and v['weight'] == 1.0
    assert [h[0] for h in vocal.head_layout(v)] == ['onset', 'dur'] and vocal.n_logits(v) == 7
    for bad in ({'inputs': ['nope']}, {'coding': 'x'}, {'aux': ['y']}, {'typo': 1}):
        try:
            vocal.spec({'vocal': {'sidecar_dir': 'x', **bad}})
            raise RuntimeError(f'{bad} accepted')
        except AssertionError:
            pass


def test_channels_use_only_the_past_and_the_present():
    on, act, _, _ = make_arrays()
    names = list(vocal.CHANNELS)
    full = vocal.channels(names, on, act, 0, 50, 150, 0, (1, 0))
    for cut in (60, 100, 149):
        on2, act2 = on.copy(), act.copy()
        on2[cut + 1:] = 0
        act2[cut + 1:] = 0
        part = vocal.channels(names, on2, act2, 0, 50, 150, 0, (1, 0))
        np.testing.assert_array_equal(full[:cut - 50 + 1], part[:cut - 50 + 1])
    assert not np.array_equal(full, vocal.channels(names, on * 0, act & False, 0, 50, 150, 0, (1, 0)))


def test_presence_channels_carry_no_caller():
    on, act, _, _ = make_arrays()
    a0 = vocal.channels(['onset', 'active', 'since', 'trace15'], on, act, 0, 0, 200, 0)
    a1 = vocal.channels(['onset', 'active', 'since', 'trace15'], on, act, 0, 0, 200, 1)
    np.testing.assert_array_equal(a0, a1)                       # the same for both mice
    np.testing.assert_array_equal(a0[:, 0], on[:200].any(1))    # every call, with or without an emitter
    own0 = vocal.channels(['own_onset', 'other_onset'], on, act, 0, 0, 200, 0)
    np.testing.assert_array_equal(own0[:, 0], on[:200, 0])
    np.testing.assert_array_equal(own0[:, 1], on[:200, 1] | on[:200, 2])


def test_history_stops_at_the_session_start():
    on, act, _, _ = make_arrays()
    with_past = vocal.channels(['since', 'trace60'], on, act, 0, 200, 232, 0)
    alone = vocal.channels(['since', 'trace60'], on[200:], act[200:], 0, 0, 32, 0)
    fresh = vocal.channels(['since', 'trace60'], on, act, 200, 200, 232, 0)
    np.testing.assert_allclose(fresh, alone)
    assert not np.allclose(with_past, fresh)


def test_labels_are_about_the_next_frame_and_masked_as_documented():
    on, act, span, has = make_arrays()
    v = vocal.spec({'vocal': {'sidecar_dir': 'x', 'aux': ['pair', 'soon15']}})
    y = vocal.labels(v, on, act, span, has, 200, 0, 200, 0)
    nxt = np.arange(1, 201)
    inside = nxt < 200
    np.testing.assert_array_equal(y['vocal_y_onset'][inside], on[nxt[inside], 0])
    np.testing.assert_array_equal(y['vocal_m_onset'], inside & (on[np.minimum(nxt, T - 1), 2] == 0))
    assert not y['vocal_m_onset'][-1]                            # the last frame's next frame is another session
    d = y['vocal_m_dur']
    np.testing.assert_array_equal(d, y['vocal_m_onset'] & (y['vocal_y_onset'] == 1))
    np.testing.assert_array_equal(y['vocal_y_dur'][d], vocal.duration_class(span[nxt[d], 0]))
    np.testing.assert_array_equal(y['vocal_y_pair'][inside], on[nxt[inside]].any(1))
    for t in np.flatnonzero(y['vocal_m_soon15'])[:50]:
        assert y['vocal_y_soon15'][t] == on[t + 1:t + 16, 0].any()
    assert list(vocal.duration_class([1, 2, 3, 4, 6, 7, 30])) == [0, 1, 2, 3, 3, 4, 4]


def test_state_coding_marks_onset_and_continuation():
    on, act, span, has = make_arrays()
    v = vocal.spec({'vocal': {'sidecar_dir': 'x', 'coding': 'state3'}})
    y = vocal.labels(v, on, act, span, has, 200, 0, 199, 1)
    nxt = np.arange(1, 200)
    expect = np.where(on[nxt, 1] > 0, 1, np.where(act[nxt, 1], 2, 0))
    np.testing.assert_array_equal(y['vocal_y_state'], expect)
    assert not y['vocal_m_state'][act[nxt, 2]].any()


def test_dataset_wrapper_joins_calls_and_maps_flipped_copies():
    with tempfile.TemporaryDirectory() as d:
        on, act, span, vid = write_sidecar(d)
        cfg = {'datadir': d, 'vocal': {'sidecar_dir': d, 'inputs': ['onset', 'active', 'sex_own', 'sex_partner']}}
        ds = vocal.wrap(FakeDataset(vid), ['file.npz'], cfg)
        assert ds.d_input == 9 and ds.get_input_shapes()[0]['vocal'] == [5, 9]
        assert ds.get_input_shapes()[1]['vocal'] == (4,) and len(ds) == 12
        item = ds[0]                                             # start 0, mouse 0, session 3 (male, female)
        assert item['input'].shape == (L, 9)
        np.testing.assert_array_equal(item['input'][:, 5], on[:L].any(1))
        np.testing.assert_array_equal(item['input'][:, 7:], np.tile([1, 0], (L, 1)))
        np.testing.assert_array_equal(ds[1]['input'][:, 7:], np.tile([0, 1], (L, 1)))
        np.testing.assert_array_equal(ds[4]['vocal_m_onset'][-1:], [False])      # window 184..199 ends its session
        flipped, original = ds[10], vocal.wrap(FakeDataset(vid), ['file.npz'], cfg).vparts[0].chunk(20, L, 0)
        np.testing.assert_array_equal(flipped['input'][:, 5:], original[0])
        assert vocal.wrap(FakeDataset(vid), ['file.npz'], {}).__class__ is FakeDataset


def test_shuffled_calls_keep_the_rate_and_move_the_moments():
    with tempfile.TemporaryDirectory() as d:
        on, act, span, vid = write_sidecar(d)
        for how in ('half', 'transplant'):
            cfg = {'datadir': d, 'vocal': {'sidecar_dir': d, 'shuffle': how}}
            p = vocal.wrap(FakeDataset(vid), ['file.npz'], cfg).vparts[0]
            assert not np.array_equal(p.on, on)
            if how == 'half':
                assert p.on[:200].sum() == on[:200].sum() and p.on[200:].sum() == on[200:].sum()
            else:
                np.testing.assert_array_equal(p.on[:200], on[200:])


def test_criterion_scores_only_the_masked_frames():
    v = vocal.spec({'vocal': {'sidecar_dir': 'x'}})
    B = 3
    logits = torch.zeros(B, L, vocal.n_logits(v))
    ex = {'vocal_y_onset': torch.zeros(B, L, dtype=torch.long), 'vocal_m_onset': torch.ones(B, L, dtype=torch.bool),
          'vocal_y_dur': torch.zeros(B, L, dtype=torch.long), 'vocal_m_dur': torch.zeros(B, L, dtype=torch.bool),
          'useoutputmask': torch.ones(B, L, dtype=torch.bool)}
    loss, parts = vocal.criterion(ex, logits, v)
    np.testing.assert_allclose(loss.item(), B * L * np.log(2), rtol=1e-6)        # per frame: log 2
    assert parts['dur'][1] == 0
    ex['vocal_m_dur'][0, 3] = True                                              # one onset: + log 5, per frame
    loss2, _ = vocal.criterion(ex, logits, v)
    np.testing.assert_allclose(loss2.item(), B * L * np.log(2) + np.log(5), rtol=1e-6)
    ex['vocal_m_onset'][:, :8] = False                                          # unscored frames change nothing
    logits2 = logits.clone()
    logits2[:, :8, :2] = torch.randn(B, 8, 2)
    a, _ = vocal.criterion(ex, logits, v)
    b, _ = vocal.criterion(ex, logits2, v)
    np.testing.assert_allclose(a.item(), b.item(), rtol=1e-6)
    ex['useoutputmask'][:] = False
    ex['useoutputmask'][0] = True
    c, parts = vocal.criterion(ex, logits, v)
    assert parts['onset'][1] == L - 8


def small_model(config, d_in=9, vocal_group=True):
    idx = OrderedDict(pose=[0, 5])
    szs = OrderedDict(pose=(5,))
    if vocal_group:
        idx['vocal'], szs['vocal'] = [5, d_in], (d_in - 5,)
    return TransformerModel(d_in if vocal_group else 5, 2, d_model=16, nhead=2, d_hid=16, nlayers=1, dropout=0.,
                            input_idx=idx, input_szs=szs, embedding_types={}, embedding_params={},
                            d_output_discrete=1, nbins=4, config=config)


def test_model_has_a_vocal_head_and_starts_blind_to_calls():
    cfg = {'vocal': {'sidecar_dir': 'x', 'inputs': ['onset', 'active', 'since', 'trace15']}}
    m = small_model(cfg).eval()
    x = torch.randn(2, L, 9)
    out = m(x)
    assert out['vocal'].shape == (2, L, 7) and out['discrete'].shape == (2, L, 1, 4)
    x2 = x.clone()
    x2[..., 5:] = torch.randn(2, L, 4)
    np.testing.assert_allclose(m(x2)['continuous'].detach(), out['continuous'].detach(), atol=1e-6)
    plain = small_model(None, vocal_group=False)
    assert not hasattr(plain, 'vocal_head') and 'vocal' not in plain(torch.randn(2, L, 5))


def test_future_calls_do_not_change_earlier_outputs():
    cfg = {'vocal': {'sidecar_dir': 'x', 'zero_init': False}}
    m = small_model(cfg, d_in=7).eval()
    mask = torch.nn.Transformer.generate_square_subsequent_mask(L)
    x = torch.randn(1, L, 7)
    x2 = x.clone()
    x2[:, 10:, 5:] += 1.
    a, b = m(x, mask=mask, is_causal=True), m(x2, mask=mask, is_causal=True)
    np.testing.assert_allclose(a['vocal'][:, :10].detach(), b['vocal'][:, :10].detach(), atol=1e-5)
    assert not np.allclose(a['vocal'][:, 10:].detach(), b['vocal'][:, 10:].detach(), atol=1e-5)


def test_weights_of_a_model_without_calls_load_and_predict_the_same():
    plain = small_model(None, vocal_group=False).eval()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'plain.pth')
        torch.save({'model': plain.state_dict()}, path)
        m = small_model({'vocal': {'sidecar_dir': 'x'}}, d_in=7).eval()
        vocal.load_weights(m, path, 'cpu')
        x = torch.randn(2, L, 7)
        np.testing.assert_allclose(m(x)['continuous'].detach(), plain(x[..., :5])['continuous'].detach(), atol=1e-6)
        other = small_model({'vocal': {'sidecar_dir': 'x'}}, d_in=7)
        torch.save({'model': {**plain.state_dict(), 'extra.weight': torch.zeros(1)}}, path)
        try:
            vocal.load_weights(other, path, 'cpu')
            raise RuntimeError('a checkpoint with unknown tensors was accepted')
        except AssertionError:
            pass


def test_sampling_follows_the_logits():
    v = vocal.spec({'vocal': {'sidecar_dir': 'x'}})
    rng = np.random.default_rng(0)
    z = np.zeros(7)
    z[:2] = [10., -10.]
    assert vocal.sample(z, v, rng) == (False, 0)
    z[:2] = [-10., 10.]
    z[2:] = [-10, -10, 10, -10, -10]
    assert vocal.sample(z, v, rng) == (True, 3)
    z[2:] = [-10, -10, -10, 10, -10]
    assert all(4 <= vocal.sample(z, v, rng)[1] <= 6 for _ in range(20))
    v3 = vocal.spec({'vocal': {'sidecar_dir': 'x', 'coding': 'state3'}})
    assert vocal.sample(np.array([-10., -10., 10.]), v3, rng) == (False, 2)


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(f'{name}: ok')
