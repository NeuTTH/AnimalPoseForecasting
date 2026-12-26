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


def make_codes(on, act, K=3, seed=1):
    """A content code per call (1..K, every fifth call without one): c (T, 3) at the onsets, p (T,) in progress."""
    rng = np.random.default_rng(seed)
    c = np.zeros((T, 3), np.uint16)
    p = np.zeros(T, np.uint16)
    n = 0
    for f in range(T):
        for col in range(3):
            if on[f, col]:
                n += 1
                c[f, col] = 0 if n % 5 == 0 else rng.integers(1, K + 1)
                e = f
                while e < T and act[e, col] and (e == f or not on[e, col]):
                    e += 1
                p[f:e] = c[f, col]
    return c, p


def write_sidecar(folder, stem='file'):
    on, act, span, has = make_arrays()
    vid = np.repeat([3, 7], 200)
    c_type, p_type = make_codes(on, act)
    np.savez(os.path.join(folder, f'{stem}_usv.npz'), videoidx=vid, onset=on[:, :2], onset_un=on[:, 2],
             span=span, span_un=np.zeros(T, np.uint8), active=act[:, :2], active_un=act[:, 2], has_summary=has,
             c_type=c_type, p_type=p_type)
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


class TinyDataset(torch.utils.data.Dataset):
    """A stand-in for apf.dataset.Dataset with what train() and VocalDataset read: tiled chunks of random pose
    inputs and labels over two tracked stretches per mouse, on the two sessions of write_sidecar."""
    d_input, d_output_discrete, d_output_continuous, discretize_nbins = 5, 1, 2, 4

    def __init__(self, vid, seed=0):
        from apf.dataset import Session, compute_chunk_indices
        self.frame_videoidx = vid
        self.context_length = L
        self.useoutputmask = None
        self.sessions = [Session(start_frame=s, duration=180, agent_id=a) for s in (5, 205) for a in (0, 1)]
        self._tile = lambda off: compute_chunk_indices(self.sessions, L, start_offset=off, useoutputmask=None)
        self.chunk_indices = self._tile(0)
        self.rng = np.random.default_rng(seed)

    def get_input_shapes(self):
        return OrderedDict(pose=[0, 5]), OrderedDict(pose=(5,))

    def recompute_chunk_indices(self, start_offset=None):
        self.chunk_indices = self._tile(self.rng.integers(L) if start_offset is None else start_offset)

    def __len__(self):
        return len(self.chunk_indices)

    def __getitem__(self, i):
        s, a = self.chunk_indices[i]
        onehot = np.eye(4, dtype=np.float32)[self.rng.integers(4, size=L)]
        return {'input': self.rng.normal(size=(L, 5)).astype(np.float32),
                'labels': self.rng.normal(size=(L, 2)).astype(np.float32), 'labels_discrete': onehot,
                'useoutputmask': np.ones(L, bool),
                'metadata': {'start_frame': int(s), 'duration': L, 'agent_id': int(a)}}


def test_training_loop_adds_logs_and_validates_the_vocal_loss():
    import json
    from apf.training import chunk_counts_by_start_offset, train
    with tempfile.TemporaryDirectory() as d:
        on, act, span, vid = write_sidecar(d)
        cfg = {'datadir': d, 'vocal': {'sidecar_dir': d, 'inputs': ['onset', 'active', 'since'], 'aux': ['pair']}}
        tr = vocal.wrap(TinyDataset(vid), ['file.npz'], cfg)
        va = vocal.wrap(TinyDataset(vid, seed=1), ['file.npz'], cfg)
        np.testing.assert_array_equal(chunk_counts_by_start_offset(tr), chunk_counts_by_start_offset(tr.base))
        idx, szs = tr.get_input_shapes()
        torch.manual_seed(0)
        model = TransformerModel(tr.d_input, 2, d_model=16, nhead=2, d_hid=16, nlayers=1, dropout=0., input_idx=idx,
                                 input_szs=szs, embedding_types={}, embedding_params={}, d_output_discrete=1,
                                 nbins=4, config=cfg)
        loader = lambda ds, sh: torch.utils.data.DataLoader(ds, batch_size=8, shuffle=sh)     # noqa: E731
        metrics = os.path.join(d, 'metrics.jsonl')
        head0 = model.vocal_head.weight.detach().clone()
        emb0 = model.encoder.encoder_dict['vocal'].weight.detach().clone()
        _, _, loss = train(train_dataloader=loader(tr, True), val_dataloader=loader(va, False), model=model,
                           num_train_epochs=3, optimizer_args={'lr': 1e-2}, max_grad_norm=1.0, metrics_file=metrics,
                           savefilestr=os.path.join(d, 'm'), save_epoch=3)
        rows = [json.loads(x) for x in open(metrics)]
        assert len(rows) == 3 and all(np.isfinite(r['train_loss_vocal']) and np.isfinite(r['val_loss_vocal']) for r in rows)
        assert rows[-1]['train_loss_vocal'] < rows[0]['train_loss_vocal']           # the head learns the call rate
        for r in rows:                                                              # the total holds the vocal part
            pose = (1 - 1 / 3) * r['val_loss_continuous'] + (1 / 3) * r['val_loss_discrete']
            np.testing.assert_allclose(r['val_loss'], pose + r['val_loss_vocal'], rtol=1e-4)
        assert not torch.equal(model.vocal_head.weight, head0)
        assert not torch.equal(model.encoder.encoder_dict['vocal'].weight, emb0)   # the zero-started input learns
        assert os.path.exists(os.path.join(d, 'm_epoch3.pth')) and 'val_vocal' in loss


def test_wrapped_shards_count_every_part_and_read_each_parts_calls():
    from apf.dataset import ShardedDataset
    from apf.training import chunk_counts_by_start_offset
    with tempfile.TemporaryDirectory() as d:
        on, act, span, vid = write_sidecar(d, 'a')
        write_sidecar(d, 'b')
        z = dict(np.load(os.path.join(d, 'b_usv.npz')))
        z['onset'] = z['onset'] * 0                                  # the second file has no assigned calls
        np.savez(os.path.join(d, 'b_usv.npz'), **z)
        sh = ShardedDataset([TinyDataset(vid), TinyDataset(vid, seed=1)])
        ds = vocal.wrap(sh, ['a.npz', 'b.npz'], {'datadir': d, 'vocal': {'sidecar_dir': d}})
        one = chunk_counts_by_start_offset(TinyDataset(vid))
        np.testing.assert_array_equal(chunk_counts_by_start_offset(ds), 2 * one)
        n = len(sh.parts[0])
        assert len(ds) == 2 * n
        assert sum(int(ds[i]['vocal_y_onset'].sum()) for i in range(n)) > 0
        assert sum(int(ds[i]['vocal_y_onset'].sum()) for i in range(n, 2 * n)) == 0


def test_content_spec_layout_and_channel_count():
    v = vocal.spec({'vocal': {'sidecar_dir': 'x', 'coding': 'state3', 'inputs': ['onset', 'active', 'heard:type:3'],
                              'content': [{'code': 'type', 'classes': 3}, {'code': 'squeak', 'classes': 2, 'weight': 1}]}})
    assert vocal.head_layout(v) == [('state', 0, 3), ('c:type', 3, 3), ('c:squeak', 6, 2)] and vocal.n_logits(v) == 8
    assert vocal.n_channels(v) == 5 and v['content'][0]['weight'] == 0.2 and v['content'][1]['weight'] == 1.0
    for bad in ({'content': [{'code': 'type'}]}, {'content': [{'code': 'type', 'classes': 3}], 'coding': None},
                {'inputs': ['heard:type']}):
        try:
            vocal.spec({'vocal': {'sidecar_dir': 'x', **bad}})
            raise RuntimeError(f'{bad} accepted')
        except AssertionError:
            pass


def test_content_labels_are_scored_only_where_the_mouse_starts_a_call_with_a_code():
    on, act, span, has = make_arrays()
    c, p = make_codes(on, act)
    v = vocal.spec({'vocal': {'sidecar_dir': 'x', 'coding': 'state3', 'content': [{'code': 'type', 'classes': 3}]}})
    y = vocal.labels(v, on, act, span, has, 200, 0, 199, 0, {'type': c})
    nxt = np.arange(1, 200)
    expect = (on[nxt, 0] > 0) & (c[nxt, 0] > 0) & (on[nxt, 2] == 0)
    np.testing.assert_array_equal(y['vocal_m_c:type'], expect)
    np.testing.assert_array_equal(y['vocal_y_c:type'][expect], c[nxt, 0][expect] - 1)
    assert expect.sum() > 0 and ((on[nxt, 0] > 0) & (c[nxt, 0] == 0)).sum() > 0     # some calls have no code


def test_heard_type_is_the_code_of_the_call_in_progress_and_causal():
    on, act, _, _ = make_arrays()
    c, p = make_codes(on, act)
    x = vocal.channels(['active', 'heard:type:3'], on, act, 0, 0, 200, 0, prog={'type': p})
    assert x.shape == (200, 4)
    for k in (1, 2, 3):
        np.testing.assert_array_equal(x[:, k], p[:200] == k)
    assert (x[:, 1:].sum(1) <= x[:, 0]).all()                    # a type only while a call is in progress
    p2 = p.copy()
    p2[101:] = 0
    np.testing.assert_array_equal(x[:101], vocal.channels(['active', 'heard:type:3'], on, act, 0, 0, 200, 0, prog={'type': p2})[:101])
    np.testing.assert_array_equal(x, vocal.channels(['active', 'heard:type:3'], on, act, 0, 0, 200, 1, prog={'type': p}))


def test_content_loss_has_its_own_weight_and_does_not_enter_the_call_loss():
    v = vocal.spec({'vocal': {'sidecar_dir': 'x', 'coding': 'state3', 'weight': 0.2,
                              'content': [{'code': 'type', 'classes': 3, 'weight': 0.5}]}})
    B = 2
    logits = torch.zeros(B, L, vocal.n_logits(v), requires_grad=True)
    ex = {'vocal_y_state': torch.zeros(B, L, dtype=torch.long), 'vocal_m_state': torch.ones(B, L, dtype=torch.bool),
          'vocal_y_c:type': torch.zeros(B, L, dtype=torch.long), 'vocal_m_c:type': torch.zeros(B, L, dtype=torch.bool),
          'useoutputmask': torch.ones(B, L, dtype=torch.bool)}
    ex['vocal_m_c:type'][0, :4] = True                            # four onsets with a code
    loss, parts = vocal.criterion(ex, logits, v)
    np.testing.assert_allclose(loss.item(), B * L * np.log(3), rtol=1e-6)        # the call's coding alone
    cl = vocal.content_loss(parts, v)
    np.testing.assert_allclose(cl.item(), 0.5 * 4 * np.log(3), rtol=1e-6)        # weight x summed cross-entropy
    cl.backward()
    g = logits.grad
    assert g[0, :4, 3:].abs().sum() > 0 and g[:, :, :3].abs().sum() == 0 and g[0, 4:, 3:].abs().sum() == 0
    assert vocal.content_loss(parts, vocal.spec({'vocal': {'sidecar_dir': 'x'}})) == 0.


def test_dataset_and_training_loop_with_a_content_head_and_the_heard_type():
    import json
    from apf.training import train
    with tempfile.TemporaryDirectory() as d:
        on, act, span, vid = write_sidecar(d)
        cfg = {'datadir': d, 'vocal': {'sidecar_dir': d, 'coding': 'state3', 'weight': 0.2,
                                       'inputs': ['onset', 'active', 'heard:type:3'],
                                       'content': [{'code': 'type', 'classes': 3, 'weight': 1.0}]}}
        tr = vocal.wrap(TinyDataset(vid), ['file.npz'], cfg)
        va = vocal.wrap(TinyDataset(vid, seed=1), ['file.npz'], cfg)
        item = tr[0]
        assert item['input'].shape == (L, 5 + 5) and 'vocal_y_c:type' in item and tr.get_input_shapes()[1]['vocal'] == (5,)
        idx, szs = tr.get_input_shapes()
        torch.manual_seed(0)
        model = TransformerModel(tr.d_input, 2, d_model=16, nhead=2, d_hid=16, nlayers=1, dropout=0., input_idx=idx,
                                 input_szs=szs, embedding_types={}, embedding_params={}, d_output_discrete=1,
                                 nbins=4, config=cfg)
        assert model.vocal_head.out_features == 6
        w0 = model.vocal_head.weight.detach().clone()
        loader = lambda ds, sh: torch.utils.data.DataLoader(ds, batch_size=8, shuffle=sh)     # noqa: E731
        metrics = os.path.join(d, 'metrics.jsonl')
        train(train_dataloader=loader(tr, True), val_dataloader=loader(va, False), model=model, num_train_epochs=2,
              optimizer_args={'lr': 1e-2}, max_grad_norm=1.0, metrics_file=metrics,
              savefilestr=os.path.join(d, 'm'), save_epoch=2)
        rows = [json.loads(x) for x in open(metrics)]
        assert all(np.isfinite(r['val_loss']) and np.isfinite(r['val_loss_vocal']) for r in rows)
        assert not torch.equal(model.vocal_head.weight[3:], w0[3:])               # the content logits were trained
        z = np.zeros(6)
        z[3:] = [-10, 10, -10]
        assert vocal.sample_content(z, vocal.spec(cfg), np.random.default_rng(0)) == {'type': 2}


def _sim_part(tmp, inputs, coding='state3', content=None, no_unassigned=True):
    """A Part over the test sidecar; without calls that have no emitter unless asked (a rollout drops their future)."""
    on, act, span, vid = write_sidecar(tmp)
    v = vocal.spec({'vocal': {'sidecar_dir': tmp, 'inputs': inputs, 'coding': coding, 'content': content or []}})
    part = vocal.Part(vid, os.path.join(tmp, 'file_usv.npz'), os.path.join(tmp, 'file_sessions.csv'), v)
    if no_unassigned:
        part.on[:, 2], part.act[:, 2] = 0, False
    return part, v


def _onehot(k, n):
    z = np.full(n, -30.)
    z[int(k)] = 30.
    return z


def test_rollout_fed_the_real_next_states_reproduces_the_real_channels_and_calls():
    with tempfile.TemporaryDirectory() as tmp:
        names = ['onset', 'active', 'own_onset', 'own_active', 'since', 'trace15', 'sex_own', 'sex_partner']
        part, v = _sim_part(tmp, names)
        s, W, burn = 10, 180, 30
        real = [part.chunk(s, W, a) for a in (0, 1)]
        sim = vocal.Sim(part, seed=0)
        x0 = sim.start(s, W, burn, [0, 1])
        assert x0.shape == (2, burn, len(names))
        got = [x0]
        for cf in range(burn, W):                                 # the label of frame cf - 1 is about frame cf
            z = np.stack([_onehot(real[a][1]['vocal_y_state'][cf - 1], 3) for a in (0, 1)])
            got.append(sim.step(cf, z)[:, None])
        got = np.concatenate(got, axis=1)
        for a in (0, 1):
            assert np.allclose(got[a], real[a][0], atol=1e-6)
        calls = np.array(sim.calls)
        for a in (0, 1):
            f = np.flatnonzero(part.on[s + burn:s + W, a]) + s + burn
            mine = calls[calls[:, 0] == a]
            assert np.array_equal(mine[:, 1], f) and len(f) > 0
            whole = f + part.span[f, a] <= s + W
            assert np.array_equal(mine[whole, 2], part.span[f, a][whole])
        assert sim.orphans == 0


MEM = ['onset', 'mem:2', 'mem:30']


def test_memory_is_a_decaying_rate_of_calls_with_a_known_caller_from_the_session_start():
    with tempfile.TemporaryDirectory() as tmp:
        on, act, span, vid = write_sidecar(tmp)
        v = vocal.spec({'vocal': {'sidecar_dir': tmp, 'inputs': MEM, 'mem_start': 0.4}})
        part = vocal.Part(np.concatenate([vid, vid]), os.path.join(tmp, 'file_usv.npz'), None, v)
        d = np.exp(-1 / (30 * 2.))
        want = np.empty(T)
        for t in range(T):                                        # by hand, session by session, unassigned calls left out
            prev = 0.4 if t in (0, 200) else want[t - 1]
            want[t] = prev * d + (1 - d) * 30 * bool(on[t, :2].any())
        assert on[:, 2].any() and np.allclose(part.mem['mem:2'], want, atol=1e-6)
        x, _ = part.chunk(T + 230, 60, 1)                         # a mirrored copy has its session's memory
        assert np.allclose(x[:, 1], np.log1p(60 * want[230:290]), atol=1e-5)
        assert np.array_equal(part.chunk(230, 60, 0)[0], x)       # the same for both mice: it does not say who called


def test_rollout_carries_the_memory_on_as_the_training_input_has_it():
    with tempfile.TemporaryDirectory() as tmp:
        for keep_unassigned in (False, True):                     # calls without a caller are not in the memory: no matter
            part, v = _sim_part(tmp, MEM, no_unassigned=not keep_unassigned)
            for s, W, burn in ((10, 180, 30), (200, 190, 16)):
                real = [part.chunk(s, W, a) for a in (0, 1)]
                sim = vocal.Sim(part, seed=0)
                got = [sim.start(s, W, burn, [0, 1])]
                for cf in range(burn, W):
                    z = np.stack([_onehot(2 * (part.act[s + cf, a]) - (part.on[s + cf, a] > 0), 3) for a in (0, 1)])
                    got.append(sim.step(cf, z)[:, None])
                got = np.concatenate(got, axis=1)
                assert np.allclose(got[..., 1:], np.stack([r[0] for r in real])[..., 1:], atol=1e-5)
        silent = vocal.Sim(part, seed=0)                          # and it follows the sampled calls, not the real ones
        silent.start(10, 180, 30, [0, 1])
        y = np.concatenate([silent.step(cf, np.stack([_onehot(0, 3)] * 2))[:1] for cf in range(30, 180)])
        assert part.on[40:190, :2].any() and (np.diff(y[:, 1]) < 0).all()


def test_memory_of_a_cut_file_is_the_full_recordings():
    with tempfile.TemporaryDirectory() as tmp:
        on, act, span, vid = write_sidecar(tmp)
        v = vocal.spec({'vocal': {'sidecar_dir': tmp, 'inputs': MEM, 'mem_start': 0.4}})
        full = vocal.Part(vid, os.path.join(tmp, 'file_usv.npz'), None, v)
        src = np.concatenate([np.arange(120, 160), np.arange(30, 70), np.arange(300, 340)])
        with np.load(os.path.join(tmp, 'file_usv.npz')) as z:
            arr = {k: z[k] for k in z.files}
        cut = {k: x[src] for k, x in {**arr, **vocal.excerpt_memory(arr['onset'], vid, [2, 30])}.items()}
        name = os.path.join(tmp, 'cut_usv.npz')
        np.savez(name, src_frame=src, **cut)
        part = vocal.Part(vid[src], name, None, v)
        for m in ('mem:2', 'mem:30'):
            assert np.allclose(part.mem[m], full.mem[m][src], atol=1e-5)
        np.savez(name, src_frame=src, **{k: x[src] for k, x in arr.items()})
        try:                                                      # without it: refused, not silently wrong
            vocal.Part(vid[src], name, None, v)
        except AssertionError as e:
            assert 'mem_2' in str(e)
        else:
            raise RuntimeError('a cut file without its memory was accepted')


def test_rollout_keeps_a_replayed_mouse_calls_and_drops_calls_without_an_emitter():
    with tempfile.TemporaryDirectory() as tmp:
        part, v = _sim_part(tmp, ['onset', 'active'], coding=None, no_unassigned=False)
        s, W, burn = 10, 180, 30
        sim = vocal.Sim(part)
        x = np.concatenate([sim.start(s, W, burn, [0])] + [sim.step(cf, None)[:, None] for cf in range(burn, W)], 1)[0]
        fut = np.arange(s + burn, s + W)
        running = np.zeros((len(part.on), 3), bool)               # real calls still in progress at the burn-in's end
        for a in range(3):
            f = s + burn
            while part.act[f, a] and part.act[f - 1, a] and not part.on[f, a]:
                running[f, a] = True
                f += 1
        assert np.array_equal(x[:burn, 0], part.on[s:s + burn].any(1))        # the burn-in: every real call
        assert np.array_equal(x[burn:, 0], part.on[fut, 1] > 0)               # then the replayed mouse's only
        assert np.array_equal(x[burn:, 1], part.act[fut, 1] | running[fut].any(1))
        assert part.on[fut, 0].any() and part.on[fut, 2].any() and part.on[fut, 1].any()
        assert sim.calls == []


def test_a_swapped_partner_brings_its_own_calls_content_and_sex():
    with tempfile.TemporaryDirectory() as tmp:
        names = ['onset', 'active', 'heard:type:3', 'sex_own', 'sex_partner']
        part, v = _sim_part(tmp, names, coding=None, no_unassigned=False)
        s, d0, W, burn = 10, 210, 180, 30                         # the donor window is in the other session
        sim = vocal.Sim(part, donor={0: d0})                      # mouse 1 is simulated, mouse 0 swapped
        x = np.concatenate([sim.start(s, W, burn, [1])] + [sim.step(cf, None)[:, None] for cf in range(burn, W)], 1)[0]
        own = vocal.Sim(part)
        y = np.concatenate([own.start(s, W, burn, [1])] + [own.step(cf, None)[:, None] for cf in range(burn, W)], 1)[0]
        assert np.array_equal(x[:burn], y[:burn])                 # the burn-in is the window's own
        fut, don = np.arange(s + burn, s + W), np.arange(d0 + burn, d0 + W)
        assert np.array_equal(x[burn:, 0], part.on[don, 0] > 0)   # then the donor mouse's onsets, not the partner's
        assert part.on[don, 0].any() and not np.array_equal(part.on[don, 0], part.on[fut, 0])
        heard = x[burn:, 2:5].argmax(1) + x[burn:, 2:5].any(1)    # 0 = none, else the class
        assert part.act[don, 0].any() and np.array_equal(heard[part.act[don, 0]], part.prog['type'][don][part.act[don, 0]])
        assert part.sex[s, 0] == 1 and part.sex[d0, 0] == 0       # a male partner swapped for a female
        assert (x[:burn, 6] == 1).all() and (x[burn:, 6] == 0).all()          # sex_partner follows the swap
        assert (x[:, 5] == part.sex[s, 1]).all()                              # sex_own does not change


def test_rollout_samples_content_and_both_mice_hear_it():
    with tempfile.TemporaryDirectory() as tmp:
        part, v = _sim_part(tmp, ['onset', 'active', 'heard:type:3'], content=[{'code': 'type', 'classes': 3}])
        s, W, burn = 10, 180, 30
        real = [part.chunk(s, W, a) for a in (0, 1)]
        sim = vocal.Sim(part, seed=0)
        got = [sim.start(s, W, burn, [0, 1])]
        for cf in range(burn, W):
            z = np.stack([np.concatenate([_onehot(real[a][1]['vocal_y_state'][cf - 1], 3),
                                          _onehot(real[a][1]['vocal_y_c:type'][cf - 1], 3)]) for a in (0, 1)])
            got.append(sim.step(cf, z)[:, None])
        got = np.concatenate(got, axis=1)
        calls, codes = np.array(sim.calls), np.array(sim.content['type'])
        assert len(codes) == len(calls) > 0
        real_code = part.codes['type'][calls[:, 1], calls[:, 0]]
        has = real_code > 0                                       # a call without a code is given class 1 here
        assert has.any() and np.array_equal(codes[has], real_code[has]) and (codes[~has] == 1).all()
        assert np.array_equal(got[0], got[1])                     # presence and the heard code: the same for both
        fut = np.arange(s + burn, s + W)
        coded = (part.prog['type'][fut] > 0) & part.act[fut, :2].any(1)   # frames inside a mouse's call that has a code
        assert coded.any() and np.allclose(got[0][burn:][coded], real[0][0][burn:][coded])


def test_call_only_baseline_sees_no_pose_and_learns_only_calls():
    with tempfile.TemporaryDirectory() as tmp:
        on, act, span, vid = write_sidecar(tmp)
        base = {'sidecar_dir': tmp, 'inputs': ['onset', 'active', 'sex_own'], 'coding': 'state3'}
        cfg = {'vocal': dict(base, pose_inputs=False, pose_weight=0.), 'datadir': tmp}
        v = vocal.spec(cfg)
        assert v['pose_inputs'] is False and v['pose_weight'] == 0. and vocal.spec({'vocal': base})['pose_weight'] == 1.

        class Moving(FakeDataset):                                # a dataset whose pose inputs are not zero
            def __getitem__(self, i):
                item = super().__getitem__(i)
                item['input'] = item['input'] + 1.
                return item
        blind = vocal.VocalDataset(Moving(vid, flip=False), ['file.npz'], cfg)
        seen = vocal.VocalDataset(Moving(vid, flip=False), ['file.npz'], {'vocal': base, 'datadir': tmp})
        a, b = blind[3], seen[3]
        d = blind.base.d_input
        assert (a['input'][:, :d] == 0).all() and np.abs(b['input'][:, :d]).sum() > 0      # no pose inputs
        assert np.array_equal(a['input'][:, d:], b['input'][:, d:])                        # the same call inputs
        assert np.array_equal(a['vocal_y_state'], b['vocal_y_state'])
        # and no encoders for them (batch normalisation on constant inputs explodes): the calls are the only group
        assert list(blind.get_input_shapes()[0]) == list(blind.get_input_shapes()[1]) == ['vocal']
        assert list(blind.get_input_shapes()[0]['vocal']) == [d, blind.d_input]
        assert set(seen.get_input_shapes()[0]) == set(seen.base.get_input_shapes()[0]) | {'vocal'}
        from apf.models import ObsEmbedding
        idx, szs = blind.get_input_shapes()
        emb = ObsEmbedding(d_model=8, input_idx=idx, input_szs=szs, embedding_types={}, embedding_params={})
        assert list(emb.encoder_dict) == ['vocal'] and emb(torch.from_numpy(a['input'])[None]).shape[-1] == 8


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
