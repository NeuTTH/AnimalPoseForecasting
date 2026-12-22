"""Checks of apf/training.py's count of the training steps, which the learning rate schedule is laid out over.

Run from the repository root with
    python -m pytest tests/test_training.py
or without pytest as
    python tests/test_training.py
No data, trained model or GPU is needed.
"""
import types

import testing_utils  # puts this checkout first on sys.path; must precede the imports below

import numpy as np
import torch

import apf.distributed as distributed
from apf.dataset import Session, compute_chunk_indices
from apf.training import (EarlyStopper, append_metrics, chunk_counts_by_start_offset, count_training_steps,
                          steps_per_epoch)

CHUNK_LENGTH = 16


class ChunkDataset(torch.utils.data.Dataset):
    """A stand-in for apf.dataset.Dataset with only what the step count reads: its sessions, chunk length,
    output mask, and chunk tiling."""

    def __init__(self, sessions: list[Session], useoutputmask: np.ndarray | None):
        self.sessions = sessions
        self.context_length = CHUNK_LENGTH
        self.useoutputmask = useoutputmask
        self.recompute_chunk_indices(start_offset=0)

    def recompute_chunk_indices(self, start_offset: int) -> None:
        self.chunk_indices = compute_chunk_indices(self.sessions, self.context_length, start_offset=start_offset,
                                                   useoutputmask=self.useoutputmask)

    def __len__(self) -> int:
        return self.chunk_indices.shape[0]

    def __getitem__(self, i: int) -> int:
        return i


def chunk_dataset(with_mask: bool) -> ChunkDataset:
    """Sessions of many lengths, some shorter than a chunk, in 3 agents' tracks, and, if with_mask, an output
    mask with gaps longer than a chunk, so that some chunks are dropped."""
    rng = np.random.default_rng(0)
    n_frames, n_agents = 2000, 3
    sessions = []
    for agent_id in range(n_agents):
        t = 0
        while True:
            duration = int(rng.integers(5, 6 * CHUNK_LENGTH))
            if t + duration > n_frames:
                break
            sessions.append(Session(start_frame=t, duration=duration, agent_id=agent_id))
            t += duration + int(rng.integers(1, 10))
    useoutputmask_maybe = None
    if with_mask:
        useoutputmask_maybe = np.ones((n_frames, n_agents), dtype=bool)
        for _ in range(40):
            t = int(rng.integers(n_frames))
            useoutputmask_maybe[t:t + int(rng.integers(1, 3 * CHUNK_LENGTH)), int(rng.integers(n_agents))] = False
    return ChunkDataset(sessions, useoutputmask_maybe)


def test_chunk_counts_match_retiling():
    """chunk_counts_by_start_offset gives the number of chunks retiling from each start offset gives, with
    and without an output mask that drops chunks."""
    for with_mask in [False, True]:
        dataset = chunk_dataset(with_mask)
        expected = []
        for start_offset in range(CHUNK_LENGTH):
            dataset.recompute_chunk_indices(start_offset)
            expected.append(len(dataset))
        assert len(set(expected)) > 1, 'the test needs chunk counts that vary with the start offset'
        np.testing.assert_array_equal(chunk_counts_by_start_offset(dataset), expected)


def test_steps_per_epoch_matches_dataloader_length():
    """steps_per_epoch gives len(dataloader) for the dataloader's dataset length, with a ShardedSampler and
    with torch's default sampler, with and without drop_last."""
    dataset = chunk_dataset(with_mask=True)
    for start_offset in [0, 7]:
        dataset.recompute_chunk_indices(start_offset)
        for drop_last in [False, True]:
            for sampler in [distributed.ShardedSampler(dataset, shuffle=True), None]:
                dataloader = torch.utils.data.DataLoader(dataset, batch_size=5, sampler=sampler, drop_last=drop_last)
                assert steps_per_epoch(dataloader, len(dataset)) == len(dataloader)


def test_training_step_count():
    """count_training_steps gives the first epoch's steps plus the mean over the start offsets for each
    later epoch, which is what the learning rate schedule needs to end at 0 on train()'s last step."""
    dataset = chunk_dataset(with_mask=True)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=5, sampler=distributed.ShardedSampler(dataset, True))
    first_epoch_steps = len(dataloader)
    later_epoch_steps = []
    for start_offset in range(CHUNK_LENGTH):
        dataset.recompute_chunk_indices(start_offset)
        later_epoch_steps.append(len(dataloader))
    dataset.recompute_chunk_indices(0)
    assert count_training_steps(dataloader, 1) == first_epoch_steps
    assert count_training_steps(dataloader, 101) == first_epoch_steps + round(100 * np.mean(later_epoch_steps))



def test_early_stopper_counts_validations_since_the_lowest_loss():
    """ EarlyStopper (scaling study): stops at the patience-th validation in a row without a new lowest loss; a
    new lowest loss resets the count; patience None or 0 never stops. """
    s = EarlyStopper(2)
    assert [s.update(v) for v in (3., 2., 2.5, 1.5, 1.6, 1.5)] == [False, False, False, False, False, True]
    assert s.best == 1.5 and s.since_best == 2
    for patience in (None, 0):
        never = EarlyStopper(patience)
        assert not any(never.update(v) for v in (1., 2., 3., 4., 5.))


def test_append_metrics_writes_one_valid_json_line_per_call(tmp_path):
    """ append_metrics: one JSON object per line; nan and inf become null; numpy numbers become plain numbers;
    no path, no file. """
    import json
    path = tmp_path / 'metrics.jsonl'
    append_metrics(str(path), {'epoch': np.int64(1), 'val_loss': float('nan'), 'lr': np.float32(5e-5)})
    append_metrics(str(path), {'epoch': 2, 'val_loss': 0.5, 'best_val_loss': float('inf')})
    append_metrics(None, {'epoch': 3})
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0] == {'epoch': 1, 'val_loss': None, 'lr': rows[0]['lr']} and abs(rows[0]['lr'] - 5e-5) < 1e-9
    assert rows[1] == {'epoch': 2, 'val_loss': 0.5, 'best_val_loss': None}
    assert len(rows) == 2


if __name__ == '__main__':
    testing_utils.run_as_script(globals())


def test_add_input_noise_touches_only_the_chosen_features_and_share_of_frames():
    """ add_input_noise perturbs only features [start, stop), at about a share p of frames, with sd sigma, and does
    not modify its input. """
    import torch
    from apf.training import add_input_noise
    g = torch.Generator().manual_seed(0)
    x = torch.zeros(64, 256, 30)
    y = add_input_noise(x, 5, 12, sigma=2.0, p=0.3, generator=g)
    assert torch.count_nonzero(x) == 0
    assert torch.count_nonzero(y[..., :5]) == 0 and torch.count_nonzero(y[..., 12:]) == 0
    noisy = (y[..., 5:12] != 0).any(-1)
    assert abs(noisy.float().mean().item() - 0.3) < 0.01
    assert abs(y[..., 5:12][noisy].std().item() - 2.0) < 0.05
    assert torch.equal(add_input_noise(x, 5, 12, 2.0, 0.0), x)


def test_input_noise_from_config_maps_the_group_to_its_features():
    """ batch_train reads config['train_input_noise'] = {group, sigma, p} into train()'s input_noise. """
    from types import SimpleNamespace
    from flyllm.batch_train import input_noise_from_config
    ds = SimpleNamespace(input_idx={'velocity': [0, 25], 'pose': [25, 47]})
    assert input_noise_from_config({}, ds) is None
    assert input_noise_from_config({'train_input_noise': None}, ds) is None
    assert input_noise_from_config({'train_input_noise': {'group': 'velocity', 'sigma': 1, 'p': 0.5}}, ds) == \
        {'start': 0, 'stop': 25, 'sigma': 1.0, 'p': 0.5}
    # a list: one entry per group, each drawn independently in train()
    assert input_noise_from_config({'train_input_noise': [{'group': 'velocity', 'sigma': 2, 'p': 0.75},
                                                          {'group': 'pose', 'sigma': 0.5, 'p': 0.5}]}, ds) == \
        [{'start': 0, 'stop': 25, 'sigma': 2.0, 'p': 0.75}, {'start': 25, 'stop': 47, 'sigma': 0.5, 'p': 0.5}]


def test_harden_discrete_targets_makes_two_hot_targets_one_hot():
    """ labmouse speed hill-climb: hard_discrete_targets turns the stored two-hot targets (features and bins
    flattened) into one-hot at the bin with the most weight, feature by feature; non-finite rows stay as they are. """
    from apf.training import harden_discrete_targets
    nbins = 4
    t = torch.tensor([[0.7, 0.3, 0., 0., 0., 0., 0.4, 0.6]])            # 2 features x 4 bins
    h = harden_discrete_targets(t, nbins)
    assert torch.equal(h, torch.tensor([[1., 0., 0., 0., 0., 0., 0., 1.]]))
    t = torch.tensor([[[0.2, 0.8, 0., 0.], [float('nan')] * 4]]).reshape(1, 1, 8)
    h = harden_discrete_targets(t, nbins)
    assert torch.equal(h[0, 0, :4], torch.tensor([0., 1., 0., 0.])) and torch.isnan(h[0, 0, 4:]).all()
    assert h.shape == t.shape


def test_train_takes_the_speed_hill_climb_settings_from_the_config():
    """ loss_weight_discrete and hard_discrete_targets are train() parameters, so batch_train passes them from the
    config (function_args_from_config), and the default config defines them with the old behaviour. """
    import json
    import os
    from apf.training import train
    from apf.utils import function_args_from_config
    cfg = {'loss_weight_discrete': 0.5, 'hard_discrete_targets': True, 'init_weights_file': '/x.pth'}
    assert function_args_from_config(cfg, train) == {'loss_weight_discrete': 0.5, 'hard_discrete_targets': True}
    default = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                          'mousellm', 'config_mouse_llm_default.json')))
    assert default['loss_weight_discrete'] is None and default['hard_discrete_targets'] is False
    assert default['init_weights_file'] is None
