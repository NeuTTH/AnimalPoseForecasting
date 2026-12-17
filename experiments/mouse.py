"""Functions for running mouse experiments, on the MABe22 mouse triplets.

The counterpart of experiments/flyllm.py.  Pose is body-centric keypoints (mousellm.features), the inputs
are the previous movement, the pose and the sensory features (vision and touch of the other mice, and vision
of the arena walls), and the labels are the next
movement: forward, sideways and turn of the body frame, discretized, and the change in the body-frame
keypoints, continuous.
"""
import logging
from dataclasses import dataclass

import numpy as np

from apf.dataset import (
    Zscore, Discretize, Data, Dataset, Operation, Fusion, Subset, Roll, Identity, Velocity, GlobalVelocity,
    LocalVelocity, apply_opers_from_data, apply_opers_from_data_params
)
from apf.io import load_and_filter_data
import mousellm.config as C
from mousellm.config import apply_config
from mousellm.features import body_centric_kp_to_pose, compute_sensory, get_sensory_feature_idx, pose_to_kp, \
    rearing_features

LOG = logging.getLogger(__name__)


@dataclass
class Sensory(Operation):
    """ Computes the mice's sensory features: vision and touch of the other mice, and vision of the arena
    walls.

    NOTE: this operation is not invertible.
    Attributes:
        idxinfo: Which dimensions of the sensory output are which kind of feature.
    """

    localattrs = ['idxinfo']
    idxinfo: dict | None = None

    def apply(self, Xkp: np.ndarray, arena_bounds: np.ndarray, isdata: np.ndarray | None = None) -> np.ndarray:
        """ Computes sensory features from keypoints (x, y; a height coordinate, D-44, is not used).

        Args:
            Xkp: (x, y) positions of the agents' keypoints, (n_agents, n_frames, 2, n_keypoints) float array.
            arena_bounds: the arena walls at each frame, (x0, x1, y0, y1), (n_frames, 4) float array.
            isdata: whether each agent has data at each frame, (n_frames, n_agents) bool array.  Other frames'
                features are NaN.  None for all frames.

        Returns:
            sensory_data: (n_agents, n_frames, n_sensory_features) float array
        """
        self.idxinfo = get_sensory_feature_idx()
        Xkp = Xkp[..., :2, :]
        sensory_data = None
        for mousenum in range(Xkp.shape[0]):
            feat = compute_sensory(Xkp, mousenum, arena_bounds, None if isdata is None else isdata[:, mousenum])
            if sensory_data is None:
                sensory_data = np.empty((Xkp.shape[0],) + feat.shape, dtype=feat.dtype)
            sensory_data[mousenum] = feat
        return sensory_data

    def invert(self, sensory: np.ndarray) -> None:
        LOG.error(f"Operation {self} is not invertible")
        return None


@dataclass
class BodyCentricKP(Operation):
    """ Computes pose features, body-centric keypoints (mousellm.config.posenames), from keypoints. """

    def __init__(self):
        self.name = 'pose'

    def apply(self, Xkp: np.ndarray) -> np.ndarray:
        """ Xkp: (n_agents, n_frames, 2 or 3, n_keypoints) -> (n_agents, n_frames, n_pose_features).  With config
        'rearing' (D-44) the pose ends with body pitch and nose height, from the third (height) coordinate; keypoints
        without one give NaN there. """
        pose = body_centric_kp_to_pose(Xkp[..., :2, :])
        if not C.POSE_PARAMS['rearing']:
            return pose
        if Xkp.shape[-2] >= 3:
            extra = rearing_features(Xkp)
        else:
            extra = np.full(pose.shape[:-1] + (len(C.REARING_FEATURES),), np.nan)
        return np.concatenate([pose, extra], axis=-1)

    def invert(self, pose: np.ndarray, ids: np.ndarray | None = None) -> np.ndarray:
        """ pose: (..., n_pose_features) -> (..., 2, n_keypoints), or with 'rearing' (..., 3, n_keypoints): the height
        row holds the nose height at the nose and NaN at the other keypoints (the pose does not determine them).

        ids, the track ids, are unused.  The dataset metadata passes them to the pose operation, since
        experiments.flyllm.Pose needs them. """
        if not C.POSE_PARAMS['rearing']:
            return pose_to_kp(pose)
        n = len(C.REARING_FEATURES)
        xy = pose_to_kp(pose[..., :-n])
        z = np.full(xy.shape[:-2] + (1, xy.shape[-1]), np.nan, dtype=xy.dtype)
        z[..., 0, C.keypointnames.index('nose')] = pose[..., -1]
        return np.concatenate([xy, z], axis=-2)


@dataclass
class LocalNext(LocalVelocity):
    """ labmouse: the body-relative pose at t + 1 as the label of frame t, instead of the change from t to t + 1
    (LocalVelocity).  A rollout then takes the predicted relative pose as it is rather than adding up predicted changes,
    so errors in the body shape do not accumulate.  NaN where LocalVelocity's is (across track starts). """

    def apply(self, pose: np.ndarray, isstart: np.ndarray | None = None) -> np.ndarray:
        return super().apply(pose, isstart=isstart) + pose

    def invert(self, label: np.ndarray, x0: np.ndarray = None) -> np.ndarray:
        """ pose[0] = x0, pose[t] = label[t - 1], as LocalVelocity.invert's pose[t] = x0 + sum(velocity[:t]). """
        ismultiagent = label.ndim == 3
        if not ismultiagent:
            label = label[None, ...]
            if x0 is not None:
                x0 = x0[None, ...]
        if x0 is None:
            x0 = np.zeros((label.shape[0], label.shape[2]))
        pose = np.concatenate([x0[:, None, :], label], axis=1)[:, :-1, :]
        return pose if ismultiagent else pose[0]


class VelocityNextPose(Velocity):
    """ labmouse (config pose_label 'next'): the labels' global movement as Velocity's (forward, sideways, turn), and the
    body-relative keypoints of the next frame (LocalNext) instead of their changes.  Named 'velocity', as the label
    operation that apf.simulation inverts.  input_velocity gives the previous-movement input a rollout feeds back,
    which stays a change, as in training (Velocity's). """

    def __init__(self, featrelative: np.ndarray, featangle: np.ndarray = None):
        super().__init__(featrelative, featangle)
        is_angle = featangle[featrelative] if featangle is not None else None
        self.fusion = Fusion(operations=[GlobalVelocity(tspred=[1]), LocalNext(is_angle=is_angle)],
                             indices_per_op=[self.global_inds, self.local_inds])
        self.name = 'velocity'

    def input_velocity(self, label: np.ndarray, x0: np.ndarray) -> np.ndarray:
        """ label (n_agents, n_frames, n_pose_features) and the pose before it, x0 (n_agents, n_pose_features) ->
        the same label with the relative features as changes from x0, frame by frame. """
        out = np.array(label, copy=True)
        prev = np.concatenate([x0[:, None, self.local_inds], label[:, :-1, self.local_inds]], axis=1)
        out[..., self.local_inds] = label[..., self.local_inds] - prev
        return out


def load_data(
        config: dict,
        filename: str,
        debug: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list, np.ndarray]:
    """ Loads a data file made by mousellm/convert_mabe22.py, filtered and flip-augmented as config says.

    Args:
        config: Config for loading the data
        filename: Name of the file to read the data from
        debug: Whether to use less data for debugging

    Returns:
        X: (x, y) keypoint positions, (n_keypoints, 2, n_frames, n_agents) float array, or (x, y, height),
            (n_keypoints, 3, n_frames, n_agents), with 'rearing' or pose_repr 'anatomical'
        ids: track ids, (n_frames, n_agents) int array, -1 where untracked
        isstart: whether a new track starts at each frame for each mouse, (n_frames, n_agents) bool array
        isdata: whether data should be used, (n_frames, n_agents) bool array
        useoutputmask: whether each frame's output may be used for the loss, (n_frames, n_agents) bool array
        labels: (n_categories, n_frames, n_agents) category labels; the mouse data has none
        categories: category names
        arena_bounds: the arena walls at each frame, (x0, x1, y0, y1), (n_frames, 4) float array
    """
    # No scale per agent: body-centric keypoints don't use one, and computing it for every track is slow.
    # the files hold all 12 keypoints (flip augmentation pairs them by name); the modeled ones are kept after
    data, _ = load_and_filter_data(
        filename,
        config,
        keypointnames=list(C.ALL_KEYPOINTNAMES),
        debug=debug,
        n_frames_per_video=15000,
        max_n_videos=5
    )
    if 'arenabounds' not in data:
        raise ValueError(f'{filename} has no arena bounds; make it with the current mousellm/convert_mabe22.py')
    assert data['X'].shape[0] == len(C.ALL_KEYPOINTNAMES), f"{filename}: X has {data['X'].shape[0]} keypoints"
    if C.loads_heights():
        # D-44: the heights, (12, T, n_agents), as a third coordinate; flip augmentation's mirrored copies (appended
        # along time) swap left and right keypoints, so their heights are swapped the same way.  A file may carry
        # more keypoints than the config models (the project's vfport --extra-nodes): only the first ones are used,
        # as apf.io does for X.  Also for pose_repr 'anatomical', which is 3-D.
        if 'Z' not in data:
            raise ValueError(f"{filename} has no heights ('Z'); convert it with the project's vfport (D-44)")
        Z = data['Z'][:len(C.ALL_KEYPOINTNAMES)]
        if C.POSE_PARAMS['repr'] == 'anatomical' and C.POSE_PARAMS.get('anatomical_dims', '3d') == '2d':
            Z = np.where(np.isnan(Z), np.nan, 0.).astype(Z.dtype)       # flat: the angles without the third dimension
        if Z.shape[1] != data['X'].shape[2]:
            from apf.data import get_flip_idx
            assert 2 * Z.shape[1] == data['X'].shape[2], 'heights do not match the (flipped) keypoints'
            Z = np.concatenate([Z, Z[get_flip_idx(list(C.ALL_KEYPOINTNAMES))]], axis=1)
        data['X'] = np.concatenate([data['X'], Z[:, None]], axis=1)                  # (12, 3, T, n_agents)
    if len(C.keptkpidx) < len(C.ALL_KEYPOINTNAMES):
        data['X'] = np.ascontiguousarray(data['X'][C.keptkpidx])
    # labmouse (scaling study): the session of every frame, as its videoidx before flip augmentation (the flipped
    # copy, appended along time, maps back to its original); make_dataset stores it on the dataset (frame_videoidx)
    vid = np.asarray(data['videoidx']).reshape(-1)
    if config.get('augment_flip'):
        half = len(vid) // 2
        vid = np.concatenate([vid[:half], vid[:half]])
    load_data.last_frame_videoidx = vid.astype(np.int32)
    if config.get('context_sex'):
        return data['X'], data['ids'], data['isstart'], data['isdata'], data['useoutputmask'], data['y'], \
            data['categories'], data['arenabounds'], data['videoidx']
    return data['X'], data['ids'], data['isstart'], data['isdata'], data['useoutputmask'], data['y'], \
        data['categories'], data['arenabounds']


def sex_context(npzfile: str, videoidx: np.ndarray, n_agents: int) -> np.ndarray:
    """ labmouse (config context_sex): each mouse's own sex and its partner's, (n_agents, n_frames, 2) float array of
    [own is male, partner is male], from the sessions table the project's converter (vfport) writes beside the data,
    <npz stem>_sessions.csv (columns videoidx, sex_0, sex_1; one row per video).  Flip augmentation's copies have
    videoidx offset by the largest videoidx + 1; they are mapped back. """
    import csv
    path = npzfile[:-len('.npz')] + '_sessions.csv'
    rows = {int(r['videoidx']): (r['sex_0'], r['sex_1']) for r in csv.DictReader(open(path))}
    # videoidx is numbered across splits (val starts after train); flipped copies are offset by the largest + 1
    maxv = max(rows)
    v = np.asarray(videoidx).reshape(-1)
    v = np.where(v > maxv, v - (maxv + 1), v)
    missing = set(np.unique(v).tolist()) - set(rows)
    assert not missing, f'{path} lacks videos {sorted(missing)[:5]}'
    assert n_agents == 2, 'sex context is for pairs'
    lut = np.zeros((maxv + 1, 2), np.float32)
    for k, sx in rows.items():
        lut[k] = [sx[0] == 'male', sx[1] == 'male']
    own = lut[v].T                                                     # (2, n_frames)
    return np.stack([own, own[::-1]], axis=-1)                         # [own, partner]


def make_dataset(
        config: dict,
        filename: str,
        ref_dataset: Dataset | None = None,
        return_all: bool = False,
        debug: bool = True,
) -> Dataset | tuple:
    """ Creates a dataset from config, for a given file name and optionally using a reference dataset.

    Args:
        config: Config for loading the data
        filename: Key of the config entry naming the file to read the data from (e.g. 'intrainfile',
            'invalfile')
        ref_dataset: Dataset to copy postprocessing operations from.
            When loading validation/test set, provide training set.
        return_all: Whether to return intermediate variables in addition to Dataset (see returns)
        debug: Whether to use less data for debugging

    Returns:
        dataset: Dataset for mouse experiment.
        [
        ids: Track ids (n_frames, n_agents) int array
        track: Keypoint data
        pose: Pose data
        velocity: Velocity data
        sensory: Sensory data
        dataset_params: The dataset's operations' parameters
        isdata, isstart, useoutputmask: (n_frames, n_agents) bool arrays
        labels, categories: category labels and names
        extra_data: {'arena_bounds': the arena walls at each frame, (x0, x1, y0, y1), (n_frames, 4) float
            array}, which simulation needs to recompute the sensory features
        ]
        The same as experiments.flyllm.make_dataset returns, plus extra_data, which flyllm.prepare adds to its
        data dict.
    """
    # the sensory settings this config chooses (wall_touch), here since overrides are applied after read_config
    apply_config(config)
    loaded = load_data(config, config[filename], debug=debug)
    Xkp, ids, isstart, isdata, useoutputmask, labels, categories, arena_bounds = loaded[:8]
    # labmouse: constant per-session context inputs (no operations: binary, used as they are)
    context = None
    if config.get('context_sex'):
        context = Data('context', sex_context(config[filename], loaded[8], Xkp.shape[-1]), [])

    LOG.info('Computing input and label features for dataset...')
    track = Data('keypoints', Xkp.T, [])

    LOG.info('Computing sensory features...')
    sensory = Sensory()(track, arena_bounds=arena_bounds, isdata=isdata)

    LOG.info('Computing body-centric keypoint pose features...')
    if C.POSE_PARAMS['repr'] == 'anatomical':
        # labmouse D-46 lane (f): rigid segments and joint angles; per-track offsets for rebuilding keypoints
        from mousellm.anatomy import AnatomicalPose
        pose = AnatomicalPose()(track, ids=ids)
    else:
        pose = BodyCentricKP()(track)

    assert not np.any(np.isnan(sensory.array[isdata.T])) and np.all(
        np.isnan(sensory.array[~isdata.T])), "Sensory features should be nan iff isdata == False"
    assert not np.any(np.isnan(pose.array[isdata.T])) and np.all(
        np.isnan(pose.array[~isdata.T])), "Pose features should be nan iff isdata == False"

    LOG.info('Computing velocity features...')
    velocity = Velocity(featrelative=C.featrelative, featangle=C.featangle)(pose, isstart=isstart)
    # the labels: the same, or (labmouse, pose_label 'next') the next frame's relative pose
    pose_label = config.get('pose_label', 'velocity') or 'velocity'
    assert pose_label in ('velocity', 'next'), f"pose_label {pose_label} must be 'velocity' or 'next'"
    label_source = velocity if pose_label == 'velocity' else \
        VelocityNextPose(featrelative=C.featrelative, featangle=C.featangle)(pose, isstart=isstart)

    metadata = {'labels': {'velocity': {'pose': ids.T, 'velocity': pose.array}},
                'inputs': {'pose': {'pose': ids.T},
                           'velocity': {'pose': ids.T}}}

    LOG.info('Assembling dataset...')

    args = {
        'context_length': config['contextl'],
        'isstart': isstart,
        'metadata': metadata,
        'useoutputmask': useoutputmask
    }

    if ref_dataset is not None:
        dataset = Dataset(
            inputs=apply_opers_from_data(ref_dataset.inputs, {'velocity': velocity, 'pose': pose, 'sensory': sensory,
                                                              **({'context': context} if context is not None else {})}),
            labels=apply_opers_from_data(ref_dataset.labels, {'velocity': label_source}),
            **args
        )
    elif 'dataset_params' in config and config['dataset_params'] is not None and \
            ('inputs' in config['dataset_params']) and ('labels' in config['dataset_params']):
        dataset = Dataset(
            inputs=apply_opers_from_data_params(config['dataset_params']['inputs'],
                                                {'velocity': velocity, 'pose': pose, 'sensory': sensory,
                                                 **({'context': context} if context is not None else {})}),
            labels=apply_opers_from_data_params(config['dataset_params']['labels'], {'velocity': label_source}),
            **args
        )
    else:
        # Need to zscore before binning, otherwise bin_epsilon values need to be divided by zscore stds
        zscored_velocity = Zscore()(label_source)

        discreteidx = config['discreteidx']

        if discreteidx is None or len(discreteidx) == 0:
            label_velocity = zscored_velocity
        else:
            continuousidx = np.setdiff1d(np.arange(velocity.array.shape[-1]), discreteidx)
            indices_per_op = [discreteidx, continuousidx]

            zsig = zscored_velocity.operations[-1].std
            zmu = zscored_velocity.operations[-1].mean
            bin_config = {'nbins': config['discretize_nbins'],
                          'bin_epsilon': config['discretize_epsilon'] / zsig[discreteidx]}

            if config.get('bin_edges_absolute'):
                assert all(idx in config['bin_edges_absolute'] for idx in discreteidx), \
                    "Not all discreteidx are present in bin_edges_absolute"
                # the edges are in the labels' raw units (as flyllm/batch_optimal_binning.py writes them); the labels
                # are z-scored, mean included (labmouse fix: upstream divided by the sd only, which shifted every
                # edge by the mean, e.g. 0.17 cm/frame for the mice's forward speed)
                bin_config['bin_edges'] = np.vstack([(np.asarray(config['bin_edges_absolute'][featidx]) - zmu[featidx])
                                                     / zsig[featidx] for featidx in discreteidx])  # nfeat x nbins + 1
                assert bin_config['bin_edges'].shape[1] == config['discretize_nbins'] + 1, \
                    'bin_edges_absolute must have discretize_nbins + 1 edges per feature'

            label_velocity = Fusion([Discretize(**bin_config), Identity()], indices_per_op)(zscored_velocity)

        inputs = {
            'velocity': Zscore()(Roll(dt=1)(velocity)),
            'pose': Zscore()(Subset(C.featrelative)(pose)),
            'sensory': Zscore()(sensory),
        }
        if context is not None:
            inputs['context'] = context

        dataset = Dataset(
            inputs=inputs,
            labels={'velocity': label_velocity},
            **args
        )
    dataset.frame_videoidx = getattr(load_data, 'last_frame_videoidx', None)
    dataset_params = dataset.get_params()
    if return_all:
        return dataset, ids, track, pose, velocity, sensory, dataset_params, isdata, isstart, useoutputmask, \
            labels, categories, {'arena_bounds': arena_bounds}
    else:
        return dataset
