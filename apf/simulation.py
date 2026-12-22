import copy
import numpy as  np
import torch
import logging

from apf.dataset import Dataset, Data, get_post_operations, get_operation, apply_inverse_operations, apply_opers_from_data
from apf.models import TransformerModel
from tqdm.auto import trange

from experiments.flyllm import BodyCentricKP, RawKP

LOG = logging.getLogger(__name__)


def _wall_excess(keypoints: np.ndarray, half) -> np.ndarray:
    """ How far the farthest keypoint is past a square wall |x|, |y| = half (cm), per agent, 0 if inside.
    keypoints (n_agents, 2 or 3, n_kp); half a number or one per keypoint, (n_kp,). """
    ex = np.abs(keypoints[:, :2, :]) - np.asarray(half, float)
    ex = np.where(np.isfinite(ex), ex, -np.inf)
    return np.maximum(0., ex.max(axis=(1, 2)))


def _wall_shift(keypoints: np.ndarray, half) -> np.ndarray:
    """ The (dx, dy) per agent that moves every keypoint inside |x|, |y| <= half (a number or one per keypoint):
    (n_agents, 2). A body that cannot fit is moved as far as the tighter side needs. """
    h = np.asarray(half, float)
    xy = np.where(np.isfinite(keypoints[:, :2, :]), keypoints[:, :2, :], np.nan)
    with np.errstate(all='ignore'):
        down = np.nanmin(h - xy, axis=-1)          # most negative: how far the farthest keypoint is past +half
        up = np.nanmax(-h - xy, axis=-1)           # most positive: how far past -half
    shift = np.minimum(0., np.nan_to_num(down)) + np.maximum(0., np.nan_to_num(up))
    return shift


def simulate(
    dataset: Dataset,
    model: TransformerModel,
    track: Data,  # TODO: embed this in dataset?
    pose: Data,  # TODO: embed this in dataset?
    identities: np.ndarray,  # TODO: embed this in dataset?
    track_len: int = 1000,
    burn_in: int = 200,
    max_contextl: int = 512,
    agent_ids: list = None,
    start_frame: int = 1000,
    transformed_cache: np.ndarray = None,
    sanity_check_gt_labels: bool = False,
    arena_bounds: np.ndarray | None = None,
    floor_z: float | None = None,
    floor_pose_index: int | None = None,
    wall_half: float | None = None,
    wall_mode: str = 'project',
    wall_tries: int = 10,
    wall_stats: dict | None = None,
    vocal=None,
) -> tuple[np.ndarray, np.ndarray]:
    """ Simulates an agent given model and some initialization.

    Args:
        dataset: Dataset that defines which operations need to be applied to the data, also used for burn-in.
        model: Transformer model used for predicting future motion.
        track: Track array corresponding to dataset (used for ground truth comparison). TODO: Can we make this optional?
        pose: Pose array corresponding to dataset (used for ground truth comparison). TODO: Can we make this optional?
        identities: Maps frame and agent id to a unique individual id. Corresponds to dataset.
        track_len: How long the total track should be after simulation (including burnin).
        burn_in: How many frames to use for the initialization.
        max_contextl: Max number of frames to feed as input to the model. If None, uses the full history.
        agent_ids: Which agents to simulate. If None, simulates all the agents.
        transformed_cache: A cache for the model hidden state output, shape n_agents, n_frames, n_layers, d_model.
        start_frame: First frame of the burn-in. The returned tracks cover frames
            [start_frame, start_frame + track_len); their first burn_in frames are real data, and
            prediction starts at frame start_frame + burn_in.
        arena_bounds: For animals whose sensory features depend on an arena that varies, such as the mice's,
            the arena at each frame of track, (n_frames, 4), as the animal's make_dataset returns it.  None for
            animals with a fixed arena, such as the flies.
        floor_z: labmouse, 3-D keypoints (D-46 lane (f)): a floor height; a rolled-out body with a keypoint below it is
            lifted (every keypoint, and the pose feature floor_pose_index, the root height) until its lowest keypoint
            is on it.  None (default): no floor.
        floor_pose_index: the pose feature that holds the root height, for floor_z.
        wall_half: labmouse (square arena centred on 0): a wall at |x| = |y| = wall_half (cm) that no simulated keypoint
            may pass; a number, or one per keypoint (n_kp,) (e.g. the real envelope: the nose reaches farther than the
            Trunk).  None (default): no wall, as trained.  Pose features 0 and 1 must be the root's world x, y.
        wall_mode: what happens to a step that puts a keypoint past the wall.  'project': the body is moved back
            (every keypoint and the root by the same shift along x and/or y), and the previous-movement input fed back
            is the step actually taken.  'resample': the model's output is drawn again (model.output and the inverse
            operations, so discrete bins and an autoregressive decoder are resampled), up to wall_tries times, keeping
            the draw with the smallest excess; a draw still past the wall is then projected.
        wall_tries: draws per frame for wall_mode 'resample'.
        wall_stats: if a dict, filled with counts: 'frames' (agent-frames simulated), 'violations' (agent-frames whose
            first draw passed the wall), 'resampled_ok' (fixed by a redraw), 'projected' (moved back).

    vocal: labmouse models with calls (apf.vocal): an apf.vocal.Sim for this rollout.  Its channels are appended
            to the model input (real calls during the burn-in), every simulated agent's next-frame call is sampled
            from the model's vocal head and fed back; the Sim lists the sampled calls afterwards.  None (default):
            a model without calls.

    Returns:
        gt_track: ground truth 2d track at each frame. Used for first burn_in frames.
        pred_track: 2d track at each frame based on open loop simulation.
    """
    if agent_ids is None:
        n_agents = track.array.shape[0]
        agent_ids = np.arange(n_agents)
    n_sim_agents = len(agent_ids)

    # Extract ground truth
    gt_input = []
    gt_labels = []
    gt_labels_discrete = []
    agent_identities = []
    for agent_idx in agent_ids:
        # Get data input chunk for this agent
        gt_chunk = dataset.get_chunk(start_frame=start_frame, duration=track_len, agent_id=agent_idx)
        gt_input.append(gt_chunk['input'])
        if 'labels' in gt_chunk:
            gt_labels.append(gt_chunk['labels'])
        if 'labels_discrete' in gt_chunk:
            gt_labels_discrete.append(gt_chunk['labels_discrete'])
        # Get agent identity (to be used for inverting pose which requires agent scale)
        agent_identity = np.unique(identities[start_frame:start_frame + track_len, agent_idx])
        assert len(agent_identity) == 1, f"Too many individual ids: {agent_identity}"
        agent_identities.append(agent_identity[0])
    gt_input = np.array(gt_input)
    gt_labels = np.array(gt_labels)
    gt_labels_discrete = np.array(gt_labels_discrete)
    gt_track = track.array[:, start_frame:start_frame + track_len]
    gt_pose = pose.array[:, start_frame:start_frame + track_len]

    # Initialize model input
    device = next(model.parameters()).device
    d_pose_in = gt_input.shape[-1]
    model_input = torch.zeros((n_sim_agents, track_len, d_pose_in + (vocal.n_in if vocal is not None else 0)))
    curr_frame = burn_in
    model_input[:, :curr_frame, :d_pose_in] = torch.from_numpy(gt_input[:, :curr_frame])
    if vocal is not None:
        model_input[:, :curr_frame, d_pose_in:] = torch.from_numpy(
            vocal.start(start_frame, track_len, burn_in, agent_ids))
    model_input = model_input.to(device)

    # Initialize tracks (set the future to nan for all agents to be simulated)
    pred_track = copy.deepcopy(gt_track)
    pred_track[agent_ids, curr_frame + 1:] = np.nan
    pred_pose = copy.deepcopy(gt_pose)
    pred_pose[agent_ids, curr_frame + 1:] = np.nan

    return_hidden = transformed_cache is not None

    masksizeprev = 0
    model.eval()
    for curr_frame in trange(curr_frame, track_len, desc='Simulating', leave=False):
        # Make a motion prediction
        frame0 = 0
        if max_contextl is not None:
            frame0 = max(0, curr_frame - max_contextl)

        masksize = curr_frame - frame0
        if masksize != masksizeprev:
            mask = torch.nn.Transformer.generate_square_subsequent_mask(masksize, device=device)
            masksizeprev = masksize

        # Apply model to previous frames
        if sanity_check_gt_labels:
            pred = {}
            if 'labels' in gt_chunk:
                pred['continuous'] = torch.from_numpy(gt_labels[:, frame0:curr_frame]).to(device)
            if 'labels_discrete' in gt_chunk:
                pred['discrete'] = torch.from_numpy(gt_labels_discrete[:, frame0:curr_frame]).to(device)
        else:
            with torch.no_grad():
                curr_input = model_input[:, frame0:curr_frame, :]
                pred = model.output(curr_input, mask=mask, is_causal=True, return_hidden=return_hidden)

        if return_hidden:
            for layer_id, out in enumerate(pred['hidden']):
                transformed_cache[layer_id, agent_ids, start_frame+curr_frame-1, :] = out[:, -1]

        # the calls of curr_frame are sampled from this first prediction (a wall resample redraws the movement only)
        vocal_logits = pred['vocal'][:, -1].float().cpu().numpy() if vocal is not None and 'vocal' in pred else None

        def _advance(pred):
            """ pred -> (velocity (A, 2, F), new_pose (A, F), keypoints), for curr_frame; None on a NaN pose. """
            # Extract velocity from the prediction
            proc_velocity = dataset.split_output_by_names(pred)['velocity'][:, -1:, :]

            # Invert preprocessing operations to obtain raw velocity
            velocity_operations = dataset.labels['velocity'].operations
            preproc_opers = get_post_operations(velocity_operations, 'velocity')
            velocity = apply_inverse_operations(proc_velocity, preproc_opers)

            # Apply velocity to current pose
            curr_pose = pred_pose[agent_ids, curr_frame - 1]
            velocity_op = get_operation(velocity_operations, 'velocity')
            velocity = np.concatenate([velocity, np.zeros_like(velocity)], axis=1)

            new_pose = velocity_op.invert(velocity, x0=curr_pose)[:, -1, :]
            # a pose operation may keep the rolled-out pose in range (labmouse mousellm.anatomy.AnatomicalPose clips the
            # joint angles to the data's range)
            pose_op = get_operation(velocity_operations, 'pose')
            if hasattr(pose_op, 'constrain'):
                new_pose = pose_op.constrain(new_pose)
            pred_pose[agent_ids, curr_frame] = new_pose
            # a label that is not a change (labmouse VelocityNextPose) is fed back as the change it implies, as the
            # previous-movement input was in training
            if hasattr(velocity_op, 'input_velocity'):
                velocity = velocity_op.input_velocity(velocity, curr_pose)
            
            if np.isnan(new_pose).sum() > 0:
                return None

            # Map pose to keypoints
            pose_op = get_operation(velocity_operations, 'pose')
            if pose_op is None:
                keypoints = pred_pose[agent_ids, curr_frame, :]
            else:
                if isinstance(pose_op, BodyCentricKP) or isinstance(pose_op, RawKP):
                    keypoints = pose_op.invert(pred_pose[agent_ids, curr_frame:curr_frame+1, :])[:, 0]
                else:
                    keypoints = pose_op.invert(pred_pose[agent_ids, curr_frame, :], agent_identities)
            if floor_z is not None and keypoints.ndim == 3 and keypoints.shape[-2] == 3:
                lift = np.maximum(0., floor_z - np.nanmin(keypoints[:, 2, :], axis=-1))      # (n_sim_agents,)
                if np.any(lift > 0):
                    keypoints = keypoints.copy()
                    keypoints[:, 2, :] += lift[:, None]
                    if floor_pose_index is not None:
                        pred_pose[agent_ids, curr_frame, floor_pose_index] += lift
                        new_pose = pred_pose[agent_ids, curr_frame].copy()
            return velocity, new_pose, keypoints

        out = _advance(pred)
        if out is None:
            LOG.error(f"Predicted pose contains a NaN, aborting at frame {curr_frame}.")
            break
        velocity, new_pose, keypoints = out
        if wall_half is not None:
            excess = _wall_excess(keypoints, wall_half)                      # (A,)
            bad = excess > 0
            if wall_stats is not None:
                for key in ('frames', 'violations', 'resampled_ok', 'projected'):
                    wall_stats.setdefault(key, 0)
                wall_stats['frames'] += len(excess)
                wall_stats['violations'] += int(bad.sum())
            if wall_mode == 'resample' and bad.any() and not sanity_check_gt_labels:
                first_bad = bad.copy()
                for _ in range(wall_tries):
                    with torch.no_grad():
                        pred2 = model.output(model_input[:, frame0:curr_frame, :], mask=mask, is_causal=True)
                    out2 = _advance(pred2)
                    if out2 is None:
                        continue
                    ex2 = _wall_excess(out2[2], wall_half)
                    better = bad & (ex2 < excess)
                    if better.any():
                        velocity = velocity.copy(); new_pose = new_pose.copy(); keypoints = keypoints.copy()
                        velocity[better] = out2[0][better]
                        new_pose[better] = out2[1][better]
                        keypoints[better] = out2[2][better]
                        excess = np.where(better, ex2, excess)
                        bad = excess > 0
                    if not bad.any():
                        break
                if wall_stats is not None:
                    wall_stats['resampled_ok'] += int((first_bad & ~bad).sum())
            elif wall_mode not in ('project', 'resample'):
                raise ValueError(f'wall_mode {wall_mode!r}: project or resample')
            if bad.any():
                shift = _wall_shift(keypoints, wall_half)                    # (A, 2)
                keypoints = keypoints.copy(); new_pose = new_pose.copy()
                keypoints[:, 0, :] += shift[:, 0, None]
                keypoints[:, 1, :] += shift[:, 1, None]
                new_pose[:, :2] += shift
                # the previous-movement input is the step actually taken
                curr_pose = pred_pose[agent_ids, curr_frame - 1]
                velocity_op = get_operation(dataset.labels['velocity'].operations, 'velocity')
                if not hasattr(velocity_op, 'input_velocity'):
                    taken = velocity_op.apply(np.stack([curr_pose, new_pose], axis=1))[:, :1]
                    velocity = velocity.copy()
                    velocity[bad, :1] = taken[bad]
                if wall_stats is not None:
                    wall_stats['projected'] += int(bad.sum())
        pred_pose[agent_ids, curr_frame] = new_pose
        pred_track[agent_ids, curr_frame] = keypoints

        # Compute sensory information
        sensory_op = get_operation(dataset.inputs['sensory'].operations, 'sensory')
        if arena_bounds is None:
            sensory = sensory_op.apply(pred_track[:, curr_frame:curr_frame+1])
        else:
            frame = start_frame + curr_frame
            sensory = sensory_op.apply(pred_track[:, curr_frame:curr_frame+1],
                                       arena_bounds=arena_bounds[frame:frame+1])

        # Assemble inputs and apply the same preproc operations to the data as the training data
        inputs = {'velocity': velocity[:, :1, :],
                  'pose': pred_pose[agent_ids, None, curr_frame],
                  'sensory': sensory[agent_ids]
                  }
        # inputs that do not depend on the simulated motion (labmouse 'context': sex), as in the data, already
        # processed (all their operations recorded as applied)
        for key, data in dataset.inputs.items():
            if key not in inputs:
                inputs[key] = Data(key, data.array[agent_ids, start_frame + curr_frame][:, None],
                                   list(data.operations))
        inputs_proc = apply_opers_from_data(dataset.inputs, inputs)
        # an input passed as Data (the 'context' group above) comes back as Data
        inputs_proc = {k: (v.array if isinstance(v, Data) else v) for k, v in inputs_proc.items()}
        curr_in = np.concatenate(list(inputs_proc.values()), axis=-1)

        curr_in = curr_in[:, 0, :].astype(np.float32)
        if vocal is not None:
            curr_in = np.concatenate([curr_in, vocal.step(curr_frame, vocal_logits)], axis=-1)
        model_input[:, curr_frame, :] = torch.from_numpy(curr_in).to(device)

    return gt_track, pred_track
