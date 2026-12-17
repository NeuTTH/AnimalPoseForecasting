"""Pose and sensory features of the MABe22 mice, computed from keypoints.

Keypoint arrays here are (n_agents, n_frames, 2, n_keypoints), the layout of the 'keypoints' Data in
experiments/mouse.py, with positions in cm.  The arena's walls are an axis-aligned box per frame,
(x0, x1, y0, y1) in cm, which mousellm/arena.py estimates for each sequence.
"""
import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import mousellm.config as C
from apf.utils import modrange, rotate_2d_points
from mousellm.config import SENSORY_PARAMS, BODY_LENGTH_CM

# compute_sensory computes this many frames at a time
SENSORY_CHUNK_N_FRAMES = 100000
# and this many chunks at once, in threads (numpy releases the GIL in its array operations): the environment
# variable APF_SENSORY_THREADS, else 8.  The features do not depend on it.
SENSORY_THREADS = int(os.environ.get('APF_SENSORY_THREADS', 8))


def body_centric_kp(Xkp: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centers keypoints on the center keypoint and rotates them so that the mouse points along +y.

    Args:
        Xkp: (n_agents, n_frames, 2, n_keypoints) keypoint positions.

    Returns:
        Xn: (n_agents, n_frames, 2, n_keypoints) keypoints in the mouse's frame.
        origin: (n_agents, n_frames, 2) position of the center keypoint.
        theta: (n_agents, n_frames) orientation, the angle of the tail base to neck vector minus pi/2, as
            for the flies.
    """
    origin = Xkp[..., C.kporigin]
    vec = Xkp[..., C.kpheading_front] - Xkp[..., C.kpheading_back]
    theta = modrange(np.arctan2(vec[..., 1], vec[..., 0]) - np.pi / 2, -np.pi, np.pi)
    # rotate_2d_points takes points on axis 0 and (x, y) on axis 1
    Xc = np.moveaxis(Xkp - origin[..., None], -1, 0)                   # (n_keypoints, n_agents, n_frames, 2)
    Xn = rotate_2d_points(np.moveaxis(Xc, -1, 1), theta)               # (n_keypoints, 2, n_agents, n_frames)
    return np.moveaxis(Xn, (0, 1), (-1, -2)), origin, theta


def body_centric_kp_to_pose(Xkp: np.ndarray) -> np.ndarray:
    """Pose features from keypoints: origin x and y, orientation, then the body-frame x and y of every
    keypoint but the origin one (mousellm.config.posenames).

    Args:
        Xkp: (n_agents, n_frames, 2, n_keypoints) keypoint positions.

    Returns:
        pose: (n_agents, n_frames, n_pose_features)
    """
    Xn, origin, theta = body_centric_kp(Xkp)
    # (n_agents, n_frames, n_relative_keypoints, 2), flattened to x, y per keypoint
    relative = np.swapaxes(Xn[..., C.kprelative], -1, -2).reshape(Xn.shape[:2] + (-1,))
    return np.concatenate([origin, theta[..., None], relative], axis=-1)


def rearing_features(Xkp: np.ndarray) -> np.ndarray:
    """labmouse D-44: body pitch (radians: the tail base -> neck vector above the floor plane) and nose height (cm),
    (n_agents, n_frames, 2), from (n_agents, n_frames, 3, n_keypoints) keypoints whose third coordinate is the height."""
    b = Xkp[..., C.kpheading_front] - Xkp[..., C.kpheading_back]                # (..., 3)
    pitch = np.arctan2(b[..., 2], np.sqrt(b[..., 0] ** 2 + b[..., 1] ** 2))
    return np.stack([pitch, Xkp[..., 2, C.keypointnames.index('nose')]], axis=-1)


def pose_to_kp(pose: np.ndarray) -> np.ndarray:
    """Inverse of body_centric_kp_to_pose.

    Args:
        pose: (..., n_pose_features)

    Returns:
        Xkp: (..., 2, n_keypoints) keypoint positions.
    """
    origin = pose[..., :2]
    theta = pose[..., 2]
    relative = pose[..., 3:].reshape(pose.shape[:-1] + (len(C.kprelative), 2))
    Xn = np.zeros(pose.shape[:-1] + (len(C.kprelative) + 1, 2), dtype=pose.dtype)
    Xn[..., C.kprelative, :] = relative
    # rotate by -theta: rotate_2d_points takes points on axis 0 and (x, y) on axis 1
    Xr = rotate_2d_points(np.moveaxis(Xn, (-2, -1), (0, 1)), -theta)
    return np.moveaxis(Xr, (0, 1), (-1, -2)) + origin[..., None]


def compute_othermice_vision(head: np.ndarray, theta: np.ndarray, Xvision_other: np.ndarray) -> np.ndarray:
    """How near the other mice look in each direction, from one mouse's head.

    Each other mouse covers the direction bins between the leftmost and rightmost of its vision keypoints,
    as seen from the head, and its distance there is the distance to its nearest vision keypoint.  The
    feature is 1 - min(1, mult * d ** exp), where d is the nearest other mouse's distance in that bin: 0
    for nothing in view, and nearer 1 for nearer mice.

    Args:
        head: (n_frames, 2) head position.
        theta: (n_frames,) heading angle, the direction the mouse faces.
        Xvision_other: (n_frames, 2, n_vision_keypoints, n_other) vision keypoints of the other mice.  An
            untracked mouse is NaN and is out of view.

    Returns:
        vision: (n_oma, n_frames)
    """
    n_oma = SENSORY_PARAMS['n_oma']
    step = 2. * np.pi / n_oma
    d = Xvision_other - head[:, :, None, None]                          # (n_frames, 2, n_kp, n_other)
    dist = np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2)                         # (n_frames, n_kp, n_other)
    angle = np.arctan2(d[:, 1], d[:, 0]) - theta[:, None, None]
    # angles relative to the direction of the mouse's nearest keypoint, so that a mouse spanning the
    # direction behind (-pi = pi) doesn't wrap
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        mind = np.nanmin(dist, axis=1)                                  # (n_frames, n_other)
        inearest = np.nanargmin(np.where(np.isnan(dist), np.inf, dist), axis=1)
    anglenearest = np.take_along_axis(angle, inearest[:, None], axis=1)
    rel = modrange(angle - anglenearest, -np.pi, np.pi)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        lo = modrange(anglenearest[:, 0] + np.nanmin(rel, axis=1), -np.pi, np.pi)
        hi = modrange(anglenearest[:, 0] + np.nanmax(rel, axis=1), -np.pi, np.pi)
    blo = np.floor((lo + np.pi) / step)
    bhi = np.floor((hi + np.pi) / step)
    # bin b is covered if it's within (bhi - blo) mod n_oma bins after blo
    bins = np.arange(n_oma)[:, None, None]
    covered = np.mod(bins - blo[None], n_oma) <= np.mod(bhi - blo, n_oma)[None]
    covered &= ~np.isnan(mind)[None]
    nearest = np.where(covered, mind[None], np.inf).min(axis=-1)          # (n_oma, n_frames)
    return 1. - np.minimum(1., SENSORY_PARAMS['othermice_vision_mult'] *
                           nearest ** SENSORY_PARAMS['othermice_vision_exp'])


def compute_othermice_touch(Xtouch: np.ndarray, Xtouch_other: np.ndarray) -> np.ndarray:
    """How near each of one mouse's touch keypoints is to each touch keypoint of the nearest other mouse.

    The feature is 1 - min(1, mult * d ** exp), with d the distance: 0 beyond about a body length.

    Args:
        Xtouch: (n_frames, 2, n_touch) the mouse's touch keypoints.
        Xtouch_other: (n_frames, 2, n_touch_other, n_other) the other mice's touch keypoints.  An untracked
            mouse is NaN and is out of reach.

    Returns:
        touch: (n_touch * n_touch_other, n_frames), touch keypoint major.
    """
    d = Xtouch[:, :, :, None, None] - Xtouch_other[:, :, None]          # (n_frames, 2, n_touch, n_touch_other, n_other)
    dist = np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2)
    dist = np.where(np.isnan(dist), np.inf, dist).min(axis=-1)          # (n_frames, n_touch, n_touch_other)
    touch = 1. - np.minimum(1., SENSORY_PARAMS['othermice_touch_mult'] * dist ** SENSORY_PARAMS['othermice_touch_exp'])
    return touch.reshape((touch.shape[0], -1)).T


def compute_wall_vision(head: np.ndarray, theta: np.ndarray, arena_bounds: np.ndarray) -> np.ndarray:
    """How near the arena walls look in each direction, from one mouse's head, in the direction bins of
    compute_othermice_vision.

    A bin's distance is the shortest distance from the head to a wall within the bin's 360 / n_oma degrees of
    directions.  For a wall with perpendicular distance D, seen at angles phi from its normal, that is D /
    max(cos(phi)) over the bin: D if the normal is in the bin, else at the bin's edge nearer the normal.  A
    head past a wall, as a simulated mouse's can be, is moved onto it first, so the bins facing that wall see
    it at distance 0.  The feature is 1 - min(1, mult * d ** exp), as for the other mice, with
    SENSORY_PARAMS['wall_vision_mult'] and ['wall_vision_exp'].

    Args:
        head: (n_frames, 2) head position.
        theta: (n_frames,) heading angle, the direction the mouse faces.
        arena_bounds: (n_frames, 4) the arena walls, (x0, x1, y0, y1).

    Returns:
        vision: (n_oma, n_frames)
    """
    n_oma = SENSORY_PARAMS['n_oma']
    step = 2. * np.pi / n_oma
    x0, x1, y0, y1 = arena_bounds.T
    hx = np.clip(head[:, 0], x0, x1)
    hy = np.clip(head[:, 1], y0, y1)
    # each wall's perpendicular distance and the direction of its normal, away from the arena's inside
    wall_dist = np.stack([x1 - hx, hx - x0, y1 - hy, hy - y0])             # (4, n_frames)
    wall_normal = np.array([0., np.pi, np.pi / 2, -np.pi / 2])
    # bin b covers the directions theta - pi + [b, b + 1) * step
    lo = theta[None] - np.pi + np.arange(n_oma)[:, None] * step            # (n_oma, n_frames)
    lo = lo[None] - wall_normal[:, None, None]                              # (4, n_oma, n_frames), from each normal
    normal_in_bin = np.mod(-lo, 2. * np.pi) < step
    max_cos = np.where(normal_in_bin, 1., np.maximum(np.cos(lo), np.cos(lo + step)))
    # a bin only grazing a wall, at an edge parallel to it, doesn't see it, though rounding leaves its cos > 0
    sees = max_cos > 1e-9
    dist = np.where(sees, wall_dist[:, None] / np.where(sees, max_cos, 1.), np.inf).min(axis=0)
    return 1. - np.minimum(1., SENSORY_PARAMS['wall_vision_mult'] * dist ** SENSORY_PARAMS['wall_vision_exp'])


def compute_wall_touch(X: np.ndarray, arena_bounds: np.ndarray) -> np.ndarray:
    """ Touch of the arena walls by each keypoint: clip(1 - d / BODY_LENGTH_CM, 0, 2), d the keypoint's signed
    distance to the nearest wall (negative outside the box).

    Args:
        X: (n_frames, 2, n_keypoints) one mouse's keypoints.
        arena_bounds: (n_frames, 4) the arena walls, (x0, x1, y0, y1).

    Returns:
        (n_keypoints, n_frames)
    """
    x, y = X[:, 0], X[:, 1]                                            # (n_frames, n_keypoints)
    x0, x1, y0, y1 = (arena_bounds[:, i:i + 1] for i in range(4))
    d = np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - y0, y1 - y))
    return np.clip(1. - d / BODY_LENGTH_CM, 0., 2.).T


def _head_end(X: np.ndarray) -> np.ndarray:
    """(..., 2, n_keypoints) -> (..., 2): the head point, between the ears, or the Head node (D-47 (b))."""
    if 'left_ear' in C.keypointnames:
        return X[..., [C.keypointnames.index('left_ear'), C.keypointnames.index('right_ear')]].mean(axis=-1)
    return X[..., C.keypointnames.index('head')]


def _kp(X: np.ndarray, name: str) -> np.ndarray:
    return X[..., C.keypointnames.index(name)]


def nearest_on_polyline(p: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """The nearest point to p (n, 2) on the polyline through nodes (n, 2, k), (n, 2)."""
    best, bestd = None, None
    for j in range(nodes.shape[-1] - 1):
        a, b = nodes[..., j], nodes[..., j + 1]
        ab = b - a
        with np.errstate(invalid='ignore', divide='ignore'):
            t = np.clip(((p - a) * ab).sum(-1) / (ab * ab).sum(-1), 0., 1.)
        t = np.where(np.isfinite(t), t, 0.)
        q = a + t[:, None] * ab
        d = np.linalg.norm(q - p, axis=-1)
        if best is None:
            best, bestd = q, d
        else:
            closer = d < bestd
            best = np.where(closer[:, None], q, best)
            bestd = np.where(closer, d, bestd)
    return best


def _in_view_frame(v: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """v (n, 2) world vectors -> their length and their unit (x, y) in the view frame (x ahead, y to the left)."""
    d = np.linalg.norm(v, axis=-1)
    a = np.arctan2(v[:, 1], v[:, 0]) - theta
    return d, np.stack([np.cos(a), np.sin(a)])


def compute_snout(nose: np.ndarray, theta: np.ndarray, other: np.ndarray) -> np.ndarray:
    """What the vibrissae around the nose feel of the partner: for its nose, its head (between the ears, or the Head
    node), the nearest point of its body axis (neck - Trunk - tail base) and its tail base (the anogenital region),
    g = max(0, 1 - d / snout_range_cm) and g times the unit direction from the nose in the view frame (x ahead,
    y to the left).  0 beyond the range and for an untracked partner.

    Args:
        nose: (n, 2) the mouse's nose.  theta: (n,) its view direction.  other: (n, 2, n_keypoints) the partner.

    Returns:
        (12, n): per part (nose, head, body, rear): g, g * x, g * y.
    """
    axis = other[..., [C.keypointnames.index(k) for k in ('neck', 'center', 'tail_base')]]
    parts = [_kp(other, 'nose'), _head_end(other), nearest_on_polyline(nose, axis), _kp(other, 'tail_base')]
    out = []
    for q in parts:
        d, u = _in_view_frame(q - nose, theta)
        g = np.clip(1. - d / SENSORY_PARAMS['snout_range_cm'], 0., 1.)
        g = np.where(np.isfinite(g), g, 0.)
        out += [g, g * np.nan_to_num(u[0]), g * np.nan_to_num(u[1])]
    return np.stack(out)


def compute_odor(nose: np.ndarray, theta: np.ndarray, other: np.ndarray) -> np.ndarray:
    """The partner's face (nose) and anogenital region (tail base) as odour sources sampled at the nose:
    concentration c = exp(-d / odor_length_cm) and c times the unit direction to the source in the view frame (the
    direction a sniffing mouse gets from comparing its nostrils and successive sniffs).  0 for an untracked partner.

    Returns:
        (6, n): per source (face, rear): c, c * x, c * y.
    """
    out = []
    for q in (_kp(other, 'nose'), _kp(other, 'tail_base')):
        d, u = _in_view_frame(q - nose, theta)
        c = np.exp(-d / SENSORY_PARAMS['odor_length_cm'])
        c = np.where(np.isfinite(c), c, 0.)
        out += [c, c * np.nan_to_num(u[0]), c * np.nan_to_num(u[1])]
    return np.stack(out)


def compute_partner_pose(head: np.ndarray, theta: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Which way the partner faces, as far as it is seen: v times its heading (tail base -> neck) relative to the
    view direction, (cos, sin), and v times how directly its head points at this mouse's head (cos of the angle
    between its head axis and the direction from its nose to this head; 1 looking straight at it).  v is the
    partner's vision value (1 - min(1, mult * d ** exp), d the distance from the head to its nearest vision
    keypoint), and 0 when the direction to its Trunk is outside the field of view, or it is untracked.

    Returns:
        (3, n)
    """
    vis_kp = other[..., C.kpvision_other]
    dmin = np.nanmin(np.linalg.norm(vis_kp - head[..., None], axis=1), axis=-1) if np.isfinite(vis_kp).any() \
        else np.full(len(head), np.nan)
    v = 1. - np.minimum(1., SENSORY_PARAMS['othermice_vision_mult'] * dmin ** SENSORY_PARAMS['othermice_vision_exp'])
    _, uc = _in_view_frame(_kp(other, 'center') - head, theta)
    bearing = np.degrees(np.abs(np.arctan2(uc[1], uc[0])))
    v = np.where(np.isfinite(v) & (bearing <= SENSORY_PARAMS['vision_fov_deg'] / 2.), v, 0.)
    _, uh = _in_view_frame(_kp(other, 'neck') - _kp(other, 'tail_base'), theta)
    ohead = _kp(other, 'nose') - _head_end(other)
    tome = head - _kp(other, 'nose')
    with np.errstate(invalid='ignore', divide='ignore'):
        facing = (ohead * tome).sum(-1) / (np.linalg.norm(ohead, axis=-1) * np.linalg.norm(tome, axis=-1))
    return np.stack([v * np.nan_to_num(uh[0]), v * np.nan_to_num(uh[1]), v * np.nan_to_num(facing)])


SOCIAL_FUNCTIONS = {'snout': compute_snout, 'odor': compute_odor, 'partner_pose': compute_partner_pose}


def nearest_other(main: np.ndarray, other: np.ndarray) -> np.ndarray:
    """main (n, 2, k), other (n, 2, k, n_other) -> the other mouse whose Trunk is nearest, (n, 2, k)."""
    if other.shape[-1] == 1:
        return other[..., 0]
    c = C.keypointnames.index('center')
    d = np.linalg.norm(other[:, :, c] - main[:, :, c, None], axis=1)              # (n, n_other)
    i = np.argmin(np.where(np.isfinite(d), d, np.inf), axis=-1)
    return np.take_along_axis(other, i[:, None, None, None], axis=-1)[..., 0]


def get_sensory_feature_idx() -> dict[str, list[int]]:
    """ The [start, end) feature indices of each kind of sensory feature compute_sensory returns.  The two visions
    have one feature per direction bin inside the field of view (mousellm.config.vision_bins). """
    n_vision = len(C.vision_bins())
    n_touch = len(C.kptouch) * len(C.kptouch_other)
    idx = {'othermice_vision': [0, n_vision], 'othermice_touch': [n_vision, n_vision + n_touch],
           'wall_vision': [n_vision + n_touch, 2 * n_vision + n_touch]}
    n = 2 * n_vision + n_touch
    if SENSORY_PARAMS.get('wall_touch'):
        idx['wall_touch'] = [n, n + len(C.keypointnames)]
        n += len(C.keypointnames)
    # labmouse social inputs, each its own group (and so its own embedding), after the others
    if SENSORY_PARAMS.get('partner_vision_parts'):
        idx['othermice_vision_head'] = [n, n + n_vision]
        n += n_vision
    for g in SENSORY_PARAMS.get('social_inputs') or []:
        idx[g] = [n, n + C.SOCIAL_GROUPS[g]]
        n += C.SOCIAL_GROUPS[g]
    return idx


def view_direction(main: np.ndarray) -> np.ndarray:
    """ The direction one mouse looks, (n_frames,) radians: the body axis (tail base to neck) or, with
    SENSORY_PARAMS['vision_heading'] 'head', the head axis (the ears' midpoint to the nose, or the Head node to the
    nose when the ears are not modeled).

    Args:
        main: (n_frames, 2, n_keypoints) the mouse's keypoints.
    """
    if SENSORY_PARAMS.get('vision_heading', 'body') == 'head':
        if 'left_ear' in C.keypointnames:
            back = main[..., [C.keypointnames.index('left_ear'), C.keypointnames.index('right_ear')]].mean(axis=-1)
        else:                                       # D-47 (b): the Head node in place of the ears
            back = main[..., C.keypointnames.index('head')]
        v = main[..., C.keypointnames.index('nose')] - back
        return np.arctan2(v[:, 1], v[:, 0])
    _, _, theta = body_centric_kp(main[None])
    return theta[0] + np.pi / 2


def compute_sensory(Xkp: np.ndarray, mousenum: int, arena_bounds: np.ndarray,
                    isdata: np.ndarray | None = None) -> np.ndarray:
    """Sensory features of one mouse: vision of the other mice, touch of the other mice, then vision of the
    arena walls (and touch of the walls, if SENSORY_PARAMS['wall_touch']).  Vision is from the head, along
    view_direction, in the direction bins inside the field of view.

    Args:
        Xkp: (n_agents, n_frames, 2, n_keypoints) keypoint positions of all the mice.
        mousenum: index of the mouse to compute the features of.
        arena_bounds: (n_frames, 4) the arena walls at each frame, (x0, x1, y0, y1).
        isdata: (n_frames,) whether the mouse has data at each frame.  Other frames are NaN.  None for all.

    Returns:
        sensory: (n_frames, n_sensory_features), with the features in get_sensory_feature_idx order.
    """
    n_frames = Xkp.shape[1]
    idx = get_sensory_feature_idx()
    n_sensory = max(v[1] for v in idx.values())
    sensory = np.full((n_frames, n_sensory), np.nan)
    if isdata is None:
        isdata = np.ones(n_frames, dtype=bool)
    if not np.any(isdata):
        return sensory
    sv = idx['othermice_vision']
    st = idx['othermice_touch']
    sw = idx['wall_vision']
    bins = C.vision_bins()
    frames = np.nonzero(isdata)[0]

    def chunk(i0):
        framescurr = frames[i0:i0 + SENSORY_CHUNK_N_FRAMES]
        X = Xkp[:, framescurr]                                          # (n_agents, n, 2, n_keypoints)
        main = X[mousenum]
        other = np.delete(X, mousenum, axis=0)
        if other.shape[0] == 0:
            # a mouse alone gets one untracked companion
            other = np.full((1,) + main.shape, np.nan)
        other = np.moveaxis(other, 0, -1)                               # (n, 2, n_keypoints, n_other)
        head = main[..., C.kphead].mean(axis=-1)
        facing = view_direction(main)
        vision = compute_othermice_vision(head, facing, other[:, :, C.kpvision_other])
        touch = compute_othermice_touch(main[..., C.kptouch], other[:, :, C.kptouch_other])
        walls = compute_wall_vision(head, facing, arena_bounds[framescurr])
        sensory[framescurr, sv[0]:sv[1]] = vision[bins].T
        sensory[framescurr, st[0]:st[1]] = touch.T
        sensory[framescurr, sw[0]:sw[1]] = walls[bins].T
        if 'wall_touch' in idx:
            wt = idx['wall_touch']
            sensory[framescurr, wt[0]:wt[1]] = compute_wall_touch(main, arena_bounds[framescurr]).T
        if 'othermice_vision_head' in idx:
            vh = idx['othermice_vision_head']
            ends = [C.keypointnames.index(k) for k in
                    (['nose', 'left_ear', 'right_ear'] if 'left_ear' in C.keypointnames else ['nose', 'head'])]
            sensory[framescurr, vh[0]:vh[1]] = compute_othermice_vision(head, facing, other[:, :, ends])[bins].T
        social = SENSORY_PARAMS.get('social_inputs') or []
        if social:
            partner = nearest_other(main, other)
            nose = main[..., C.keypointnames.index('nose')]
            for g in social:
                origin = head if g == 'partner_pose' else nose
                sensory[framescurr, idx[g][0]:idx[g][1]] = SOCIAL_FUNCTIONS[g](origin, facing, partner).T

    # in chunks of frames, since the intermediate arrays take a few kB per frame; chunks write disjoint rows
    starts = range(0, len(frames), SENSORY_CHUNK_N_FRAMES)
    if SENSORY_THREADS > 1 and len(starts) > 1:
        with ThreadPoolExecutor(min(SENSORY_THREADS, len(starts))) as ex:
            list(ex.map(chunk, starts))
    else:
        for i0 in starts:
            chunk(i0)
    return sensory
