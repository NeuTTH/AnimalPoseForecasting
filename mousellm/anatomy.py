"""labmouse: the anatomical pose (vocal_forecasting D-46 lane (f), D-47 (b)): rigid segments joined by joint angles.

Config 'pose_repr': 'anatomical' replaces the body-frame keypoints (experiments.mouse.BodyCentricKP) with these pose
features (mousellm.config.anatomical_posenames), computed from 3-D keypoints (x, y and height, cm):

| feature | definition | kind |
|---|---|---|
| center_x, center_y | Trunk ('center') position | global |
| orientation | pelvis heading (the 'bend' of the pelvis frame about the vertical) - pi/2, the convention of BodyCentricKP's
  orientation, so the labels' forward / sideways / turn mean what they mean there; with config 'anatomical_heading'
  'body', the body axis (tail base -> neck in the floor plane) - pi/2, exactly BodyCentricKP's | global, angle |
| root_yaw | only with 'anatomical_heading' 'body': the pelvis heading relative to the body axis | relative, angle |
| center_z | Trunk height above the floor | relative |
| root_pitch, root_roll | the pelvis frame's flexion (+ front down) and roll (+ left side up) | relative, angles |
| lumbar_bend, lumbar_flex, lumbar_roll | thorax relative to pelvis: about the pelvis's dorsal axis (+ front to the
  left), lateral axis (+ front dips), long axis (+ left side up) | relative, angles |
| cervical_bend, cervical_flex | skull relative to thorax: head yaw (+ nose to the left), head flexion (+ nose down);
  with the Head node, the Head -> nose direction is Ry(flex) Rz(bend) e_x in the thorax frame (head_angles) |
  relative, angles |
| cervical_roll | skull roll (+ left ear up); only when the skull is the ears' (no 'head' keypoint) | relative, angle |
| len_thorax | Trunk - neck distance (the spine compresses) | relative |
| len_skull | Head - nose distance (or ears' midpoint - nose) | relative |

Segments (frames: x forward, y to the animal's left, z = x cross y, dorsal): pelvis tail_base -> center with the
hindpaws ('Haunch' in the lab's names) across; thorax center -> neck with the forepaws ('Shoulder') across; skull Head ->
nose (D-47 (b); 2 angles, no roll) or, without a 'head' keypoint, the ears' midpoint -> nose with the ears across (3
angles).  Each joint is R_parent^T R_child = Rz(bend) Rx(roll) Ry(flex), MIMIC-MJX's hinge order (bending, rotation,
flexion), which keeps head flexion near 90 degrees away from the decomposition's singularity (roll +-90).

The keypoints are rebuilt from the angles and fixed offsets of each segment's keypoints in its own frame (`fit_offsets`),
one set per track id, the median over the id's frames (a body shape, not a movement); unknown ids use the median over
all ids.  The project's data_inventory/segments.py is the same geometry for the lab's 12 nodes with the ears.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

import mousellm.config as C
from apf.dataset import Operation
from apf.utils import modrange

LOG = logging.getLogger(__name__)


# ---------- rotations (radians) ----------
def _rz(a):
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)


def rot(bend, roll, flex):
    """Rz(bend) Rx(roll) Ry(flex), radians -> (..., 3, 3)."""
    return _rz(bend) @ _rx(roll) @ _ry(flex)


def unrot(R):
    """Inverse of rot: (..., 3, 3) -> bend, roll, flex in radians (singular only at roll +-pi/2)."""
    roll = np.arcsin(np.clip(R[..., 2, 1], -1, 1))
    flex = np.arctan2(-R[..., 2, 0], R[..., 2, 2])
    bend = np.arctan2(-R[..., 0, 1], R[..., 1, 1])
    return bend, roll, flex


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def frame(front, back, left, right):
    """Columns x (back -> front), y (right -> left, made orthogonal to x), z = x cross y: (..., 3, 3)."""
    x = _unit(front - back)
    y = left - right
    y = _unit(y - (y * x).sum(-1, keepdims=True) * x)
    return np.stack([x, y, np.cross(x, y)], axis=-1)


def _T(R):
    return np.swapaxes(R, -1, -2)


def _loc(R, v):
    """R^T v for (..., 3, 3) and (..., 3)."""
    return np.einsum('...ji,...j->...i', R, v)


def _glob(R, v):
    """R v for (..., 3, 3) and (..., 3) or (3,)."""
    return np.einsum('...ij,...j->...i', R, v)


def skull_mode() -> str:
    """'head' when the 'head' keypoint is modeled (D-47 (b)), else 'ears'."""
    return 'head' if 'head' in C.keypointnames else 'ears'


def offset_names() -> list[str]:
    """The per-identity offsets, in the order of the offsets arrays: pelvis (TTI, hindpaws) and thorax (forepaws) in
    their frames from the center; the skull's origin (Head, or the ears' midpoint) from the neck in the skull frame;
    with the ears, each ear from their midpoint in the skull frame."""
    names = ['tail_base', 'left_hindpaw', 'right_hindpaw', 'left_forepaw', 'right_forepaw', 'skull_from_neck']
    if skull_mode() == 'ears':
        names += ['left_ear', 'right_ear']
    return names


def _kp(Xkp: np.ndarray, name: str) -> np.ndarray:
    """(..., 3, K) -> (..., 3) of a modeled keypoint."""
    return Xkp[..., C.keypointnames.index(name)]


def head_angles(v):
    """The Head -> nose direction v (..., 3) (unit, in the thorax frame) -> (bend, flex), with v = Ry(flex) Rz(bend) e_x:
    flexion first, then the yaw about the flexed skull's own dorsal axis.  Singular only with the nose straight to the
    side (bend +-90 degrees); the bend-then-flex order would be singular with the nose straight down, which mice do
    (head flexion reaches 80 degrees)."""
    bend = np.arcsin(np.clip(v[..., 1], -1, 1))
    flex = np.arctan2(-v[..., 2], v[..., 0])
    return bend, flex


def head_rot(bend, flex):
    return _ry(flex) @ _rz(bend)


def frames(Xkp: np.ndarray):
    """(..., 3, K) keypoints -> pelvis, thorax, skull frames (..., 3, 3) and the skull's origin (..., 3)."""
    k = lambda n: _kp(Xkp, n)
    Rp = frame(k('center'), k('tail_base'), k('left_hindpaw'), k('right_hindpaw'))
    Rt = frame(k('neck'), k('center'), k('left_forepaw'), k('right_forepaw'))
    if skull_mode() == 'head':
        origin = k('head')
        # the skull's direction in the thorax frame (head_angles), no roll
        b, f = head_angles(_loc(Rt, _unit(k('nose') - origin)))
        Rs = Rt @ head_rot(b, f)
    else:
        origin = (k('left_ear') + k('right_ear')) / 2
        Rs = frame(k('nose'), origin, k('left_ear'), k('right_ear'))
    return Rp, Rt, Rs, origin


def decompose(Xkp: np.ndarray) -> np.ndarray:
    """(..., 3, K) keypoints -> (..., n_pose) anatomical pose (mousellm.config.posenames); NaN where a keypoint is."""
    Rp, Rt, Rs, origin = frames(Xkp)
    h, rr, rp = unrot(Rp)
    lb, lr, lf = unrot(_T(Rp) @ Rt)
    if skull_mode() == 'head':
        cb, cf = head_angles((_T(Rt) @ Rs)[..., :, 0])
        cr = np.zeros_like(cb)
    else:
        cb, cr, cf = unrot(_T(Rt) @ Rs)
    center = _kp(Xkp, 'center')
    if C.POSE_PARAMS.get('anatomical_heading', 'pelvis') == 'body':
        # the movement's frame is the body axis (tail base -> neck, in the floor plane), as BodyCentricKP's; the pelvis
        # heading is then a relative angle, root_yaw
        b = _kp(Xkp, 'neck') - _kp(Xkp, 'tail_base')
        theta = np.arctan2(b[..., 1], b[..., 0])
    else:
        theta = h
    out = {'center_x': center[..., 0], 'center_y': center[..., 1], 'orientation': modrange(theta - np.pi / 2, -np.pi, np.pi),
           'root_yaw': modrange(h - theta, -np.pi, np.pi),
           'center_z': center[..., 2], 'root_pitch': rp, 'root_roll': rr, 'lumbar_bend': lb, 'lumbar_flex': lf,
           'lumbar_roll': lr, 'cervical_bend': cb, 'cervical_flex': cf, 'cervical_roll': cr,
           'len_thorax': np.linalg.norm(_kp(Xkp, 'neck') - center, axis=-1),
           'len_skull': np.linalg.norm(_kp(Xkp, 'nose') - origin, axis=-1)}
    return np.stack([out[n] for n in C.posenames], axis=-1)


def local_offsets(Xkp: np.ndarray) -> np.ndarray:
    """(..., 3, K) -> (..., n_offsets, 3): each offset_names() point in its segment's frame, per frame."""
    Rp, Rt, Rs, origin = frames(Xkp)
    k = lambda n: _kp(Xkp, n)
    c = k('center')
    out = [_loc(Rp, k('tail_base') - c), _loc(Rp, k('left_hindpaw') - c), _loc(Rp, k('right_hindpaw') - c),
           _loc(Rt, k('left_forepaw') - c), _loc(Rt, k('right_forepaw') - c), _loc(Rs, origin - k('neck'))]
    if skull_mode() == 'ears':
        out += [_loc(Rs, k('left_ear') - origin), _loc(Rs, k('right_ear') - origin)]
    return np.stack(out, axis=-2)


def rebuild(pose: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """(..., n_pose) pose and (..., n_offsets, 3) (or (n_offsets, 3)) offsets -> (..., 3, K) keypoints in
    mousellm.config.keypointnames order."""
    p = {n: pose[..., i] for i, n in enumerate(C.posenames)}
    names = offset_names()
    off = lambda n: offsets[..., names.index(n), :]
    zero = np.zeros_like(p['center_x'])
    g = lambda n: p.get(n, zero)                     # features absent from the pose (anatomical_dims '2d') are 0
    Rp = rot(p['orientation'] + np.pi / 2 + g('root_yaw'), g('root_roll'), g('root_pitch'))
    Rt = Rp @ rot(p['lumbar_bend'], g('lumbar_roll'), g('lumbar_flex'))
    if skull_mode() == 'head':
        Rs = Rt @ head_rot(p['cervical_bend'], g('cervical_flex'))
    else:
        Rs = Rt @ rot(p['cervical_bend'], g('cervical_roll'), g('cervical_flex'))
    c = np.stack([p['center_x'], p['center_y'], g('center_z')], axis=-1)
    kp = {'center': c}
    for n in ('tail_base', 'left_hindpaw', 'right_hindpaw'):
        kp[n] = c + _glob(Rp, off(n))
    for n in ('left_forepaw', 'right_forepaw'):
        kp[n] = c + _glob(Rt, off(n))
    kp['neck'] = c + Rt[..., :, 0] * p['len_thorax'][..., None]
    origin = kp['neck'] + _glob(Rs, off('skull_from_neck'))
    kp['nose'] = origin + Rs[..., :, 0] * p['len_skull'][..., None]
    if skull_mode() == 'head':
        kp['head'] = origin
    else:
        kp['left_ear'] = origin + _glob(Rs, off('left_ear'))
        kp['right_ear'] = origin + _glob(Rs, off('right_ear'))
    missing = set(C.keypointnames) - set(kp)
    assert not missing, f'the anatomical pose does not rebuild {sorted(missing)}'
    return np.stack([kp[n] for n in C.keypointnames], axis=-1)


@dataclass
class AnatomicalPose(Operation):
    """ Keypoints (n_agents, n_frames, 3, K) -> anatomical pose (n_agents, n_frames, n_pose) (module docstring), and
    back.  apply fits the per-track-id offsets (`offsets`, a dict id -> (n_offsets, 3); local, not stored in model
    files) and the population median (`default_offsets`), and the 0.1 / 99.9 percentile range of every relative
    feature (`lo`, `hi`) that `constrain` clips a rolled-out pose to.

    Named 'pose', as the operation apf.simulation inverts to keypoints (invert(pose, ids)). """

    localattrs = ['offsets']
    default_offsets: np.ndarray | None = None
    lo: np.ndarray | None = None
    hi: np.ndarray | None = None
    offsets: dict | None = None

    def __post_init__(self):
        self.name = 'pose'

    def apply(self, Xkp: np.ndarray, ids: np.ndarray | None = None) -> np.ndarray:
        """ Xkp (n_agents, n_frames, 3, K); ids (n_frames, n_agents) track ids (-1 untracked), for the offsets. """
        assert Xkp.shape[-2] == 3, 'the anatomical pose needs 3-D keypoints (config rearing loads the heights)'
        pose = decompose(Xkp)
        loc = local_offsets(Xkp)                                      # (A, T, n_off, 3)
        ok = np.isfinite(pose).all(-1) & np.isfinite(loc).all((-1, -2))
        if ok.any():
            self.default_offsets = np.median(loc[ok], axis=0)
            rel = pose[ok][:, C.featrelative]
            self.lo = np.full(pose.shape[-1], -np.inf)
            self.hi = np.full(pose.shape[-1], np.inf)
            self.lo[C.featrelative] = np.percentile(rel, .1, axis=0)
            self.hi[C.featrelative] = np.percentile(rel, 99.9, axis=0)
        self.offsets = {}
        if ids is not None:
            idsT = np.asarray(ids).T                                  # (A, T)
            sel = ok & (idsT >= 0)
            flat_ids, flat_loc = idsT[sel], loc[sel]
            order = np.argsort(flat_ids, kind='stable')
            flat_ids, flat_loc = flat_ids[order], flat_loc[order]
            uniq, first = np.unique(flat_ids, return_index=True)
            for u, a, b in zip(uniq, first, list(first[1:]) + [len(flat_ids)]):
                self.offsets[int(u)] = np.median(flat_loc[a:b], axis=0)
        return pose

    def offsets_for(self, ids) -> np.ndarray:
        """(len(ids), n_offsets, 3): each id's offsets, the population's for an id without its own (or ids None)."""
        own = self.offsets or {}
        return np.stack([own.get(int(i), self.default_offsets) for i in ids])

    def invert(self, pose: np.ndarray, ids=None) -> np.ndarray:
        """ pose (n_agents, n_pose) with ids (n_agents,) track ids, as apf.simulation calls it, or any (..., n_pose)
        with ids None (population offsets) -> keypoints (..., 3, K). """
        if ids is not None and pose.ndim == 2 and len(ids) == pose.shape[0]:
            off = self.offsets_for(ids)
        else:
            off = self.default_offsets
        return rebuild(pose, off)

    def constrain(self, pose: np.ndarray) -> np.ndarray:
        """ A rolled-out pose with its relative features clipped to the data's 0.1 / 99.9 percentile range, so that
        added-up angle changes cannot drift into postures the mice never take (apf.simulation calls it). """
        if self.lo is None:
            return pose
        return np.clip(pose, self.lo, self.hi)
