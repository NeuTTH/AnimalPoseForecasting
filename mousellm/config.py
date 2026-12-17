"""Constants for modeling the MABe22 mouse triplets: keypoints, pose features, sensory parameters.

Positions are in cm, in a frame centered on the video frame's center, with x to the right and y down in
the video image.  See mousellm/convert_mabe22.py for how the MABe22 pixel coordinates are converted.
"""
import os
import pathlib

import numpy as np

codedir = pathlib.Path(__file__).parent.resolve()
DEFAULTCONFIGFILE = os.path.join(codedir, 'config_mouse_llm_default.json')
assert os.path.exists(DEFAULTCONFIGFILE), f"{DEFAULTCONFIGFILE} does not exist."

FPS = 30

# Keypoints, in the order of the MABe22 (JAX) data.  Left/right pairs must differ only in 'left'/'right',
# for flip augmentation (apf.data.get_flip_idx).
BASE_KEYPOINTNAMES = (
    'nose',
    'left_ear',
    'right_ear',
    'neck',
    'left_forepaw',
    'right_forepaw',
    'center',
    'left_hindpaw',
    'right_hindpaw',
    'tail_base',
    'tail_middle',
    'tail_tip',
)
ALL_SKELETON_EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 3), (3, 6), (6, 9), (9, 10), (10, 11), (3, 4), (3, 5), (9, 7), (9, 8),
)
# labmouse: keypoints a data file may carry after the 12 (config 'keypoints_extra'; the project's vfport
# --extra-nodes): 'head', the lab's Head node between the ears (vocal_forecasting D-47 (b)), with its skeleton edges
EXTRA_KEYPOINTS = {'head': (('nose', 'head'), ('head', 'neck'))}
# the keypoints in the data files: BASE_KEYPOINTNAMES then the config's extras (set_keypoints rebinds it)
ALL_KEYPOINTNAMES = BASE_KEYPOINTNAMES
# The modeled keypoints: ALL_KEYPOINTNAMES less the config's 'keypoints_exclude' (labmouse; apply_config).  The data
# files keep all 12; experiments.mouse.load_data keeps the modeled ones (keptkpidx).  The lists below are changed in
# place and the arrays rebound by set_keypoints, so read the arrays as mousellm.config.<name> at call time.
keypointnames = list(ALL_KEYPOINTNAMES)
keptkpidx = np.arange(len(ALL_KEYPOINTNAMES), dtype=int)
keypointidx = np.arange(len(keypointnames), dtype=int)
skeleton_edges = np.array(ALL_SKELETON_EDGES)

# The body frame: origin at the center keypoint, y axis from the tail base to the neck.
kporigin = keypointnames.index('center')
kpheading_back = keypointnames.index('tail_base')
kpheading_front = keypointnames.index('neck')

# Pose features, from BodyCentricKP: the origin and orientation, then the x and y of every keypoint but
# the origin one (which is always (0, 0)) in the body frame.
kprelative = [i for i in range(len(keypointnames)) if i != kporigin]
posenames = ['center_x', 'center_y', 'orientation'] + \
    [f'{keypointnames[i]}_{c}' for i in kprelative for c in ['x', 'y']]
featglobal = [0, 1, 2]
featthetaglobal = 2
featrelative = np.ones(len(posenames), dtype=bool)
featrelative[featglobal] = False
featangle = np.zeros(len(posenames), dtype=bool)
featangle[featthetaglobal] = True
nfeatures = len(posenames)

# Pixel to cm conversion, for pixels in the 512 x 512 frame of the MABe22 files with videos.  The 52 cm x
# 52 cm arena floor is 379 px across in the median video, centered at (256, 239) px, though both vary from
# one four-day experiment to another (mousellm/arena.py finds each sequence's arena).  Positions in cm are
# about the frame's center, ORIGIN_PX.
FRAME_SIZE_PX = 512
ORIGIN_PX = np.array([FRAME_SIZE_PX / 2, FRAME_SIZE_PX / 2])
ARENA_SIZE_CM = 52.
ARENA_SIZE_PX = 379.43
CM_PER_PX = ARENA_SIZE_CM / ARENA_SIZE_PX
ARENA_CENTER_PX = np.array([256., 238.86])
# The median arena's center, in cm
ARENA_CENTER_CM = (ARENA_CENTER_PX - ORIGIN_PX) * CM_PER_PX

# labmouse (Falkner lab 3D data, vocal_forecasting decisions D-16, D-33, D-20): the lab's measured arena and body
# length set the sensory ranges, and touch feels every partner keypoint. Upstream `mouse` keeps the MABe22 values
# (52 cm arena, 6 cm body length, 5 partner touch keypoints).
# The lab's floor is a square 63.5 x 63.5 cm (45 cm walls), the same for every session. Only the vision range uses
# it: ARENA_SIZE_CM above stays the MABe22 arena, because it also sets CM_PER_PX.
VISION_ARENA_SIZE_CM = 63.5
# Typical nose to tail base distance, in cm: one constant for every session, 7.75 cm (median of the 59 pilot sessions
# 7.74, range 6.6-8.7; MABe22 was 6 cm, 44 px)
BODY_LENGTH_CM = 7.75

SENSORY_PARAMS = {
    # vision of the other mice, from the head, in n_oma direction bins
    'n_oma': 72,
    'vision_kpnames': ['nose', 'neck', 'center', 'tail_base'],
    'othermice_vision_exp': .6,
    # touch: the distance from each touch keypoint to the nearest touch_other keypoint of another mouse
    'touch_kpnames': keypointnames,
    'touch_other_kpnames': list(keypointnames),   # all modeled ones (MABe22: nose, neck, center, tail_base, tail_middle)
    'othermice_touch_exp': 1.3,
    # vision of the arena walls, from the head, in the same n_oma direction bins, with the shortest distance
    # to a wall in each bin (mousellm.features.compute_wall_vision)
    'wall_vision_exp': .6,
    # touch of the arena walls: for each of the 12 own keypoints, clip(1 - d / BODY_LENGTH_CM, 0, 2), d its
    # signed distance to the nearest wall (negative outside the floor box): 0 at one body length or more inside,
    # 1 on the floor line, up to 2 at one body length past it (mousellm.features.compute_wall_touch).  Off by
    # default; the config entry 'wall_touch' turns it on (apply_config).
    'wall_touch': False,
    # labmouse: the field of view of both visions, in degrees centred on the view direction; the n_oma direction bins
    # whose centres lie inside it are features, the others are left out.  360 (default) keeps all n_oma; config
    # 'vision_fov_deg' (apply_config).
    'vision_fov_deg': 360.,
    # the view direction: 'body' (default; the tail base to neck axis, as upstream) or 'head' (the ears' midpoint to
    # the nose, where the eyes look); config 'vision_heading' (apply_config).
    'vision_heading': 'body',
    # labmouse social inputs (config 'social_inputs', a list of SOCIAL_GROUPS names; default none), each its own
    # input group, after the others (mousellm.features.compute_social): 'snout' (what the vibrissae feel around
    # the nose: the partner's nose, head, nearest point of its body axis and tail base, within snout_range_cm),
    # 'odor' (its face and anogenital region as odour sources with decay length odor_length_cm), 'partner_pose'
    # (which way the visible partner faces); and config 'partner_vision_parts' (an extra vision of the partner's head
    # end only, 'othermice_vision_head').  All in the view direction's frame, from the nose.
    'social_inputs': [],
    'snout_range_cm': 4.,
    'odor_length_cm': BODY_LENGTH_CM,
    'partner_vision_parts': False,
}
# the social input groups and their sizes: 'snout' 4 parts x (nearness, its x and y along / across the head),
# 'odor' 2 sources x (concentration, its x and y), 'partner_pose' (heading relative x and y, facing me)
SOCIAL_GROUPS = {'snout': 12, 'odor': 6, 'partner_pose': 3}
# Vision, of the other mice and of the walls, reaches across the arena diagonal, and touch one body length.
SENSORY_PARAMS['othermice_vision_mult'] = 1. / ((np.sqrt(2.) * VISION_ARENA_SIZE_CM) ** SENSORY_PARAMS['othermice_vision_exp'])
SENSORY_PARAMS['wall_vision_mult'] = 1. / ((np.sqrt(2.) * VISION_ARENA_SIZE_CM) ** SENSORY_PARAMS['wall_vision_exp'])
SENSORY_PARAMS['othermice_touch_mult'] = 1. / (BODY_LENGTH_CM ** SENSORY_PARAMS['othermice_touch_exp'])

# The head point vision is from: the mean of these keypoints.
kphead = [keypointnames.index(x) for x in ['nose', 'left_ear', 'right_ear']]
kpvision_other = [keypointnames.index(x) for x in SENSORY_PARAMS['vision_kpnames']]
kptouch = [keypointnames.index(x) for x in SENSORY_PARAMS['touch_kpnames']]
kptouch_other = [keypointnames.index(x) for x in SENSORY_PARAMS['touch_other_kpnames']]


# labmouse D-44 (config 'rearing'): two height features appended to the pose, body pitch (radians, tail base -> neck
# above the floor plane) and nose height (cm above the floor), from the data files' 'Z' (heights of the 12 keypoints)
REARING_FEATURES = ['body_pitch', 'nose_height']
# labmouse 'pose_repr': 'keypoints' (default; BodyCentricKP) or 'anatomical' (mousellm.anatomy: rigid segments and
# joint angles, vocal_forecasting D-46 lane (f)); 'anatomical' needs the heights (it loads them as 'rearing' does)
POSE_PARAMS = {'rearing': False, 'repr': 'keypoints', 'anatomical_heading': 'pelvis', 'anatomical_dims': '3d'}
ANATOMICAL_ANGLES = ['orientation', 'root_yaw', 'root_pitch', 'root_roll', 'lumbar_bend', 'lumbar_flex', 'lumbar_roll',
                     'cervical_bend', 'cervical_flex', 'cervical_roll']


def anatomical_posenames(names) -> list[str]:
    """ The anatomical pose's features for modeled keypoints `names` (mousellm.anatomy): the skull has no roll when
    it is the Head node's (D-47 (b)). """
    roll = [] if 'head' in names else ['cervical_roll']
    yaw = ['root_yaw'] if POSE_PARAMS.get('anatomical_heading', 'pelvis') == 'body' else []
    if POSE_PARAMS.get('anatomical_dims', '3d') == '2d':
        # the heights are zero (anatomical_dims '2d'): only the in-plane angles and lengths are features
        return ['center_x', 'center_y', 'orientation'] + yaw + ['lumbar_bend', 'cervical_bend', 'len_thorax', 'len_skull']
    return ['center_x', 'center_y', 'orientation', 'center_z'] + yaw + ['root_pitch', 'root_roll', 'lumbar_bend', 'lumbar_flex',
            'lumbar_roll', 'cervical_bend', 'cervical_flex'] + roll + ['len_thorax', 'len_skull']


def loads_heights() -> bool:
    """ Whether the data's heights ('Z') are loaded as a third keypoint coordinate. """
    return POSE_PARAMS['rearing'] or POSE_PARAMS['repr'] == 'anatomical'


def set_keypoints(exclude=(), extra=()) -> None:
    """ Models ALL_KEYPOINTNAMES (BASE_KEYPOINTNAMES + `extra`, EXTRA_KEYPOINTS names) less `exclude` (names): rebuilds
    every keypoint-derived setting of this module.  The body-frame keypoints (center, neck, tail_base), the nose and
    the vision keypoints cannot be excluded; the ears only when the 'head' keypoint is modeled (it then takes their
    place as the head, D-47 (b)); with pose_repr 'anatomical' neither the paws (the segments' sides) nor the tail
    middle / tip (not in the anatomical pose) may be modeled differently. """
    global ALL_KEYPOINTNAMES, keptkpidx, keypointidx, skeleton_edges, featrelative, featangle, nfeatures, kporigin, \
        kpheading_back, kpheading_front
    extra = list(extra or ())
    unknown = set(extra) - set(EXTRA_KEYPOINTS)
    assert not unknown, f'unknown extra keypoints {sorted(unknown)}; known: {sorted(EXTRA_KEYPOINTS)}'
    ALL_KEYPOINTNAMES = BASE_KEYPOINTNAMES + tuple(extra)
    exclude = list(exclude or ())
    unknown = set(exclude) - set(ALL_KEYPOINTNAMES)
    assert not unknown, f'unknown keypoints {sorted(unknown)}'
    needed = {'center', 'neck', 'tail_base', 'nose'} | set(SENSORY_PARAMS['vision_kpnames'])
    if 'head' not in extra or 'head' in exclude:
        needed |= {'left_ear', 'right_ear'}
    if POSE_PARAMS['repr'] == 'anatomical':
        needed |= {'left_forepaw', 'right_forepaw', 'left_hindpaw', 'right_hindpaw'}
        tail = {'tail_middle', 'tail_tip'} - set(exclude)
        assert not tail, f"the anatomical pose has no tail: exclude {sorted(tail)}"
        assert not POSE_PARAMS['rearing'], "pose_repr 'anatomical' has its own heights: leave 'rearing' off"
    assert not (set(exclude) & needed), f'cannot exclude {sorted(set(exclude) & needed)}'
    kept = [i for i, n in enumerate(ALL_KEYPOINTNAMES) if n not in exclude]
    keptkpidx = np.array(kept, dtype=int)
    keypointnames[:] = [ALL_KEYPOINTNAMES[i] for i in kept]
    keypointidx = np.arange(len(keypointnames), dtype=int)
    edges = [tuple(BASE_KEYPOINTNAMES[i] for i in e) for e in ALL_SKELETON_EDGES]
    for e in extra:
        edges += list(EXTRA_KEYPOINTS[e])
    skeleton_edges = np.array([[keypointnames.index(a), keypointnames.index(b)] for a, b in edges
                               if a in keypointnames and b in keypointnames])
    kporigin = keypointnames.index('center')
    kpheading_back = keypointnames.index('tail_base')
    kpheading_front = keypointnames.index('neck')
    kprelative[:] = [i for i in range(len(keypointnames)) if i != kporigin]
    if POSE_PARAMS['repr'] == 'anatomical':
        posenames[:] = anatomical_posenames(keypointnames)
    else:
        posenames[:] = ['center_x', 'center_y', 'orientation'] + \
            [f'{keypointnames[i]}_{c}' for i in kprelative for c in ['x', 'y']] + \
            (REARING_FEATURES if POSE_PARAMS['rearing'] else [])
    featrelative = np.ones(len(posenames), dtype=bool)
    featrelative[featglobal] = False
    featangle = np.zeros(len(posenames), dtype=bool)
    featangle[featthetaglobal] = True
    if POSE_PARAMS['repr'] == 'anatomical':
        featangle[[i for i, n in enumerate(posenames) if n in ANATOMICAL_ANGLES]] = True
    nfeatures = len(posenames)
    SENSORY_PARAMS['touch_kpnames'] = keypointnames
    SENSORY_PARAMS['touch_other_kpnames'] = list(keypointnames)
    # the head point vision is from: between the nose and the ears, or the nose and the Head node (D-47 (b))
    kphead[:] = [keypointnames.index(x) for x in
                 (['nose', 'head'] if 'head' in keypointnames and 'left_ear' not in keypointnames
                  else ['nose', 'left_ear', 'right_ear'])]
    kpvision_other[:] = [keypointnames.index(x) for x in SENSORY_PARAMS['vision_kpnames']]
    kptouch[:] = [keypointnames.index(x) for x in SENSORY_PARAMS['touch_kpnames']]
    kptouch_other[:] = [keypointnames.index(x) for x in SENSORY_PARAMS['touch_other_kpnames']]


def vision_bins() -> np.ndarray:
    """ Indices of the n_oma direction bins inside the field of view (SENSORY_PARAMS['vision_fov_deg']).  Bin b covers
    the directions [-180 + 5 b, -180 + 5 (b + 1)) degrees from the view direction (for n_oma 72); a bin is kept if its
    centre is within half the field of view of the view direction. """
    n_oma = SENSORY_PARAMS['n_oma']
    centre = -180. + (np.arange(n_oma) + .5) * 360. / n_oma
    return np.nonzero(np.abs(centre) <= SENSORY_PARAMS['vision_fov_deg'] / 2. + 1e-9)[0]


def apply_config(config: dict) -> None:
    """ Sets the settings a config chooses: 'wall_touch' (default False), 'keypoints_exclude' (default [], all 12
    keypoints modeled), 'vision_fov_deg' (default 360), 'vision_heading' (default 'body') and 'rearing' (default
    False: no height features), 'keypoints_extra' (default []: the 12 MABe22 keypoints), 'pose_repr' (default
    'keypoints'), 'anatomical_heading' (default 'pelvis': the movement's frame for the anatomical pose) and
    'anatomical_dims' (default '3d'; '2d': the heights are zeroed, only in-plane angles and lengths are features), 'social_inputs'
    (default []), 'snout_range_cm' (default 4), 'odor_length_cm' (default BODY_LENGTH_CM) and 'partner_vision_parts'
    (default False).  read_config calls it;
    code that builds datasets from a config it did not read with read_config (e.g. one stored in a model file)
    must call it too.  Missing keys reset to the defaults, so configs can be applied one after another. """
    SENSORY_PARAMS['wall_touch'] = bool(config.get('wall_touch', False))
    fov = float(config.get('vision_fov_deg', 360.) or 360.)
    assert 0 < fov <= 360, f'vision_fov_deg {fov} must be in (0, 360]'
    SENSORY_PARAMS['vision_fov_deg'] = fov
    heading = config.get('vision_heading', 'body') or 'body'
    assert heading in ('body', 'head'), f"vision_heading {heading} must be 'body' or 'head'"
    SENSORY_PARAMS['vision_heading'] = heading
    social = list(config.get('social_inputs') or [])
    for g in social:
        assert g in SOCIAL_GROUPS, f'social_inputs: {g} is not one of {list(SOCIAL_GROUPS)}'
    SENSORY_PARAMS['social_inputs'] = [g for g in SOCIAL_GROUPS if g in social]      # a fixed order
    SENSORY_PARAMS['snout_range_cm'] = float(config.get('snout_range_cm', 4.) or 4.)
    SENSORY_PARAMS['odor_length_cm'] = float(config.get('odor_length_cm', BODY_LENGTH_CM) or BODY_LENGTH_CM)
    SENSORY_PARAMS['partner_vision_parts'] = bool(config.get('partner_vision_parts', False))
    _set_pose_params(config)
    set_keypoints(config.get('keypoints_exclude') or (), config.get('keypoints_extra') or ())


def _set_pose_params(config: dict) -> None:
    POSE_PARAMS['rearing'] = bool(config.get('rearing', False))
    r = config.get('pose_repr', 'keypoints') or 'keypoints'
    assert r in ('keypoints', 'anatomical'), f"pose_repr {r} must be 'keypoints' or 'anatomical'"
    POSE_PARAMS['repr'] = r
    h = config.get('anatomical_heading', 'pelvis') or 'pelvis'
    assert h in ('pelvis', 'body'), f"anatomical_heading {h} must be 'pelvis' or 'body'"
    POSE_PARAMS['anatomical_heading'] = h
    d = config.get('anatomical_dims', '3d') or '3d'
    assert d in ('3d', '2d'), f"anatomical_dims {d} must be '3d' or '2d'"
    POSE_PARAMS['anatomical_dims'] = d


def read_config(configfile, **kwargs):
    import json
    from apf.io import read_config as apf_read_config
    # the keypoints set the pose names, which read_config uses to index discreteidx
    with open(configfile) as f:
        raw = json.load(f)
    _set_pose_params(raw)
    set_keypoints(raw.get('keypoints_exclude') or (), raw.get('keypoints_extra') or ())
    config = apf_read_config(
        configfile,
        default_configfile=DEFAULTCONFIGFILE,
        posenames=posenames,
        featglobal=featglobal,
        **kwargs,
    )
    apply_config(config)
    return config
