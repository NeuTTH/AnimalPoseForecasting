"""Checks of the mouse pipeline: mousellm/features.py, mousellm/convert_mabe22.py, experiments/mouse.py.

Run from the repository root with
    python -m pytest tests/test_mouse.py
or without pytest as
    python tests/test_mouse.py
The tests use made-up keypoints, so need no data, trained model or GPU.
"""
import testing_utils  # puts this checkout first on sys.path; must precede the imports below

import os

import numpy as np
import pytest

from apf.data import flip_agents, flip_arena_bounds, get_flip_idx
from experiments.mouse import BodyCentricKP, Sensory
from mousellm import arena, convert_mabe22
from mousellm.config import (
    SENSORY_PARAMS, keypointnames, kphead, kporigin, kpheading_back, kpheading_front, posenames
)
from mousellm.features import body_centric_kp, compute_wall_vision, get_sensory_feature_idx

N_KEYPOINTS = len(keypointnames)
# An arena so big that the walls are far from every mouse in the tests of the other sensory features
BIG_ARENA_BOUNDS = np.array([-1000., 1000., -1000., 1000.])


def sensory_in_big_arena(Xkp, **kwargs):
    """ Sensory features of Xkp, (n_agents, n_frames, 2, n_keypoints), in BIG_ARENA_BOUNDS. """
    return Sensory()(Xkp, arena_bounds=np.tile(BIG_ARENA_BOUNDS, (Xkp.shape[1], 1)), **kwargs)


def straight_mouse(x0, y0, heading, length=6.):
    """ (2, n_keypoints) keypoints of a mouse at (x0, y0) facing heading, with all its keypoints on its
    midline, nose ahead and tail behind, spread over length cm, plus a little left-right offset for the
    paired keypoints so that no two coincide. """
    along = np.linspace(length / 2, -length / 2, N_KEYPOINTS)
    across = np.array([.3 if 'left' in n else -.3 if 'right' in n else 0. for n in keypointnames])
    # put the center keypoint exactly at (x0, y0)
    along = along - along[kporigin]
    c, s = np.cos(heading), np.sin(heading)
    return np.array([x0 + c * along - s * across, y0 + s * along + c * across])


def test_pose_round_trip():
    """ BodyCentricKP.invert undoes BodyCentricKP.apply. """
    rng = np.random.default_rng(0)
    Xkp = rng.normal(size=(3, 50, 2, N_KEYPOINTS)) * 5
    op = BodyCentricKP()
    pose = op.apply(Xkp)
    assert pose.shape == (3, 50, len(posenames))
    assert np.allclose(op.invert(pose), Xkp)


def test_body_frame_points_along_y():
    """ In the body frame the center keypoint is at the origin and the tail base to neck vector points along
    +y, and the orientation is the heading minus pi/2, as for the flies. """
    heading = .7
    Xkp = straight_mouse(3., -2., heading)[None, None]
    Xn, origin, theta = body_centric_kp(Xkp)
    assert np.allclose(origin[0, 0], [3., -2.])
    assert np.allclose(Xn[0, 0, :, kporigin], 0.)
    v = Xn[0, 0, :, kpheading_front] - Xn[0, 0, :, kpheading_back]
    assert abs(v[0]) < 1e-9 and v[1] > 0
    assert np.isclose(theta[0, 0], heading - np.pi / 2)


def test_flip_swaps_left_and_right():
    """ get_flip_idx pairs each left keypoint with its right one, for flip augmentation. """
    flipidx = get_flip_idx(keypointnames)
    for i, name in enumerate(keypointnames):
        expected = name.replace('left', 'RIGHT').replace('right', 'left').replace('RIGHT', 'right')
        assert keypointnames[flipidx[i]] == expected


def test_vision_sees_a_mouse_ahead():
    """ A mouse straight ahead lights up the bins around straight ahead, and no others; an untracked mouse
    is not seen. """
    a = straight_mouse(0., 0., 0.)
    ahead = straight_mouse(15., 0., np.pi / 2)
    untracked = np.full_like(a, np.nan)
    Xkp = np.stack([a, ahead, untracked])[:, None]                       # (3 mice, 1 frame, 2, n_keypoints)
    sensory = sensory_in_big_arena(Xkp)
    s = get_sensory_feature_idx()['othermice_vision']
    vision = sensory[0, 0, s[0]:s[1]]
    n_oma = SENSORY_PARAMS['n_oma']
    lit = np.nonzero(vision > 0)[0]
    # straight ahead is angle 0, bin n_oma // 2
    assert len(lit) > 0 and np.all(np.abs(lit - n_oma // 2) <= 3), lit
    assert np.all(vision[lit] < 1)


def test_vision_wraps_behind():
    """ A mouse straight behind, which spans the angle -pi = pi, lights up bins at both ends. """
    a = straight_mouse(0., 0., 0.)
    behind = straight_mouse(-15., 0., np.pi / 2)
    sensory = sensory_in_big_arena(np.stack([a, behind])[:, None])
    s = get_sensory_feature_idx()['othermice_vision']
    lit = np.nonzero(sensory[0, 0, s[0]:s[1]] > 0)[0]
    n_oma = SENSORY_PARAMS['n_oma']
    assert 0 in lit and n_oma - 1 in lit and len(lit) < n_oma // 4, lit


def test_touch_is_zero_far_away_and_high_close():
    """ Touch is 0 when the other mouse is well over a body length away, and near 1 for touching. """
    a = straight_mouse(0., 0., 0.)
    s = get_sensory_feature_idx()['othermice_touch']
    far = sensory_in_big_arena(np.stack([a, straight_mouse(0., 30., 0.)])[:, None])[0, 0, s[0]:s[1]]
    assert np.all(far == 0)
    near = sensory_in_big_arena(np.stack([a, straight_mouse(0., .5, 0.)])[:, None])[0, 0, s[0]:s[1]]
    assert near.max() > .8


def test_sensory_nan_iff_no_data():
    """ Frames without data get NaN sensory features, and the rest none. """
    rng = np.random.default_rng(1)
    Xkp = np.stack([np.stack([straight_mouse(*rng.uniform(-20, 20, 2), rng.uniform(-np.pi, np.pi))
                              for _ in range(10)]) for _ in range(3)])    # (3, 10, 2, n_keypoints)
    isdata = rng.uniform(size=(10, 3)) > .3
    sensory = sensory_in_big_arena(Xkp, isdata=isdata)
    assert np.array_equal(np.isnan(sensory).any(-1), ~isdata.T)
    assert not np.isnan(sensory[isdata.T]).any()


def wall_vision(Xkp, arena_bounds):
    """ The wall_vision sensory features of one mouse, Xkp (2, n_keypoints), alone in arena_bounds (4,). """
    sensory = Sensory()(Xkp[None, None], arena_bounds=arena_bounds[None])
    s = get_sensory_feature_idx()['wall_vision']
    return sensory[0, 0, s[0]:s[1]]


def nearness(d):
    """ The vision feature for distance d. """
    return 1. - np.minimum(1., SENSORY_PARAMS['wall_vision_mult'] * d ** SENSORY_PARAMS['wall_vision_exp'])


def brute_force_wall_vision(head, theta, arena_bounds, n_rays_per_bin=400):
    """ compute_wall_vision for one frame, by casting n_rays_per_bin rays across each bin from the head moved
    inside the arena, and taking the shortest. """
    x0, x1, y0, y1 = arena_bounds
    h = np.clip(head, [x0, y0], [x1, y1])
    n_oma = SENSORY_PARAMS['n_oma']
    step = 2. * np.pi / n_oma
    out = []
    for b in range(n_oma):
        angle = theta - np.pi + (b + np.linspace(0., 1., n_rays_per_bin)) * step
        dx, dy = np.cos(angle), np.sin(angle)
        with np.errstate(divide='ignore', invalid='ignore'):
            tx = np.where(dx > 0, (x1 - h[0]) / dx, np.where(dx < 0, (x0 - h[0]) / dx, np.inf))
            ty = np.where(dy > 0, (y1 - h[1]) / dy, np.where(dy < 0, (y0 - h[1]) / dy, np.inf))
        out.append(np.minimum(tx, ty).min())
    return nearness(np.array(out))


def test_wall_vision_ahead_and_behind():
    """ A mouse facing +x in a square arena sees the +x wall straight ahead, in the bin starting at straight
    ahead, at the head's perpendicular distance to it, and the -x wall straight behind, in the first bin. """
    bounds = np.array([-26., 26., -26., 26.])
    a = straight_mouse(0., 0., 0.)
    head = a[:, kphead].mean(axis=-1)
    v = wall_vision(a, bounds)
    n_oma = SENSORY_PARAMS['n_oma']
    assert np.isclose(v[n_oma // 2], nearness(26. - head[0]))
    assert np.isclose(v[0], nearness(26. + head[0]))
    assert np.all((v > 0) & (v < 1))


def test_wall_vision_matches_brute_force():
    """ compute_wall_vision matches casting many rays across each bin, for heads anywhere, including near
    and past the walls, facing any way. """
    rng = np.random.default_rng(3)
    bounds = np.array([-20., 30., -24., 27.])
    n = 40
    head = rng.uniform(-28., 34., (n, 2))
    theta = rng.uniform(-np.pi, np.pi, n)
    v = compute_wall_vision(head, theta, np.tile(bounds, (n, 1)))
    expected = np.stack([brute_force_wall_vision(head[i], theta[i], bounds) for i in range(n)], axis=1)
    assert np.abs(v - expected).max() < 1e-3


def test_wall_vision_is_one_toward_a_wall_the_head_is_past():
    """ A head past the +x wall sees it at distance 0, so with nearness 1, in every bin with a direction
    within 90 degrees of +x, and less near in the others. """
    bounds = np.array([-26., 26., -26., 26.])
    v = compute_wall_vision(np.array([[28., 0.]]), np.array([0.]), bounds[None])[:, 0]
    n_oma = SENSORY_PARAMS['n_oma']
    ahead = np.arange(n_oma // 4, 3 * n_oma // 4)                       # bins from -90 to +90 degrees
    assert np.allclose(v[ahead], 1.) and np.all(np.delete(v, ahead) < 1.)


def test_flipped_mouse_in_flipped_arena_mirrors_wall_vision():
    """ Flipping a mouse, as flip augmentation does, along with its arena reverses its wall vision bins. """
    bounds = np.array([-20., 30., -24., 27.])
    a = straight_mouse(4., -9., .8)
    flipped = flip_agents(a.T[:, :, None], keypointnames)[:, :, 0].T   # flip_agents takes (n_kp, 2, T)
    flipped_bounds = flip_arena_bounds(bounds[None])[0]
    assert np.allclose(flipped_bounds, [-30., 20., -24., 27.])
    v, vf = wall_vision(a, bounds), wall_vision(flipped, flipped_bounds)
    assert np.allclose(vf, v[::-1], atol=1e-6)


def test_placements_and_assignment():
    """ estimate_arena_bounds groups video floor boxes into placements, and assigns sequences without videos
    to the placement whose walls their keypoints run along. """
    rng = np.random.default_rng(3)
    placement_bounds = np.array([[-26., 26., -26., 26.], [-23., 29., -21., 31.], [-28., 24., -30., 22.]])
    n_per = 3 * arena.MIN_PLACEMENT_N_SEQS
    true_placement = np.repeat(np.arange(3), 2 * n_per)
    hists, video_bounds = [], []
    for i, p in enumerate(true_placement):
        x0, x1, y0, y1 = placement_bounds[p]
        # keypoints mostly near the walls, some anywhere inside
        n = 2000
        X = np.stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)])
        wall = rng.integers(4, size=n // 2)
        X[0, :n // 2] = np.where(wall == 0, x0 + rng.uniform(0, 2, n // 2), np.where(wall == 1, x1 - rng.uniform(0, 2, n // 2), X[0, :n // 2]))
        X[1, :n // 2] = np.where(wall == 2, y0 + rng.uniform(0, 2, n // 2), np.where(wall == 3, y1 - rng.uniform(0, 2, n // 2), X[1, :n // 2]))
        hists.append(arena.keypoint_histograms(X[None, :, :, None]))
        # every other sequence has a video, whose floor box is measured with a little noise
        video_bounds.append(placement_bounds[p] + rng.normal(scale=.1, size=4) if i % 2 == 0 else np.full(4, np.nan))
    out = arena.estimate_arena_bounds(np.array(hists), np.array(video_bounds))
    assert len(out['placement_bounds']) == 3
    # placements are numbered in their own order; map them to the true ones by their arenas
    found = np.array([np.argmin(np.abs(placement_bounds - b).sum(1)) for b in out['placement_bounds']])
    assert np.allclose(out['placement_bounds'], placement_bounds[found], atol=.2)
    assert np.mean(found[out['placement']] == true_placement) > .95
    assert np.allclose(out['arena_bounds'], out['placement_bounds'][out['placement']])


def test_short_gaps_are_filled():
    """ Gaps of up to MAX_GAP_N_FRAMES frames are interpolated, and longer ones, ones at the ends, and ones
    across too big a jump are left. """
    n = convert_mabe22.MAX_GAP_N_FRAMES
    x = np.tile(np.arange(30.)[:, None], (1, 2))
    x[3:3 + n] = np.nan                                 # short: filled
    x[12:13 + n] = np.nan                               # one frame too long: left
    x[:2] = np.nan                                      # at the start: left
    expected = np.isnan(x)
    expected[3:3 + n] = False
    filled = x.copy()
    assert convert_mabe22.fill_short_gaps_bang(filled) == n
    assert np.array_equal(np.isnan(filled), expected)
    assert np.allclose(filled[3:3 + n, 0], np.arange(3, 3 + n))
    jump = np.zeros((10, 2))
    jump[5:] = convert_mabe22.MAX_STEP_PX + 1
    jump[4] = np.nan
    assert convert_mabe22.fill_short_gaps_bang(jump) == 0


def test_clean_sequence_tracks():
    """ clean_sequence converts (y, x) pixels to (x, y) cm, marks (0, 0) keypoints missing, and starts a new
    track after an untracked frame, at a jump and at a flip. """
    n_frames = 20
    xy = np.zeros((n_frames, 1, N_KEYPOINTS, 2))
    xy[..., 0] = 200 + np.arange(N_KEYPOINTS)                           # x
    xy[..., 1] = 250.                                                   # y
    xy[15:, :, :, 0] += convert_mabe22.MAX_STEP_PX + 5                  # a jump at frame 15
    kp = np.round(xy[..., ::-1]).astype(np.int32)                      # (y, x)
    kp[6:12] = 0                                                       # untracked, too long to fill
    X, ids, stats = convert_mabe22.clean_sequence(kp, 512, first_id=7)
    assert X.shape == (N_KEYPOINTS, 2, n_frames, 1)
    tracked = ids[:, 0] >= 0
    assert np.array_equal(np.isnan(X).any(axis=(0, 1))[:, 0], ~tracked)
    assert np.array_equal(np.unique(ids[tracked, 0]), [7, 8, 9])
    assert ids[5, 0] == 7 and ids[11, 0] == -1 and ids[12, 0] == 8 and ids[14, 0] == 8 and ids[15, 0] == 9
    assert stats['n_jumps'] == 1
    # a head-tail flip at frame 17 starts another track
    flipped = kp.copy()
    flipped[17:] = flipped[17:, :, ::-1]
    _, ids, stats = convert_mabe22.clean_sequence(flipped, 512, first_id=7)
    assert ids[16, 0] == 9 and ids[17, 0] == 10 and stats['n_jumps'] == 2
    from mousellm.config import CM_PER_PX
    # cm about the frame's center
    assert np.allclose(X[:, 0, 0, 0], (200 + np.arange(N_KEYPOINTS) - 256) * CM_PER_PX)
    assert np.allclose(X[:, 1, 0, 0], (250 - 256) * CM_PER_PX)
    # the same sequence in the 800-pixel frame gives the same cm
    X800, _, _ = convert_mabe22.clean_sequence(np.round(kp * 800 / 512).astype(np.int32), 800, first_id=7)
    assert np.allclose(X800, X, atol=CM_PER_PX, equal_nan=True)


def test_animate_pose_writes_a_video():
    """ mousellm.simulation.animate_pose saves one video frame per track frame, skipping NaN keypoints. """
    import os
    import subprocess
    import tempfile
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mousellm.simulation import animate_pose
    n_frames = 5
    X = np.array([[straight_mouse(-10 + t + 8 * m, 5 * m, .3 * m) for t in range(n_frames)] for m in range(3)])
    X_sim = X.copy()
    X_sim[2, 3:] = np.nan                                              # an untracked mouse
    with tempfile.TemporaryDirectory() as dir_path:
        out_file_path = os.path.join(dir_path, 'anim.mp4')
        animate_pose({'Real': X, 'Simulated': X_sim}, burn_in=2, out_file_path_maybe=out_file_path)
        plt.close('all')
        n_video_frames = subprocess.run(
            ['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries',
             'stream=nb_read_frames', '-of', 'csv=p=0', out_file_path], capture_output=True, text=True).stdout
        assert int(n_video_frames) == n_frames


if __name__ == '__main__':
    testing_utils.run_as_script(globals())


def test_wall_touch_is_off_by_default_and_measures_signed_distance_to_the_walls():
    """ config['wall_touch'] adds 12 features after wall vision: clip(1 - d / body length, 0, 2) per keypoint, d the
    signed distance to the nearest wall; off by default, which keeps the sensory layout. """
    import mousellm.config as mc
    from mousellm.features import get_sensory_feature_idx, compute_wall_touch, compute_sensory
    try:
        mc.apply_config({})
        assert 'wall_touch' not in get_sensory_feature_idx()
        n_off = max(v[1] for v in get_sensory_feature_idx().values())
        mc.apply_config({'wall_touch': True})
        idx = get_sensory_feature_idx()
        assert idx['wall_touch'] == [n_off, n_off + 12]
        bounds = np.array([[-10., 10., -10., 10.]])
        X = np.zeros((1, 2, 12))
        X[0, 0, 0] = 10.                                   # keypoint 0 on the x1 wall
        X[0, 0, 1] = 10. + mc.BODY_LENGTH_CM / 2           # keypoint 1 half a body length past it
        X[0, 0, 2] = 10. - mc.BODY_LENGTH_CM / 2           # keypoint 2 half a body length inside
        wt = compute_wall_touch(X, bounds)[:, 0]
        assert np.allclose(wt[:3], [1., 1.5, .5]) and np.allclose(wt[3:], 0.)   # the rest are 10 cm in: > 1 body
        Xkp = np.stack([X, X + 30.])                       # two mice, the second far away
        s = compute_sensory(Xkp, 0, bounds)
        assert s.shape[1] == n_off + 12 and np.allclose(s[0, n_off:], wt)
    finally:
        mc.apply_config({})


def test_make_dataset_applies_the_configs_wall_touch_even_when_set_after_read_config(monkeypatch):
    """ batch_train applies --overrideconfig after read_config, so make_dataset itself must apply the config's
    sensory settings: an override wall_touch=True gives 12 more sensory features. """
    import pytest
    import mousellm.config as mc
    import experiments.mouse as em
    seen = {}

    def fake_load_data(config, filename, debug=False):
        seen['wall_touch'] = mc.SENSORY_PARAMS['wall_touch']
        raise RuntimeError('stop here')
    monkeypatch.setattr(em, 'load_data', fake_load_data)
    try:
        for value in (True, False):
            with pytest.raises(RuntimeError, match='stop here'):
                em.make_dataset({'wall_touch': value, 'intrainfile': 'x'}, 'intrainfile')
            assert seen['wall_touch'] is value
    finally:
        mc.apply_config({})


def test_keypoints_exclude_drops_the_tail_and_resets():
    """ config['keypoints_exclude'] (labmouse) models a subset of the 12 keypoints: the pose, touch and wall-touch
    layouts shrink, the skeleton loses the edges to dropped keypoints, and an empty config restores all 12. """
    import mousellm.config as mc
    from mousellm.features import get_sensory_feature_idx, body_centric_kp_to_pose, pose_to_kp
    try:
        mc.apply_config({'keypoints_exclude': ['tail_middle', 'tail_tip'], 'wall_touch': True})
        assert mc.keypointnames == list(mc.ALL_KEYPOINTNAMES[:10]) and list(mc.keptkpidx) == list(range(10))
        assert len(mc.posenames) == 3 + 9 * 2 == mc.nfeatures == len(mc.featrelative) == len(mc.featangle)
        assert len(mc.skeleton_edges) == 10 and mc.skeleton_edges.max() == 9
        idx = get_sensory_feature_idx()
        assert idx['othermice_touch'][1] - idx['othermice_touch'][0] == 100
        assert idx['wall_touch'][1] - idx['wall_touch'][0] == 10
        X = np.random.default_rng(0).normal(size=(1, 5, 2, 10))
        assert np.allclose(pose_to_kp(body_centric_kp_to_pose(X)), X)
        with pytest.raises(AssertionError):
            mc.apply_config({'keypoints_exclude': ['neck']})
        mc.apply_config({})
        assert len(mc.keypointnames) == 12 and mc.nfeatures == 25 and len(mc.skeleton_edges) == 12
    finally:
        mc.apply_config({})


def test_load_data_keeps_the_modeled_keypoints(tmp_path):
    """ The data files keep all 12 keypoints; load_data returns the modeled ones, in order. """
    import mousellm.config as mc
    import experiments.mouse as em
    rng = np.random.default_rng(1)
    n = 40
    X = rng.normal(size=(12, 2, n, 2)).astype(np.float32)
    np.savez(tmp_path / 'd.npz', X=X, ids=np.tile([[0, 1]], (n, 1)), videoidx=np.zeros((n, 1), int),
             frames=np.arange(n)[:, None], arenabounds=np.tile([-30., 30., -30., 30.], (n, 1)),
             y=np.zeros((0, n, 2), np.float32), categories=np.array([], dtype='<U1'),
             kpnames=np.array(mc.ALL_KEYPOINTNAMES))
    cfg = {'discreteidx': [0, 1, 2], 'discretize_epsilon': np.array([.01, .01, .01]), 'categories': [],
           'augment_flip': False, 'max_n_videos': None}
    try:
        mc.apply_config({'keypoints_exclude': ['tail_middle', 'tail_tip']})
        Xl = em.load_data(cfg, str(tmp_path / 'd.npz'))[0]
        assert Xl.shape[0] == 10 and np.allclose(Xl, X[:10])
    finally:
        mc.apply_config({})


def test_vision_field_of_view_keeps_the_bins_ahead():
    """ vision_fov_deg keeps the direction bins whose centres are within half the field of view of the view
    direction, for both visions; the kept features equal those bins of the full 360-degree features. """
    import mousellm.config as mc
    from mousellm.features import compute_sensory, get_sensory_feature_idx
    rng = np.random.default_rng(2)
    Xkp = np.stack([straight_mouse(0., 0., .3), straight_mouse(8., 3., 2.)])[:, None]   # (2, 1, 2, 12)
    Xkp = Xkp + rng.normal(scale=.01, size=(2, 5, 2, 12))
    bounds = np.tile([-20., 20., -20., 20.], (5, 1))
    try:
        mc.apply_config({})
        full = compute_sensory(Xkp, 0, bounds)
        mc.apply_config({'vision_fov_deg': 300})
        b = mc.vision_bins()
        assert len(b) == 60 and b[0] == 6 and b[-1] == 65
        part = compute_sensory(Xkp, 0, bounds)
        idx = get_sensory_feature_idx()
        assert idx['othermice_vision'] == [0, 60] and part.shape[1] == full.shape[1] - 24
        assert np.allclose(part[:, :60], full[:, b])
        t0, t1 = idx['othermice_touch']
        assert np.allclose(part[:, t0:t1], full[:, 72:72 + t1 - t0])
        w0, w1 = idx['wall_vision']
        assert np.allclose(part[:, w0:w1], full[:, 72 + 144:][:, b])
    finally:
        mc.apply_config({})


def test_head_view_direction_follows_the_ears_to_nose_axis():
    """ vision_heading 'head' looks along the ears' midpoint to the nose; for a straight mouse that is its body axis,
    so the features match 'body'; turning only the head moves what it sees. """
    import mousellm.config as mc
    from mousellm.features import compute_sensory, view_direction
    X = np.stack([straight_mouse(0., 0., .7), straight_mouse(10., 0., 0.)])[:, None]      # (2, 1, 2, 12)
    bounds = np.array([[-50., 50., -50., 50.]])
    try:
        mc.apply_config({})
        body = compute_sensory(X, 0, bounds)
        mc.apply_config({'vision_heading': 'head'})
        assert np.allclose(view_direction(X[0]), .7)
        assert np.allclose(compute_sensory(X, 0, bounds), body)
        Y = X.copy()
        head = Y[0, 0, :, [0, 1, 2]].mean(axis=0)                               # rotate nose and ears by 0.5 rad
        c, s = np.cos(.5), np.sin(.5)
        for k in (0, 1, 2):
            d = Y[0, 0, :, k] - head
            Y[0, 0, :, k] = head + [c * d[0] - s * d[1], s * d[0] + c * d[1]]
        assert np.allclose(view_direction(Y[0]), 1.2)
        assert not np.allclose(compute_sensory(Y, 0, bounds)[:, :72], body[:, :72])
    finally:
        mc.apply_config({})


def test_threaded_sensory_equals_serial(monkeypatch):
    """ Chunks computed in threads give the same features as one after another. """
    import mousellm.features as mf
    rng = np.random.default_rng(3)
    Xkp = rng.normal(scale=10., size=(2, 1000, 2, 12))
    bounds = np.tile([-30., 30., -30., 30.], (1000, 1))
    monkeypatch.setattr(mf, 'SENSORY_CHUNK_N_FRAMES', 97)
    monkeypatch.setattr(mf, 'SENSORY_THREADS', 1)
    serial = mf.compute_sensory(Xkp, 1, bounds)
    monkeypatch.setattr(mf, 'SENSORY_THREADS', 4)
    assert np.array_equal(mf.compute_sensory(Xkp, 1, bounds), serial, equal_nan=True)


def test_bin_edges_absolute_are_in_raw_label_units(monkeypatch):
    """ config['bin_edges_absolute'] edges are raw velocities (cm/frame, rad/frame): after make_dataset, the Discretize
    edges times the label sd plus the label mean give them back (upstream left out the mean). """
    import mousellm.config as mc
    import experiments.mouse as em
    from apf.dataset import Zscore, Fusion, Discretize
    rng = np.random.default_rng(4)
    T = 400
    x = np.cumsum(np.full(T, .3) + rng.normal(scale=.1, size=T))          # walks forward: forward mean ~0.3 cm/frame
    one = np.stack([straight_mouse(xi, 0., 0.) for xi in x], axis=-1)            # (2, 12, T), facing +x
    one = one + rng.normal(scale=.02, size=one.shape)
    X = np.stack([np.moveaxis(one, 0, 1), np.moveaxis(one, 0, 1) + 20.], axis=-1)   # (12, 2, T, 2)
    ids = np.tile([[0, 1]], (T, 1))
    isstart = np.zeros((T, 2), bool); isstart[0] = True
    ones = np.ones((T, 2), bool)
    bounds = np.tile([-1000., 1000., -1000., 1000.], (T, 1))
    monkeypatch.setattr(em, 'load_data', lambda config, filename, debug=False:
                        (X, ids, isstart, ones, ones, np.zeros((0, T, 2)), [], bounds))
    from types import SimpleNamespace
    monkeypatch.setattr(em, 'Dataset', lambda inputs, labels, **kw:          # the labels are all this checks
                        SimpleNamespace(inputs=inputs, labels=labels, get_params=lambda: {}))
    edges = {0: [-1., -.05, .05, .2, .4, 1.], 1: [-1., -.1, -.02, .02, .1, 1.], 2: [-1., -.1, -.01, .01, .1, 1.]}
    cfg = {'intrainfile': 'x', 'contextl': 16, 'discreteidx': [0, 1, 2], 'discretize_nbins': 5,
           'discretize_epsilon': np.array([.01, .01, .01]), 'bin_edges_absolute': edges}
    try:
        mc.apply_config({})
        ds = em.make_dataset(cfg, 'intrainfile', debug=False)
        ops = ds.labels['velocity'].operations
        z = [o for o in ops if isinstance(o, Zscore)][-1]
        disc = [o for o in [o for o in ops if isinstance(o, Fusion)][-1].operations if isinstance(o, Discretize)][0]
        assert abs(z.mean[0]) > .1                                        # the shift the old code made
        back = disc.bin_edges * z.std[:3, None] + z.mean[:3, None]
        assert np.allclose(back, np.array([edges[i] for i in range(3)]), atol=1e-6)
    finally:
        mc.apply_config({})


def test_every_setting_apply_config_reads_is_in_the_dataset_cache_key():
    """ Datasets built under different labmouse settings must not share a cache file: every config entry
    mousellm.config.apply_config reads is in flyllm.prepare.DATASET_CONFIG_KEYS. """
    import mousellm.config as mc
    from flyllm.prepare import DATASET_CONFIG_KEYS

    class Recorder(dict):
        seen = set()

        def get(self, k, default=None):
            self.seen.add(k)
            return super().get(k, default)
    try:
        mc.apply_config(Recorder())
    finally:
        mc.apply_config({})
    assert Recorder.seen and Recorder.seen <= set(DATASET_CONFIG_KEYS), Recorder.seen - set(DATASET_CONFIG_KEYS)


def test_next_pose_labels_round_trip_and_feed_back_changes():
    """ pose_label 'next' (VelocityNextPose): the global part is Velocity's; the relative part is the next frame's
    relative pose; invert from x0 gives the poses back; input_velocity turns the labels into Velocity's changes. """
    import mousellm.config as mc
    from apf.dataset import Velocity
    from experiments.mouse import VelocityNextPose, BodyCentricKP
    rng = np.random.default_rng(5)
    T = 30
    X = np.stack([straight_mouse(.3 * t, .1 * t, .05 * t) for t in range(T)])[None]   # (1, T, 2, 12)
    X = X + rng.normal(scale=.05, size=X.shape)
    pose = BodyCentricKP().apply(X)                                                   # (1, T, 25)
    vel = Velocity(featrelative=mc.featrelative, featangle=mc.featangle).apply(pose)
    nxt = VelocityNextPose(featrelative=mc.featrelative, featangle=mc.featangle)
    lab = nxt.apply(pose)
    g, l = nxt.global_inds, nxt.local_inds
    assert nxt.name == 'velocity'
    assert np.allclose(lab[..., g], vel[..., g], equal_nan=True)
    assert np.allclose(lab[0, :-1][:, l], pose[0, 1:][:, l])
    back = nxt.invert(lab[:, :-1], x0=pose[:, 0])
    assert np.allclose(back[0], pose[0, :-1], atol=1e-6)
    fed = nxt.input_velocity(lab[:, :-1], pose[:, 0])
    assert np.allclose(fed, vel[:, :-1], atol=1e-9)


def test_make_dataset_pose_label_next_labels_the_next_relative_pose(monkeypatch):
    """ config pose_label 'next': the continuous labels are the next frame's relative pose (z-scored); the
    previous-movement inputs are still changes. """
    import mousellm.config as mc
    import experiments.mouse as em
    from types import SimpleNamespace
    from apf.dataset import Zscore, Fusion
    rng = np.random.default_rng(6)
    T = 200
    X = np.stack([np.stack([straight_mouse(.3 * t, 0., .02 * t), straight_mouse(20., .2 * t, 1.)], -1)
                  for t in range(T)], axis=2) + rng.normal(scale=.03, size=(2, 12, T, 2))  # (2, 12, T, 2)
    X = np.moveaxis(X, 0, 1)                                                                 # (12, 2, T, 2)
    ids = np.tile([[0, 1]], (T, 1))
    isstart = np.zeros((T, 2), bool); isstart[0] = True
    ones = np.ones((T, 2), bool)
    bounds = np.tile([-1000., 1000., -1000., 1000.], (T, 1))
    monkeypatch.setattr(em, 'load_data', lambda config, filename, debug=False:
                        (X, ids, isstart, ones, ones, np.zeros((0, T, 2)), [], bounds))
    monkeypatch.setattr(em, 'Dataset', lambda inputs, labels, **kw:
                        SimpleNamespace(inputs=inputs, labels=labels, get_params=lambda: {}))
    cfg = {'intrainfile': 'x', 'contextl': 16, 'discreteidx': [0, 1, 2], 'discretize_nbins': 5,
           'discretize_epsilon': np.array([.01, .01, .01]), 'pose_label': 'next'}
    try:
        mc.apply_config({})
        ds = em.make_dataset(cfg, 'intrainfile', debug=False)
        lab = ds.labels['velocity']
        z = [o for o in lab.operations if isinstance(o, Zscore)][-1]
        assert any(isinstance(o, em.VelocityNextPose) for o in lab.operations)
        pose = em.BodyCentricKP().apply(np.moveaxis(X, (0, 1, 2, 3), (3, 2, 1, 0)))           # (2, T, 25)
        cont = lab.array[..., -22:] * z.std[3:] + z.mean[3:]                                  # continuous part, raw
        assert np.allclose(cont[:, :-1], pose[:, 1:, 3:], atol=1e-4)
        vin = ds.inputs['velocity']
        assert not any(isinstance(o, em.VelocityNextPose) for o in vin.operations)
    finally:
        mc.apply_config({})


def test_sex_context_maps_videos_and_flipped_copies(tmp_path):
    """ context_sex: [own is male, partner is male] per mouse and frame, from <stem>_sessions.csv; flipped copies
    (videoidx + n_videos) map back to their video. """
    from experiments.mouse import sex_context
    (tmp_path / 'd_sessions.csv').write_text('videoidx,sex_0,sex_1\n0,male,female\n1,female,female\n')
    v = np.array([0, 0, 1, 2, 3])                                  # 2, 3: the flipped copies of 0, 1
    c = sex_context(str(tmp_path / 'd.npz'), v[:, None], 2)
    assert c.shape == (2, 5, 2)
    assert c[0, :, 0].tolist() == [1, 1, 0, 1, 0] and c[0, :, 1].tolist() == [0, 0, 0, 0, 0]
    assert c[1, :, 0].tolist() == [0, 0, 0, 0, 0] and c[1, :, 1].tolist() == [1, 1, 0, 1, 0]
    # a split numbered from 40 (as val is), flipped copies at 40 + 41 + i
    (tmp_path / 'v_sessions.csv').write_text('videoidx,sex_0,sex_1\n40,female,male\n41,female,female\n')
    c = sex_context(str(tmp_path / 'v.npz'), np.array([40, 41, 82, 83])[:, None], 2)
    assert c[1, :, 0].tolist() == [1, 0, 1, 0] and c[0, :, 1].tolist() == [1, 0, 1, 0]


def test_make_dataset_adds_the_sex_context_input(monkeypatch, tmp_path):
    """ config context_sex adds an input group 'context' with no operations; without it there is none. """
    import mousellm.config as mc
    import experiments.mouse as em
    from types import SimpleNamespace
    rng = np.random.default_rng(9)
    T = 60
    X = np.stack([np.stack([straight_mouse(.3 * t, 0., 0.), straight_mouse(20., .2 * t, 1.)], -1)
                  for t in range(T)], axis=2) + rng.normal(scale=.03, size=(2, 12, T, 2))
    X = np.moveaxis(X, 0, 1)
    ids = np.tile([[0, 1]], (T, 1))
    isstart = np.zeros((T, 2), bool); isstart[0] = True
    ones = np.ones((T, 2), bool)
    bounds = np.tile([-1000., 1000., -1000., 1000.], (T, 1))
    (tmp_path / 'train_sessions.csv').write_text('videoidx,sex_0,sex_1\n0,female,male\n')
    base = (X, ids, isstart, ones, ones, np.zeros((0, T, 2)), [], bounds)
    monkeypatch.setattr(em, 'load_data', lambda config, filename, debug=False:
                        base + ((np.zeros((T, 1), int),) if config.get('context_sex') else ()))
    monkeypatch.setattr(em, 'Dataset', lambda inputs, labels, **kw:
                        SimpleNamespace(inputs=inputs, labels=labels, get_params=lambda: {}))
    cfg = {'intrainfile': str(tmp_path / 'train.npz'), 'contextl': 16, 'discreteidx': [0, 1, 2],
           'discretize_nbins': 5, 'discretize_epsilon': np.array([.01, .01, .01])}
    try:
        mc.apply_config({})
        assert 'context' not in em.make_dataset(cfg, 'intrainfile', debug=False).inputs
        ds = em.make_dataset(dict(cfg, context_sex=True), 'intrainfile', debug=False)
        c = ds.inputs['context']
        assert c.operations == [] and c.array.shape == (2, T, 2)
        assert np.all(c.array[0] == [0, 1]) and np.all(c.array[1] == [1, 0])     # mouse 0 female, mouse 1 male
    finally:
        mc.apply_config({})


def test_rearing_adds_body_pitch_and_nose_height_to_the_pose(tmp_path):
    """ config 'rearing' (D-44): the pose ends with body pitch (rad) and nose height (cm) from the files' heights 'Z';
    load_data stacks Z as a third coordinate and swaps left/right heights in flipped copies; BodyCentricKP round trips
    x, y and the nose height; sensory features ignore the height. """
    import mousellm.config as mc
    import experiments.mouse as em
    rng = np.random.default_rng(10)
    n = 30
    X = rng.normal(size=(12, 2, n, 2)).astype(np.float32)
    Z = np.abs(rng.normal(size=(12, n, 2))).astype(np.float32)
    np.savez(tmp_path / 'd.npz', X=X, Z=Z, ids=np.tile([[0, 1]], (n, 1)), videoidx=np.zeros((n, 1), int),
             frames=np.arange(n)[:, None], arenabounds=np.tile([-30., 30., -30., 30.], (n, 1)),
             y=np.zeros((0, n, 2), np.float32), categories=np.array([], dtype='<U1'),
             kpnames=np.array(mc.ALL_KEYPOINTNAMES))
    cfg = {'discreteidx': [0, 1, 2], 'discretize_epsilon': np.array([.01, .01, .01]), 'categories': [],
           'augment_flip': True, 'max_n_videos': None}
    try:
        mc.apply_config({'rearing': True, 'keypoints_exclude': ['tail_middle', 'tail_tip']})
        assert mc.posenames[-2:] == ['body_pitch', 'nose_height'] and mc.nfeatures == 23 and mc.featrelative[-2:].all()
        Xl = em.load_data(cfg, str(tmp_path / 'd.npz'))[0]                       # (10, 3, 2n, 2)
        assert Xl.shape == (10, 3, 2 * n, 2)
        assert np.allclose(Xl[:, 2, :n], Z[:10])
        fl = np.array([mc.ALL_KEYPOINTNAMES.index(k.replace('left', 'X').replace('right', 'left').replace('X', 'right'))
                       for k in mc.ALL_KEYPOINTNAMES[:10]])
        assert np.allclose(Xl[:, 2, n:], Z[fl])                                    # mirrored copies: L/R heights swap
        kp = np.moveaxis(Xl[..., :n, :], (0, 1, 2, 3), (3, 2, 1, 0)).astype(float)  # (A, T, 3, K)
        pose = em.BodyCentricKP().apply(kp)
        b = kp[..., mc.kpheading_front] - kp[..., mc.kpheading_back]
        assert np.allclose(pose[..., -2], np.arctan2(b[..., 2], np.linalg.norm(b[..., :2], axis=-1)))
        assert np.allclose(pose[..., -1], kp[..., 2, mc.keypointnames.index('nose')])
        back = em.BodyCentricKP().invert(pose)
        assert back.shape == kp.shape and np.allclose(back[..., :2, :], kp[..., :2, :], atol=1e-5)
        assert np.allclose(back[..., 2, 0], kp[..., 2, 0]) and np.isnan(back[..., 2, 1:]).all()
        bounds = np.tile([-30., 30., -30., 30.], (n, 1))
        s3 = np.asarray(em.Sensory()(kp, arena_bounds=bounds))
        s2 = np.asarray(em.Sensory()(kp[..., :2, :], arena_bounds=bounds))
        assert np.array_equal(s3, s2, equal_nan=True)
        mc.apply_config({'keypoints_exclude': ['tail_middle', 'tail_tip']})
        assert mc.nfeatures == 21
    finally:
        mc.apply_config({})


def test_rearing_needs_heights_in_the_data(tmp_path):
    import mousellm.config as mc
    import experiments.mouse as em
    n = 10
    np.savez(tmp_path / 'd.npz', X=np.zeros((12, 2, n, 2), np.float32), ids=np.tile([[0, 1]], (n, 1)),
             videoidx=np.zeros((n, 1), int), frames=np.arange(n)[:, None],
             arenabounds=np.tile([-30., 30., -30., 30.], (n, 1)), y=np.zeros((0, n, 2), np.float32),
             categories=np.array([], dtype='<U1'), kpnames=np.array(mc.ALL_KEYPOINTNAMES))
    try:
        mc.apply_config({'rearing': True})
        with pytest.raises(ValueError, match='heights'):
            em.load_data({'discreteidx': [0, 1, 2], 'discretize_epsilon': np.array([.01] * 3), 'categories': [],
                          'augment_flip': False, 'max_n_videos': None}, str(tmp_path / 'd.npz'))
    finally:
        mc.apply_config({})


def _anat_cfg():
    return {'pose_repr': 'anatomical', 'keypoints_extra': ['head'],
            'keypoints_exclude': ['tail_middle', 'tail_tip', 'left_ear', 'right_ear']}


def _synthetic_mouse_3d(n=40, seed=0):
    """ (A=2, n, 3, 9) keypoints of a plausible mouse in the anatomical config's order (nose, neck, forepaws, center,
    hindpaws, tail base, head), built from random joint angles with mousellm.anatomy.rebuild. """
    import mousellm.config as mc
    from mousellm import anatomy
    rng = np.random.default_rng(seed)
    P = len(mc.posenames)
    pose = np.zeros((2, n, P))
    names = mc.posenames
    def put(nm, v):
        pose[..., names.index(nm)] = v
    put('center_x', rng.uniform(-20, 20, (2, n))); put('center_y', rng.uniform(-20, 20, (2, n)))
    put('orientation', rng.uniform(-np.pi, np.pi, (2, n))); put('center_z', rng.uniform(2, 5, (2, n)))
    put('root_pitch', rng.uniform(-1., -.2, (2, n))); put('root_roll', rng.uniform(-.3, .3, (2, n)))
    for nm in ('lumbar_bend', 'lumbar_flex', 'lumbar_roll', 'cervical_bend'):
        put(nm, rng.uniform(-.4, .4, (2, n)))
    put('cervical_flex', rng.uniform(.5, 1.5, (2, n)))
    put('len_thorax', rng.uniform(3, 5, (2, n))); put('len_skull', rng.uniform(2, 3.5, (2, n)))
    off = np.array([[-2.5, 0, 0], [-1, 1, -.5], [-1, -1, -.5], [-.5, 1, -.5], [-.5, -1, -.5], [.8, 0, .5]])
    return anatomy.rebuild(pose, off), pose, off


def test_extra_head_keypoint_replaces_the_ears():
    """ keypoints_extra ['head'] (D-47 (b)): 13 keypoints in the files, 'head' last; the ears may then be excluded;
    vision is from between the nose and the Head node, along Head -> nose; settings reset with apply_config({}). """
    import mousellm.config as mc
    from mousellm.features import view_direction
    try:
        mc.apply_config({'keypoints_extra': ['head'], 'keypoints_exclude': ['tail_middle', 'tail_tip', 'left_ear',
                                                                            'right_ear']})
        assert mc.ALL_KEYPOINTNAMES[-1] == 'head' and len(mc.ALL_KEYPOINTNAMES) == 13
        assert mc.keypointnames == ['nose', 'neck', 'left_forepaw', 'right_forepaw', 'center', 'left_hindpaw',
                                    'right_hindpaw', 'tail_base', 'head']
        assert [mc.keypointnames[i] for i in mc.kphead] == ['nose', 'head']
        assert ['nose', 'head'] in [[mc.keypointnames[a], mc.keypointnames[b]] for a, b in mc.skeleton_edges]
        mc.SENSORY_PARAMS['vision_heading'] = 'head'
        kp = np.zeros((5, 2, 9))
        kp[:, :, mc.keypointnames.index('head')] = [0, 0]
        kp[:, :, mc.keypointnames.index('nose')] = [0, 1]
        assert np.allclose(view_direction(kp), np.pi / 2)
        with pytest.raises(AssertionError):
            mc.apply_config({'keypoints_exclude': ['left_ear']})               # no head: the ears are needed
    finally:
        mc.apply_config({})
    assert len(mc.ALL_KEYPOINTNAMES) == 12 and 'head' not in mc.keypointnames


def test_anatomical_pose_round_trips_and_constrains():
    """ pose_repr 'anatomical' (D-46 lane (f)): keypoints built from joint angles decompose back to the same angles,
    rebuild to the same keypoints with the per-track offsets apply fits, and constrain clips to the fitted range. """
    import mousellm.config as mc
    from mousellm.anatomy import AnatomicalPose
    try:
        mc.apply_config(_anat_cfg())
        assert mc.posenames[:4] == ['center_x', 'center_y', 'orientation', 'center_z'] and mc.nfeatures == 13
        assert 'cervical_roll' not in mc.posenames and mc.featangle[mc.posenames.index('cervical_flex')]
        kp, pose, off = _synthetic_mouse_3d()
        ids = np.tile([[3, 4]], (kp.shape[1], 1))
        op = AnatomicalPose()
        got = op.apply(kp, ids=ids)
        assert np.allclose(got, pose, atol=1e-8)
        assert set(op.offsets) == {3, 4} and np.allclose(op.offsets[3], off) and np.allclose(op.default_offsets, off)
        back = op.invert(got[:, 7], ids=[3, 4])                                   # as apf.simulation calls it
        assert np.allclose(back, kp[:, 7], atol=1e-8)
        assert np.allclose(op.invert(got), kp, atol=1e-8)                        # population offsets
        wild = got[:, 0].copy()
        wild[:, mc.posenames.index('lumbar_bend')] = 3.
        c = op.constrain(wild)
        assert c[0, mc.posenames.index('lumbar_bend')] == op.hi[mc.posenames.index('lumbar_bend')]
        assert np.array_equal(c[:, :3], wild[:, :3])                             # globals untouched
    finally:
        mc.apply_config({})


def test_make_dataset_anatomical_from_a_13_keypoint_file(monkeypatch, tmp_path):
    """ make_dataset with pose_repr 'anatomical' reads a file with the Head node and heights, builds the 13-feature
    anatomical pose (NaN iff no data), and its labels' pose operation inverts to the modeled keypoints; a 12-keypoint
    config reads the same file (the extra row dropped). """
    import mousellm.config as mc
    import experiments.mouse as em
    from apf.dataset import get_operation
    try:
        mc.apply_config(_anat_cfg())
        kp, pose, off = _synthetic_mouse_3d(n=60, seed=3)                       # (2, n, 3, 9)
        n = kp.shape[1]
        names13 = list(mc.ALL_KEYPOINTNAMES)
        X = np.zeros((13, 3, n, 2), np.float32)
        for j, nm in enumerate(mc.keypointnames):
            X[names13.index(nm)] = np.moveaxis(kp[:, :, :, j], (0, 1, 2), (2, 1, 0))
        for nm in ('left_ear', 'right_ear', 'tail_middle', 'tail_tip'):        # not modeled: anywhere finite
            X[names13.index(nm)] = X[names13.index('neck')]
        np.savez(tmp_path / 'train.npz', X=X[:, :2], Z=X[:, 2], ids=np.tile([[0, 1]], (n, 1)),
                 videoidx=np.zeros((n, 1), int), frames=np.arange(n)[:, None],
                 arenabounds=np.tile([-30., 30., -30., 30.], (n, 1)), y=np.zeros((0, n, 2), np.float32),
                 categories=np.array([], dtype='<U1'), kpnames=np.array(names13))
        config = mc.read_config(os.path.join(os.path.dirname(mc.__file__), 'configs',
                                             'config_labmouse_3d_anat_20261215.json'))
        config.update({'intrainfile': str(tmp_path / 'train.npz'), 'augment_flip': False, 'contextl': 16,
                       'max_n_videos': None})
        from types import SimpleNamespace                                         # no training windows needed
        monkeypatch.setattr(em, 'Dataset', lambda inputs, labels, **kw:
                            SimpleNamespace(inputs=inputs, labels=labels, get_params=lambda: {}))
        out = em.make_dataset(config, 'intrainfile', return_all=True, debug=False)
        posed = out[3]
        assert posed.array.shape == (2, n, 13) and np.allclose(posed.array, pose, atol=1e-4)
        op = get_operation(out[0].labels['velocity'].operations, 'pose')
        assert op is not None and hasattr(op, 'constrain')
        assert np.allclose(op.invert(posed.array[:, 5], ids=[0, 1]), kp[:, 5], atol=1e-3)
        mc.apply_config({'keypoints_exclude': ['tail_middle', 'tail_tip']})
        Xl = em.load_data({'discreteidx': [0, 1, 2], 'discretize_epsilon': np.array([.01] * 3), 'categories': [],
                           'augment_flip': False, 'max_n_videos': None},
                          str(tmp_path / 'train.npz'))[0]
        assert Xl.shape[:2] == (10, 2)
    finally:
        mc.apply_config({})


def test_debug_plots_draw_3d_keypoints_from_above():
    """ training's debug plots (flyllm.plotting.plot_fly) take (n_keypoints, 3) poses of the 3-D models (rearing,
    anatomical): the height row is dropped (the a01 launch crashed here, 2026-12-15). """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from flyllm.plotting import plot_fly
    pose = np.random.default_rng(1).normal(size=(9, 3))
    fig, ax = plt.subplots()
    out = plot_fly(pose, kptidx=np.arange(9), skelidx=np.array([[0, 1], [1, 2]]), ax=ax)
    assert out[1] is not None
    plt.close(fig)


def test_flattened_decoder_mask_is_on_the_models_device():
    """ APF builds models inside a torch.device context (apf.models.initialize_model); the autoregressive decoder's
    causal mask must land there too (it stayed on the CPU, and DDP refused it: a04, 2026-12-16). """
    import torch
    from apf.models import FlattenedDecoderTransformer
    with torch.device('meta'):
        dec = FlattenedDecoderTransformer(32, 5, 7, d_dec=16, nhead=2, nlayers=1, d_hid=32)
    assert dec.mask.device.type == 'meta' and dec.heads[0].weight.device.type == 'meta'


def test_anatomical_body_heading_round_trips():
    """ anatomical_heading 'body' (a05): orientation is the tail base -> neck heading, as BodyCentricKP's, and the pelvis
    heading becomes root_yaw; keypoints round-trip as with the pelvis heading. """
    import mousellm.config as mc
    from mousellm.anatomy import AnatomicalPose
    from mousellm.features import body_centric_kp
    try:
        mc.apply_config(_anat_cfg())
        kp, _, _ = _synthetic_mouse_3d(n=30, seed=5)
        mc.apply_config({**_anat_cfg(), 'anatomical_heading': 'body'})
        assert 'root_yaw' in mc.posenames and mc.featangle[mc.posenames.index('root_yaw')] and mc.nfeatures == 14
        op = AnatomicalPose()
        pose = op.apply(kp, ids=np.tile([[1, 2]], (kp.shape[1], 1)))
        _, _, theta = body_centric_kp(kp[..., :2, :])
        d = np.angle(np.exp(1j * (pose[..., 2] - theta)))
        assert np.allclose(d, 0, atol=1e-6)
        assert np.allclose(op.invert(pose[:, 4], ids=[1, 2]), kp[:, 4], atol=1e-6)
    finally:
        mc.apply_config({})


def test_anatomical_2d_keeps_only_in_plane_features():
    """ anatomical_dims '2d' (diagnosis d02): with the heights zeroed, the pose is centre x, y, heading, lumbar bend,
    head yaw and the two lengths, and flat keypoints round-trip exactly. """
    import mousellm.config as mc
    from mousellm.anatomy import AnatomicalPose
    try:
        mc.apply_config(_anat_cfg())
        from mousellm import anatomy
        _, pose3, off = _synthetic_mouse_3d(n=20, seed=7)
        for nm in ('center_z', 'root_pitch', 'root_roll', 'lumbar_flex', 'lumbar_roll', 'cervical_flex'):
            pose3[..., mc.posenames.index(nm)] = 0.                             # a flat, rigid mouse
        off = off.copy()
        off[:, 2] = 0.
        kp = anatomy.rebuild(pose3, off)
        assert np.allclose(kp[..., 2, :], 0)
        mc.apply_config({**_anat_cfg(), 'anatomical_dims': '2d'})
        assert mc.posenames == ['center_x', 'center_y', 'orientation', 'lumbar_bend', 'cervical_bend', 'len_thorax',
                                'len_skull']
        op = AnatomicalPose()
        pose = op.apply(kp, ids=np.tile([[1, 2]], (kp.shape[1], 1)))
        assert np.isfinite(pose).all()
        assert np.allclose(op.invert(pose[:, 3], ids=[1, 2]), kp[:, 3], atol=1e-6)
    finally:
        mc.apply_config({})


def test_social_inputs_are_off_by_default_and_appended_as_their_own_groups():
    """ config 'social_inputs' and 'partner_vision_parts' add input groups after the others, each its own group (so
    its own embedding); off by default, which keeps the sensory layout. """
    import mousellm.config as mc
    try:
        mc.apply_config({'wall_touch': True})
        base = get_sensory_feature_idx()
        n = max(v[1] for v in base.values())
        mc.apply_config({'wall_touch': True, 'social_inputs': ['partner_pose', 'snout', 'odor'],
                         'partner_vision_parts': True})
        idx = get_sensory_feature_idx()
        for k, v in base.items():
            assert idx[k] == v
        nv = len(mc.vision_bins())
        assert idx['othermice_vision_head'] == [n, n + nv]
        assert idx['snout'] == [n + nv, n + nv + 12]                  # a fixed order: snout, odor, partner_pose
        assert idx['odor'] == [n + nv + 12, n + nv + 18]
        assert idx['partner_pose'] == [n + nv + 18, n + nv + 21]
        with pytest.raises(AssertionError):
            mc.apply_config({'social_inputs': ['smell']})
    finally:
        mc.apply_config({})


def test_snout_and_odor_give_nearness_and_direction_in_the_view_frame():
    """ A partner whose tail base is 2 cm straight ahead of the nose: the snout's rear part is g = 1 - 2 / 4 ahead
    (x = g, y = 0); turned so that it is to the left, y = g.  Odour from the rear is exp(-d / length) in the same
    direction; an untracked partner is felt as nothing. """
    import mousellm.config as mc
    from mousellm.features import compute_snout, compute_odor
    me = straight_mouse(0., 0., 0.)                                   # facing +x
    nose = me[:, keypointnames.index('nose')]
    # a partner facing away along +x, its tail base 2 cm ahead of my nose
    other = straight_mouse(0., 0., 0.)
    other = other - other[:, [keypointnames.index('tail_base')]] + (nose + [2., 0.])[:, None]
    try:
        mc.apply_config({})
        s = compute_snout(nose[None], np.zeros(1), other[None])[:, 0]
        assert np.allclose(s[9:12], [.5, .5, 0.], atol=1e-6)          # rear: g, g x, g y
        assert s[0] == 0                                              # its nose is 8 cm away: beyond the snout
        s_left = compute_snout(nose[None], np.array([-np.pi / 2]), other[None])[:, 0]   # looking along -y
        assert np.allclose(s_left[9:12], [.5, 0., .5], atol=1e-6)
        o = compute_odor(nose[None], np.zeros(1), other[None])[:, 0]
        c = np.exp(-2. / mc.BODY_LENGTH_CM)
        assert np.allclose(o[3:6], [c, c, 0.], atol=1e-6)
        assert np.allclose(compute_snout(nose[None], np.zeros(1), np.full((1, 2, N_KEYPOINTS), np.nan)), 0.)
        assert np.allclose(compute_odor(nose[None], np.zeros(1), np.full((1, 2, N_KEYPOINTS), np.nan)), 0.)
    finally:
        mc.apply_config({})


def test_snout_body_part_is_the_nearest_point_of_the_partners_body_axis():
    """ The 'body' part is the nearest point on the neck - Trunk - tail base polyline, not a keypoint: a nose 1 cm
    beside the middle of the partner's flank feels it at 1 cm, straight to the side. """
    import mousellm.config as mc
    from mousellm.features import compute_snout
    other = straight_mouse(0., 0., 0.)                               # along x, Trunk at the origin
    mid = (other[:, keypointnames.index('neck')] + other[:, keypointnames.index('center')]) / 2
    nose = mid + [0., 1.]                                            # 1 cm to its left, looking along -x
    try:
        mc.apply_config({})
        s = compute_snout(nose[None], np.array([np.pi]), other[None])[:, 0]
        g = 1. - 1. / 4.
        assert np.allclose(s[6:9], [g, 0., g], atol=1e-6)            # straight to the left of a mouse facing -x
    finally:
        mc.apply_config({})


def test_partner_pose_sees_a_partner_facing_this_mouse_and_nothing_behind():
    """ A partner ahead facing back toward this mouse: its heading relative to the view direction is pi (x = -v,
    y = 0) and it faces this mouse (facing = v); behind, outside a 300-degree field of view, all 0. """
    import mousellm.config as mc
    from mousellm.features import compute_partner_pose
    me = straight_mouse(0., 0., 0.)
    head = me[:, kphead].mean(-1)
    ahead = straight_mouse(10., 0., np.pi)
    behind = straight_mouse(-12., 0., 0.)
    try:
        mc.apply_config({'vision_fov_deg': 300})
        p = compute_partner_pose(head[None], np.zeros(1), ahead[None])[:, 0]
        assert p[0] < -.3 and abs(p[1]) < 1e-6 and p[2] > .3 and np.isclose(-p[0], p[2], atol=1e-3)
        assert np.allclose(compute_partner_pose(head[None], np.zeros(1), behind[None]), 0.)
    finally:
        mc.apply_config({})


def test_compute_sensory_with_social_inputs_has_no_nan_where_there_is_data():
    """ With every social input on, compute_sensory fills the new groups for every frame with data, and the old
    groups are unchanged. """
    import mousellm.config as mc
    from mousellm.features import compute_sensory
    rng = np.random.default_rng(5)
    Xkp = np.stack([straight_mouse(0., 0., .3), straight_mouse(5., 2., 2.)])[:, None] + \
        rng.normal(scale=.5, size=(2, 20, 2, N_KEYPOINTS))
    bounds = np.tile([-20., 20., -20., 20.], (20, 1))
    try:
        mc.apply_config({'vision_fov_deg': 300, 'vision_heading': 'head'})
        old = compute_sensory(Xkp, 0, bounds)
        mc.apply_config({'vision_fov_deg': 300, 'vision_heading': 'head', 'partner_vision_parts': True,
                         'social_inputs': ['snout', 'odor', 'partner_pose']})
        new = compute_sensory(Xkp, 0, bounds)
        assert new.shape[1] == old.shape[1] + 60 + 21 and not np.isnan(new).any()
        assert np.allclose(new[:, :old.shape[1]], old)
        vh = get_sensory_feature_idx()['othermice_vision_head']
        h = new[:, vh[0]:vh[1]]
        assert h.min() >= 0 and h.max() <= 1 and (h > 0).any()        # the head end (nose, ears) in view
        assert ((h > 0).sum(1) <= (new[:, :60] > 0).sum(1) + 3).all()  # a part: about as narrow as the whole or less
    finally:
        mc.apply_config({})


def _write_shard(path, vid, T=400, seed=0):
    """ A vfport-format file of one session, and its <stem>_sessions.csv: two mice circling near the walls at
    different speeds, so they meet, touch the walls and vary every input. """
    rng = np.random.default_rng(seed)

    def circling(r, w, phase, t):
        a = phase + w * t
        return straight_mouse(r * np.cos(a), r * np.sin(a), a + np.pi / 2)
    X = np.stack([np.stack([circling(26., .03, 0., t), circling(23., -.02, 1. + seed, t)], -1)
                  for t in range(T)], axis=2) + rng.normal(scale=.3, size=(2, 12, T, 2))
    X = np.moveaxis(X, 0, 1).astype(np.float32)                                   # (12, 2, T, 2)
    np.savez(path, X=X, ids=np.tile([[2 * vid, 2 * vid + 1]], (T, 1)), videoidx=np.full((T, 1), vid),
             frames=np.arange(T)[:, None], arenabounds=np.tile([-31.75, 31.75, -31.75, 31.75], (T, 1)),
             y=np.zeros((0, T, 2), np.float32), categories=np.array([], dtype='<U1'),
             kpnames=np.array(list(keypointnames)))
    stem = os.path.splitext(str(path))[0]
    with open(f'{stem}_sessions.csv', 'w') as f:
        f.write(f'videoidx,request\n{vid},User/s{vid}\n')


def _h05_config(tmp_path, **kw):
    import mousellm.config as mc
    config = mc.read_config(os.path.join(os.path.dirname(mc.__file__), 'configs',
                                         'config_labmouse_2d_v2fovbins_20261215.json'))
    config.update({'datadir': str(tmp_path), 'intrainfilestr': 'train_a.npz', 'invalfilestr': 'val.npz',
                   'intrainfile': str(tmp_path / 'train_a.npz'), 'invalfile': str(tmp_path / 'val.npz'),
                   'contextl': 16, 'max_n_videos': None, 'num_workers': 0, 'batch_size': 4})
    config.update(kw)
    return config


def _items(ds):
    return [ds[i] for i in range(len(ds))]


def _same_items(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        for k in ('input', 'labels', 'labels_discrete', 'useoutputmask'):
            if k in x:
                assert np.array_equal(np.asarray(x[k]), np.asarray(y[k])), k


def test_memmap_dataset_cache_reloads_exactly_the_built_datasets(tmp_path, monkeypatch):
    """ dataset_cache_format 'memmap' (scaling study): the datasets' large arrays become .npy files opened
    memory-mapped; the reloaded train and val datasets give exactly the items, chunks and parameters of the build,
    without the intermediates. """
    import mousellm.config as mc
    import flyllm.prepare as fp
    from flyllm.prepare import init_datasets
    monkeypatch.setattr(fp, '_MEMMAP_MIN_BYTES', 0)                       # tiny test arrays go to files too
    for name, vid in (('train_a', 0), ('val', 5)):
        _write_shard(tmp_path / f'{name}.npz', vid, seed=vid)
    try:
        import torch

        def seeded():                                                       # building draws random numbers
            np.random.seed(123)
            torch.manual_seed(456)
        seeded()
        c0 = _h05_config(tmp_path)
        built = init_datasets(c0, res={'config': c0})          # one dict: building writes dataset_params into it
        cfg = _h05_config(tmp_path, dataset_cache_dir=str(tmp_path / 'cache'), dataset_cache_format='memmap')
        seeded()
        first = init_datasets(cfg, res={'config': cfg})                     # builds, saves, reopens memory-mapped
        c2 = _h05_config(tmp_path, dataset_cache_dir=str(tmp_path / 'cache'), dataset_cache_format='memmap')
        again = init_datasets(c2, res={'config': c2})
        for r in (first, again):
            assert isinstance(r['train_dataset'].inputs['sensory'].array, np.memmap)
            assert 'train_data' not in r or r.get('train_data') is None
            assert np.array_equal(r['train_dataset'].chunk_indices, built['train_dataset'].chunk_indices)
            _same_items(_items(r['train_dataset']), _items(built['train_dataset']))
            _same_items(_items(r['val_dataset']), _items(built['val_dataset']))
        assert np.array_equal(again['train_dataset'].frame_videoidx, built['train_dataset'].frame_videoidx)
        assert set(np.unique(built['train_dataset'].frame_videoidx)) == {0}       # flipped copies map back
    finally:
        mc.apply_config({})


def test_train_shards_join_parts_built_with_the_first_shards_operations(tmp_path, monkeypatch):
    """ train_shards: the first shard fits the operations, the others reuse them; the ShardedDataset's items are
    the parts' items; train_sessions keeps only the listed sessions; its chunk counts per start offset match
    retiling. """
    import mousellm.config as mc
    from flyllm.prepare import init_datasets
    from apf.dataset import ShardedDataset
    from apf.training import chunk_counts_by_start_offset
    import flyllm.prepare as fp
    monkeypatch.setattr(fp, '_MEMMAP_MIN_BYTES', 0)
    for name, vid in (('train_a', 0), ('train_b', 1), ('val', 5)):
        _write_shard(tmp_path / f'{name}.npz', vid, seed=vid)
    try:
        kw = dict(dataset_cache_dir=str(tmp_path / 'cache'), dataset_cache_format='memmap',
                  train_shards=['train_a.npz', 'train_b.npz'])
        cfg = _h05_config(tmp_path, **kw)
        r = init_datasets(cfg, res={'config': cfg})
        ds = r['train_dataset']
        assert isinstance(ds, ShardedDataset) and len(ds.parts) == 2
        a, b = ds.parts
        assert len(ds) == len(a) + len(b)
        _same_items(_items(ds), _items(a) + _items(b))
        za = a.inputs['sensory'].operations[-1]
        zb = b.inputs['sensory'].operations[-1]
        assert np.array_equal(getattr(za, 'mu', None), getattr(zb, 'mu', None))     # b z-scored with a's statistics
        offsets = chunk_counts_by_start_offset(ds)
        for off in (0, 5):
            ds.recompute_chunk_indices(start_offset=off)
            assert len(ds) == offsets[off]
        cfg2 = _h05_config(tmp_path, train_sessions=['User/s1'], **kw)
        only_b = init_datasets(cfg2, res={'config': cfg2})['train_dataset']
        assert len(only_b) == len(b) and len(only_b) > 0
    finally:
        mc.apply_config({})


def test_val_sessions_restricts_the_validation_chunks(tmp_path, monkeypatch):
    """ val_sessions (scaling study; flyllm.batch_train.restrict_val_sessions): keeps the validation chunks of the
    listed sessions; without it the dataset is unchanged; a list that keeps nothing is an error. """
    import pytest
    import mousellm.config as mc
    import flyllm.prepare as fp
    from flyllm.prepare import init_datasets
    from flyllm.batch_train import restrict_val_sessions
    monkeypatch.setattr(fp, '_MEMMAP_MIN_BYTES', 0)
    for name, vid in (('train_a', 0), ('val', 5)):
        _write_shard(tmp_path / f'{name}.npz', vid, seed=vid)
    try:
        kw = dict(dataset_cache_dir=str(tmp_path / 'cache'), dataset_cache_format='memmap',
                  train_shards=['train_a.npz'])
        cfg = _h05_config(tmp_path, **kw)
        val = init_datasets(cfg, res={'config': cfg})['val_dataset']
        assert restrict_val_sessions(cfg, val) is val
        kept = restrict_val_sessions(dict(cfg, val_sessions=['User/s5']), val)
        assert len(kept) == len(val) > 0
        _same_items(_items(kept), _items(val))
        with pytest.raises(ValueError):
            restrict_val_sessions(dict(cfg, val_sessions=['User/s9']), val)
    finally:
        mc.apply_config({})
