"""apf.simulation's optional wall (labmouse): the excess past a square wall and the shift that moves a body back."""
import testing_utils  # noqa: F401  (puts this checkout first on sys.path)
import numpy as np

from apf.simulation import _wall_excess, _wall_shift


def _body(cx, cy, n=5, spread=2.0):
    """(1, 2, n) keypoints on a line along x centred at (cx, cy)."""
    x = cx + np.linspace(-spread, spread, n)
    return np.stack([x, np.full(n, cy)])[None]


def test_excess_inside_is_zero():
    assert _wall_excess(_body(0., 0.), 33.25)[0] == 0.


def test_excess_and_shift_past_plus_x():
    kp = _body(32., 5.)                                   # farthest keypoint at x = 34
    assert np.isclose(_wall_excess(kp, 33.25)[0], 0.75)
    shift = _wall_shift(kp, 33.25)
    assert np.allclose(shift, [[-0.75, 0.]])
    assert _wall_excess(kp + shift[:, :, None], 33.25)[0] == 0.


def test_shift_corner_and_nan_and_3d():
    kp = _body(-32., 0.)
    kp[0, 1, :] = -34.                                    # past -x and -y
    kp[0, 0, 2] = np.nan                                  # a missing keypoint is ignored
    kp3 = np.concatenate([kp, np.zeros((1, 1, kp.shape[-1]))], axis=1)   # a height row is not touched
    shift = _wall_shift(kp3, 33.25)
    assert shift[0, 0] > 0 and np.isclose(shift[0, 1], 0.75)
    moved = kp3.copy()
    moved[:, 0] += shift[:, 0, None]
    moved[:, 1] += shift[:, 1, None]
    assert _wall_excess(moved, 33.25)[0] == 0.


def test_per_keypoint_half():
    kp = _body(31., 0.)                                   # x from 29 to 33
    half = np.array([40., 40., 40., 40., 32.])            # only the last keypoint (x = 33) is held at 32
    assert np.isclose(_wall_excess(kp, half)[0], 1.)
    shift = _wall_shift(kp, half)
    assert np.allclose(shift, [[-1., 0.]])
