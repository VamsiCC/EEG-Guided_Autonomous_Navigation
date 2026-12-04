import numpy as np
import pytest

from plannedcntrl.trajectory import (
    OBSTACLE_RADIUS, ordered_cone_pair, path_clearance, plan_trajectory,
)


@pytest.mark.parametrize('side, sign', [('left', 1), ('right', -1)])
@pytest.mark.parametrize('mode', ['straight', 'bezier'])
def test_passes_outside_selected_cone(side, sign, mode):
    cones = [(1.1, -0.3), (1.3, 0.3)]
    # Rotate the robot 90 degrees and translate it. Convert back to base_link
    # for assertions about which side of the cone the path actually passes.
    timed = plan_trajectory(cones, (3, 2, np.pi / 2), mode=mode, plot=False,
                            cone_side=side, tracking_offset=0.1)
    points = [(y - 2, 3 - x) for _, x, y, _, _ in timed]
    cone_x, cone_y = cones[1 if side == 'left' else 0]
    at_cone = min(points, key=lambda point: abs(point[0] - cone_x))
    assert OBSTACLE_RADIUS <= sign * (at_cone[1] - cone_y) <= 0.48
    assert 0 < points[-1][0] - cone_x < 0.72
    assert points[-1][1] == pytest.approx(cone_y)
    assert path_clearance(points, cones) >= OBSTACLE_RADIUS + 0.1
    assert timed[-1][-1] == 0


def test_orders_by_view_angle_even_at_different_depths():
    assert ordered_cone_pair([(2, 0.4), (1, 0.3)]) == [(1, 0.3), (2, 0.4)]
    for points in ([], [(1, 0)], [(1, 0), (2, 0)], [(1, 0)] * 3):
        assert ordered_cone_pair(points) is None


def test_rejects_close_approach():
    with pytest.raises(ValueError, match='too close'):
        plan_trajectory([(0.3, 0.1), (1, -0.3)], (0, 0, 0), plot=False,
                        cone_side='left', tracking_offset=0.1)
