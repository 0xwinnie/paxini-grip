from paxini_grip.challenge_runner import _collect_contact
from paxini_grip.voxel_map import AutoTareTracker


def active(z, holding=False, force=1.0, brushes=False):
    return _collect_contact(force, [(0, 0, v) for v in z], 0.35, 3, holding, brushes)


def test_residual_force_is_not_a_grasp():
    assert not active([2] * 85, True, 1.8)
    assert not active([0] * 84 + [9])
    assert not active([], True)
    assert active([2] * 85, brushes=True)


def test_pressure_onset_and_hold():
    assert active([4, 3])
    assert not active([3, 3])
    assert active([3, 3], True)
    assert not active([4, 3], True, 0.2)


def test_no_tare_during_sustained_grasp():
    tare = AutoTareTracker(["index"], tare_during_contact=False)
    for i in range(600):
        assert tare.apply("index", 0, 0, 1.2, i / 90, in_contact=True)[2] == 1.2
    assert tare.apply("index", 0, 0, 0, 7)[2] == 0
