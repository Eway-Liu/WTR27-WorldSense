import math
import pytest
from sense.rig import CameraRig

def test_default_rig_matches_spec():
    rig = CameraRig()
    assert rig.mount_height == 500 and rig.pan_limit == math.pi and rig.pan_speed == math.pi
    assert rig.resolution == (1280, 720)
    assert math.degrees(rig.fov_h) == pytest.approx(69.54, abs=0.01)
    assert math.degrees(rig.fov_v) == pytest.approx(42.64, abs=0.01)
