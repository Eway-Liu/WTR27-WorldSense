import math
import pytest
from sense.rig import CameraRig

def test_default_rig_matches_spec():
    rig = CameraRig()
    assert rig.mount_height == 500 and rig.pan_limit == math.pi and rig.pan_speed == math.pi
    assert math.degrees(rig.fov_h) == pytest.approx(70.0, abs=1.0)
