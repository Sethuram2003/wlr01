# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kit-less checks of the packaged WLR-01 URDF against the task's constants."""

import xml.etree.ElementTree as ET

import pytest

from wlr01.assets.wlr01 import LEG_JOINTS, NOMINAL_HIP, NOMINAL_KNEE, WHEEL_JOINTS, WLR01_URDF_PATH


@pytest.mark.unit
@pytest.mark.kitless
def test_urdf_matches_task_constants():
    """Joints the task drives exist with the expected types; the nominal stance is inside the limits; meshes exist."""
    root = ET.parse(WLR01_URDF_PATH).getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}
    for name in LEG_JOINTS:
        assert joints[name].get("type") == "revolute", name
        lim = joints[name].find("limit")
        q = NOMINAL_HIP if "hip" in name else NOMINAL_KNEE
        assert float(lim.get("lower")) < q < float(lim.get("upper")), name
    for name in WHEEL_JOINTS:
        assert joints[name].get("type") == "continuous", name
    moving = [n for n, j in joints.items() if j.get("type") != "fixed"]
    assert sorted(moving) == sorted(LEG_JOINTS + WHEEL_JOINTS)
    for mesh in root.iter("mesh"):
        assert (WLR01_URDF_PATH.parent / mesh.get("filename")).resolve().is_file(), mesh.get("filename")
    masses = [float(m.get("value")) for m in root.iterfind("link/inertial/mass")]
    assert abs(sum(masses) - 1.5564) < 0.002
