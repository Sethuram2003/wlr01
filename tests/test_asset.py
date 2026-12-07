# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kit-less checks of the packaged WLR-01 URDF against the task's constants."""

import xml.etree.ElementTree as ET

import pytest

from wlr01.assets.wlr01 import LEG_JOINTS, NOMINAL_HIP, NOMINAL_KNEE, WHEEL_JOINTS, WLR01_URDF_PATH
from wlr01.robot_constants import BODY_HALF_WIDTH, BODY_HULL_XZ, BODY_ON_GROUND_HEIGHT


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


@pytest.mark.unit
@pytest.mark.kitless
def test_body_hull_matches_urdf():
    """The body outline used to place sitting robots on the floor matches base_link's lower collision boxes."""
    root = ET.parse(WLR01_URDF_PATH).getroot()
    base = next(link for link in root.findall("link") if link.get("name") == "base_link")
    boxes = []
    for col in base.findall("collision"):
        sx, sy, sz = (float(v) for v in col.find("geometry/box").get("size").split())
        x, _, z = (float(v) for v in col.find("origin").get("xyz").split())
        boxes.append((x - sx / 2, x + sx / 2, sy / 2, z - sz / 2, z + sz / 2))
    bottom = min(b[3] for b in boxes)
    lower = [b for b in boxes if abs(b[3] - bottom) < 1e-6]  # boxes that reach the bottom face
    xs, zs = [p[0] for p in BODY_HULL_XZ], [p[1] for p in BODY_HULL_XZ]
    assert min(zs) == pytest.approx(bottom, abs=1e-3)
    assert -bottom == pytest.approx(BODY_ON_GROUND_HEIGHT, abs=1e-3)
    assert min(xs) == pytest.approx(min(b[0] for b in lower), abs=1e-3)
    assert max(xs) == pytest.approx(max(b[1] for b in lower), abs=1e-3)
    assert max(b[2] for b in lower) == pytest.approx(BODY_HALF_WIDTH, abs=1e-3)
