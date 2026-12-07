# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kit-less tests of the shared policy interface and the policy-switching supervisor (pure Python)."""

import math

import pytest

from wlr01 import interface as io
from wlr01.robot_constants import LEG_TARGET_LIMITS, NOMINAL_BASE_HEIGHT, NOMINAL_LEG_POS, WHEEL_VELOCITY
from wlr01.supervisor import Mode, Supervisor, SupervisorCfg, estimate_base_height, tilt_angle

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

DT = 0.01
LEVEL = (0.0, 0.0, -1.0)
STILL = (0.0, 0.0, 0.0)


def pitched(theta: float) -> tuple[float, float, float]:
    """Projected gravity of a body pitched by ``theta`` about +y."""
    return (math.sin(theta), 0.0, -math.cos(theta))


def run(sup: Supervisor, seconds: float, gravity=LEVEL, ang_vel=STILL, legs=NOMINAL_LEG_POS) -> Mode:
    for _ in range(round(seconds / DT)):
        sup.update(DT, gravity, ang_vel, legs)
    return sup.mode


def standing() -> Supervisor:
    sup = Supervisor()
    assert run(sup, 0.6) is Mode.LOCOMOTION
    return sup


# -- interface


def test_layout():
    assert io.FRAME_SIZE == 25 and io.NUM_OBS == 250 and io.NUM_ACTIONS == 6
    sl = io.term_slices()
    assert [(sl[n].start, sl[n].stop) for n, _ in io.OBS_TERMS] == [
        (0, 30), (30, 60), (60, 90), (90, 130), (130, 170), (170, 190), (190, 250)
    ]  # fmt: skip


def test_history_backfill_and_order():
    h = io.ObservationHistory()
    h.push([1.0] * io.FRAME_SIZE)
    assert h.flat() == [1.0] * io.NUM_OBS  # first push fills every slot
    h.push([float(i) for i in range(io.FRAME_SIZE)])
    flat = h.flat()
    # base_ang_vel block: 9 old frames then the newest
    assert flat[0:27] == [1.0] * 27 and flat[27:30] == [0.0, 1.0, 2.0]
    # actions block (frame values 19..24) ends with the newest frame
    assert flat[-6:] == [19.0, 20.0, 21.0, 22.0, 23.0, 24.0]
    h.reset()
    assert h.empty
    with pytest.raises(ValueError):
        h.push([0.0] * 24)


def test_build_frame_subtracts_stance():
    f = io.build_frame(STILL, LEVEL, (0.3, 0.0, 1.0), NOMINAL_LEG_POS, [0] * 4, [0] * 2, [0] * 6)
    assert f[io.frame_slices()["leg_pos"]] == [0.0] * 4
    assert f[io.frame_slices()["velocity_commands"]] == [0.3, 0.0, 1.0]


def test_actions_to_targets_units_and_clip():
    legs, wheels, ref = io.actions_to_targets([1.0, 0.0, 0.0, 0.0, 0.5, -0.5], io.LOCOMOTION_LEG_SCALE)
    assert legs[0] == pytest.approx(NOMINAL_LEG_POS[0] + 0.25)
    assert wheels == [7.5, -7.5]
    assert ref == pytest.approx([1.0, 0.0, 0.0, 0.0, 0.5, -0.5])  # locomotion: ref == raw action
    # recovery: same physical target is a third of the action, and ref stays in 0.25 rad units
    legs_r, _, ref_r = io.actions_to_targets([1.0 / 3.0, 0, 0, 0, 0, 0], io.RECOVERY_LEG_SCALE)
    assert legs_r[0] == pytest.approx(legs[0]) and ref_r[0] == pytest.approx(1.0)
    # clipping to the soft joint limits and +-30 rad/s, reflected in ref
    legs_c, wheels_c, ref_c = io.actions_to_targets([100, -100, 100, -100, 100, -100], io.RECOVERY_LEG_SCALE)
    lim = LEG_TARGET_LIMITS
    assert legs_c == [lim[0][1], lim[1][0], lim[2][1], lim[3][0]]
    assert wheels_c == [WHEEL_VELOCITY, -WHEEL_VELOCITY]
    assert ref_c[0] == pytest.approx((LEG_TARGET_LIMITS[0][1] - NOMINAL_LEG_POS[0]) / io.LEG_REF_SCALE)
    with pytest.raises(ValueError):
        io.actions_to_targets([math.nan, 0, 0, 0, 0, 0], io.LOCOMOTION_LEG_SCALE)


# -- geometry


def test_height_estimate():
    assert estimate_base_height(NOMINAL_LEG_POS, LEVEL) == pytest.approx(NOMINAL_BASE_HEIGHT, abs=1e-3)
    th = 0.4
    assert estimate_base_height(NOMINAL_LEG_POS, pitched(th)) == pytest.approx(0.042 + 0.115 * math.cos(th), abs=1e-3)
    assert estimate_base_height((0.0, 0.0, 0.0, 0.0), LEVEL) == pytest.approx(0.042 + 0.17, abs=1e-6)  # legs straight
    assert math.isnan(estimate_base_height(NOMINAL_LEG_POS, (0.0, 0.0, 0.0)))
    assert tilt_angle(LEVEL) == pytest.approx(0.0)
    assert tilt_angle((0.0, 0.0, 1.0)) == pytest.approx(math.pi)


# -- state machine


def test_startup_upright_goes_to_locomotion_with_held_command():
    sup = Supervisor()
    assert run(sup, 0.4) is Mode.LIMP  # must be ready for 0.5 s first
    assert run(sup, 0.2) is Mode.LOCOMOTION
    assert sup.leg_scale == io.LOCOMOTION_LEG_SCALE
    assert sup.command_scale == 0.0
    run(sup, 1.0)
    assert 0.0 < sup.command_scale < 1.0  # ramping
    run(sup, 0.5)
    assert sup.command_scale == 1.0


def test_startup_lying_goes_straight_to_recovery():
    sup = Supervisor()
    sup.update(DT, pitched(1.5), STILL, NOMINAL_LEG_POS)
    assert sup.mode is Mode.RECOVERY and sup.changed and sup.attempts == 1
    assert sup.leg_scale == io.RECOVERY_LEG_SCALE and sup.command_scale == 0.0


def test_fall_needs_hold_time_and_brief_tilts_do_not_switch():
    sup = standing()
    assert run(sup, 0.25, gravity=pitched(1.0)) is Mode.LOCOMOTION  # caught within 0.3 s
    run(sup, 0.05)  # back upright: timer resets
    for _ in range(20):  # flicker around the threshold never accumulates 0.3 s
        run(sup, 0.1, gravity=pitched(1.0))
        run(sup, 0.02)
    assert sup.mode is Mode.LOCOMOTION
    assert run(sup, 0.31, gravity=pitched(1.0)) is Mode.RECOVERY


def test_recovery_hands_back_only_when_ready_long_enough():
    sup = standing()
    run(sup, 0.35, gravity=pitched(1.5))
    assert sup.mode is Mode.RECOVERY
    # upright but crouched (height off): not ready
    assert run(sup, 1.0, legs=(0.3, 0.6, 0.3, 0.6)) is Mode.RECOVERY
    # upright, stance, but still spinning: not ready
    assert run(sup, 1.0, ang_vel=(0.0, 1.0, 0.0)) is Mode.RECOVERY
    # between 15 and 50 deg: neither ready nor fallen
    assert run(sup, 1.0, gravity=pitched(math.radians(25))) is Mode.RECOVERY
    assert run(sup, 0.45) is Mode.RECOVERY
    assert run(sup, 0.1) is Mode.LOCOMOTION
    assert sup.attempts == 0 and sup.command_scale == 0.0


def test_timeout_retries_then_needs_help():
    cfg = SupervisorCfg()
    sup = standing()
    lying = pitched(1.5)
    run(sup, 0.35, gravity=lying)
    for attempt in range(1, cfg.max_recovery_attempts + 1):
        assert sup.mode is Mode.RECOVERY and sup.attempts == attempt
        assert run(sup, cfg.recovery_timeout_s, gravity=lying) is Mode.LIMP
        assert sup.leg_scale is None
        run(sup, cfg.limp_retry_s + DT, gravity=lying)
    assert sup.mode is Mode.LIMP and sup.needs_help
    assert run(sup, 30.0, gravity=lying) is Mode.LIMP
    # a person stands it up: it takes over again and the budget resets
    assert run(sup, 0.6) is Mode.LOCOMOTION
    assert not sup.needs_help and sup.attempts == 0


def test_get_up_disabled():
    sup = Supervisor(SupervisorCfg(allow_get_up=False))
    assert run(sup, 0.6) is Mode.LOCOMOTION
    assert run(sup, 0.35, gravity=pitched(1.5)) is Mode.LIMP
    assert run(sup, 20.0, gravity=pitched(1.5)) is Mode.LIMP
    assert not sup.needs_help
    assert run(sup, 0.6) is Mode.LOCOMOTION


def test_faults_latch():
    sup = standing()
    sup.update(DT, (math.nan, 0.0, -1.0), STILL, NOMINAL_LEG_POS)
    assert sup.mode is Mode.FAULT and sup.leg_scale is None and sup.command_scale == 0.0
    assert run(sup, 2.0) is Mode.FAULT  # stays latched with good data
    sup.reset()
    assert run(sup, 0.6) is Mode.LOCOMOTION

    sup.update(DT, LEVEL, STILL, NOMINAL_LEG_POS, sensor_age=0.2)
    assert sup.mode is Mode.FAULT and "stale" in sup.fault_reason

    sup = standing()
    sup.update(DT, (0.0, 0.0, -0.1), STILL, NOMINAL_LEG_POS)  # not a unit vector
    assert sup.mode is Mode.FAULT

    sup = standing()
    sup.report_fault("non-finite policy output")
    assert sup.mode is Mode.FAULT and sup.changed

    with pytest.raises(ValueError):
        Supervisor().update(0.0, LEVEL, STILL, NOMINAL_LEG_POS)


def test_start_in_locomotion():
    sup = Supervisor()
    sup.reset(Mode.LOCOMOTION)
    assert sup.mode is Mode.LOCOMOTION
    assert run(sup, 0.35, gravity=pitched(1.5)) is Mode.RECOVERY
    with pytest.raises(ValueError):
        sup.reset(Mode.RECOVERY)


def test_changed_flag_only_on_switch():
    sup = standing()
    sup.update(DT, LEVEL, STILL, NOMINAL_LEG_POS)
    assert not sup.changed
    run(sup, 0.29, gravity=pitched(1.5))
    assert not sup.changed
    sup.update(DT, pitched(1.5), STILL, NOMINAL_LEG_POS)
    sup.update(DT, pitched(1.5), STILL, NOMINAL_LEG_POS)
    assert sup.mode is Mode.RECOVERY


# -- sitting / crouching

SITTING_LEGS = (0.6, 2.38, 0.6, 2.38)  # knees folded, wheels ahead: rests on the rear body edge leaning back ~30 deg
SITTING_GRAVITY = pitched(-0.53)
CROUCH_LEGS = (1.19, 2.38, 1.19, 2.38)  # deepest squat with the axle under the hip, upright on the wheels


def test_sitting_geometry():
    cfg = SupervisorCfg()
    h_sit = estimate_base_height(SITTING_LEGS, SITTING_GRAVITY)
    assert 0.06 < h_sit < 0.08 and tilt_angle(SITTING_GRAVITY) < cfg.fall_tilt  # tilt alone would miss it
    assert h_sit < cfg.fall_height
    h_crouch = estimate_base_height(CROUCH_LEGS, LEVEL)
    assert cfg.fall_height < h_crouch < 0.11  # a squat on the wheels is not a fall
    # leaning hard while balancing in the stance is not "low" either (tilt decides there)
    assert estimate_base_height(NOMINAL_LEG_POS, pitched(cfg.fall_tilt)) > cfg.fall_height + 0.02


def test_sitting_in_locomotion_hands_to_recovery():
    sup = standing()
    assert run(sup, 0.25, gravity=SITTING_GRAVITY, legs=SITTING_LEGS) is Mode.LOCOMOTION  # needs the hold time
    run(sup, 0.05)
    assert run(sup, 0.31, gravity=SITTING_GRAVITY, legs=SITTING_LEGS) is Mode.RECOVERY
    assert sup.down and sup.attempts == 1
    # sitting is never "ready": recovery keeps going until it stands, then hands back
    assert run(sup, 2.0, gravity=SITTING_GRAVITY, legs=SITTING_LEGS) is Mode.RECOVERY
    assert run(sup, 2.0, legs=CROUCH_LEGS) is Mode.RECOVERY  # squatting upright is not ready either
    assert run(sup, 0.55) is Mode.LOCOMOTION


def test_startup_sitting_goes_to_recovery_and_squat_stays_in_locomotion():
    sup = Supervisor()
    sup.update(DT, SITTING_GRAVITY, STILL, SITTING_LEGS)
    assert sup.mode is Mode.RECOVERY
    sup = standing()
    assert run(sup, 3.0, legs=CROUCH_LEGS) is Mode.LOCOMOTION and not sup.down


def test_sitting_timeout_retries_then_needs_help():
    cfg = SupervisorCfg()
    sup = standing()
    run(sup, 0.35, gravity=SITTING_GRAVITY, legs=SITTING_LEGS)
    for attempt in range(1, cfg.max_recovery_attempts + 1):
        assert sup.mode is Mode.RECOVERY and sup.attempts == attempt
        assert run(sup, cfg.recovery_timeout_s, gravity=SITTING_GRAVITY, legs=SITTING_LEGS) is Mode.LIMP
        run(sup, cfg.limp_retry_s + DT, gravity=SITTING_GRAVITY, legs=SITTING_LEGS)
    assert sup.mode is Mode.LIMP and sup.needs_help
