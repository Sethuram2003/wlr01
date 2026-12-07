# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run the locomotion and the recovery policy together under the phone-side supervisor.

This is a dress rehearsal of the phone app: it builds the 250 policy inputs itself with ``wlr01.interface`` (the
code the app will port), lets ``wlr01.supervisor.Supervisor`` pick a policy per robot every step, converts the
policy outputs to joint targets exactly like the robot will, and drives the simulation with them. Robots get
shoved over and some start on the ground (task ``Wlr01-Supervisor-Play``).

Before the main run it checks its own input pipeline against the environment's observation manager for
``--check_io_steps`` steps and stops if they differ (a layout or unit mismatch would break deployment).

Both policies are loaded from the TorchScript files that ``isaaclab play`` exports (``<run>/exported/policy.pt``,
observation normalization included), like the phone loads ``policy.onnx``.

Example (on beast24)::

    # export both policies once: play writes <run>/exported/policy.pt as it starts (then Ctrl+C)
    uv run --extra importers isaaclab play --rl_library rsl_rl --task Wlr01-Locomotion-Robot --checkpoint best
    uv run --extra importers isaaclab play --rl_library rsl_rl --task Wlr01-Recovery-Robot --checkpoint best
    # watch them work together
    uv run --extra importers python scripts/supervisor_play.py --viz newton_gl
"""

# Warp captures ``enable_backward`` when a module is created, so set it before importing anything with kernels.
import warp as wp

wp.config.enable_backward = False

import argparse
import contextlib
import glob
import logging
import os
import random
import sys
from dataclasses import dataclass, field

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import validate

from isaaclab_rl.entrypoints.common import (
    add_video_args,
    apply_env_overrides,
    apply_video_recording,
    close_env,
    enable_cameras_for_video,
    pre_launch_video_config,
    video_playback_steps,
)

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import wlr01.tasks  # noqa: F401  (registers the WLR-01 tasks)
from wlr01 import interface as io
from wlr01.robot_constants import LEG_JOINTS, LEG_TARGET_LIMITS, NOMINAL_LEG_POS, WHEEL_JOINTS, WHEEL_VELOCITY
from wlr01.supervisor import Mode, Supervisor, SupervisorCfg, estimate_base_height, is_down, tilt_angle

logger = logging.getLogger("supervisor_play")


##
# Command line
##


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WLR-01: locomotion + recovery policies under the supervisor.")
    parser.add_argument("--task", type=str, default="Wlr01-Supervisor-Play", help="World to run in.")
    parser.add_argument("--num_envs", type=int, default=None, help="Number of robots (default 16).")
    parser.add_argument(
        "--locomotion",
        type=str,
        default=None,
        help="Locomotion policy: exported policy.pt, a run folder, or empty for the newest wlr01_locomotion run.",
    )
    parser.add_argument(
        "--recovery",
        type=str,
        default=None,
        help="Recovery policy: exported policy.pt, a run folder, or empty for the newest wlr01_recovery run.",
    )
    parser.add_argument("--no_get_up", action="store_true", help="Get-up disabled: a fall goes to LIMP.")
    parser.add_argument("--noise", action="store_true", help="Add the training sensor noise to the inputs.")
    parser.add_argument(
        "--history_on_switch",
        choices=("reset", "keep"),
        default="reset",
        help="reset (default, matches training): back-fill the input history when the policy changes.",
    )
    parser.add_argument(
        "--check_io_steps", type=int, default=100, help="Steps of input-pipeline self-check first (0: skip)."
    )
    parser.add_argument("--max_steps", type=int, default=None, help="Stop after this many steps.")
    parser.add_argument("--report_s", type=float, default=5.0, help="Print statistics every this many sim seconds.")
    parser.add_argument("--seed", type=int, default=42, help="Environment seed.")
    parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric (USD I/O).")
    add_video_args(parser, action="the supervisor run")
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    args_cli, hydra_args = setup_preset_cli(parser, argv)
    enable_cameras_for_video(args_cli)
    sys.argv = [sys.argv[0]] + hydra_args
    return args_cli


##
# Policies
##


def resolve_policy(arg: str | None, experiment: str) -> str:
    """Path of an exported TorchScript policy from a file, a run folder or the newest run of ``experiment``."""
    hint = (
        "Export it with `uv run isaaclab play --rl_library rsl_rl --task <task> --checkpoint best` "
        "(it writes <run>/exported/policy.pt as it starts; then Ctrl+C), or pass the path."
    )
    if arg is None:
        root = os.path.abspath(os.path.join("logs", "rsl_rl", experiment))
        found = glob.glob(os.path.join(root, "*", "exported", "policy.pt"))
        if not found:
            raise SystemExit(f"No exported policy under {root}/*/exported/. {hint}")
        return max(found, key=os.path.getmtime)
    path = os.path.abspath(os.path.expanduser(arg))
    if os.path.isdir(path):
        for candidate in (os.path.join(path, "exported", "policy.pt"), os.path.join(path, "policy.pt")):
            if os.path.isfile(candidate):
                return candidate
        raise SystemExit(f"No exported/policy.pt in {path}. {hint}")
    if not os.path.isfile(path):
        raise SystemExit(f"Policy file not found: {path}")
    if os.path.basename(path).startswith("model_"):
        raise SystemExit(f"{path} is a training checkpoint, not an exported policy. {hint}")
    return path


def load_policy(path: str, device: str, name: str) -> torch.jit.ScriptModule:
    """Load an exported policy and check its input/output sizes against the shared interface."""
    policy = torch.jit.load(path, map_location=device)
    policy.eval()
    with torch.inference_mode():
        out = policy(torch.zeros(2, io.NUM_OBS, device=device))
    if tuple(out.shape) != (2, io.NUM_ACTIONS):
        raise SystemExit(f"{name} policy {path}: output shape {tuple(out.shape)}, expected (N, {io.NUM_ACTIONS}).")
    logger.info(f"{name} policy: {path}")
    return policy


##
# Statistics
##


@dataclass
class Stats:
    falls: int = 0
    recoveries: int = 0
    recovery_times: list[float] = field(default_factory=list)
    timeouts: int = 0
    limp_falls: int = 0
    faults: int = 0
    needs_help: int = 0

    def record(self, sup: Supervisor, time_before: float) -> None:
        old, new = sup.previous_mode, sup.mode
        if old is Mode.LOCOMOTION and new is Mode.RECOVERY:
            self.falls += 1
        elif old is Mode.LOCOMOTION and new is Mode.LIMP:
            self.falls += 1
            self.limp_falls += 1
        elif old is Mode.RECOVERY and new is Mode.LOCOMOTION:
            self.recoveries += 1
            self.recovery_times.append(time_before)
        elif old is Mode.RECOVERY and new is Mode.LIMP:
            self.timeouts += 1
        if new is Mode.FAULT:
            self.faults += 1

    def line(self, sups: list[Supervisor], t: float) -> str:
        counts = {m: 0 for m in Mode}
        for s in sups:
            counts[s.mode] += 1
        mean_t = sum(self.recovery_times) / len(self.recovery_times) if self.recovery_times else float("nan")
        helpless = sum(1 for s in sups if s.needs_help)
        # down by height but not by tilt: resting on the body edge with the wheels on the ground
        sitting = sum(1 for s in sups if s.height < s.cfg.fall_height and not s.tilt > s.cfg.fall_tilt)
        return (
            f"t={t:7.1f}s | loco {counts[Mode.LOCOMOTION]:3d}  recov {counts[Mode.RECOVERY]:3d}  "
            f"limp {counts[Mode.LIMP]:3d}  fault {counts[Mode.FAULT]:3d} | falls {self.falls}  "
            f"got up {self.recoveries} (mean {mean_t:.2f}s)  timeouts {self.timeouts}  "
            f"fell w/o get-up {self.limp_falls}  sitting now {sitting}  needs help now {helpless}  faults {self.faults}"
        )


##
# Main
##


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    env_cfg, _ = resolve_task_config(args.task, "", play_mode=True)
    apply_env_overrides(args, env_cfg)
    env_cfg.seed = args.seed
    pre_launch_video_config(env_cfg, args)
    try:
        validate(env_cfg)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"Invalid environment configuration: {exc}") from None

    # sensor noise of the training config (applied by this script, the env itself runs noise-free in play mode)
    noise_ranges: dict[str, tuple[float, float]] = {}
    for name, _ in io.OBS_TERMS:
        noise = getattr(getattr(env_cfg.observations.policy, name, None), "noise", None)
        if noise is not None and hasattr(noise, "n_min"):
            noise_ranges[name] = (float(noise.n_min), float(noise.n_max))

    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        log_dir = os.path.abspath(os.path.join("logs", "supervisor_play"))
        apply_video_recording(env_cfg, log_dir, args, subdir="play")
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))
        cleanup.enter_context(torch.inference_mode())  # no autograd anywhere below
        uw = env.unwrapped
        device = uw.device
        n_envs = uw.num_envs
        dt = uw.step_dt

        # -- the world's action terms must be the locomotion units: recovery actions are converted below
        leg_term = uw.action_manager.get_term("leg_pos")
        wheel_term = uw.action_manager.get_term("wheel_vel")
        if (
            abs(leg_term.cfg.scale - io.LOCOMOTION_LEG_SCALE) > 1e-9
            or abs(wheel_term.cfg.scale - io.WHEEL_SCALE) > 1e-9
        ):
            raise SystemExit(f"{args.task}: action scales differ from the interface; use a locomotion-based world.")
        terms = list(uw.observation_manager.active_terms["policy"])
        if terms != [name for name, _ in io.OBS_TERMS]:
            raise SystemExit(f"{args.task}: policy terms {terms} differ from wlr01/interface.py OBS_TERMS.")
        obs_dim = uw.observation_manager.group_obs_dim["policy"]
        if tuple(obs_dim) != (io.NUM_OBS,):
            raise SystemExit(f"{args.task}: policy observation is {obs_dim}, the interface says ({io.NUM_OBS},).")

        loco = load_policy(resolve_policy(args.locomotion, "wlr01_locomotion"), device, "locomotion")
        rec = None
        if not args.no_get_up:
            rec = load_policy(resolve_policy(args.recovery, "wlr01_recovery"), device, "recovery")

        robot = uw.scene["robot"]
        legs_cfg = SceneEntityCfg("robot", joint_names=LEG_JOINTS, preserve_order=True)
        wheels_cfg = SceneEntityCfg("robot", joint_names=WHEEL_JOINTS, preserve_order=True)
        legs_cfg.resolve(uw.scene)
        wheels_cfg.resolve(uw.scene)

        nominal = torch.tensor(NOMINAL_LEG_POS, device=device)
        leg_lo = torch.tensor([lo for lo, _ in LEG_TARGET_LIMITS], device=device)
        leg_hi = torch.tensor([hi for _, hi in LEG_TARGET_LIMITS], device=device)

        def read_state() -> dict[str, list[list[float]]]:
            d = robot.data
            cmd = uw.command_manager.get_command("base_velocity")[:, :3]
            state = {
                "base_ang_vel": d.root_ang_vel_b.torch,
                "projected_gravity": d.projected_gravity_b.torch,
                "command": cmd,
                "leg_pos": d.joint_pos.torch[:, legs_cfg.joint_ids],
                "leg_vel": d.joint_vel.torch[:, legs_cfg.joint_ids],
                "wheel_vel": d.joint_vel.torch[:, wheels_cfg.joint_ids],
            }
            return {k: v.detach().cpu().tolist() for k, v in state.items()}

        def noisy(name: str, values: list[float]) -> list[float]:
            if not args.noise or name not in noise_ranges:
                return values
            lo, hi = noise_ranges[name]
            return [v + rng.uniform(lo, hi) for v in values]

        def frame_for(i: int, s: dict, command: list[float], last_ref: list[float]) -> list[float]:
            return io.build_frame(
                noisy("base_ang_vel", s["base_ang_vel"][i]),
                noisy("projected_gravity", s["projected_gravity"][i]),
                command,
                noisy("leg_pos", s["leg_pos"][i]),
                noisy("leg_vel", s["leg_vel"][i]),
                noisy("wheel_vel", s["wheel_vel"][i]),
                last_ref,
            )

        def to_targets(actions: torch.Tensor, leg_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Batched ``io.actions_to_targets``: absolute leg targets and wheel targets, clipped."""
            leg_abs = torch.clamp(nominal + leg_scale.unsqueeze(-1) * actions[:, 0:4], leg_lo, leg_hi)
            wheel = torch.clamp(io.WHEEL_SCALE * actions[:, 4:6], -WHEEL_VELOCITY, WHEEL_VELOCITY)
            return leg_abs, wheel

        def env_action(leg_abs: torch.Tensor, wheel: torch.Tensor) -> torch.Tensor:
            """Joint targets -> the world's (locomotion-unit) action; the env re-applies the same clip."""
            return torch.cat([(leg_abs - nominal) / io.LOCOMOTION_LEG_SCALE, wheel / io.WHEEL_SCALE], dim=-1)

        def ref_of(leg_abs: torch.Tensor, wheel: torch.Tensor) -> torch.Tensor:
            return torch.cat([(leg_abs - nominal) / io.LEG_REF_SCALE, wheel / io.WHEEL_REF_SCALE], dim=-1)

        # ------------------------------------------------------------------------------------------------------
        # 1) input-pipeline self-check: locomotion everywhere, own history vs the observation manager
        # ------------------------------------------------------------------------------------------------------
        obs, _ = env.reset()
        if args.check_io_steps > 0:
            hists = [io.ObservationHistory() for _ in range(n_envs)]
            last_ref = [[0.0] * io.NUM_ACTIONS for _ in range(n_envs)]
            slices = io.term_slices()
            worst = {name: 0.0 for name, _ in io.OBS_TERMS}
            saved_noise, args.noise = args.noise, False
            for _ in range(args.check_io_steps):
                s = read_state()
                for i in range(n_envs):
                    hists[i].push(frame_for(i, s, s["command"][i], last_ref[i]))
                mine = torch.tensor([h.flat() for h in hists], device=device)
                ref = obs["policy"]
                for name, sl in slices.items():
                    worst[name] = max(worst[name], float((mine[:, sl] - ref[:, sl]).abs().max()))
                actions = loco(ref)
                leg_abs, wheel = to_targets(actions, torch.full((n_envs,), io.LOCOMOTION_LEG_SCALE, device=device))
                refs = ref_of(leg_abs, wheel).cpu().tolist()
                obs, _, terminated, truncated, _ = env.step(env_action(leg_abs, wheel))
                done = (terminated | truncated).cpu().tolist()
                for i in range(n_envs):
                    last_ref[i] = [0.0] * io.NUM_ACTIONS if done[i] else refs[i]
                    if done[i]:
                        hists[i].reset()
            args.noise = saved_noise
            report = ", ".join(f"{k} {v:.1e}" for k, v in worst.items())
            if max(worst.values()) > 1e-4:
                raise SystemExit(f"Input pipeline differs from the environment's observations: {report}")
            logger.info(f"Input pipeline check passed over {args.check_io_steps} steps (max error per term: {report})")
            obs, _ = env.reset()

        # ------------------------------------------------------------------------------------------------------
        # 2) the supervised run
        # ------------------------------------------------------------------------------------------------------
        sup_cfg = SupervisorCfg(allow_get_up=not args.no_get_up)
        sups = [Supervisor(sup_cfg) for _ in range(n_envs)]
        hists = [io.ObservationHistory() for _ in range(n_envs)]
        last_ref = [[0.0] * io.NUM_ACTIONS for _ in range(n_envs)]
        stats = Stats()

        def start(i: int, s: dict) -> None:
            """(Re)start robot i like the app does: balancing if it stands, else (lying, sitting) get-up/LIMP."""
            g = s["projected_gravity"][i]
            down = is_down(tilt_angle(g), estimate_base_height(s["leg_pos"][i], g), sup_cfg)
            sups[i].reset(Mode.LIMP if down else Mode.LOCOMOTION)
            hists[i].reset()
            last_ref[i] = [0.0] * io.NUM_ACTIONS

        s0 = read_state()
        for i in range(n_envs):
            start(i, s0)

        budgets = [b for b in (args.max_steps, video_playback_steps(args, env_cfg)) if b is not None]
        max_steps = min(budgets, default=None)
        report_every = max(1, round(args.report_s / dt))
        step = 0
        logger.info(f"Running {n_envs} robots, get-up {'on' if rec is not None else 'off'}. Ctrl+C to stop.")
        while uw.sim.is_running():
            if max_steps is not None and step >= max_steps:
                break
            s = read_state()

            # supervisor first, then the inputs of whichever policy it picked
            modes = []
            for i in range(n_envs):
                time_before = sups[i].time_in_mode
                sups[i].update(dt, s["projected_gravity"][i], s["base_ang_vel"][i], s["leg_pos"][i])
                if sups[i].changed:
                    stats.record(sups[i], time_before)
                    if args.history_on_switch == "reset":
                        hists[i].reset()
                        last_ref[i] = [0.0] * io.NUM_ACTIONS
                command = [c * sups[i].command_scale for c in s["command"][i]]
                hists[i].push(frame_for(i, s, command, last_ref[i]))
                modes.append(sups[i].mode)
            policy_obs = torch.tensor([h.flat() for h in hists], device=device)

            # run each policy on its robots
            actions = torch.zeros(n_envs, io.NUM_ACTIONS, device=device)
            leg_scale = torch.zeros(n_envs, device=device)
            active = torch.zeros(n_envs, dtype=torch.bool, device=device)
            for mode, policy, scale in (
                (Mode.LOCOMOTION, loco, io.LOCOMOTION_LEG_SCALE),
                (Mode.RECOVERY, rec, io.RECOVERY_LEG_SCALE),
            ):
                ids = [i for i, m in enumerate(modes) if m is mode]
                if not ids or policy is None:
                    continue
                idx = torch.tensor(ids, device=device)
                actions[idx] = policy(policy_obs[idx])
                leg_scale[idx] = scale
                active[idx] = True

            # a non-finite output latches FAULT for that robot (motors stopped from this step on)
            bad = active & ~torch.isfinite(actions).all(dim=1)
            for i in bad.nonzero().flatten().tolist():
                sups[i].report_fault("non-finite policy output")
                stats.record(sups[i], 0.0)
            active &= ~bad
            actions = torch.nan_to_num(actions, nan=0.0, posinf=0.0, neginf=0.0)

            leg_abs, wheel = to_targets(actions, leg_scale)
            # LIMP / FAULT: legs follow their current position (no holding torque), wheels commanded to stop
            current_legs = torch.tensor(s["leg_pos"], device=device)
            leg_abs = torch.where(active.unsqueeze(-1), leg_abs, torch.clamp(current_legs, leg_lo, leg_hi))
            wheel = torch.where(active.unsqueeze(-1), wheel, torch.zeros_like(wheel))
            refs = ref_of(leg_abs, wheel).cpu().tolist()

            _, _, terminated, truncated, _ = env.step(env_action(leg_abs, wheel))
            step += 1

            done = (terminated | truncated).cpu().tolist()
            s_after = read_state() if any(done) else None
            for i in range(n_envs):
                last_ref[i] = refs[i]
                if done[i]:
                    start(i, s_after)

            if step % report_every == 0:
                print(stats.line(sups, step * dt), flush=True)

        print("final: " + stats.line(sups, step * dt), flush=True)


if __name__ == "__main__":
    main()
