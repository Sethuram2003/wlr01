# wlr01: WLR-01 balance-and-drive task for Isaac Lab

Isaac Lab task package for **WLR-01 v5.1**. It's a 1.56 kg two-wheeled legged robot:
- ST3215 hip and knee servos;
- GM5208 wheels on SimpleFOC;
- an iPhone 15 Pro as the head and computer.

One PPO policy learns to:
- **stand and balance by itself** at exactly 0.157 m, with the body (and so the iPhone) level and steady, riding out tilted starts and shoves;
- **get back up after a fall** (a quarter of the episodes start lying down, and falls do not end the episode);
- **drive forward and backward** at a commanded speed (±0.8 m/s);
- **turn left and right** at a commanded yaw rate (±2 rad/s). A two-wheeled robot can't move sideways, so "left/right" means turning.

Registered task: `Wlr01-Locomotion-Robot` (manager-based, RSL-RL PPO, flat ground).

## Quick start (on beast24)

```bash
cd ~/wlr01/wlr01
uv sync --extra importers               # the URDF importer is needed to spawn the robot from the URDF
uv run pytest -m kitless                # URDF / constants check (no simulator)

# 1. look at it: 16 robots, zero action. They hold the stance and tip over. The URDF, masses and contacts are fine if
#    they stand on both wheels, at about 0.16 m, before falling. (--viz newton_gl opens a window; use --viz viser
#    for a browser view over SSH, or --viz kit with --extra isaacsim)
uv run --extra importers isaaclab zero_agent --task Wlr01-Locomotion-Robot --num_envs 16 --viz newton_gl

# 2. train (Newton MJWarp, 4096 envs; headless unless you add --viz)
uv run --extra importers isaaclab train --rl_library rsl_rl --task Wlr01-Locomotion-Robot

# 3. watch the result
uv run --extra importers isaaclab play --rl_library rsl_rl --task Wlr01-Locomotion-Robot --checkpoint latest --viz newton_gl

# same task on Isaac Sim PhysX instead of Newton (cross-check before going to hardware)
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task Wlr01-Locomotion-Robot physics=isaacsim_physx
```

Logs go to `logs/rsl_rl/wlr01_balance_drive/`. Watch them with `uv run tensorboard --logdir logs/rsl_rl`.

**Expected progress:**
- Falls don't end episodes, so every episode lasts 20 s. Watch the rewards instead.
- `Episode_Reward/fallen` should rise toward 0 (it is −2 × the share of time spent fallen). It can't reach 0, because a quarter of the episodes start fallen and getting up takes time.
- `Episode_Reward/upright` and `base_height_exp` should rise.
- `Episode_Reward/track_lin_vel_xy` should approach 2.0 and `track_ang_vel_z` should approach 1.0.
- Getting up is the slowest skill. Expect it after a few thousand iterations; give it 5000 or more.

**Using your own converted USD instead of the URDF:**
```bash
export WLR01_USD=~/custom_robot_ws/src/wlr01_description/urdf/wlr01_isaac/wlr01_isaac.usda
```
Then run the same commands; `--extra importers` is not needed. The body and joint names must be the URDF ones.

## What the task does

| Part | Setting |
|---|---|
| Robot | `src/wlr01/assets/data/robots/wlr01/urdf/wlr01_isaac.urdf` (copy of `wlr01_description`, 7 bodies after fixed-joint merge, collisions = boxes + wheel cylinders r 0.042) |
| Start pose | base_link at 0.157 m (+5 mm), hips 0.8278 rad, knees 1.6556 rad (wheel under the hip) |
| Rates | physics 500 Hz (dt 2 ms), policy 100 Hz (decimation 5), episodes 20 s |
| Physics | Newton MJWarp by default; `physics=isaacsim_physx` / `ovphysx` presets |
| Actions (6) | `[L hip, L knee, R hip, R knee]` position offsets from the stance × 0.25 rad, then `[L wheel, R wheel]` velocity targets × 15 rad/s |
| Policy obs (250) | **last 10 steps (0.1 s)** of: gyro (3), gravity direction (3), command (3), leg positions − stance (4), leg speeds (4), wheel speeds (2), last action (6). Noise on every sensor; IMU delay 0–1 step. The history lets the policy feel grip and load |
| Critic obs | current values without noise + true base linear velocity + base height + every link's randomized mass (asymmetric actor-critic) |
| Commands | vx ∈ [−0.8, 0.8] m/s, wz ∈ [−2, 2] rad/s, vy = 0; 15 % of robots get "stand still"; resampled every 5–10 s |
| Rewards | see *Rewards* below |
| Terminations | timeout only (falls don't end the episode) |
| Randomization | see *Robustness* below |

Files:
- `src/wlr01/assets/wlr01.py`: articulation and actuator models, robot constants.
- `src/wlr01/tasks/locomotion/config/robot/env_cfg.py`: scene, MDP and timing.
- `src/wlr01/tasks/locomotion/mdp/rewards.py`: custom rewards: upright gate, height, phone stability, gated tracking.
- `src/wlr01/tasks/locomotion/mdp/events.py`: `reset_fallen` (episodes that start lying down).
- `src/wlr01/tasks/locomotion/mdp/observations.py`: privileged `body_mass` for the critic.
- `.../agents/rsl_rl_ppo_cfg.py`: PPO ([512, 256, 128] ELU, obs normalization, init std 0.5, 5000 iterations).

## Rewards

The robot counts as **upright** while its body tilts less than about 34° from vertical. "Upright only" terms switch off while it's fallen. Otherwise a robot lying still would earn the stand-still tracking reward and be punished for every move it makes to get up.

| Group | Terms (weight) | When |
|---|---|---|
| Follow the command | forward/back and sideways speed (2.0, σ 0.25 m/s); turn rate (1.0, σ 0.5 rad/s) | upright only |
| Get up | uprightness (1.0); being fallen (−2.0) | always |
| Exact height | sharp peak at 0.157 m (2.0, σ 2 cm); wide pull toward it (−50 × error²) | always |
| Level, steady phone | body level (−8.0); roll/pitch rate (−0.3); vertical speed (−2.0); body acceleration (−0.02) | level: always; the rest upright only |
| Posture | legs near the stance (−0.05); left = right (−2.0); wheels on the ground (−20); quiet when told to stand (−0.01) | upright only |
| Smooth and safe | servo torque, servo acceleration, action changes, joint limits | always |

The body is kept level with a strong weight, which is possible because the legs can move the wheels forward or back under the body, so it doesn't have to lean to speed up or brake. The leg-stance penalty is therefore kept small, leaving the legs free for that.

## Fall recovery: what to expect

- **Face-down and face-up falls** are the main target. The hips swing −45°…145° in the pitch plane and have 2.94 Nm, enough to lever the 0.8 kg body back over the wheels. This is still unproven until training shows it.
- **Side falls** (20 % of the fallen starts) may be impossible: the legs have no sideways (hip-roll) joint. If `fallen` stops improving at about the side-fall share, set `side_share` to 0 in `EventCfg.reset_fallen` so it doesn't waste training on them.
- **Real robot:**
  - Every fall hits the phone and the deck. Fit a bumper or a rugged case before testing recovery.
  - Getting up drives the servos near stall, so check their temperature.
  - In the app, add a manual "allow get-up" switch. Until it's on, go limp when the tilt passes about 60°.
- **Watch recovery in play** with stronger shoves:
  ```bash
  uv run isaaclab play --rl_library rsl_rl --task Wlr01-Locomotion-Robot --num_envs 16 --checkpoint latest \
    physics=isaacsim_physx --viz kit env.events.reset_fallen.params.probability=0.8
  ```
  Play episodes last 10 s, so with probability 0.8 most robots start lying down every 10 s.

## Robustness (domain randomization)

Every robot gets its own floor and build at startup (4096 different ones). The ranges are at the top of `env_cfg.py`:

| What | Range | Real-world reason |
|---|---|---|
| Tyre-floor friction (each wheel separately) | 0.3–1.4 (`FRICTION_RANGE`) | wet or polished tile ... rubber mat |
| Body mass | ×0.85–1.30 (`BASE_MASS_SCALE`): 0.68–1.04 kg | phone case, bigger battery, cables, glue |
| Thigh / shin / wheel masses | ×0.85–1.15 (`LIMB_MASS_SCALE`) | print density, infill, motor-to-motor spread |
| Body centre of mass | x ±20, y ±10, z ±20 mm (`BASE_COM_RANGE`) | battery or phone not centred |
| Servo Kp / Kd | ×0.7–1.3 / ×0.6–1.5 | servo-to-servo spread, battery voltage |
| Servo gearbox friction / armature | ×0.5–2.0 / ×0.7–1.3 | wear, temperature |
| Wheel damping / bearing friction | ×0.6–1.5 / ×0.5–3.0 | SimpleFOC tuning, cogging |
| Actuator delay | 2–8 ms | bus + USB latency |
| Shoves | every 4–8 s, up to 0.6 m/s forward, 0.3 sideways, 0.6 rad/s pitch, 1 rad/s yaw | bumps, kicks |
| Start state | pitch ±0.2 rad, moving, joint offsets ±0.1 rad | put down crooked |

Friction is combined as max(tyre, ground) on every backend. Newton/MuJoCo always does this, and PhysX is set to "max". The ground sits at 0.3, so the randomized tyre value is the real grip.

**Test a specific case in play** with Hydra overrides (here: slippery floor + heavy body):
```bash
uv run isaaclab play --rl_library rsl_rl --task Wlr01-Locomotion-Robot --num_envs 16 --checkpoint latest \
  physics=isaacsim_physx --viz kit \
  env.events.physics_material.params.static_friction_range="[0.3,0.3]" \
  env.events.physics_material.params.dynamic_friction_range="[0.3,0.3]" \
  env.events.base_mass.params.mass_distribution_params="[1.3,1.3]"
```

**If training stalls** (robots never stop falling): narrow the ranges first, for example friction (0.5, 1.2) and body mass (0.9, 1.15). Train, then widen them again and continue with `--checkpoint <that run's model>`. The network shape doesn't change, so the checkpoint loads.

## Actuator models: estimates to replace before sim-to-real [I]

| Joints | Model | Value used | How to measure |
|---|---|---|---|
| hips, knees (ST3215) | `DelayedPDActuatorCfg` | Kp 12 Nm/rad, Kd 0.4, armature 0.01 kg m², friction 0.03 Nm, effort 2.94 Nm, delay 1–4 physics steps | Log a 0.3 rad position step of one servo at your bus rate (500 Hz) with a known load; fit Kp/Kd/armature/delay |
| wheels (GM5208 + SimpleFOC) | `DCMotorCfg` (velocity PD) | Kd 0.03 Nm s/rad, 0.15 Nm saturation, 30 rad/s no-load | SimpleFOC `find_kv_rating` and phase resistance → torque constant and stall torque; wheel velocity step response → Kd |

After you measure:
1. Update the constants in `src/wlr01/assets/wlr01.py`.
2. Update `WHEEL_EFFORT/WHEEL_VEL` in `cad/build/make_urdf_v5.py` and regenerate the URDF.
3. Copy the new URDF here.
4. Retrain.

## Deploying to the real robot (outline)

- `play` exports the trained policy next to the checkpoint (`exported/policy.onnx` and `policy.pt`). It runs on the iPhone through Core ML / ONNX Runtime at 100 Hz.
- **Inputs** (keep a rolling buffer of the last 10 steps; Isaac Lab flattens history per term, oldest first, then concatenates the terms in the order listed):
  - Phone gyro and gravity, rotated from the Core Motion device frame into base_link:
    - device x → +Z (robot up);
    - device y → −Y (robot right);
    - device z → +X (robot forward).
  - Servo positions minus the stance.
  - Servo and wheel speeds.
  - The command.
  - The previous action.
- **Outputs:**
  - Servo position targets = stance + 0.25 × action[0:4]. Convert to counts with `hardware_mapping.yaml` (651.9 counts/rad around 2048).
  - Wheel velocity targets = 15 × action[4:6] rad/s, sent to SimpleFOC.
- Use the same joint order everywhere: L hip, L knee, R hip, R knee, L wheel, R wheel.

## Tuning notes

- **It doesn't learn to balance:**
  - Check the zero-agent run first: both tyres should touch the ground and the base should sit at about 0.16 m.
  - Then try `physics=isaacsim_physx`.
  - If the wheels slip, raise the friction range.
- **It balances but won't drive:**
  - Narrow `lin_vel_x` to ±0.5 for the first run, or lower `base_height_l2` to −50.
  - Then continue from that run with `--checkpoint latest` and the full range.
- **It jitters when standing:** raise `action_rate_l2` (−0.05) and `stand_still` (−0.05).
- **Sim-to-real gap on the wheels:** the 0.15 Nm limit is the critical number. Measure it before trusting a policy on hardware.

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then create the project environment. The default
environment uses the Newton backend and does not install Isaac Sim:

```bash
uv sync
```

This project's `pyproject.toml` uses editable relative paths to an Isaac Lab source checkout. Update
`[tool.uv.sources]` if either directory moves.

The project forwards every optional extra declared by the Isaac Lab package used to create it, including physics,
rendering, visualizer, RL, teleoperation, and development features. Inspect `pyproject.toml` for the complete list and
pass each required extra to `uv run`:

```bash
# Standalone OV PhysX
uv run --extra ovphysx isaaclab random_agent --task <TASK_NAME> physics=ovphysx

# Isaac Sim with PhysX and RTX rendering
uv run --extra isaacsim isaaclab random_agent --task <TASK_NAME> physics=isaacsim_physx

# Isaac Sim with the Rerun visualizer
uv run --extra isaacsim --extra rerun isaaclab random_agent --task <TASK_NAME> --viz rerun
```

The `all` extra forwards Isaac Lab's `all` selection. The `ov` extra installs both the `ovphysx` and `ovrtx` runtimes;
you can also select either independently. Commit `pyproject.toml` and `uv.lock` so collaborators use the same
environment.

## Run the tasks

Replace the placeholders below with a task listed above and a selected RL library.

```bash
# List this project's environments and their available presets
uv run isaaclab list_envs --show_presets

# Exercise an environment without a trained policy
uv run isaaclab zero_agent --task <TASK_NAME> --num_envs 16
uv run isaaclab random_agent --task <TASK_NAME> --num_envs 16

# Train and play
uv run isaaclab train --rl_library <RL_LIBRARY> --task <TASK_NAME>
uv run isaaclab play --rl_library <RL_LIBRARY> --task <TASK_NAME> --checkpoint latest

# Distributed training
uv run isaaclab train_multigpu --rl_library <RL_LIBRARY> --task <TASK_NAME> --num_gpus 2

# Benchmark startup, runtime, training, or play
uv run isaaclab benchmark runtime --task <TASK_NAME> --num_envs 16 --num_steps 1000
uv run isaaclab benchmark training --rl_library <RL_LIBRARY> --task <TASK_NAME> --max_iterations 10
```

Use `physics=<PRESET>` to select one of the presets shown by `isaaclab list_envs`.

## Project structure

Task families live in `src/wlr01/tasks`. Within a manager-based family, task-wide MDP terms live in `mdp`, while
robot-specific scenes, registrations, and agent configurations live in `config/robot`. Add another robot by
creating a sibling of `config/robot`; add another task by creating a sibling task-family directory.

## Project assets

Keep project-owned USD files and related data under `src/wlr01/assets/data`. The asset module exposes a
stable path that works from an editable checkout and an installed wheel:

```python
from wlr01.assets import WLR01_ASSETS_DIR

robot_usd_path = WLR01_ASSETS_DIR / "robots" / "my_robot.usd"
```

Keep asset configuration in the `wlr01.assets` package and pass `str(robot_usd_path)` to configuration fields that
expect a string. USD files are configured for Git LFS by the project's `.gitattributes`; install Git LFS before adding
large binary assets.

## Development

Run the registration test and code-quality checks through the project environment:

```bash
uv run pytest
uv run pre-commit run --all-files
```

The test helpers under `source/isaaclab_tasks/test` in the Isaac Lab repository are not part of the installed
`isaaclab_tasks` package. Keep test fixtures in this project and use public Isaac Lab APIs. If you copy
`env_test_utils.py`, it becomes vendored code whose upstream changes you must track.

To configure VS Code or Cursor, run the `setup_python_env` task or invoke its command directly:

```bash
uv run isaaclab --editor
```

The setup command selects the active interpreter and writes a git-ignored `pyrightconfig.json`. The resulting
configuration inherits the project's checked-in Pyright settings and adds the Isaac Sim extensions, project `src` root,
and any Isaac Lab packages discovered in the active Python environment. This supports both Pylance in VS Code and
basedpyright in Cursor.

In VS Code, use Pylance and select the interpreter that ran the setup command. In Cursor, install the
[basedpyright extension](https://marketplace.visualstudio.com/items?itemName=detachhead.basedpyright) instead of
Pylance, select the same interpreter, and reload the window. Both language servers read `pyrightconfig.json`.

When using the `isaacsim` extra, include it while generating the editor configuration so the command can discover the
Isaac Sim installation:

```bash
uv run --extra isaacsim isaaclab --editor
```

For an Isaac Sim binaries installation that is not available in the project environment, provide its path explicitly:

```bash
# Linux
uv run isaaclab --editor --isaac_path <isaac-sim-path>

# Windows
uv run isaaclab --editor --isaac_path <isaac-sim-path>
```

## Troubleshooting

If Pylance or basedpyright cannot resolve modules, confirm that the selected interpreter matches the one used to run the
setup command, then reload the editor window. To add a missing extension or reduce indexing memory, edit the `extraPaths`
array in the root `pyrightconfig.json`; remove simulator extension directories that the project does not use.
