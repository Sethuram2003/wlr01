# wlr01: WLR-01 locomotion + fall-recovery tasks for Isaac Lab

Isaac Lab task package for **WLR-01 v5.1**. It's a 1.56 kg two-wheeled legged robot:
- ST3215 hip and knee servos;
- GM5208 wheels on SimpleFOC;
- an iPhone 15 Pro as the head and computer.

**Two policies**, trained separately, switched on the phone by a small supervisor:

| Task | Policy learns to | Episode ends on |
|---|---|---|
| `Wlr01-Locomotion-Robot` | stand and balance at exactly 0.157 m with the body (and the iPhone) level and steady; drive forward/backward (±0.8 m/s); turn left/right (±2 rad/s); ride out shoves | a fall (tilt > 50°), body on the ground, 20 s |
| `Wlr01-Recovery-Robot` | get back onto the wheels from lying face-down/up, on a side, mid-fall, sitting on the body edge or squatting, and finish in the stance, at rest, ready to hand back | 8 s only (it must get up from anything) |

`Wlr01-Supervisor-Play` is not a training task: it's the world for `scripts/supervisor_play.py`, which runs both policies under the supervisor and shoves the robots over.

**Why two policies:** locomotion wants small, smooth, level motion and is safest when falling is catastrophic for it (episode over). Getting up needs violent full-range leg swings near stall torque and lots of exploration. One network has to settle on a single exploration noise for both, and with falls being "cheap" it learns to be careless. Separately, each trains faster, can be debugged on its own, and locomotion can go on the real robot first. Recovery waits behind an "allow get-up" switch.

## Quick start (on beast24)

```bash
cd ~/wlr01/wlr01
uv sync --extra importers               # the URDF importer is needed to spawn the robot from the URDF
uv run pytest -m kitless                # URDF / interface / supervisor checks (no simulator)

# 0. look at it: 16 robots, zero action. They hold the stance and tip over. The URDF, masses and contacts are fine if
#    they stand on both wheels, at about 0.16 m, before falling. (--viz newton_gl opens a window; use --viz viser
#    for a browser view over SSH, or --viz kit with --extra isaacsim)
uv run --extra importers isaaclab zero_agent --task Wlr01-Locomotion-Robot --num_envs 16 --viz newton_gl
uv run --extra importers isaaclab zero_agent --task Wlr01-Recovery-Robot --num_envs 16 --viz newton_gl  # start states

# 1. train the two policies (independent; run them one after the other, or at the same time on two GPUs)
uv run --extra importers isaaclab train --rl_library rsl_rl --task Wlr01-Locomotion-Robot
uv run --extra importers isaaclab train --rl_library rsl_rl --task Wlr01-Recovery-Robot

# 2. watch each one (play also exports <run>/exported/policy.onnx and policy.pt)
uv run --extra importers isaaclab play --rl_library rsl_rl --task Wlr01-Locomotion-Robot --checkpoint latest --viz newton_gl
uv run --extra importers isaaclab play --rl_library rsl_rl --task Wlr01-Recovery-Robot --checkpoint latest --viz newton_gl

# 3. both together under the supervisor (uses the newest exported/policy.pt of each experiment: run step 2 first)
uv run --extra importers python scripts/supervisor_play.py --viz newton_gl
uv run --extra importers python scripts/supervisor_play.py --no_get_up --viz newton_gl   # locomotion only, falls -> LIMP

# cross-check on Isaac Sim PhysX before hardware: add  --extra isaacsim ... physics=isaacsim_physx
```

Logs: `logs/rsl_rl/wlr01_locomotion/` and `logs/rsl_rl/wlr01_recovery/` (`uv run tensorboard --logdir logs/rsl_rl`). Runs from before the split are in `logs/rsl_rl/wlr01_balance_drive/`.

**Expected progress, locomotion:**
- `Metrics/success_rate` (share of episodes that reach 20 s without falling) should climb toward 1.0, and the episode length toward 2000 steps.
- `Episode_Reward/track_lin_vel_xy` should approach 2.0 and `track_ang_vel_z` should approach 1.0; `base_height_exp` should approach 2.0.
- The observation and network shapes are the same as the earlier combined policy, so you can fine-tune from it: `--checkpoint logs/rsl_rl/wlr01_balance_drive/<run>/model_<N>.pt`.

**Expected progress, recovery:**
- `Episode_Reward/upright` rises first (it learns to roll back over), then `upright_height`, then `handover_ready`.
- `handover_ready` is the success measure: 3.0 × the share of the 8 s it spends ready to hand over. A robot that gets up in 2 s and then holds scores about 2.2. Side falls (12 % of starts) may never get there; see below.
- Expect first get-ups after ~500–1500 iterations; run the full 4000.

**Using your own converted USD instead of the URDF:**
```bash
export WLR01_USD=~/custom_robot_ws/src/wlr01_description/urdf/wlr01_isaac/wlr01_isaac.usda
```
Then run the same commands; `--extra importers` is not needed. The body and joint names must be the URDF ones.

## The shared interface (`src/wlr01/interface.py`)

Both policies use the **same 250 inputs and 6 outputs**, so the phone runs one input pipeline and only changes which network it calls.

| Part | Setting |
|---|---|
| Inputs (250) | last **10 steps** (0.1 s) of: gyro (3), gravity direction (3), command (3), leg positions − stance (4), leg speeds (4), wheel speeds (2), last sent targets (6). Laid out term by term, oldest to newest inside each term: 30, 30, 30, 40, 40, 20, 60 |
| "last sent targets" | legs (target − stance) / 0.25 rad, wheels / 15 rad/s, the same units for both policies |
| Outputs (6) | `[L hip, L knee, R hip, R knee]` offsets from the stance × **0.25 rad (locomotion) / 0.75 rad (recovery)**, then `[L wheel, R wheel]` × 15 rad/s |
| Clipping | leg targets to the soft joint limits (hip −0.70…2.45, knee 0.06…2.38 rad), wheels ±30 rad/s; in simulation and on the robot |
| Command | the user's command in locomotion; always 0 for recovery |
| History reset | back-fill all 10 slots with the first frame and set the last targets to 0 at start-up **and whenever the active policy changes**: that is how every training episode starts |

## The supervisor (`src/wlr01/supervisor.py`)

Plain Python, deterministic, unit-tested (`tests/test_supervisor.py`), meant to be ported 1:1 to the app. It runs every control step before the policy.

| From → to | When |
|---|---|
| LOCOMOTION → RECOVERY | *down* for 0.3 s (a stumble it catches doesn't count). Down = tilt > 50° **or** estimated base height < 9 cm: the height catches a robot sitting on its body edge with both wheels down, which leans only 30–65° |
| LOCOMOTION → LIMP | the same, but get-up is off or 3 attempts in a row failed (`needs_help`) |
| RECOVERY → LOCOMOTION | *ready* for 0.5 s: tilt < 15°, height (from the leg angles) within 2 cm of 0.157 m, gyro < 0.5 rad/s, every leg joint within 0.3 rad of the stance |
| RECOVERY → LIMP | not ready after 8 s (the recovery episode length); retried after 2 s in LIMP, up to 3 attempts |
| LIMP → LOCOMOTION | ready for 0.5 s (someone stood it up, or it is upright at start-up) |
| any → FAULT (latched) | NaN or stale (> 50 ms) sensor data, a gravity vector that isn't unit length, or a NaN policy output |

- LIMP and FAULT: servos torque-off, wheels commanded to 0. FAULT stays until the app calls `reset()`.
- After entering LOCOMOTION the drive command is held at 0 for 1 s, then ramped in over 0.5 s.
- The 50°/15° gap and the hold timers give hysteresis, so the policies can't flicker.
- The recovery task's success reward (`handover_ready`) uses exactly the supervisor's *ready* numbers, and the locomotion task's fall termination uses its 50°. Both read `SupervisorCfg`, so they can't drift apart.
- Hand-overs are trained on both sides: locomotion starts tilted up to 17°, moving, with legs up to 0.15 rad off (recovery's finish), and recovery starts 20 % mid-fall (locomotion's hand-over) and 5 % nearly upright (a false alarm).

**`scripts/supervisor_play.py`** is a dress rehearsal of the app. It builds the inputs with `interface.py`, runs `Supervisor` per robot and converts outputs to targets like the robot will:
- It first checks its own input pipeline against the environment's observations for 100 steps and stops if any term differs (catches layout or unit mistakes before deployment).
- Then it runs 16 robots with hard shoves every 4–8 s and 30 % fallen starts, and prints every 5 s: robots per mode, falls, successful get-ups and their mean time, timeouts, robots that need help, faults.
- Options: `--locomotion/--recovery <policy.pt or run folder>`, `--no_get_up`, `--noise` (training sensor noise), `--history_on_switch keep` (to compare with not resetting the history), `--max_steps`, `--video`.

## Locomotion task

| Part | Setting |
|---|---|
| Robot | `src/wlr01/assets/data/robots/wlr01/urdf/wlr01_isaac.urdf` (copy of `wlr01_description`, 7 bodies after fixed-joint merge, collisions = boxes + wheel cylinders r 0.042) |
| Start state | base_link at 0.157 m (+5 mm), stance ±0.15 rad, pitch ±0.3 rad, roll ±0.1 rad, moving |
| Rates | physics 500 Hz (dt 2 ms), policy 100 Hz (decimation 5), episodes 20 s |
| Physics | Newton MJWarp by default; `physics=isaacsim_physx` / `ovphysx` presets |
| Critic obs | current values without noise + true base linear velocity + base height + every link's randomized mass (asymmetric actor-critic) |
| Commands | vx ∈ [−0.8, 0.8] m/s, wz ∈ [−2, 2] rad/s, vy = 0; 15 % of robots get "stand still"; resampled every 5–10 s |
| Terminations | timeout; tilt > 50°; base below 0.09 m (the supervisor's `fall_height`); simulation blow-up |

| Group | Terms (weight) | When |
|---|---|---|
| Follow the command | forward/back and sideways speed (2.0, σ 0.25 m/s); turn rate (1.0, σ 0.5 rad/s) | tilt < 34° |
| Don't fall | one-off −10 when the episode ends early (on top of losing the rest of the episode) | on a fall |
| Exact height | sharp peak at 0.157 m (2.0, σ 2 cm); wide pull toward it (−50 × error²) | always |
| Level, steady phone | body level (−8.0); roll/pitch rate (−0.3); vertical speed (−2.0); body acceleration (−0.02) | level: always; the rest < 34° |
| Posture | legs near the stance (−0.05); left = right (−2.0); wheels on the ground (−20); quiet when told to stand (−0.01) | < 34° |
| Smooth and safe | servo torque, servo acceleration, action changes, joint limits | always |

The body is kept level with a strong weight. That works because the legs can move the wheels forward or back under the body, so it doesn't have to lean to speed up or brake. The leg-stance penalty is kept small, leaving the legs free for that.

## Recovery task

| Part | Setting |
|---|---|
| Start states (`mdp.reset_recovery_start`) | 40 % lying face-down/up (tilt 69–100°), 12 % on a side, both dropped from 0.25 m with legs in the stance (40 %) or anywhere in range; 20 % mid-fall (wheels on the ground, tilt 29–63°, rotating 0.3–2.5 rad/s into the fall); 15 % sitting (resting on the body edge and both wheels, leaning 20–63°, legs squatted or random); 8 % squatting upright on the wheels (base 10–14 cm); 5 % nearly upright (< 14°) |
| Command | always 0 (same input as locomotion) |
| Leg action scale | 0.75 rad (full joint range); the "last sent targets" input stays in 0.25 rad units |
| Episodes | 8 s, ends only on timeout or a simulation blow-up |
| Randomization | identical to locomotion; shoves milder (≤ 0.4 m/s, 1 rad/s) but every 2–5 s, so it also learns to get up again |
| PPO | same network; init std 0.8 (more exploration), entropy 0.01, γ 0.995, 4000 iterations |

| Group | Terms (weight) |
|---|---|
| Get up | uprightness (2.0); height × uprightness, sharp (2.0, σ 3 cm) and linear from body-on-the-ground 4.5 cm up to 15.7 cm (2.0), so lifting a lying body pays almost nothing but every centimetre of rising from a sit does; sitting (−1.0: not lying but base < 9 cm); body level (−1.0) |
| Finish like locomotion expects | legs in the stance (1.0, σ 0.35 rad); come to rest (1.0, only with the base above 12.7 cm: resting while sitting earns nothing); left = right (−0.5); both wheels down (−10) |
| Success | `handover_ready` (3.0): the supervisor's ready test, every step it holds |
| Protect the phone | body falling faster than 0.5 m/s (−2 × excess²), after the first 0.5 s (the reset drop) |
| Protect the servos | torque (−1e−3), torque asked beyond what the servo can give (−5e−3), acceleration, action changes, joint limits, wheel speed |

**What to expect:**
- **Face-down and face-up** are the main target: the hips swing −45°…145° in the pitch plane with 2.94 Nm, enough in principle to lever the 0.8 kg body back over the wheels. Unproven until training shows it.
- **Sitting** (on the body edge with both wheels down, or squatting low) is stable and nearly upright, so a policy can settle there instead of balancing. The sitting penalty, the linear height reward and the height-gated rest reward remove that payoff; `Episode_Reward/sitting` should go to about 0 and `supervisor_play.py` prints `sitting now` (should stay 0 apart from brief passes). If robots still sit, raise the `sitting` weight to −2 before anything else.
- **Side falls** may be impossible (no hip-roll joint). If `handover_ready` plateaus at about 85 % of what front/back starts reach, drop `side` from `mode_weights` in `config/recovery/env_cfg.py` (`RecoveryEventCfg`) so training isn't wasted on them; the supervisor's timeout and LIMP handle a side fall on the real robot.
- **Real robot:**
  - every fall hits the phone and the deck: fit a bumper or a rugged case before testing recovery;
  - getting up drives the servos near stall: check their temperature;
  - ship locomotion first with `allow_get_up=False`; turn get-up on only after bench tests.

## Robustness (domain randomization, both tasks)

Every robot gets its own floor and build at startup (4096 different ones). The ranges are at the top of `config/robot/env_cfg.py`:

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
| Shoves (locomotion) | every 4–8 s, up to 0.6 m/s forward, 0.3 sideways, 0.6 rad/s pitch, 1 rad/s yaw | bumps, kicks |

Friction is combined as max(tyre, ground) on every backend. Newton/MuJoCo always does this, and PhysX is set to "max". The ground sits at 0.3, so the randomized tyre value is the real grip.

**Test a specific case in play** with Hydra overrides (here: slippery floor + heavy body):
```bash
uv run isaaclab play --rl_library rsl_rl --task Wlr01-Locomotion-Robot --num_envs 16 --checkpoint latest \
  physics=isaacsim_physx --viz kit \
  env.events.physics_material.params.static_friction_range="[0.3,0.3]" \
  env.events.physics_material.params.dynamic_friction_range="[0.3,0.3]" \
  env.events.base_mass.params.mass_distribution_params="[1.3,1.3]"
```
The same overrides work for `Wlr01-Recovery-Robot` and for `scripts/supervisor_play.py`.

**If training stalls:** narrow the ranges first, for example friction (0.5, 1.2) and body mass (0.9, 1.15). Train, then widen them again and continue with `--checkpoint <that run's model>`. The network shape doesn't change, so the checkpoint loads.

## Actuator models: estimates to replace before sim-to-real [I]

| Joints | Model | Value used | How to measure |
|---|---|---|---|
| hips, knees (ST3215) | `DelayedPDActuatorCfg` | Kp 12 Nm/rad, Kd 0.4, armature 0.01 kg m², friction 0.03 Nm, effort 2.94 Nm, delay 1–4 physics steps | Log a 0.3 rad position step of one servo at your bus rate (500 Hz) with a known load; fit Kp/Kd/armature/delay |
| wheels (GM5208 + SimpleFOC) | `DCMotorCfg` (velocity PD) | Kd 0.03 Nm s/rad, 0.15 Nm saturation, 30 rad/s no-load | SimpleFOC `find_kv_rating` and phase resistance → torque constant and stall torque; wheel velocity step response → Kd |

After you measure:
1. Update the constants in `src/wlr01/robot_constants.py` (gains in `src/wlr01/assets/wlr01.py`).
2. Update `WHEEL_EFFORT/WHEEL_VEL` in `cad/build/make_urdf_v5.py` and regenerate the URDF.
3. Copy the new URDF here.
4. Retrain both policies.

## Deploying to the real robot (outline)

- `play` exports each policy next to its checkpoint (`exported/policy.onnx` and `policy.pt`, input normalization included). Both run on the iPhone through Core ML / ONNX Runtime at 100 Hz; load both at start-up.
- Port `interface.py` (input frame, 10-step history, action → targets) and `supervisor.py` (switching) to the app. `scripts/supervisor_play.py` shows the whole loop in ~40 lines.
- Every 10 ms:
  1. Read the IMU and joint states. Rotate the Core Motion vectors from the device frame into base_link: device x → +Z (up), device y → −Y (right), device z → +X (forward); normalize gravity.
  2. `supervisor.update(dt, gravity, gyro, leg_pos, sensor_age)`. If `changed`: reset the history and set the last targets to 0.
  3. Command = user command × `supervisor.command_scale` (always 0 in recovery).
  4. Push the frame; if the mode is LOCOMOTION or RECOVERY run that policy on the 250 inputs.
  5. Targets with that policy's leg scale (`supervisor.leg_scale`), clipped. A NaN output → `report_fault`. LIMP/FAULT → servos torque-off, wheels 0.
  6. Servo counts with `hardware_mapping.yaml` (651.9 counts/rad around 2048); wheel rad/s to SimpleFOC. Keep the sent targets (in reference units) for the next frame.
- Use the same joint order everywhere: L hip, L knee, R hip, R knee, L wheel, R wheel.
- Before trusting an exported file: run one recorded `play` input through onnxruntime and compare to the PyTorch output (normalization baked in).
- Not covered yet: detecting that the robot was picked up (wheels in the air). Until then, hold the app's stop button when you lift it.

## Tuning notes

- **Locomotion doesn't learn to balance:**
  - check the zero-agent run first: both tyres should touch the ground and the base should sit at about 0.16 m;
  - then try `physics=isaacsim_physx`;
  - if the wheels slip, raise the friction range.
- **It balances but won't drive:** narrow `lin_vel_x` to ±0.5 for the first run, then continue from that run with `--checkpoint latest` and the full range.
- **It jitters when standing:** raise `action_rate_l2` (−0.05) and `stand_still` (−0.05).
- **Recovery flails without ever getting up:** raise `upright` to 3.0 first, then try `RECOVERY_LEG_SCALE` 1.0 (`interface.py`; it changes the deployed scale too).
- **Recovery gets up but never counts as ready:** look at which ready condition fails in play (tilt, height, spin, legs). Loosen it in `SupervisorCfg`: the reward and the supervisor follow together.
- **Hand-over drops it:** run `supervisor_play.py`. If robots fall right after RECOVERY → LOCOMOTION, widen the locomotion start state (pitch, leg offsets) or tighten `ready_*`.
- **Sim-to-real gap on the wheels:** the 0.15 Nm limit is the critical number. Measure it before trusting a policy on hardware.

## Files

| File | What |
|---|---|
| `src/wlr01/robot_constants.py` | joint names, stance, geometry, limits, actuator limits (pure Python) |
| `src/wlr01/interface.py` | the shared policy I/O contract and helpers (pure Python, port to the app) |
| `src/wlr01/supervisor.py` | the policy switch (pure Python, port to the app) |
| `src/wlr01/assets/wlr01.py` | articulation and actuator models |
| `src/wlr01/tasks/locomotion/config/robot/` | `Wlr01-Locomotion-Robot`: scene, MDP, timing, randomization; PPO in `agents/` |
| `src/wlr01/tasks/locomotion/config/recovery/` | `Wlr01-Recovery-Robot`: start states, rewards, terminations; PPO in `agents/` |
| `src/wlr01/tasks/locomotion/config/supervisor/` | `Wlr01-Supervisor-Play` world |
| `src/wlr01/tasks/locomotion/mdp/` | custom rewards, `reset_recovery_start`, `last_action_ref`, `body_mass`, `invalid_state` |
| `scripts/supervisor_play.py` | both policies + supervisor in simulation |
| `tests/` | URDF vs constants, registrations, interface + supervisor (all kit-less) |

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
