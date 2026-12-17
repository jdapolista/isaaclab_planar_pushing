# isaaclab_planar_pushing

An installable downstream Isaac Lab task package with a standard uv `src` layout.

The SO-101 planar-pushing task contains the robot, a dynamic puck, a fixed visual goal, and the desk. Its actor and
critic receive robot state plus puck position, puck velocity, puck-to-goal displacement, three-dimensional jaw-on-puck
contact force, and a contact flag. It uses five arm-joint actions with a fixed closed gripper and minimal-hybrid shaping:
behind-puck progress, positive puck-to-goal proximity, stable success, puck-loss penalties, and light regularization.

Every episode restores the robot and puck from the bundled six-phase reset dataset. The phases are `home_approach`,
`pre_contact`, `contact`, `early_push`, `late_push`, and `near_goal`. Training assigns equal total probability mass to
each phase, then divides that phase's mass uniformly among its rows, so phase sampling remains uniform even if phase
row counts differ. Interactive play uses phase-0 starts and at most 16 parallel environments. The exact evaluator runs
one phase-0 first episode per environment, aggregates trajectory metrics from pre-step states so autoresets cannot
contaminate them, and reports raw termination rates plus a mutually exclusive primary outcome (`success`, `puck_lost`,
`unstable`, `timeout`, then `other`).

New schema-v2 artifacts use a deterministic decoupled layout: rows 0–127 are 128 independent measured phase-0 home
sources, and rows 128–767 are 128 contiguous connected `[1,2,3,4,5]` physical trajectory-source groups. Phase 0 does
not claim connection to any later group. Its immutable 4×4 policy-image quotas provide eight unique starts per bin
over the principled region whose full projected and rendered puck silhouette has at least 8 pixels of crop clearance.
Generator-only wrist-camera geometry and puck semantic segmentation verify containment, silhouette area, and coverage.
Camera images and
segmentation are validation-only and are never stored or exposed to the state teacher. Legacy schema-v1 artifacts are
loaded with explicitly unknown connectivity/start semantics and never receive synthetic source IDs.


## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then create the project environment. The default
environment uses the Newton backend and does not install Isaac Sim:

```bash
uv sync
```

Isaac Lab 3.0.0 is resolved from the `release/3.0.0` Git source declared in `pyproject.toml` and locked in `uv.lock`.
It is not loaded from editable relative paths.

The only declared optional extras are `leapp`, `ovphysx`, `ovrtx`, `video`, `viser`, and `wandb`. Pass a required extra
to `uv run`, for example:

```bash
# Standalone OV PhysX
uv run --extra ovphysx isaaclab random_agent --task Isaac-Planar-Pushing-SO101-v0 physics=ovphysx
```

Commit `pyproject.toml` and `uv.lock` so collaborators use the same environment.

## Run the planar-pushing task

The task ID is `Isaac-Planar-Pushing-SO101-v0`. List the registered task and run a Newton zero-agent smoke test with:

```bash
uv run isaaclab list_envs --show_presets
uv run isaaclab zero_agent \
  --task Isaac-Planar-Pushing-SO101-v0 \
  --num_envs 16 \
  --max_steps 650 \
  --visualizer newton
```

The smoke test should show the robot, puck, fixed visual goal, and desk. At 650 steps it also crosses the nominal
600-step timeout and exercises the single dataset reset event. Rewards and terminations remain active. The
minimal-hybrid reward design is tracked in [`docs/reward-decisions.md`](docs/reward-decisions.md).

Run the exact 100-episode checkpoint evaluation with:

```bash
SO101_EVALUATION_OUTPUT=/tmp/so101-planar-pushing-evaluation.json uv run isaaclab play \
  --rl_library rsl_rl \
  --task Isaac-Planar-Pushing-SO101-v0 \
  --num_envs 100 --seed 42 \
  --checkpoint logs/rsl_rl/so101_planar_pushing_state/2026-12-15_14-18-19_visible-puck-starts-state-teacher/model_400.pt \
  --device cuda:0 --visualizer none \
  --external_callback isaaclab_planar_pushing.utils.evaluation.install_episode_counter \
  presets=newton_mjwarp
```

The callback prints a single `SO101_EVAL_RESULT=<json>` line and writes detailed per-episode records when
`SO101_EVALUATION_OUTPUT` is set. `SO101_EVALUATION_EPISODES` may override 100 with a positive value, but `--num_envs`
must match it. For an auditable hash, `--checkpoint` must name an explicit existing file; checkpoint selectors and
directories are rejected. Trajectory metrics sample the initial and policy-visible pre-step states; the final
post-physics state that triggers termination is unavailable because the scene has already autoreset before the wrapper
returns.

Run one episode from every bundled phase-0 source with:

```bash
SO101_EVALUATION_OUTPUT=logs/rsl_rl/so101_planar_pushing_state/2026-12-15_14-18-19_visible-puck-starts-state-teacher/evaluation_all_128_starts_model_400.json \
uv run isaaclab play \
  --rl_library rsl_rl \
  --task Isaac-Planar-Pushing-SO101-v0 \
  --num_envs 128 --seed 42 \
  --checkpoint logs/rsl_rl/so101_planar_pushing_state/2026-12-15_14-18-19_visible-puck-starts-state-teacher/model_400.pt \
  --device cuda:0 --visualizer none \
  --external_callback isaaclab_planar_pushing.utils.evaluation.install_exhaustive_episode_counter \
  env.events.reset_from_dataset.params.sequential=true \
  presets=newton_mjwarp
```

The exhaustive callback derives the expected phase-0 count from the bundled artifact, then refuses to run unless the
active reset event is sequential, the environment count matches, and every phase-0 row and schema-v2 source ID appears
exactly once. The output JSON records these coverage checks under `runtime.home_starts.exhaustive_coverage`.

The accepted state teacher is `model_400.pt` from the visible-start run above (SHA-256
`9b9b39fb4f49e64280aadbf90ae7dfa7bb4bd8dbb7beb4d28c4a63e7aacd2470`). Its exhaustive evaluation succeeded on
128/128 phase-0 sources with 100% contact and goal-entry rates, 5.532 s mean time to success, 10.697 N mean peak jaw
contact force, and 0.0991 mean action-rate L2. Later checkpoints were faster but rougher; `model_799.pt` regressed to
123/128, so checkpoint selectors such as `latest` must not be used for teacher-data generation.

### Camera distillation

Camera distillation uses the separate task ID `Isaac-Planar-Pushing-SO101-Camera-v0` and requires
`presets=newton_mjwarp,newton_renderer`. The student receives two RGB frames stacked as `6x48x64` plus 23 values of
proprioception. A frozen teacher receives the exact 49-value state-policy observation and labels the student's five
actions. Training enables moderate RGB and proprioception corruption; play and evaluation disable that corruption.

Verify and smoke-test the accepted teacher with:

```bash
sha256sum logs/rsl_rl/so101_planar_pushing_state/2026-12-15_14-18-19_visible-puck-starts-state-teacher/model_400.pt

TEACHER_CHECKPOINT='logs/rsl_rl/so101_planar_pushing_state/2026-12-15_14-18-19_visible-puck-starts-state-teacher/model_400.pt'
env -u PYTHONPATH uv run isaaclab train \
  --rl_library rsl_rl \
  --task Isaac-Planar-Pushing-SO101-Camera-v0 \
  --num_envs 8 --max_iterations 2 --run_name smoke \
  --checkpoint "$TEACHER_CHECKPOINT" \
  presets=newton_mjwarp,newton_renderer
```

This smoke run verifies strict teacher-checkpoint loading, finite distillation loss, and student checkpoint saving; two
iterations do not establish useful policy quality. The completed run below subsequently validated 1024 environments on
this 8 GB GPU; select the environment count for other hardware from measured VRAM usage.

The completed student run is
`logs/rsl_rl/so101_planar_pushing_camera_distillation/2026-12-16_15-09-23_distillation`. Its accepted checkpoint is
`model_1599.pt` (SHA-256 `8346765c63d4f26f4222a49c83ea511d730a1282323267a3564c26175a1d01de`). Under the
clean, corruption-disabled exhaustive home-start protocol, it succeeded on all 128/128 fixed sources with 5.5776 s
mean time to success, 9.9479 N mean and 21.2294 N maximum peak jaw contact force, and 0.08053 mean action-rate L2. The
accepted state teacher `model_400.pt`, evaluated under the same protocol, achieved 128/128, 5.5323 s, 10.6968 N mean
and 23.9272 N maximum peak force, and 0.09914 mean action-rate L2.

All 17 student checkpoints were evaluated with identical source coverage. `model_100.pt` and `model_900.pt` each had
one timeout, while the later checkpoints showed no sustained regression. The accepted `model_1599.pt` is a balanced
selection: `model_1200.pt` was the fastest and `model_1400.pt` had the lowest maximum force, but `model_1599.pt`
combined full success with low mean and maximum force without being claimed as a unique optimum. Full per-checkpoint
JSON and log files plus CSV and JSON summaries are under the run's `exhaustive_evaluations/` directory.

Play the accepted student in one environment with Newton physics and rendering:

```bash
env -u PYTHONPATH uv run isaaclab play \
  --rl_library rsl_rl \
  --task Isaac-Planar-Pushing-SO101-Camera-v0 \
  --num_envs 1 --seed 42 \
  --checkpoint logs/rsl_rl/so101_planar_pushing_camera_distillation/2026-12-16_15-09-23_distillation/model_1599.pt \
  --device cuda:0 \
  --visualizer newton \
  presets=newton_mjwarp,newton_renderer
```

Validation remains limited to one training seed and the clean, corruption-disabled, fixed 128-source nominal protocol.
There is no sim-to-real randomization, camera PPO, or hardware validation, and unsafe-contact rate is unavailable.

The repository bundles the validated decoupled schema-v2 reset artifact at
`src/isaaclab_planar_pushing/assets/data/planar_pushing/so101_planar_pushing_reset_dataset.pt`. Its provenance records
independent phase-0 sources and connected phase-1–5 groups without claiming a connection between the two banks.
Generate a candidate artifact or view the bundled states in deterministic row order with:

```bash
uv run generate-planar-pushing-resets
uv run view-planar-pushing-resets --num-envs 4 --dwell-steps 30
# Bounded inspection/smoke:
uv run view-planar-pushing-resets --num-envs 2 --dwell-steps 2 --max-states 4
```

Generation uses a deterministic 4×4 policy-image census, fixed per-bin budgets and immutable equal phase-0 selection
quotas. Dynamic push success does not gate phase-0 eligibility. A separate physically successful trajectory bank
retains force, monotonic-progress, and stable-goal validation for phases 1–5. Before atomic save, generation restores
and rerenders every selected phase-0 row and audits the later groups and phase semantics. Generation defaults to the
bundled path, so use `--output PATH` while validating a candidate artifact. The viewer defaults to all six phases with
sequential sampling and never writes the selected dataset.

## Project structure

The planar-pushing task package is under `src/isaaclab_planar_pushing/tasks/planar_pushing`. Import task packages from
`src/isaaclab_planar_pushing/tasks` so their Gymnasium registrations load through the project's `isaaclab.tasks` entry
point.

## Project assets

Keep project-owned USD files and related data under `src/isaaclab_planar_pushing/assets/data`. The asset module exposes
stable paths that work from an editable checkout and an installed wheel:

```python
from isaaclab_planar_pushing.assets import ISAACLAB_PLANAR_PUSHING_ASSETS_DIR, PLANAR_PUSHING_RESET_DATASET

robot_usd_path = ISAACLAB_PLANAR_PUSHING_ASSETS_DIR / "robots" / "my_robot.usd"
reset_dataset_path = PLANAR_PUSHING_RESET_DATASET
```

Keep asset configuration in the `isaaclab_planar_pushing.assets` package and pass `str(robot_usd_path)` to configuration fields that
expect a string. USD files are configured for Git LFS by the project's `.gitattributes`; install Git LFS before adding
large binary assets.

## Third-party provenance

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for legacy code provenance and the modification notice.
The applicable third-party licenses are the copied
[IsaacLabTutorial Apache-2.0 license](THIRD_PARTY_LICENSES/IsaacLabTutorial-Apache-2.0.txt) and the separate
[workshop asset license](src/isaaclab_planar_pushing/assets/data/workshop/LICENSE).

## Development

Run the registration test and code-quality checks through the project environment:

```bash
uv run pytest
uv run pre-commit run --all-files
```

If the shell has sourced ROS 2 Humble, remove its Python 3.10 paths when testing this Python 3.12 project so pytest
does not auto-load incompatible ROS plugins:

```bash
env -u PYTHONPATH uv run pytest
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
