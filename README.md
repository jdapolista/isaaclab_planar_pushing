# isaaclab_planar_pushing

An installable downstream Isaac Lab task package with a standard uv `src` layout.

The SO-101 planar-pushing task contains the robot, a dynamic puck, a fixed visual goal, and the desk. Its actor and
critic receive robot state plus puck position, puck velocity, puck-to-goal displacement, three-dimensional jaw-on-puck
contact force, and a contact flag. It uses five arm-joint actions with a fixed closed gripper and minimal-hybrid shaping:
behind-puck progress, positive puck-to-goal proximity, stable success, puck-loss penalties, and light regularization.

Every episode restores the robot and puck from the bundled, physics-validated six-phase reset dataset. The phases are
`home_approach`, `pre_contact`, `contact`, `early_push`, `late_push`, and `near_goal`. Training assigns equal total
probability mass to each phase, then divides that phase's mass uniformly among its rows, so phase sampling remains
uniform even if phase row counts differ. Interactive play uses only canonical phase 0 and at most 16 parallel
environments. The exact evaluator runs one canonical phase-0 first episode per environment, aggregates trajectory
metrics from pre-step states so autoresets cannot contaminate them, and reports raw termination rates plus a mutually
exclusive primary outcome (`success`, `puck_lost`, `unstable`, `timeout`, then `other`).

Phase 0 has exact canonical joint positions and targets, exact fixed puck pose, and zero robot and puck velocities.
Phases 1–5 are varied states captured along connected physical pushing rollouts; their initial puck positions vary and
they are not alternate canonical starts.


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
  --checkpoint logs/rsl_rl/so101_planar_pushing_state/2026-12-08_08-11-42_state-teacher/model_550.pt \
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

The validated reset artifact is bundled at
`src/isaaclab_planar_pushing/assets/data/planar_pushing/so101_planar_pushing_reset_dataset.pt`. Regenerate a dataset or
view the bundled states in deterministic row order with:

```bash
uv run generate-planar-pushing-resets
uv run view-planar-pushing-resets --num-envs 4 --dwell-steps 30
# Bounded inspection/smoke:
uv run view-planar-pushing-resets --num-envs 2 --dwell-steps 2 --max-states 4
```

Generation defaults to the bundled path, so use `--output PATH` when experimenting without replacing the validated
artifact. The viewer defaults to all six phases with sequential sampling and never writes the selected dataset.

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
