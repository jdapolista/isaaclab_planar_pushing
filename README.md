# isaaclab_planar_pushing

An installable downstream Isaac Lab task package with a standard uv `src` layout.

The `feature/planar-pushing` branch exposes the planar-pushing task identity while temporarily retaining the verified
SO-101 vial-placement state-teacher behavior ported from `IsaacLabTutorial` `origin/main` commit
`917689a8876cfc154ab0216d5f378622ab9d1322`. The behavior will be converted incrementally; pushing physics is not
implemented yet.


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

## Run the planar-pushing task identity

The task ID is `Isaac-Planar-Pushing-SO101-v0`. On this feature branch it still runs the verified vial baseline behavior.
List the registered task and run a short Newton smoke test with:

```bash
uv run isaaclab list_envs --show_presets
uv run isaaclab zero_agent \
  --task Isaac-Planar-Pushing-SO101-v0 \
  --num_envs 16 \
  --max_steps 300 \
  --visualizer newton
```

The smoke test should show environments initialized at different phases of the vial pick-place sequence because the
training reset dataset samples all phases.

## Project structure

The planar-pushing task package is under `src/isaaclab_planar_pushing/tasks/planar_pushing`. Import task packages from
`src/isaaclab_planar_pushing/tasks` so their Gymnasium registrations load through the project's `isaaclab.tasks` entry
point.

## Project assets

Keep project-owned USD files and related data under `src/isaaclab_planar_pushing/assets/data`. The asset module exposes a
stable path that works from an editable checkout and an installed wheel:

```python
from isaaclab_planar_pushing.assets import ISAACLAB_PLANAR_PUSHING_ASSETS_DIR

robot_usd_path = ISAACLAB_PLANAR_PUSHING_ASSETS_DIR / "robots" / "my_robot.usd"
```

Keep asset configuration in the `isaaclab_planar_pushing.assets` package and pass `str(robot_usd_path)` to configuration fields that
expect a string. USD files are configured for Git LFS by the project's `.gitattributes`; install Git LFS before adding
large binary assets.

## Third-party provenance

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the temporary baseline provenance and modification notice.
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
