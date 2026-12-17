# Third-party notices

## IsaacLabTutorial-derived legacy code

Relevant legacy code derives from [IsaacLabTutorial](https://github.com/isaac-sim/IsaacLabTutorial) commit [`917689a8876cfc154ab0216d5f378622ab9d1322`](https://github.com/isaac-sim/IsaacLabTutorial/commit/917689a8876cfc154ab0216d5f378622ab9d1322), licensed under Apache-2.0. A copy of the upstream license is included at [`THIRD_PARTY_LICENSES/IsaacLabTutorial-Apache-2.0.txt`](THIRD_PARTY_LICENSES/IsaacLabTutorial-Apache-2.0.txt).

Derived code and provenance remain under:

- `src/isaaclab_planar_pushing/tasks/planar_pushing/`
- `src/isaaclab_planar_pushing/utils/`

Some tests under `tests/` also retain upstream-derived code; `tests/test_registration.py` was generated for this project.

Changes from upstream include the planar-pushing task and reset workflow, Gym ID, public configuration identities, state-only registration, PPO configuration with camera and distillation variants removed, and integration into this generated project. The former upstream `assets/data/reset_poses.pt` runtime artifact was replaced by the project-generated planar-pushing dataset at `src/isaaclab_planar_pushing/assets/data/planar_pushing/so101_planar_pushing_reset_dataset.pt`.

## Workshop assets

The workshop assets retain their separate license at [`src/isaaclab_planar_pushing/assets/data/workshop/LICENSE`](src/isaaclab_planar_pushing/assets/data/workshop/LICENSE).
