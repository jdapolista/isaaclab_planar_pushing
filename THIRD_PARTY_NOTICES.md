# Third-party notices

## IsaacLabTutorial temporary vial baseline

The temporary vial baseline derives from [IsaacLabTutorial](https://github.com/isaac-sim/IsaacLabTutorial) commit [`917689a8876cfc154ab0216d5f378622ab9d1322`](https://github.com/isaac-sim/IsaacLabTutorial/commit/917689a8876cfc154ab0216d5f378622ab9d1322), licensed under Apache-2.0. A copy of the upstream license is included at [`THIRD_PARTY_LICENSES/IsaacLabTutorial-Apache-2.0.txt`](THIRD_PARTY_LICENSES/IsaacLabTutorial-Apache-2.0.txt).

Derived code is under:

- `src/isaaclab_planar_pushing/tasks/planar_pushing/`
- `src/isaaclab_planar_pushing/utils/`

The copied baseline tests under `tests/` are also upstream-derived, except for the generated/new `tests/test_registration.py`.

Changes from upstream include the planar-pushing package, Gym ID, and public configuration identities while retaining the temporary vial baseline behavior, plus state-only registration and PPO configuration with camera and distillation variants removed and integration into this generated project.

`src/isaaclab_planar_pushing/assets/data/reset_poses.pt` is an unmodified runtime artifact from that commit.

## Workshop assets

The workshop assets retain their separate license at [`src/isaaclab_planar_pushing/assets/data/workshop/LICENSE`](src/isaaclab_planar_pushing/assets/data/workshop/LICENSE).
