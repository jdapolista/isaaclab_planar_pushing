# Planar-pushing reward decisions

This is an append-only engineering log. Change one reward or reset variable at a time where practical, and record the
observed behavior before accepting or rejecting the change.

## Experiment index

| ID | Parent | Single intended change | Reset distribution | Status | Decision |
|---|---|---|---|---|---|
| EXP-001 | `2e29c87` | First minimal-hybrid reward | Canonical start only | Implemented, untrained | Pending |

## EXP-001 — minimal hybrid

- Parent commit: `2e29c87`
- Training budget and seeds: not assigned
- Reset distribution: canonical robot and puck start only; six-phase reset distribution is not implemented
- Control interval: `dt = 4 × 1/120 = 1/30 s`
- Hypothesis: behind-puck progress supplies approach credit, positive goal proximity supplies push credit without
  rewarding early failure, and a stable terminal success bonus is sufficient without contact or milestone rewards.

### Success and failure contract

- Success: planar puck-center distance to goal ≤ `0.015 m` and puck linear speed < `0.05 m/s` for 10 consecutive
  control steps.
- Failure: puck center leaves the desk footprint inset by the puck radius, falls below `z = 0.025 m`, rises above
  `z = 0.20 m`, or becomes non-finite.
- Other terminations: unstable robot and 20-second timeout.

### Reward terms

| Term | Exact raw formula | Weight | Effective coefficient (`weight × dt`) | Gate/state |
|---|---|---:|---:|---|
| Behind-puck progress | `(d_previous - d_current) / 0.01` where the target is `0.05 m` behind the puck | 1.0 | 0.033333 | Exact potential difference; zero on first step; no clipping or stage gate |
| Goal proximity | `exp(-d_goal_xy / 0.10)` | 0.1 | 0.003333 | Always active |
| Success | Selected `success` termination flag | 200.0 | 6.666667 | Terminal step, including simultaneous timeout |
| Puck lost | Selected `puck_out_of_bounds` termination flag | -50.0 | -1.666667 | Terminal step, including simultaneous timeout |
| Action rate | `sum((action_t - action_previous)^2)` | -0.002 | -0.0000667 | Always active |
| Joint limits | Soft joint-limit violation | -1.0 | -0.033333 | Always active |

No sustained contact reward, contact milestone, puck-speed penalty, or joint-velocity cost is active.

### Expected behavior

1. Move the closed gripper toward the point behind the puck relative to the goal.
2. Acquire contact without farming contact reward.
3. Push the puck inward, increasing goal-proximity reward.
4. Leave the puck fully inside the visible target and nearly still long enough to terminate successfully.

### Metrics to record

| Metric | Result |
|---|---|
| Canonical-start success over 100 episodes | Pending |
| Goal-entry rate | Pending |
| Median final puck-goal distance | Pending |
| Contact acquisition rate/time | Pending |
| Puck out-of-bounds rate | Pending |
| Peak jaw-on-puck force | Pending |
| Mean action rate | Pending |

### Observed behavior and reward hacking

Pending first training run. An implementation review rejected transition clipping and contact/goal gating because
they made closed approach cycles reward-positive; EXP-001 uses an ungated exact potential difference instead. Watch for
orbiting behind the puck, stationary reward collection, throwing the puck off the desk, excessive force, and success
fly-throughs. Episode success accounting uses Isaac Lab's reset-time `Episode_Termination/success` metric.

### Planned single-variable ablations

1. Remove behind-puck progress.
2. Replace exponential goal proximity with negative planar Euclidean distance.
3. Remove the terminal success bonus while retaining the success metric.
4. Remove regularizers.
5. Add a one-shot validated-contact milestone only if contact acquisition is the measured bottleneck.

### Decision

Pending training evidence.
