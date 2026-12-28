# Rover world-model validation plan

## Goal and evidence

Select a model and planner that reach native RLRoverLab goals in Isaac Sim.
Success requires distance below 0.18 m, heading error below 0.1 rad, and no
collision. Several command sequences can succeed. Exact action matching is
therefore not the target.

The [Wayfinder map](https://github.com/sameeerkashyap/mars-world-rover/issues/4)
tracks decisions and their evidence. The completed small Nautilus experiment
contains 12 paired cases, with three controllers per case. The
[verified report](rover-navigation-v2-verification.json) records 36 trials.
Development goal counts were scan-aware 4/6, transport 3/6, and JEPA 4/6.
Fresh-layout counts were 5/6, 6/6, and 6/6. All trials had zero collisions.
The fresh baseline miss ended at 0.180314 m, near the success threshold.
JEPA added latency and did not beat transport on fresh goal count.

These results justify a diagnostic experiment. They do not select an ideal
architecture or establish improved learned navigation. The inspected test
layouts must now be treated as development layouts.

## Model implementation to compare

The existing rover model uses the upstream DINO-WM predictor. It has a frozen
DINOv2 encoder, a train-only feature projection, a frozen command-to-motion
model, a trainable feature correction, and a geometric terrain-cost readout.
The motion model supplies every pose forecast. Training the feature correction
cannot change those pose forecasts. See [RoverJEPA](../scripts/train_rover_jepa.py)
and the [live forecast adapter](../src/rover_forecast.py).

Compare the upstream main AdaLN predictor against upstream DINO-WM on the same
rover features. AdaLN uses actions to change transformer layer normalization.
DINO-WM attaches action information to its input tokens. Both implementations
exist in the pinned [upstream factory](https://github.com/facebookresearch/jepa-wms/blob/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0/app/vjepa_wm/utils.py#L709).
Use the upstream [loss and rollout implementation](https://github.com/facebookresearch/jepa-wms/blob/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0/app/vjepa_wm/video_wm.py#L372)
as the reference for the adapter contract. Keep the existing transported
feature residual as a separate control. The new learned arms must predict
future features without receiving motion-transported input features. Otherwise
the comparison cannot separate learned dynamics from the frozen motion prior.

This comparison follows the completed
[architecture decision](https://github.com/sameeerkashyap/mars-world-rover/issues/6#issuecomment-7069683135)
and its [pinned source review](https://github.com/sameeerkashyap/mars-world-rover/blob/40c3d37/notes/world-model-source-research.md).
The adapter must verify tensor shapes, causal masks, action timing, loss, and
parameter counts before a new training launch. A robot-manipulation checkpoint is not
validated rover dynamics merely because its architecture supports actions.

The implementation needs one model adapter in `src/`, backed by the pinned
upstream predictor classes. Its input is observed feature history, previous
commands, and proposed future command blocks. Its output is predicted future
features. Dataset loading and training stay in thin `scripts/` entry points.
Keep goal geometry in the shared planner; future goal fields must not leak
into model context. Reuse the existing forecast/readout interface for inference
and preserve checkpoint validation. The new predictor adapter is implemented in
[`src/rover_world_model.py`](../src/rover_world_model.py). The older transported
`RoverJEPA` control remains in its original training script.

## Small discriminating pilot

1. Freeze recording hashes and split by recording and terrain. Fit feature
   scaling and projection on training only. Keep the existing two 1-second
   context frames and five 0.2-second commands per prediction interval.
2. Fit 64 training windows first. Check that each predictor can reduce its
   training loss, reload its checkpoint, and run recursively without future
   observations. Check that changing a future action cannot change an earlier
   prediction. This checks the causal mask and command alignment.
3. Train one configuration per family on the same small training subset.
   Use three initialization seeds. Freeze encoder, training-only normalization,
   motion prior, and labels across comparisons. Use full 384-dimensional DINO
   features in both new arms to avoid confounding conditioning with the old
   64-dimensional projection. Use the motion prior only in the transport
   controls and shared planner pose model. Record trainable parameter counts;
   match model width/depth where possible and report any remaining mismatch.
4. Compare copy, transport, current residual, DINO-WM, and AdaLN on exactly the
   same held-out windows. Report 1-second and 5-second feature errors and
   terrain-cost errors separately by terrain. Shuffle actions as a diagnostic
   of action use. An error increase alone does not establish correct physics.
5. Check whether model forecasts change candidate rankings on recorded
   development states. Compare rankings with later measured costs for the
   command actually executed. Recordings contain no measured outcomes for
   unexecuted actions; use simulator branches to validate those alternatives.
6. Run simulator branches at matched saved starts with identical candidate
   commands. Measure future scans, goal progress, and collisions. This separates
   useful prediction from a convenient offline loss. Keep the measured-scan
   rejection rules fixed for all deployed controllers.

A feature predictor that fails to beat transport should not receive a large
training sweep. If all controllers fail at the same narrow goal or local-map
boundary, examine the planner before adding model capacity. Report low-speed
distance and heading failures separately from obstacle failures.

## Parameters to optimize, in order

The values below are proposed experiments, not measured optima. Change one
group at a time. Reuse cached frozen features and compare paired seeds.

| Group | Initial values to compare | Reason |
| --- | --- | --- |
| Action conditioning | DINO-WM versus AdaLN | Test the upstream design choice directly. |
| Training rollout | 1 versus 2 prediction intervals; 5 only if needed | Start with the upstream AdaLN two-step recipe; evaluate 1-second and 5-second drift. |
| Learning rate | Start at 0.0003; test 0.0001 or 0.0005 if needed | Anchor to the original rover rate and upstream 0.0005, then respond to measured stability or underfitting. |
| Capacity | Existing width/depth first; increase only after a fit failure | Avoid confusing more parameters with better conditioning. |
| Forecast cost weight | 0, 0.1, 0.25, 0.5 | Include the scan-only case and the deployed 0.25 setting. |
| Forecast horizon | 1, 3, 5 seconds | Balance useful lookahead against forecast drift. |
| Candidate search | Existing candidates first; one expanded set if needed | Determine whether good commands exist before changing the optimizer. |

Keep batch size and weight decay fixed in the first comparison. Use the
existing validation-based early stopping and save optimizer and RNG state.
Select the model family first, then training settings, then planner settings.
Do not run the full Cartesian product. More data should add new layouts and
varied commands, rather than many correlated windows from one trajectory.

The cheap pilot keeps the current 112-pixel scan image and two-frame context,
but uses the cached full 384-dimensional DINO features. The existing projected
model remains a control. Start both new arms with two layers and four heads;
record the conditioning channels and resulting parameter counts rather than
claiming exact parameter matching. The upstream simulator recipe instead uses
224-pixel images, six layers, and three context frames.
That higher-fidelity check is a separate experiment if the cheap pilot fails;
it must not change at the same time as conditioning. The new
[`train_world_model_pilot`](../scripts/train_world_model_pilot.py) entry point
implements two-step training with detached predicted inputs. The older scaled
trainer's previous 0.00003 learning rate is an observed run
setting, not a measured optimum.

## Nautilus execution and final evidence

Reuse the existing feature-cache trainer and immutable-source deployment
pattern. Name every experiment uniquely. Store input, source, encoder, and
checkpoint hashes with metrics under `/data/runs/`. Use atomic checkpoints
and resume state. Jobs have epoch limits and validation stopping, with no
elapsed-time deadlines or automatic timed deletion. Let launched jobs finish.

Freeze selection rules before opening a new final layout set. Compare the
scan-aware, transport, and selected learned planner from paired starts. Report
goal completion, collision count, stalls, path length on comparable successful
cases, and mean/p95 planning latency. Report variation across layouts and
training seeds. The final layout count and practical improvement threshold
remain decisions in the map; six trials on two layouts are insufficient to
claim a reliable navigation gain or physical safety.

## Current status

Setup and tracker configuration are applied. The completed small navigation
experiment is archived and its evidence decision is closed. Source-interface
research is published on an unmerged research branch, and the architecture
decision is closed. The AdaLN/DINO-WM pilot is implemented and launched as
`mars-rover-world-model-pilot-20261121-v1` on Nautilus. It samples 256 training
windows and 128 validation windows, with three seeds per architecture. The
job is queued for a GPU. The [deployment guide](../deploy/nautilus-world-model-pilot/README.md)
defines the frozen procedure and output paths. No optimum has been measured;
no navigation controller has been replaced.
