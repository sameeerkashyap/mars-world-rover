# Mars rover world model

**Step 1 — Predict one second of motion.** Given a rover's last command and five proposed commands, where will it end up? This job trains two small models from scratch on bundled Isaac Lab recordings. One also gets a local height scan. The comparison tells us whether the scan helps.

## Run once on Coolify

1. On the server with the RTX 5080, choose **+ New → Public Repository**. Paste this URL and select **Check repository**.

   ```text
   https://github.com/sameeerkashyap/mars-world-rover/tree/rover-restart
   ```

2. Confirm the branch is **rover-restart**. [Smart Scan](https://coolify.io/docs/applications/builds/smart-scan) should select **Docker Compose**. If needed, select **Scan repository**. The base directory is `/` and the file is `/compose.yaml`.
3. Select **Deploy**. Open **Runtime Logs** for `train`. The last lines show the two comparisons and the path to the report.

The host must already expose an NVIDIA GPU to Docker. The [Compose file](compose.yaml) requests one GPU, creates a persistent volume at `/data`, and sets `restart: "no"`. The image includes the training data and model code. Leave variables, domains, ports, and custom commands empty. No Isaac Lab install is needed for this step.

A stopped container is expected after the final **Finished** line. Exit code 0 means the experiment ran to completion. Each deployment creates a new `/data/runs/<UTC timestamp>/` with `metrics.json` and six model checkpoints. Keep the volume to keep the runs. Wait for the current job to finish before deploying again.

See Coolify's [public repository](https://coolify.io/docs/applications/sources/public-repositories) and [one-time Compose service](https://coolify.io/docs/applications/builds/docker-compose) guides.

## Read the result

| Log entry | Meaning |
| --- | --- |
| `mars` and `debug` | Two separate recordings held out from training and checkpoint selection |
| `commands` and `terrain` | The same architecture trained without and with the height scan |
| `model` | Mean position error in centimetres and mean heading error in degrees. Lower is better. |
| `stationary` | Error if the rover stays at its starting pose |
| `shuffled` | Error after swapping proposed command sequences among examples |
| `beats controls` | Both errors are lower than both controls for every training seed |
| `terrain improved` | Number of paired seeds where adding the scan lowered each error |

First check whether the commands model beats both controls. Then compare terrain against commands on the same seeds. If the scan gives mixed results, keep the commands model as the baseline. Three seeds measure sensitivity to training randomness. The overlapping samples in one recording are not independent trips.

**Next experiment.** Freeze the baseline. In Isaac Lab, try candidate commands, predict their effects, execute the first command, then observe again. Compare goal completion, collisions, and distance remaining against a scripted controller on the same fresh starts. Measure navigation there before claiming a benefit.

## What the job learns

```text
previous command + five proposed commands     optional 9 × 9 height grid
                      └────────────────┬────────────────┘
                                 RoverWorldModel
                                        ↓
                          forward, left, heading change
```

- [Data](rover/data.py) loads a checksummed 3.6 MB input set from [RLRoverLab](https://github.com/abmoRobotics/RLRoverLab/tree/578906ad5c3383087aeec038be82b87e05d4ee2c). The 11 simulator recordings come from the [earlier collection](https://github.com/sameeerkashyap/mars-world-rover/blob/a80efbc/deploy/nautilus-jepa-rover/README.md). The original archive SHA-256 is `3fefffb6ec1fb926f65f584b52861e5f409d942a328e48b9f28c7ff18c55c14a`.
- Each sample stays inside one episode. We skip the stale reset row, check the previous command against the action log, and average 5 × 5 cells in the centre 45 × 45 scan area. We infer displacement and rotation from the change in the fixed goal's relative position and heading over five 0.2 s steps.
- Eight recordings supply 13,014 training examples. Debug seed 1 supplies 882 validation examples. We set aside Mars seed 18 (`train/007.hdf5`, 2,964 examples) for this restart and keep debug seed 2 (888 examples) separate. These are development checks on known terrain layouts.
- [RoverWorldModel](rover/model.py) imports the unmodified [JEPA-WMs ViTPredictor](https://github.com/facebookresearch/jepa-wms/blob/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0/app/plan_common/models/vit.py) by Facebook, Inc. and its affiliates under [CC BY-NC 4.0](rover/jepa_wms/LICENSE). The rover model uses supervised motion targets. It needs no pretrained weights or external model checkout.
- [Training](rover/__main__.py) pairs seeds 0, 1, and 2. Each model trains for 12 epochs. Training data sets the scale for each motion component. The lowest validation loss selects the checkpoint for scoring.

The experiment draws on [TartanDrive](https://arxiv.org/abs/2205.01791) for off-road dynamics prediction and [DINO-WM](https://proceedings.mlr.press/v267/zhou25t.html) for learning from recorded actions before testing a planner.

## Run locally on CPU

With Python 3.12 and uv, run these commands from the repository root.

```bash
rtk proxy uv run --with-requirements requirements.txt python -m unittest discover -s tests
rtk proxy uv run --with-requirements requirements.txt python -m rover
```

Outputs go to `runs/` and stay out of Git.
