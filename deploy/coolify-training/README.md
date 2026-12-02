# Coolify training on one RTX 5080

Deploy the repository with `compose.training.yaml`. It trains the existing rover
JEPA predictor from recorded HDF5 data. The GPU runs offline training. Isaac Sim
does not run inside this container.

```text
Nautilus recordings → verified dataset copy on /data
                             ↓
                  Fit goal-motion baseline
                             ↓
            Frozen DINOv2 → cached terrain features
                             ↓
           Train action-conditioned JEPA predictor
                             ↓
              Select checkpoint with validation
                             ↓
             Score separate development test set
                             ↓
       best.pt + metrics.json + QUALITY_PASSED (if passed)
```

## 1. Copy the existing Nautilus data

Run these commands from the repository on a computer with Nautilus access. The
export pod mounts `mars-world-data` read-only. It needs no GPU. Its idle process
keeps the archive available until the copy finishes.

```bash
rtk proxy mkdir -p artifacts/coolify
rtk proxy kubectl --context nautilus -n razvanlab create -f deploy/coolify-training/export-pod.yaml
rtk proxy kubectl --context nautilus -n razvanlab get pod mars-rover-coolify-export
```

Once the pod is `Running` and ready:

```bash
rtk proxy kubectl --context nautilus -n razvanlab cp deploy/nautilus-jepa-rover/prepare_split.py mars-rover-coolify-export:/tmp/prepare_split.py
rtk proxy kubectl --context nautilus -n razvanlab cp scripts/rover_training_bundle.py mars-rover-coolify-export:/tmp/rover_training_bundle.py
rtk proxy kubectl --context nautilus -n razvanlab exec mars-rover-coolify-export -- python /tmp/prepare_split.py /tmp
rtk proxy kubectl --context nautilus -n razvanlab exec mars-rover-coolify-export -- python /tmp/rover_training_bundle.py --split /tmp/split.json --output /tmp/rover-training.tar.gz
rtk proxy kubectl --context nautilus -n razvanlab cp --retries=3 mars-rover-coolify-export:/tmp/rover-training.tar.gz artifacts/coolify/rover-training.tar.gz
rtk proxy shasum -a 256 artifacts/coolify/rover-training.tar.gz
```

Check that the local checksum equals the export command's checksum. After the
copy is verified, remove only this idle export helper:

```bash
rtk proxy kubectl --context nautilus -n razvanlab delete pod mars-rover-coolify-export
```

The existing split selects nine training recordings, one validation recording,
and one development test recording when all collections are present. It leaves
reserved seeds 20 and 21 out of the archive. Check these counts in the split
output. Do not move recordings between splits to improve reported scores.

Upload the archive to private object storage and make an HTTPS download link.
Use that link as `DATASET_URL`. A signed link is sufficient; it only needs to
remain valid until the first download completes. Do not commit the archive,
URL, checkpoints, logs, or per-run reports.

If the lab admin has already copied the archive into the application's volume
at `/data/rover-training.tar.gz`, leave `DATASET_URL` empty. The checksum is still
required. Neither method needs cluster credentials inside the training image.

## 2. Set up the Coolify application

1. Open your lab Coolify dashboard. Create a unique project, such as
   `mars-world-rover-<your-name>`.
2. Select **+ New > Public Repository** and enter
   `https://github.com/sameeerkashyap/mars-world-rover`. Select branch
   `feat/coolify-gpu-training` until this change is merged into `main`.
   Select **Docker Compose** as the build pack (called **Compose** under
   **General > Build pipeline > Build strategy** in newer versions).
3. Set **Base Directory** to `/` and **Docker Compose Location** to
   `/compose.training.yaml`. Keep the build context at the repository root.
4. Set the environment values below. Store the private URL in Coolify, outside
   the repository. Set its **Build time** scope to **Not available during build**
   and its **Runtime** scope to **Available in the container**. Use the GPU device
   ID assigned by the lab admin.
5. Disable automatic deployments and preview deployments for this application.
   Leave domains and port mappings empty. This is a batch workload.
6. Confirm that Persistent Storage lists `training-data` mounted at `/data`.
   Keep the same application and volume for later runs. Select **Deploy**.

Coolify hides **Advanced > GPU** for Docker Compose applications. GPU access is
already defined in this repository's Compose file. Leave custom build and start
commands empty. Use the normal Docker build cache.

| Variable | Value |
| --- | --- |
| `TRAINING_RUN_ID` | `rover-5080-001` |
| `DATASET_URL` | Private HTTPS link to the exported archive, unless preloaded |
| `DATASET_SHA256` | Full 64-character checksum from the export |
| `GPU_DEVICE_ID` | `0`, or the device ID assigned to this workload |
| `BATCH_SIZE` | `32`; use `16` with a new run ID if GPU memory is insufficient |

The image uses Python 3.12, PyTorch 2.10.0 with CUDA 12.8, and torchvision 0.25.0.
It pins the DINOv2 and JEPA-WMs source revisions and verifies the pretrained
encoder weights. Model weights and packages are installed during the build.
The build does not need a GPU.

The container requests one NVIDIA device, four CPU cores, and up to 16 GiB RAM.
Allow disk space for the image, recordings, feature cache, and run checkpoints;
start with at least 30 GiB free. The container uses the host's NVIDIA driver.
If GPU access fails, ask the lab admin to check its driver and NVIDIA Container
Toolkit. Do not change the shared host configuration from this application.

## 3. Check training and the result

Open **Runtime Logs**. Startup runs a bfloat16 GPU calculation, checks the archive
and recording checksums, and rejects duplicate recordings across the split.
It then trains the motion model and caches the frozen DINOv2 features.

The predictor uses batch size 32, bfloat16 training, a learning rate of `0.00003`,
and five-step forecasts. Validation runs in float32. Training stops at 60 epochs,
after eight validation checks without useful improvement, or when validation
passes the existing target after at least five epochs. These are starting
settings for this model; they do not guarantee a quality pass on new hardware.

The test split is scored after checkpoint selection. The run passes only when
both validation and test satisfy the repository's existing checks at one and
five seconds: feature error below copying by more than 10%, below motion-based
transport by more than 2%, and worse predictions when actions are shuffled.
The goal-state checks must also pass. Offline prediction quality does not prove
better navigation. Use separate closed-loop simulation before deploying a model
to the planner.

Outputs remain on the persistent volume:

```text
/data/
  datasets/<archive-sha256>/       verified recordings and split.json
  cache/features/                 reusable frozen encoder features
  runs/<TRAINING_RUN_ID>/
    run.json                     data, source, packages, GPU, batch identity
    packages.txt                 installed package versions
    console.log                  persistent process output
    baseline/<timestamp>/        fitted goal-motion model
    training/
      last.pt                    model, optimizer, random state, last full epoch
      best.pt                    checkpoint selected with validation
      manifest.json              data/source hashes and full training settings
      history.jsonl              epoch measurements
      metrics.json               validation and test scores
      FINISHED                   evaluation completed
      QUALITY_PASSED             present only when both splits pass
```

The container exits after evaluation. An exited container is expected. Exit code
zero and `QUALITY_PASSED` mean the offline quality checks passed. A failed quality
gate exits nonzero and preserves the model and metrics for inspection. It never
silently replaces the result with an older checkpoint.

Redeploy the same commit, settings, run ID, and volume to resume after an
interruption. Resume restores the last complete epoch; work within the interrupted
epoch is repeated. An interruption before the first checkpoint restarts training.
A completed run prints its result and exits without training again. Change the
run ID when changing code, packages, data, GPU model, or batch size. Do not remove
the volume to start a new run. Back it up before removing a Coolify application.

Promote only a reviewed checkpoint and consolidated final report. Keep all other
run artifacts in this volume or private artifact storage, outside Git.

## Verification commands

Use a Python 3.12 environment with the image's package versions and the pinned
JEPA-WMs source at `external/jepa-wms`:

```bash
rtk proxy python -m unittest tests.test_coolify_training tests.test_scaled_training tests.test_rover_training tests.test_rover_jepa tests.test_rover_baseline
rtk docker compose -f compose.training.yaml config --quiet
rtk docker build --platform linux/amd64 -f deploy/coolify-training/Dockerfile -t mars-rover-training .
```

Compose validation requires `DATASET_SHA256` in the environment. The small
training test substitutes a deterministic encoder and runs the real predictor,
optimizer, checkpoint, evaluation, and resume path on CPU. GPU startup and actual
quality still need validation on the target server.

References: [Coolify Compose applications](https://coolify.io/docs/applications/builds/docker-compose),
[Docker GPU reservations](https://docs.docker.com/compose/how-tos/gpu-support/),
[PyTorch version installation commands](https://pytorch.org/get-started/previous-versions/).
