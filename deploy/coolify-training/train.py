"""Run one resumable offline JEPA training session on a Coolify GPU."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen

import torch

from scripts.rover_training_bundle import digest, read_split, unpack


def prepare_data(root, checksum, url):
    if not re.fullmatch(r"[a-f0-9]{64}", checksum):
        raise ValueError("Set DATASET_SHA256 to the exported archive checksum")
    destination = root / "datasets" / checksum
    if not destination.exists():
        archive = root / "rover-training.tar.gz"
        if archive.exists():
            unpack(archive, destination, checksum)
        else:
            if not url.startswith("https://"):
                raise ValueError("Set DATASET_URL to a private HTTPS download link, or copy /data/rover-training.tar.gz")
            print("Downloading the dataset to persistent storage", flush=True)
            with tempfile.NamedTemporaryFile(dir=root) as temporary:
                with urlopen(url) as response:
                    if not response.url.startswith("https://"):
                        raise ValueError("Dataset download redirected away from HTTPS")
                    shutil.copyfileobj(response, temporary)
                temporary.flush()
                unpack(temporary.name, destination, checksum)
    return read_split(destination)


def run_training(split, run_dir, identity, batch_size):
    run_dir.mkdir(parents=True, exist_ok=True)
    config = run_dir / "run.json"
    if config.exists():
        if json.loads(config.read_text()) != identity:
            raise ValueError("This run ID has different data, code, packages, hardware, or settings; use a new run ID")
    else:
        config.write_text(json.dumps(identity, indent=2) + "\n")
    output = run_dir / "training"
    if not (output / "FINISHED").exists():
        baselines = list((run_dir / "baseline").glob("*/model.pt"))
        common = ["--data", *split["train"], "--validation-data", *split["validation"]]
        if not baselines:
            subprocess.run([sys.executable, "-m", "scripts.train_rover_baseline", *common,
                            "--output", str(run_dir / "baseline")], check=True)
            baselines = list((run_dir / "baseline").glob("*/model.pt"))
        if len(baselines) != 1:
            raise ValueError("Expected exactly one motion baseline")
        command = [sys.executable, "-m", "scripts.train_rover_jepa_scaled", *common,
                   "--test-data", *split["test"], "--motion-baseline", str(baselines[0]),
                   "--encoder-source", "/opt/dinov2",
                   "--predictor-source", "/opt/jepa-wms/app/plan_common/models/vit.py",
                   "--cache-dir", "/data/cache/features", "--output", str(output),
                   "--device", "cuda", "--mixed-precision", "--batch-size", str(batch_size),
                   "--epochs", "60", "--patience", "8", "--learning-rate", "0.00003", "--rollout-steps", "5"]
        if output.exists():
            command.append("--resume")
        subprocess.run(command, check=True)
    report = json.loads((output / "metrics.json").read_text())
    print(json.dumps(report, indent=2), flush=True)
    if not report["quality_passed"]:
        raise SystemExit("Training finished, but validation/test quality gates failed. Check metrics.json; do not promote this model.")
    print(f"QUALITY_PASSED: {output / 'best.pt'}", flush=True)


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with bfloat16 is required. Ask the server admin to check GPU access for this container.")
    probe = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    (probe @ probe.T).float().square().mean().backward()
    torch.cuda.synchronize()
    if not torch.isfinite(probe.grad).all():
        raise RuntimeError("GPU computation check failed")
    print(f"GPU: {torch.cuda.get_device_name()}; torch: {torch.__version__}; CUDA: {torch.version.cuda}", flush=True)
    root = Path("/data")
    checksum = os.environ.get("DATASET_SHA256", "")
    batch_size = int(os.environ.get("BATCH_SIZE", "32"))
    if batch_size < 1:
        raise ValueError("BATCH_SIZE must be positive")
    split = prepare_data(root, checksum, os.environ.get("DATASET_URL", ""))
    run_dir = root / "runs" / os.environ["TRAINING_RUN_ID"]
    identity = {"dataset": checksum, "split": split, "source": digest("/opt/source.sha256"), "batch_size": batch_size,
                "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                "packages": Path("/opt/packages.txt").read_text()}
    run_training(split, run_dir, identity, batch_size)


if __name__ == "__main__":
    main()
