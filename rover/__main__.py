"""Train paired command-only and terrain models, then score held-out recordings."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import torch

from . import data
from .model import RoverWorldModel


SEEDS = (0, 1, 2)
EPOCHS = 12


def fit(train, validation, use_terrain, seed, epochs):
    commands, heights, target = train
    torch.manual_seed(seed)
    model = RoverWorldModel(use_terrain).to(target.device)
    model.scale.copy_(target.std(dim=0, unbiased=False).clamp_min(1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for rows in torch.randperm(len(target), device=target.device).split(256):
            error = model(commands[rows], heights[rows]) - target[rows]
            loss = (error / model.scale).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            error = model(*validation[:2]) - validation[2]
            score = (error / model.scale).square().mean().item()
        if not math.isfinite(score):
            raise RuntimeError("Non-finite validation loss")
        if score < best:
            best, selected, weights = score, epoch, deepcopy(model.state_dict())
    model.load_state_dict(weights)
    return model, selected, best


def errors(prediction, target):
    delta = prediction - target
    angle = delta[:, 2]
    return {
        "position_cm": 100 * delta[:, :2].norm(dim=1).mean().item(),
        "yaw_deg": torch.atan2(angle.sin(), angle.cos()).abs().rad2deg().mean().item(),
    }


@torch.inference_mode()
def evaluate(model, sample):
    commands, heights, target = sample
    shuffled = commands.clone()
    order = torch.randperm(len(commands), generator=torch.Generator().manual_seed(42))
    shuffled[:, 1:] = commands[order, 1:]
    return {
        "model": errors(model(commands, heights), target),
        "shuffled": errors(model(shuffled, heights), target),
        "stationary": errors(torch.zeros_like(target), target),
    }


def summarize(trials):
    summary = {}
    for split in ("mars", "debug"):
        rows = [trial[split] for trial in trials]
        scores = {key: {unit: mean(row[key][unit] for row in rows)
                        for unit in ("position_cm", "yaw_deg")} for key in rows[0]}
        scores["beats_controls"] = all(
            row["model"][unit] < min(row["stationary"][unit], row["shuffled"][unit])
            for row in rows for unit in ("position_cm", "yaw_deg")
        )
        summary[split] = scores
    return summary


def run(root, device):
    print(f"Training on {torch.cuda.get_device_name() if device == 'cuda' else 'CPU'}")
    samples = data.load_data(device)
    output = root / "runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output.mkdir(parents=True)
    source = hashlib.sha256()
    for path in sorted(Path(__file__).parent.rglob("*.py")):
        source.update(path.read_bytes())
    report = {
        "dataset_sha256": data.SHA256, "source_sha256": source.hexdigest(), "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "samples": {name: len(values[0]) for name, values in samples.items()},
        "trials": {}, "summary": {}, "terrain_wins": {},
    }
    print(f"Writing to {output}. Samples {report['samples']}")
    for name in ("commands", "terrain"):
        trials = []
        for seed in SEEDS:
            model, epoch, score = fit(samples["train"], samples["validation"], name == "terrain", seed, EPOCHS)
            checkpoint = f"{name}-{seed}.pt"
            torch.save({"use_terrain": model.use_terrain, "weights": model.state_dict()}, output / checkpoint)
            trial = {"seed": seed, "epoch": epoch, "validation_loss": score, "checkpoint": checkpoint}
            for split in ("mars", "debug"):
                trial[split] = evaluate(model, samples[split])
            trials.append(trial)
            print(f"{name} seed {seed} selected epoch {epoch}, validation loss {score:.5f}")
        report["trials"][name] = trials
        report["summary"][name] = summarize(trials)
    for split in ("mars", "debug"):
        for name, summary in report["summary"].items():
            row = summary[split]
            print(f"{split} {name} | " + " | ".join(
                f"{key} {row[key]['position_cm']:.2f} cm, {row[key]['yaw_deg']:.2f} deg"
                for key in ("model", "stationary", "shuffled")
            ) + f" | beats controls on all seeds: {row['beats_controls']}")
        trials = report["trials"]
        wins = {unit: sum(scan[split]["model"][unit] < base[split]["model"][unit]
                          for scan, base in zip(trials["terrain"], trials["commands"], strict=True))
                for unit in ("position_cm", "yaw_deg")}
        report["terrain_wins"][split] = wins
        print(f"{split} terrain improved position in {wins['position_cm']}/{len(SEEDS)} pairs, "
              f"heading in {wins['yaw_deg']}/{len(SEEDS)} pairs")
    result = output / "metrics.json"
    result.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Finished. Lower errors are better. Full results in {result}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is required for this job. Check the NVIDIA driver and container GPU access.")
    torch.set_num_threads(2)
    run(args.output, args.device)
