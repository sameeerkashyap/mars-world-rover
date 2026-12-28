"""Train the rover JEPA predictor with disk caches, lazy windows, and epoch resume."""

import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from scripts.train_rover_baseline import model_for
from scripts.train_rover_jepa import (
    RoverJEPA, encode_episodes, evaluate, file_hash, forecast_loss, quality_passed, rollout, update_plateau,
)
from src.rover_training import (
    WindowDataset, atomic_save, cached_episodes, feature_statistics, restore_progress, save_progress,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--validation-data", type=Path, nargs="+", required=True)
    parser.add_argument("--test-data", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictor-source", type=Path, required=True)
    parser.add_argument("--encoder-source", type=Path, required=True)
    parser.add_argument("--motion-baseline", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--rollout-steps", type=int, default=1, choices=(1, 2, 5))
    args = parser.parse_args()
    paths = args.data + args.validation_data + args.test_data
    if (len({path.resolve() for path in paths}) != len(paths) or args.epochs < 1 or args.patience < 1
            or args.batch_size < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("Use distinct recording files and positive epoch/patience counts")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The training job requires CUDA")
    if args.mixed_precision and (args.device != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("Mixed precision requires CUDA with bfloat16 support")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    encoder = torch.hub.load(str(args.encoder_source), "dinov2_vits14", source="local", pretrained=True)
    encoder = encoder.to(device).eval().requires_grad_(False)
    weights = Path(torch.hub.get_dir()) / "checkpoints/dinov2_vits14_pretrain.pth"
    encoder_hash = file_hash(weights)
    if encoder_hash != "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9":
        raise ValueError("The pretrained encoder weights changed")
    signature = {"weights": encoder_hash, "preprocessing": file_hash(Path(encode_episodes.__code__.co_filename)),
                 "loader": file_hash(Path(model_for.__code__.co_filename)),
                 "encoder_source": file_hash(args.encoder_source / "hubconf.py")}
    def encoded(recordings):
        return cached_episodes(recordings, encoder, device, args.cache_dir, signature, encode_episodes, file_hash)
    train_episodes = encoded(args.data)
    val_episodes = encoded(args.validation_data)
    mean, scale, projection, latent_scale, feature_std, retained_variance = feature_statistics(train_episodes)
    train_data, val_data = [WindowDataset(episodes, mean, scale, projection, latent_scale)
                           for episodes in (train_episodes, val_episodes)]
    copy_reference = torch.zeros(5)
    for indices in torch.arange(len(train_data)).split(32):
        obs = train_data.batch(indices)[0]
        copy_reference += ((obs[:, 2:] - obs[:, 1:2]) * latent_scale).square().sum(dim=(0, 2, 3))
    copy_reference = (copy_reference / (len(train_data) * 64 * 64)).clamp_min(1e-6).to(device)
    baseline = model_for(5, 2).to(device).eval().requires_grad_(False)
    baseline.load_state_dict(torch.load(args.motion_baseline, map_location=device, weights_only=True)["model"])
    model = RoverJEPA(args.predictor_source, motion_prior=baseline).to(device)
    state_scale = torch.cat([ep[2][1:, 2:] - ep[2][:-1, 2:] for ep in train_episodes]).std(
        dim=0, unbiased=False).clamp_min(0.001).to(device)
    manifest = {"model": "rover-dino-wm-v6", "encoder": "dinov2_vits14 pretrained, frozen; train-only PCA to 64 features",
                "predictor": "Meta JEPA-WMs ViTPredictor; depth 2, width 96, 4 heads, residual readout",
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "motion_prior": "Frozen GoalDynamics trained on this run split; learns forward, lateral, and yaw motion",
                "transport": "Frozen motion aligns both observations to the predicted next frame; JEPA learns feature corrections",
                "transport_raster_extent_m": 5.05,
                "training_objective": "Per-horizon feature error relative to training-copy error; motion prior frozen",
                "training_copy_error_by_horizon": copy_reference.cpu().tolist(),
                "input": "112x112 height grid; previous command; goal-relative pose; five applied commands",
                "motion_baseline_sha256": file_hash(args.motion_baseline),
                "state_targets": "goal vector x/y (distance scaled 0.11); heading-error cosine/sine",
                "context_frames": 2, "frame_stride": 5, "seconds_per_frame": 1.,
                "train_windows": len(train_data), "validation_windows": len(val_data),
                "feature_std": feature_std, "seed": 0, "learning_rate": args.learning_rate,
                "retained_training_feature_variance": retained_variance,
                "evaluation": "All 384 original features; persist components outside the training PCA subspace",
                "training_rollout_steps": args.rollout_steps, "max_epochs": args.epochs, "patience": args.patience,
                "files": {str(path): file_hash(path) for path in paths},
                "source_hashes": {str(path): file_hash(path) for path in (
                    Path(__file__), Path(encode_episodes.__code__.co_filename),
                    Path(model_for.__code__.co_filename), Path(feature_statistics.__code__.co_filename), args.predictor_source)},
                "encoder_weights_sha256": encoder_hash, "batch_size": args.batch_size,
                "mixed_precision": args.mixed_precision, "device": args.device,
                "hardware": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
                "projection_method": "Streaming float64 covariance eigendecomposition, training data only",
                "torch": str(torch.__version__), "numpy": np.__version__}
    if len(set(manifest["files"].values())) != len(paths):
        raise ValueError("Recording contents overlap between input files")
    manifest_path = args.output / "manifest.json"
    if args.resume and manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Resume requires the same data, source, hardware, and training configuration")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    best, plateau_reference, stale, stopped = math.inf, math.inf, 0, "epoch_limit"
    history = []
    first_epoch = 0
    if args.resume and (args.output / "last.pt").exists():
        saved = restore_progress(args.output / "last.pt", model, optimizer, manifest)
        first_epoch, history, best = saved["epoch"], saved["history"], saved["best"]
        plateau_reference, stale, stopped = saved["plateau"], saved["stale"], saved["stopped"]
        print(f"Resumed after epoch {first_epoch}", flush=True)
    for epoch in range(first_epoch, args.epochs):
        if stopped != "epoch_limit":
            break
        start_time = time.monotonic()
        model.train()
        total = count = scan_total = pose_total = 0
        for batch in torch.randperm(len(train_data)).split(args.batch_size):
            obs, states, actions = [value.to(device) for value in train_data.batch(batch)[:3]]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.mixed_precision):
                prediction, pose = rollout(model, obs, states, actions, args.rollout_steps)
                scan_loss = forecast_loss(prediction, obs[:, 2:2 + args.rollout_steps], latent_scale.to(device),
                                          copy_reference[:args.rollout_steps])
                pose_loss = ((pose[..., 2:] - states[:, 2:2 + args.rollout_steps, 2:]) / state_scale).square().mean()
                loss = scan_loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(batch)
            scan_total += scan_loss.item() * len(batch)
            pose_total += pose_loss.item() * len(batch)
            count += len(batch)
        scores = evaluate(model, val_data.columns(), device, projection, latent_scale, baseline)
        row = {"epoch": epoch + 1, "train_loss": total / count,
               "train_scan_loss": scan_total / count, "frozen_motion_loss": pose_total / count,
               "seconds": time.monotonic() - start_time, "validation": scores}
        history.append(row)
        print(json.dumps(row), flush=True)
        with (args.output / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        if scores["selection_score"] < best or quality_passed(scores):
            best = scores["selection_score"]
            atomic_save({"model": model.state_dict(), "mean": mean, "scale": scale,
                        "projection": projection, "latent_scale": latent_scale, "state_scale": state_scale.cpu(),
                        "epoch": epoch + 1, "validation": scores, "manifest": manifest}, args.output / "best.pt")
        plateau_reference, stale = update_plateau(scores["selection_score"], plateau_reference, stale)
        if epoch >= 4 and quality_passed(scores):
            stopped = "validation_target_met"
        elif stale >= args.patience:
            stopped = "validation_plateau"
        save_progress(args.output / "last.pt", model, optimizer, manifest, epoch + 1,
                      history, best, plateau_reference, stale, stopped)
        if stopped != "epoch_limit":
            break
    checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    validation = evaluate(model, val_data.columns(), device, projection, latent_scale, baseline)
    if abs(validation["selection_score"] - checkpoint["validation"]["selection_score"]) > 1e-5:
        raise RuntimeError("Checkpoint reload changed validation results")
    test_episodes = encoded(args.test_data)
    test = evaluate(model, WindowDataset(test_episodes, mean, scale, projection, latent_scale).columns(), device,
                    projection, latent_scale, baseline)
    report = {"stop_reason": stopped, "epochs": len(history), "best_epoch": checkpoint["epoch"],
              "validation": validation, "test": test,
              "quality_passed": quality_passed(validation) and quality_passed(test),
              "scope": "Offline future-feature prediction; not closed-loop navigation or safety evidence"}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "FINISHED").touch()
    if report["quality_passed"]:
        (args.output / "QUALITY_PASSED").touch()
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
