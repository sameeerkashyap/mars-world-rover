from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from scripts import train_rover_jepa_scaled as training
from scripts.train_rover_baseline import model_for


class SmallEncoder(torch.nn.Module):
    def forward_features(self, images):
        patches = torch.nn.functional.adaptive_avg_pool2d(images[:, :1], (8, 8)).flatten(2).transpose(1, 2)
        return {"x_norm_patchtokens": patches * torch.linspace(0.5, 2, 384)[None, None]}


class ScaledTrainingTests(unittest.TestCase):
    def test_real_optimizer_checkpoint_and_resume_match_uninterrupted_training(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            recordings = []
            for index in range(3):
                path = root / f"{index}.hdf5"
                rng = np.random.default_rng(index)
                obs = rng.normal(0, 0.2, (42, 10206)).astype(np.float32)
                actions = rng.normal(0, 0.1, (42, 2)).astype(np.float32)
                obs[1:, :2] = actions[:-1]
                obs[:, 2] = np.linspace(0.5, 0.1, 42)
                with h5py.File(path, "w") as handle:
                    group = handle.create_group("data/demo_0")
                    group["obs"] = obs
                    group["actions"] = actions
                    group["dones"] = np.zeros(42)
                recordings.append(str(path))
            baseline = root / "motion.pt"
            torch.save({"model": model_for(5, 2).state_dict()}, baseline)
            (root / "hubconf.py").write_text("test encoder")
            predictor = Path(__file__).resolve().parents[1] / "external/jepa-wms/app/plan_common/models/vit.py"
            common = ["train", "--data", recordings[0], "--validation-data", recordings[1],
                      "--test-data", recordings[2], "--motion-baseline", str(baseline),
                      "--encoder-source", str(root), "--predictor-source", str(predictor),
                      "--cache-dir", str(root / "cache"), "--device", "cpu", "--epochs", "2", "--batch-size", "2"]
            real_hash = training.file_hash

            def file_hash(path):
                if Path(path).name == "dinov2_vits14_pretrain.pth":
                    return "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
                return real_hash(path)

            real_save = training.save_progress

            def interrupt(*args):
                real_save(*args)
                raise RuntimeError("interrupted after checkpoint")

            with patch.object(training.torch.hub, "load", return_value=SmallEncoder()), \
                    patch.object(training, "file_hash", side_effect=file_hash):
                with patch("sys.argv", common + ["--output", str(root / "resumed")]), \
                        patch.object(training, "save_progress", side_effect=interrupt):
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        training.main()
                with patch("sys.argv", common + ["--output", str(root / "resumed"), "--resume"]):
                    training.main()
                with patch("sys.argv", common + ["--output", str(root / "full")]):
                    training.main()
            resumed = torch.load(root / "resumed/last.pt", weights_only=True)
            full = torch.load(root / "full/last.pt", weights_only=True)
            self.assertEqual(resumed["epoch"], 2)
            for key, value in full["model"].items():
                torch.testing.assert_close(value, resumed["model"][key], atol=0, rtol=0)
            for name in ("resumed", "full"):
                self.assertTrue((root / name / "FINISHED").exists())
                report = json.loads((root / name / "metrics.json").read_text())
                self.assertIn("test", report)
                self.assertEqual((root / name / "QUALITY_PASSED").exists(), report["quality_passed"])


if __name__ == "__main__":
    unittest.main()
