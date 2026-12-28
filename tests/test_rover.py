import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from rover import data
from rover.__main__ import errors, evaluate, run
from rover.model import RoverWorldModel


class RoverTests(unittest.TestCase):
    def test_frozen_recordings(self):
        sizes = {"train": 13014, "validation": 882, "mars": 2964, "debug": 888}
        samples = data.load_data("cpu")
        self.assertEqual(samples.keys(), sizes.keys())
        for key, (commands, heights, target) in samples.items():
            n = sizes[key]
            self.assertEqual(commands.shape, (n, 6, 2))
            self.assertEqual(heights.shape, (n, 81))
            self.assertEqual(target.shape, (n, 3))
            for values in (commands, heights, target):
                self.assertTrue(torch.isfinite(values).all())

    def test_position_and_wrapped_heading_units(self):
        prediction = torch.tensor([[0.03, 0.04, torch.pi - 0.01]])
        target = torch.tensor([[0., 0., -torch.pi + 0.01]])
        scores = errors(prediction, target)
        self.assertAlmostEqual(scores["position_cm"], 5., places=5)
        self.assertAlmostEqual(scores["yaw_deg"], 0.02 * 180 / torch.pi, places=4)

    def test_paired_training_and_replay(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch("rover.__main__.SEEDS", (0,)), patch("rover.__main__.EPOCHS", 2):
                run(root, "cpu")
            output, = (root / "runs").iterdir()
            report = json.loads((output / "metrics.json").read_text())
            mars = data.load_data("cpu")["mars"]
            for name in ("commands", "terrain"):
                trial = report["trials"][name][0]
                state = torch.load(output / trial["checkpoint"], weights_only=True)
                self.assertEqual(state["use_terrain"], name == "terrain")
                model = RoverWorldModel(state["use_terrain"]).eval()
                model.load_state_dict(state["weights"])
                self.assertEqual(evaluate(model, mars), trial["mars"])
                self.assertTrue(report["summary"][name]["mars"]["beats_controls"])
            base, scan = (report["trials"][name][0]["mars"]["model"] for name in ("commands", "terrain"))
            self.assertEqual(report["terrain_wins"]["mars"], {k: int(scan[k] < base[k]) for k in base})
