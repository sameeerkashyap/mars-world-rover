import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from scripts.rover_training_bundle import digest, pack, read_split, unpack


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("coolify_training", ROOT / "deploy/coolify-training/train.py")
TRAINING = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TRAINING)


class CoolifyTrainingTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("docker"), "Docker Compose CLI is not installed")
    def test_compose_build_does_not_require_runtime_dataset_settings(self):
        environment = os.environ.copy()
        environment.pop("DATASET_SHA256", None)
        environment.pop("DATASET_URL", None)
        result = subprocess.run(["docker", "compose", "-f", str(ROOT / "compose.training.yaml"),
                                 "config", "--format", "json"], env=environment, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        settings = json.loads(result.stdout)["services"]["trainer"]["environment"]
        self.assertEqual(settings["DATASET_SHA256"], "")
        self.assertEqual(settings["DATASET_URL"], "")

    def make_bundle(self, root):
        split = {}
        for group in ("train", "validation", "test"):
            path = root / f"{group}.hdf5"
            path.write_bytes(group.encode())
            split[group] = [str(path)]
        source = root / "source.json"
        source.write_text(json.dumps(split))
        archive = root / "rover-training.tar.gz"
        return archive, pack(source, archive)

    def test_bundle_round_trip_reuse_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive, checksum = self.make_bundle(root)
            split = TRAINING.prepare_data(root, checksum, "")
            self.assertEqual(Path(split["train"][0]).read_bytes(), b"train")
            with patch.object(TRAINING, "urlopen", side_effect=AssertionError("No download needed")):
                self.assertEqual(TRAINING.prepare_data(root, checksum, ""), split)
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                unpack(archive, root / "wrong", "0" * 64)
            Path(split["test"][0]).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_split(root / "datasets" / checksum)

    def test_archive_rejects_links_and_path_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, kind in (("link", tarfile.SYMTYPE), ("../escaped", tarfile.REGTYPE)):
                archive = root / f"{kind.decode()}.tar"
                with tarfile.open(archive, "w") as handle:
                    member = tarfile.TarInfo(name)
                    member.type = kind
                    member.linkname = "/etc/passwd" if kind == tarfile.SYMTYPE else ""
                    handle.addfile(member, io.BytesIO())
                with self.assertRaises((ValueError, tarfile.FilterError)):
                    unpack(archive, root / "dataset", digest(archive))
            self.assertFalse((root / "escaped").exists())

    def test_https_download_is_verified_before_becoming_the_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive, checksum = self.make_bundle(root)
            response = io.BytesIO(archive.read_bytes())
            response.url = "https://storage.example/recordings"
            archive.unlink()
            with patch.object(TRAINING, "urlopen", return_value=response):
                split = TRAINING.prepare_data(root, checksum, response.url)
            self.assertEqual(Path(split["validation"][0]).read_bytes(), b"validation")
            with self.assertRaisesRegex(ValueError, "HTTPS"):
                TRAINING.prepare_data(root, "0" * 64, "http://storage.example/recordings")
            with self.assertRaisesRegex(ValueError, "DATASET_SHA256"):
                TRAINING.prepare_data(root, "", "")

    def test_duplicate_recording_contents_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_bundle(root)
            (root / "test.hdf5").write_bytes(b"train")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                pack(root / "source.json", root / "duplicate.tar.gz")

    def test_training_orders_baseline_then_predictor_and_does_not_repeat_finished_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split = {group: [group + ".hdf5"] for group in ("train", "validation", "test")}
            identity = {"dataset": "fixed", "batch_size": 32}
            calls = []

            def execute(command, check):
                self.assertTrue(check)
                calls.append(command)
                output = Path(command[command.index("--output") + 1])
                if command[2] == "scripts.train_rover_baseline":
                    self.assertNotIn("--test-data", command)
                    (output / "first").mkdir(parents=True)
                    (output / "first/model.pt").touch()
                else:
                    self.assertIn("--test-data", command)
                    output.mkdir()
                    (output / "FINISHED").touch()
                    (output / "metrics.json").write_text('{"quality_passed": true}')

            with patch.object(TRAINING.subprocess, "run", side_effect=execute):
                TRAINING.run_training(split, root, identity, 32)
                TRAINING.run_training(split, root, identity, 32)
            self.assertEqual(len(calls), 2)
            with self.assertRaisesRegex(ValueError, "different"):
                TRAINING.run_training(split, root, {"dataset": "changed"}, 32)
            (root / "training/metrics.json").write_text('{"quality_passed": false}')
            with self.assertRaisesRegex(SystemExit, "quality gates failed"):
                TRAINING.run_training(split, root, identity, 32)

    def test_interrupted_run_reuses_baseline_and_resumes_predictor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "baseline/first").mkdir(parents=True)
            (root / "baseline/first/model.pt").touch()
            (root / "training").mkdir()
            split = {group: [group + ".hdf5"] for group in ("train", "validation", "test")}
            with patch.object(TRAINING.subprocess, "run", side_effect=RuntimeError("interrupted")) as execute:
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    TRAINING.run_training(split, root, {"dataset": "fixed"}, 32)
                self.assertEqual(execute.call_count, 1)
                self.assertIn("--resume", execute.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
