import importlib.util
import json
import os
import py_compile
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))

import plot_history
import train
from metrics import (DEFAULT_THRESHOLD, EarlyStopping, apply_threshold, compute_macro_f1,
                     find_best_threshold, sigmoid)
from splits import split_train_val_indices

HAS_TORCH = all(importlib.util.find_spec(name) for name in ("torch", "torchvision"))

# Built from parts so that this file does not contain the strings itself.
FORBIDDEN = ["g" + "down", "14T-" + "lYPIv2", "drive.google" + ".com", "66" + "88", "@" + "student",
             "SN23341" + "J001185", "labeled_data" + ".zip", "AI" + "za", "C:\\" + "Users"]
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
MEDICAL_TYPES = {".dcm", ".nii", ".gz", ".mha", ".mhd", ".nrrd", ".zip", ".pth", ".pt", ".npy", ".npz"}
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv"}


def project_files():
    return [p for p in ROOT.rglob("*")
            if p.is_file() and not SKIP_DIRS & set(p.relative_to(ROOT).parts)]


class MetricTests(unittest.TestCase):
    def test_early_stopping_needs_min_delta_and_resets(self):
        stop = EarlyStopping(patience=2, min_delta=0.01)
        self.assertFalse(stop(1.0))
        self.assertFalse(stop(0.995))  # better, but by less than min_delta
        self.assertEqual(stop.state_dict(), {"best_loss": 1.0, "counter": 1, "early_stop": False})
        self.assertFalse(stop(0.9))
        self.assertEqual(stop.state_dict(), {"best_loss": 0.9, "counter": 0, "early_stop": False})
        self.assertFalse(stop(0.95))
        self.assertTrue(stop(0.95))

    def test_early_stopping_replays_the_recorded_run(self):
        stop = EarlyStopping(patience=7, min_delta=0.001)
        stopped = [stop(loss) for loss in plot_history.load_history()["val_loss"]]
        self.assertEqual(stopped.index(True) + 1, 27)

    def test_sigmoid(self):
        values = sigmoid([-1000, 0, 1000])
        np.testing.assert_allclose(values, [0, 0.5, 1])
        self.assertAlmostEqual(float(sigmoid(1.0)), 0.7310585786)

    def test_threshold_is_strict(self):
        self.assertEqual(DEFAULT_THRESHOLD, 0.449)
        self.assertEqual(apply_threshold([0.448, 0.449, 0.45]).tolist(), [0, 0, 1])

    def test_macro_f1_flattens_labels(self):
        # Class 1 F1 = 0.8 and class 0 F1 = 2/3.
        score = compute_macro_f1([[1, 0], [1, 0]], [[1, 0], [1, 1]])
        self.assertAlmostEqual(score, (0.8 + 2 / 3) / 2)

    def test_find_best_threshold(self):
        threshold, score = find_best_threshold([0, 0, 1, 1], [0.1, 0.3, 0.35, 0.9], grid=[0.2, 0.32, 0.5])
        self.assertEqual((threshold, score), (0.32, 1.0))
        self.assertEqual(find_best_threshold([0, 1], [0.2, 0.8])[1], 1.0)


class SplitTests(unittest.TestCase):
    def test_default_keeps_file_order(self):
        self.assertEqual(split_train_val_indices(10), (list(range(7)), [7, 8, 9]))

    def test_seeded_split_is_repeatable_and_complete(self):
        first = split_train_val_indices(50, seed=1)
        self.assertEqual(first, split_train_val_indices(50, seed=1))
        self.assertNotEqual(first, split_train_val_indices(50, seed=2))
        self.assertEqual(sorted(first[0] + first[1]), list(range(50)))

    def test_bad_input(self):
        for args in [(1,), (10, 0), (10, 1)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                split_train_val_indices(*args)


class TrainingLogTests(unittest.TestCase):
    def setUp(self):
        self.history = plot_history.load_history()

    def test_recorded_scores(self):
        self.assertEqual(self.history["epoch"].tolist(), list(range(1, 28)))
        best = self.history.loc[self.history["val_loss"].idxmin()]
        self.assertEqual((best["epoch"], best["val_loss"], best["val_macro_f1"]), (20, 0.5550, 0.7362))
        peak = self.history.loc[self.history["val_macro_f1"].idxmax()]
        self.assertEqual((peak["epoch"], peak["val_macro_f1"]), (21, 0.7392))

    def test_saved_summary_matches_the_log(self):
        saved = json.loads((ROOT / "results/training_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, plot_history.summarize(self.history))
        self.assertEqual(saved["decision_threshold"], DEFAULT_THRESHOLD)

    def test_chart(self):
        self.assertEqual((ROOT / "results/training_curves.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "chart.png"
            plot_history.plot_curves(self.history, plot_history.summarize(self.history), path)
            self.assertGreater(path.stat().st_size, 10_000)


class TrainCommandTests(unittest.TestCase):
    def test_missing_data_is_explained(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, "intentionally not in this repository"):
                train.main(["--data-dir", str(Path(folder) / "missing")])

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_one_epoch_on_random_images(self):
        from PIL import Image

        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for part, count in [("train", 6), ("test", 2)]:
                (folder / "data" / part / "img").mkdir(parents=True)
                names = [f"{part}_{i}.png" for i in range(count)]
                for name in names:
                    noise = rng.integers(0, 256, (32, 32), dtype=np.uint8)
                    Image.fromarray(noise).save(folder / "data" / part / "img" / name)
                info = pd.DataFrame({"img_name": names})
                if part == "train":
                    info["left"], info["right"] = [0, 1] * 3, [1, 1, 0] * 2
                info.to_csv(folder / "data" / part / "dataset_info.csv", index=False)
            (folder / "data/train/class_labels.json").write_text('{"left": 0, "right": 1}', encoding="utf-8")

            done = subprocess.run(
                [sys.executable, "-B", str(ROOT / "src/train.py"), "--data-dir", str(folder / "data"),
                 "--epochs", "1", "--batch-size", "2", "--no-pretrained", "--output-dir", str(folder / "out")],
                capture_output=True, text=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            self.assertEqual(done.returncode, 0, done.stderr)
            predictions = pd.read_csv(folder / "out/prediction.csv")
            self.assertEqual(predictions.columns.tolist(), ["img_name", "left", "right"])
            self.assertEqual(len(predictions), 2)
            self.assertTrue(predictions[["left", "right"]].isin([0, 1]).all().all())
            self.assertTrue((folder / "out/best_model.pth").is_file())


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class ModelTests(unittest.TestCase):
    def test_forward_pass(self):
        import torch
        from model import build_cbct_mobilenet_v2

        model = build_cbct_mobilenet_v2(num_classes=3, pretrained=False).eval()
        self.assertEqual(model.features[0][0].in_channels, 1)
        self.assertIsNone(model.features[0][0].bias)
        with torch.no_grad():
            self.assertEqual(tuple(model(torch.rand(2, 1, 224, 224)).shape), (2, 3))

    def test_training_components(self):
        from model import build_cbct_mobilenet_v2, build_training_components

        loss_fn, optimizer, scheduler, stop = build_training_components(
            build_cbct_mobilenet_v2(1, pretrained=False))
        self.assertEqual(loss_fn.pos_weight.item(), 1.5)
        group = optimizer.param_groups[0]
        self.assertEqual((group["lr"], group["weight_decay"]), (1e-5, 1e-4))
        self.assertEqual((scheduler.patience, scheduler.factor), (3, 0.5))
        self.assertEqual((stop.patience, stop.min_delta), (7, 0.001))


class RepositoryTests(unittest.TestCase):
    def test_python_files_compile(self):
        with tempfile.TemporaryDirectory() as folder:
            for path in [p for p in project_files() if p.suffix == ".py"]:
                with self.subTest(file=path.name):
                    py_compile.compile(str(path), cfile=str(Path(folder) / "out.pyc"), doraise=True)

    def test_no_private_strings_in_any_file(self):
        for path in project_files():
            data = path.read_bytes().lower()
            for value in FORBIDDEN:
                with self.subTest(file=str(path.relative_to(ROOT))):
                    self.assertFalse(value.lower().encode() in data, "forbidden text found")

    def test_the_only_image_is_the_training_chart(self):
        files = project_files()
        images = [p.relative_to(ROOT).as_posix() for p in files if p.suffix.lower() in IMAGE_TYPES]
        self.assertEqual(images, ["results/training_curves.png"])
        self.assertEqual([p.name for p in files if p.suffix.lower() in MEDICAL_TYPES], [])

    def test_readme(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for value in ["0.5550", "0.7362", "0.7392", "0.449", "not a medical device", "1st Place"]:
            self.assertIn(value, readme)
        for link in re.findall(r"\]\(([^)#]+)\)", readme):
            if not link.startswith("http"):
                self.assertTrue((ROOT / link).exists(), link)


if __name__ == "__main__":
    unittest.main()
