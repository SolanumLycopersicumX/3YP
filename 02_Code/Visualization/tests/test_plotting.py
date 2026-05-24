import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from plotting import (
    export_csv,
    export_jsonl,
    make_eeg_figure,
    make_probability_figure,
    make_trajectory_figure,
)
from matplotlib import pyplot as plt


class TestPlotting(unittest.TestCase):
    def test_plotting_sets_default_matplotlib_cache_dir_when_unset(self):
        project_root = Path(__file__).resolve().parents[3]
        env = os.environ.copy()
        env.pop("MPLCONFIGDIR", None)
        env["PYTHONPATH"] = str(project_root / "02_Code" / "Visualization")

        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import os; "
                    "os.environ.pop('MPLCONFIGDIR', None); "
                    "import plotting; "
                    "print(os.environ.get('MPLCONFIGDIR', ''))"
                ),
            ],
            cwd=project_root,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )

        self.assertTrue(result.stdout.strip().startswith("/tmp/"))
        self.assertNotIn("not a writable directory", result.stderr)

    def test_eeg_figure_contains_axes(self):
        raw = np.zeros((3, 100), dtype=float)
        preprocessed = np.ones((3, 100), dtype=float)

        fig = make_eeg_figure(
            raw,
            preprocessed,
            sampling_rate=100.0,
            channel_names=["C1", "C2", "C3"],
            max_channels=2,
        )
        self.addCleanup(plt.close, fig)

        self.assertEqual(len(fig.axes), 2)

    def test_eeg_figure_scales_height_with_displayed_channels_and_uses_microvolts(self):
        raw = np.zeros((16, 100), dtype=float)
        preprocessed = np.ones((16, 100), dtype=float) * 1e-6

        fig = make_eeg_figure(
            raw,
            preprocessed,
            sampling_rate=100.0,
            channel_names=[f"Ch {index + 1}" for index in range(16)],
            max_channels=16,
        )
        self.addCleanup(plt.close, fig)

        width, height = fig.get_size_inches()
        self.assertGreaterEqual(height, 16 * 1.1)
        self.assertLess(width, height)
        self.assertEqual(fig.axes[0].get_ylabel(), "Ch 1 (uV)")

    def test_eeg_figure_rejects_1d_input(self):
        raw = np.zeros(100, dtype=float)
        preprocessed = np.ones(100, dtype=float)

        with self.assertRaisesRegex(ValueError, "2D"):
            make_eeg_figure(
                raw,
                preprocessed,
                sampling_rate=100.0,
                channel_names=["C1"],
            )

    def test_eeg_figure_rejects_shape_mismatch(self):
        raw = np.zeros((3, 100), dtype=float)
        preprocessed = np.ones((2, 100), dtype=float)

        with self.assertRaises(ValueError):
            make_eeg_figure(
                raw,
                preprocessed,
                sampling_rate=100.0,
                channel_names=["C1", "C2", "C3"],
            )

    def test_eeg_figure_rejects_empty_channels_or_samples(self):
        cases = [
            (np.zeros((0, 100), dtype=float), np.ones((0, 100), dtype=float)),
            (np.zeros((3, 0), dtype=float), np.ones((3, 0), dtype=float)),
        ]

        for raw, preprocessed in cases:
            with self.subTest(shape=raw.shape):
                with self.assertRaisesRegex(ValueError, "positive"):
                    make_eeg_figure(
                        raw,
                        preprocessed,
                        sampling_rate=100.0,
                        channel_names=["C1", "C2", "C3"],
                    )

    def test_eeg_figure_rejects_non_positive_max_channels(self):
        raw = np.zeros((3, 100), dtype=float)
        preprocessed = np.ones((3, 100), dtype=float)

        for max_channels in [0, -1]:
            with self.subTest(max_channels=max_channels):
                with self.assertRaisesRegex(ValueError, "max_channels"):
                    make_eeg_figure(
                        raw,
                        preprocessed,
                        sampling_rate=100.0,
                        channel_names=["C1", "C2", "C3"],
                        max_channels=max_channels,
                    )

    def test_trajectory_figure_contains_one_axis(self):
        fig = make_trajectory_figure([(0.0, 0.0), (0.2, 0.1)])
        self.addCleanup(plt.close, fig)

        self.assertEqual(len(fig.axes), 1)

    def test_probability_figure_contains_one_axis(self):
        fig = make_probability_figure(np.array([0.1, 0.2, 0.3, 0.4]))
        self.addCleanup(plt.close, fig)

        self.assertEqual(len(fig.axes), 1)

    def test_export_jsonl_writes_records(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "nested" / "records.jsonl"

            export_jsonl(path, [{"label": "Left", "confidence": 0.8}])

            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(records, [{"label": "Left", "confidence": 0.8}])

    def test_export_csv_writes_union_headers_in_first_seen_order(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "nested" / "records.csv"

            export_csv(
                path,
                [
                    {"label": "Left", "confidence": 0.8},
                    {"epoch": 2, "label": "Right"},
                ],
            )

            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

            self.assertEqual(rows[0], {"label": "Left", "confidence": "0.8", "epoch": ""})
            self.assertEqual(rows[1], {"label": "Right", "confidence": "", "epoch": "2"})

    def test_export_csv_writes_empty_file_for_no_records(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "nested" / "records.csv"

            export_csv(path, [])

            self.assertEqual(path.read_text(encoding="utf-8"), "")


if __name__ == "__main__":
    unittest.main()
