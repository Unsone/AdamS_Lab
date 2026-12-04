import csv
import gzip
import json
import random
import tarfile
import tempfile
import unittest
from pathlib import Path

import torch

from repro.diagnostics import select_names, step_statistics
from repro.export_diagnostics import export


class DiagnosticsTests(unittest.TestCase):
    def test_selection_is_fixed_and_does_not_consume_training_rng(self):
        state = random.getstate()
        torch_state = torch.get_rng_state()
        first = select_names([str(i) for i in range(40)], 16, 2026)
        self.assertEqual(first, select_names(list(reversed([str(i) for i in range(40)])), 16, 2026))
        self.assertEqual(len(first), 16)
        self.assertEqual(state, random.getstate())
        torch.testing.assert_close(torch_state, torch.get_rng_state(), rtol=0, atol=0)

    def test_observed_norms_and_zero_denominator(self):
        model = torch.nn.Linear(2, 1)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[3., 4.]]))
            model.bias.zero_()
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        model.weight.grad = torch.tensor([[.3, .4]])
        model.bias.grad = torch.zeros_like(model.bias)
        with torch.no_grad():
            model.weight.mul_(2)
        opt = torch.optim.SGD(model.parameters(), lr=.1)
        record = step_statistics(model, before, opt, None, 1, .1, False)
        stats = record["tensors"]["weight"]
        self.assertEqual(stats["weight_norm_before"], 5)
        self.assertEqual(stats["weight_norm_after"], 10)
        self.assertAlmostEqual(stats["grad_norm"], .5)
        self.assertEqual(stats["update_norm"], 5)
        self.assertEqual(stats["relative_update"], 1)
        self.assertIsNone(record["tensors"]["bias"]["relative_update"])
        self.assertEqual(record["tensors"]["bias"]["update_norm"], 0)
        subset = step_statistics(model, before, opt, None, 1, .1, False, ["weight"])
        self.assertEqual(set(subset["tensors"]), {"weight"})

    def test_export_legacy_keeps_unknown_values_empty_and_excludes_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "runs/run1"
            run.mkdir(parents=True)
            (run / "config.json").write_text("{}")
            (run / "s_table.csv").write_text("name,s\nweight,1\nbias,1\n")
            (run / "checkpoint.pt").write_bytes(b"not included")
            (run / "relative_updates.jsonl").write_text(json.dumps(
                dict(step=50, skipped=False, tensors={"weight": .2, "bias": None})) + "\n")
            manifest = export(root / "runs", root / "out", tensor_count=1)
            with gzip.open(root / "out/parameter_steps.csv.gz", "rt") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["record_source"], "legacy_relative_only")
            self.assertEqual(rows[0]["grad_norm"], "")
            self.assertEqual(rows[0]["update_norm"], "")
            self.assertEqual(manifest["runs"]["run1"]["full_stat_steps"], 0)
            with tarfile.open(root / "out/training_diagnostics.tar.gz") as bundle:
                self.assertFalse(any(name.endswith(".pt") for name in bundle.getnames()))

    def test_export_new_records_are_not_duplicated_by_legacy_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "runs/run1"
            run.mkdir(parents=True)
            (run / "config.json").write_text("{}")
            (run / "tensor_selection.json").write_text(json.dumps({"names": ["weight"]}))
            (run / "tensor_stats.jsonl").write_text(json.dumps(dict(step=50, lr=.1, skipped=False,
                tensors={"weight": {"grad_norm": .5, "update_norm": .2, "relative_update": .1}})) + "\n")
            (run / "relative_updates.jsonl").write_text(json.dumps(dict(step=50, skipped=False,
                tensors={"weight": .1})) + "\n")
            (run / "scales.jsonl").write_text(json.dumps(dict(step=50, tensors={"weight": .2, "bias": .3})) + "\n")
            export(root / "runs", root / "out")
            with gzip.open(root / "out/parameter_steps.csv.gz", "rt") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["grad_norm"], "0.5")
            with tarfile.open(root / "out/training_diagnostics.tar.gz") as bundle:
                record = json.loads(bundle.extractfile("runs/run1/selected_scales.jsonl").read())
                self.assertEqual(record["tensors"], {"weight": .2})


if __name__ == "__main__":
    unittest.main()
