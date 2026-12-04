import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from repro.analyze import GRID, analyze, test_report
from repro.prepare_wikitext103 import sha256


class AnalyzeTests(unittest.TestCase):
    def make_grid(self, root, device="cuda"):
        for name, optimizer, lr in GRID:
            directory = root / name
            directory.mkdir()
            args = dict(optimizer=optimizer, lr=lr, max_iters=3150, batch_size=32,
                        block_size=1024, warmup_iters=63, seed=1337, dtype="float16",
                        device=device, n_layer=12, n_head=12, n_embd=768, vocab_size=50257,
                        eval_interval=250, log_interval=10, update_interval=50, bias_scale=1.0)
            config = dict(args=args, data_provenance=dict(dataset="Salesforce/wikitext",
                          config="wikitext-103-raw-v1", tokenizer="gpt2"),
                          data_sha256={"train": "same", "val": "same"}, init_sha256="same")
            result = dict(status="completed", step=3150, final_eval={"val_ppl": 22 if optimizer == "adam" else 19},
                          data_order_sha256="same", train_loss=3, elapsed_seconds=10)
            (directory / "config.json").write_text(json.dumps(config))
            (directory / "result.json").write_text(json.dumps(result))
            report = dict(step=3150, checkpoint="final", test_ppl=22 if optimizer == "adam" else 19,
                          test_sha256="same", data_provenance=config["data_provenance"],
                          training_result_sha256=sha256(directory / "result.json"))
            (directory / "test_result.json").write_text(json.dumps(report))
            (directory / "s_table.csv").write_text("name,numel,raw_rms,s,inherited_from\na,1,.004,.004,\nb,1,1,1,\n")
            (directory / "relative_updates.jsonl").write_text("".join(
                json.dumps(dict(step=i, layers={"h.0": .01})) + "\n" for i in range(50, 3151, 50)))

    @patch("repro.analyze.plot_updates")
    def test_missing_runs_report_pending(self, plot):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            analyze(root / "runs", root / "results")
            text = (root / "results/summary.md").read_text(encoding="utf-8")
            self.assertIn("合格完成 0/4", text)
            self.assertEqual(text.count("待运行"), 6)

    @patch("repro.analyze.plot_updates")
    def test_nonprotocol_and_mismatched_order_cannot_claim_gain(self, plot):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_grid(root, device="cpu")
            analyze(root, root / "results")
            text = (root / "results/summary.md").read_text(encoding="utf-8")
            self.assertNotIn("所选配置 test ppl", text)
            for name, _, _ in GRID:
                path = root / name / "config.json"
                config = json.loads(path.read_text())
                config["args"]["device"] = "cuda"
                path.write_text(json.dumps(config))
            analyze(root, root / "results")
            self.assertIn("所选配置 test ppl", (root / "results/summary.md").read_text(encoding="utf-8"))
            path = root / GRID[2][0] / "result.json"
            result = json.loads(path.read_text())
            result["data_order_sha256"] = "different"
            path.write_text(json.dumps(result))
            analyze(root, root / "results")
            self.assertNotIn("所选配置 test ppl", (root / "results/summary.md").read_text(encoding="utf-8"))

    @patch("repro.analyze.plot_updates")
    def test_test_results_do_not_select_learning_rate_and_stale_results_are_rejected(self, plot):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_grid(root)
            directory = root / "adam_lr1e-4"
            path = directory / "result.json"
            result = json.loads(path.read_text())
            result["final_eval"]["val_ppl"] = 25
            path.write_text(json.dumps(result))
            self.assertIsNone(test_report(directory, result))
            report = json.loads((directory / "test_result.json").read_text())
            report.update(test_ppl=1, training_result_sha256=sha256(path))
            (directory / "test_result.json").write_text(json.dumps(report))
            analyze(root, root / "results")
            text = (root / "results/summary.md").read_text(encoding="utf-8")
            self.assertIn("所选配置 test ppl：Adam=22.0000", text)


if __name__ == "__main__":
    unittest.main()
