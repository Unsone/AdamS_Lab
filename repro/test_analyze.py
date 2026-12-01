import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from repro.analyze import GRID, analyze


class AnalyzeTests(unittest.TestCase):
    def make_grid(self, root, device="cuda"):
        for name, optimizer, lr in GRID:
            directory = root / name
            directory.mkdir()
            args = dict(optimizer=optimizer, lr=lr, max_iters=3150, batch_size=32,
                        block_size=1024, warmup_iters=63, seed=1337, dtype="float16",
                        device=device, n_layer=12, n_head=12, n_embd=768, vocab_size=50257,
                        eval_interval=250, log_interval=10, update_interval=50)
            config = dict(args=args, data_provenance=dict(dataset="Salesforce/wikitext",
                          config="wikitext-103-raw-v1", tokenizer="gpt2"),
                          data_sha256={"train": "same", "val": "same"}, init_sha256="same")
            result = dict(status="completed", step=3150, final_eval={"val_ppl": 22 if optimizer == "adam" else 19},
                          data_order_sha256="same", train_loss=3, elapsed_seconds=10)
            (directory / "config.json").write_text(json.dumps(config))
            (directory / "result.json").write_text(json.dumps(result))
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
            self.assertEqual(text.count("待运行"), 4)

    @patch("repro.analyze.plot_updates")
    def test_nonprotocol_and_mismatched_order_cannot_claim_gain(self, plot):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_grid(root, device="cpu")
            analyze(root, root / "results")
            text = (root / "results/summary.md").read_text(encoding="utf-8")
            self.assertNotIn("优势成立", text)
            for name, _, _ in GRID:
                path = root / name / "config.json"
                config = json.loads(path.read_text())
                config["args"]["device"] = "cuda"
                path.write_text(json.dumps(config))
            analyze(root, root / "results")
            self.assertIn("优势成立", (root / "results/summary.md").read_text(encoding="utf-8"))
            path = root / GRID[-1][0] / "result.json"
            result = json.loads(path.read_text())
            result["data_order_sha256"] = "different"
            path.write_text(json.dumps(result))
            analyze(root, root / "results")
            self.assertNotIn("优势成立", (root / "results/summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
