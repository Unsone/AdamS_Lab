import argparse
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from repro.adam_s import tensor_scales
from repro.model import GPT, GPTConfig
from repro.prepare_wikitext103 import write_rows, sha256
from repro import train
from repro.evaluate_test import evaluate_run


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_init_tying_and_causality(self):
        torch.manual_seed(1337)
        model = GPT(GPTConfig(n_layer=12, n_head=2, n_embd=64, vocab_size=79,
                              block_size=16, loss_chunk_size=5))
        self.assertIs(model.wte.weight, model.lm_head.weight)
        scales = tensor_scales(model.named_parameters())
        self.assertGreater(max(r["s"] for r in scales) / min(r["s"] for r in scales), 200)
        for name, p in model.named_parameters():
            if name.endswith("c_proj.weight"):
                self.assertAlmostEqual(float(p.std()), .02 / (24 ** .5), delta=.0002)
        model.eval()
        tokens = torch.randint(79, (2, 8))
        changed = tokens.clone()
        changed[:, 4:] = torch.randint(79, (2, 4))
        torch.testing.assert_close(model(tokens)[:, :4], model(changed)[:, :4], rtol=0, atol=0)

    def test_chunk_loss_and_gradients_equal_dense(self):
        torch.manual_seed(5)
        chunked = GPT(GPTConfig(n_layer=1, n_head=2, n_embd=16, vocab_size=31,
                                block_size=8, loss_chunk_size=3))
        dense = copy.deepcopy(chunked)
        x, y = torch.randint(31, (2, 8)), torch.randint(31, (2, 8))
        loss = chunked(x, y)
        reference = F.cross_entropy(dense(x).reshape(-1, 31), y.reshape(-1))
        loss.backward()
        reference.backward()
        torch.testing.assert_close(loss, reference)
        for a, b in zip(chunked.parameters(), dense.parameters()):
            torch.testing.assert_close(a.grad, b.grad, atol=1e-7, rtol=1e-4)

    def test_sampler_state_and_eval_tail(self):
        data = np.arange(54, dtype=np.uint16) % 31
        a, b = [train.BatchStream(data, 8, 2, 1337) for _ in range(2)]
        for _ in range(5):
            self.assertEqual(a.next("cpu")[2], b.next("cpu")[2])
        saved = copy.deepcopy(a.state_dict())
        expected = a.next("cpu")[2]
        b.load_state_dict(saved)
        self.assertEqual(expected, b.next("cpu")[2])
        model = GPT(GPTConfig(n_layer=1, n_head=2, n_embd=16, vocab_size=31, block_size=8))
        result = train.evaluate(model, data, 2, 8, "cpu", "float32")
        self.assertEqual(result["val_tokens"], len(data) - 1)

    def test_preparation_skips_blank_lines_uint16(self):
        class Encoder:
            def encode_ordinary(self, text):
                return [ord(c) for c in text]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.bin"
            meta = write_rows([{"text": "ab\n"}, {"text": " \n"}, {"text": "c"}], path, Encoder(), 2)
            self.assertEqual(np.fromfile(path, dtype="<u2").tolist(), [97, 98, 10, 99])
            self.assertEqual(meta["bytes"], 8)

    def test_best_model_is_preserved_when_later_validation_worsens(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "val"):
                (np.arange(73) % 31).astype("<u2").tofile(root / f"{split}.bin")
            with patch("sys.argv", ["train", "--data_dir", str(root), "--out_dir", str(root / "run"),
                    "--device", "cpu", "--dtype", "float32", "--max_iters", "4", "--warmup_iters", "1",
                    "--eval_interval", "2", "--batch_size", "2", "--block_size", "8", "--n_layer", "1",
                    "--n_head", "2", "--n_embd", "16", "--vocab_size", "31"]):
                args = train.parse_args()
            with patch("repro.train.evaluate", side_effect=[dict(val_loss=1., val_ppl=float(np.exp(1)), val_tokens=72),
                                                           dict(val_loss=2., val_ppl=float(np.exp(2)), val_tokens=72)]):
                train.run(args)
            best = torch.load(root / "run/best_model.pt", weights_only=True)
            final = torch.load(root / "run/checkpoint.pt", weights_only=False)
            self.assertEqual(best["step"], 2)
            self.assertEqual(final["step"], 4)
            self.assertTrue(any(not torch.equal(best["model"][k], final["model"][k]) for k in best["model"]))

    def test_compact_screen_matches_training_and_low_disk_preserves_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "val"):
                (np.arange(73) % 31).astype("<u2").tofile(root / f"{split}.bin")

            def args_for(name, *extra):
                with patch("sys.argv", ["train", "--data_dir", str(root), "--out_dir", str(root / name),
                        "--device", "cpu", "--dtype", "float32", "--max_iters", "4", "--warmup_iters", "1",
                        "--eval_interval", "2", "--batch_size", "2", "--block_size", "8", "--n_layer", "1",
                        "--n_head", "2", "--n_embd", "16", "--vocab_size", "31", *extra]):
                    return train.parse_args()

            train.run(args_for("normal"))
            train.run(args_for("compact", "--no_best_model"))
            normal = torch.load(root / "normal/checkpoint.pt", weights_only=False)
            compact = torch.load(root / "compact/checkpoint.pt", weights_only=False)
            for name in normal["model"]:
                torch.testing.assert_close(normal["model"][name], compact["model"][name], rtol=0, atol=0)
            self.assertEqual(normal["history"], compact["history"])
            self.assertFalse((root / "compact/best_model.pt").exists())
            enough = argparse.Namespace(free=100 * 1024**3)
            empty = argparse.Namespace(free=0)
            with patch("repro.train.shutil.disk_usage", side_effect=[enough, empty]):
                with self.assertRaisesRegex(OSError, "disk reserve"):
                    train.run(args_for("low_disk", "--min_free_gb", "10"))
            saved = torch.load(root / "low_disk/checkpoint.pt", weights_only=False)
            self.assertEqual(saved["step"], 2)
            self.assertEqual(json.loads((root / "low_disk/result.json").read_text())["status"], "failed")

    def test_interrupted_resume_and_test_evaluation_for_all_three_optimizers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            for split, n in (("train", 137), ("val", 54), ("test", 47)):
                (np.arange(n) % 31).astype("<u2").tofile(data / f"{split}.bin")
            metadata = dict(dataset="Salesforce/wikitext", config="wikitext-103-raw-v1", tokenizer="gpt2",
                            splits={s: {"sha256": sha256(data / f"{s}.bin")} for s in ("train", "val", "test")})
            (data / "metadata.json").write_text(json.dumps(metadata))
            reference_digest = None
            for optimizer in ("adam", "adam_s", "adam_s_dynamic"):
                with patch("sys.argv", ["train", "--data_dir", str(data), "--device", "cpu",
                     "--dtype", "float32", "--max_iters", "4", "--warmup_iters", "1",
                     "--batch_size", "2", "--block_size", "8", "--n_layer", "1",
                     "--n_head", "2", "--n_embd", "16", "--vocab_size", "31",
                     "--loss_chunk_size", "5", "--eval_interval", "2", "--log_interval", "1",
                     "--update_interval", "2", "--optimizer", optimizer]):
                    args = train.parse_args()
                args.out_dir = str(root / (optimizer + "_full"))
                args.lr = 5e-5 if optimizer == "adam" else .0025
                train.run(args)
                full = torch.load(Path(args.out_dir) / "checkpoint.pt", weights_only=False)
                result = json.loads((Path(args.out_dir) / "result.json").read_text())
                test = evaluate_run(args.out_dir, data, device="cpu", dtype="float32")
                self.assertEqual(test["test_tokens"], 46)
                self.assertEqual(test["checkpoint"], "final")
                best_test = evaluate_run(args.out_dir, data, device="cpu", dtype="float32", checkpoint="best")
                self.assertEqual(best_test["step"], result["best_eval"]["step"])
                self.assertEqual(best_test["training_step"], 4)
                self.assertEqual(best_test["checkpoint"], "best")
                best_model = torch.load(Path(args.out_dir) / "best_model.pt", weights_only=True)
                self.assertEqual(best_model["evaluation"], min(full["history"], key=lambda r: r["val_loss"]))
                if optimizer == "adam_s_dynamic":
                    original = (data / "test.bin").read_bytes()
                    # Alter a valid token: vocabulary checks alone cannot detect it.
                    (data / "test.bin").write_bytes(original[:-2] + b"\x01\x00")
                    with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                        evaluate_run(args.out_dir, data, device="cpu", dtype="float32")
                    (data / "test.bin").write_bytes(original)
                if reference_digest is None:
                    reference_digest = result["data_order_sha256"]
                self.assertEqual(reference_digest, result["data_order_sha256"])
                args.out_dir = str(root / (optimizer + "_resumed"))
                # Instrumented replay must match an uninstrumented trajectory.
                args.tensor_stats_interval = 1
                args.tensor_stats_count = 3
                actual_evaluate = train.evaluate
                calls = 0
                def interrupt(*a, **kw):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        raise RuntimeError("simulated interruption")
                    return actual_evaluate(*a, **kw)
                with patch("repro.train.evaluate", side_effect=interrupt):
                    with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                        train.run(args)
                args.resume = True
                train.run(args)
                resumed = torch.load(Path(args.out_dir) / "checkpoint.pt", weights_only=False)
                for key in full["model"]:
                    torch.testing.assert_close(full["model"][key], resumed["model"][key], rtol=0, atol=0)
                self.assertEqual(full["order_digest"], resumed["order_digest"])
                self.assertEqual(full["history"], resumed["history"])
                records = [json.loads(s) for s in (Path(args.out_dir) / "tensor_stats.jsonl").read_text().splitlines()]
                self.assertEqual([r["step"] for r in records], [1, 2, 3, 4])
                self.assertTrue(all(len(r["tensors"]) == 3 for r in records))
                saved_selection = json.loads((Path(args.out_dir) / "tensor_selection.json").read_text())
                self.assertEqual(set(saved_selection["names"]), set(records[-1]["tensors"]))
                if optimizer != "adam":
                    for key, state in full["optimizer"]["state"].items():
                        torch.testing.assert_close(state["s"], resumed["optimizer"]["state"][key]["s"],
                                                   rtol=0, atol=0)
                    logs = [json.loads(s) for s in (Path(args.out_dir) / "scales.jsonl").read_text().splitlines()]
                    self.assertEqual([row["step"] for row in logs], [2, 4])


if __name__ == "__main__":
    unittest.main()
