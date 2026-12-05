import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from repro.run_search import Workers, choose_long_jobs, screen_jobs, training_command, parse_args
from repro.search_report import select_finalists, valid_best_test


class SearchTests(unittest.TestCase):
    def test_worker_error_stops_other_waiters(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("sys.argv", ["run_search", "--out_dir", tmp, "--gpus", "0,1"]):
                args = parse_args()
            args.min_free_gb = 0
            workers = Workers(args)
            import threading
            second = threading.Event()

            def launch(command, gpu, log_path):
                if gpu == "0":
                    second.wait(timeout=2)
                    raise RuntimeError("synthetic launch error")
                second.set()
                workers.stopped.wait(timeout=3)
                return False

            with patch.object(workers, "launch", side_effect=launch):
                with self.assertRaisesRegex(RuntimeError, "synthetic launch error"):
                    workers.train(screen_jobs([.0004], [.04], 6300))
            self.assertTrue(workers.stopped.is_set())
            self.assertFalse(workers.interrupted)

    def test_economy_automatic_gpu_search_budget(self):
        with patch("sys.argv", ["run_search", "--preset", "economy", "--gpus", "auto"]):
            args = parse_args()
        jobs = screen_jobs(args.adam_lrs, args.scaled_lrs, args.screen_iters)
        self.assertEqual(len(jobs), 18)
        self.assertEqual(sum(j["steps"] for j in jobs) + 3 * args.top_k * args.long_iters, 170100)
        self.assertEqual(args.long_iters, 9450)
        self.assertEqual(args.max_parallel, 2)
        self.assertEqual(args.storage_policy, "compact")
        self.assertEqual(args.gpu_idle_seconds, 60)
        self.assertEqual(args.gpu_min_free_gb, 40)

    def test_refined_defaults_and_compact_commands(self):
        with patch("sys.argv", ["run_search"]):
            args = parse_args()
        self.assertEqual(args.gpus, ["0", "2"])
        self.assertEqual(len(args.adam_lrs), 12)
        self.assertEqual(len(args.scaled_lrs), 12)
        jobs = screen_jobs(args.adam_lrs, args.scaled_lrs, args.screen_iters)
        self.assertEqual(len(jobs), 36)
        self.assertEqual(args.screen_iters, 6300)
        self.assertEqual(args.long_iters, 9450)
        self.assertEqual(args.top_k, 2)
        self.assertEqual(args.min_free_gb, 10)
        screen = training_command(args, jobs[0])
        long = training_command(args, dict(jobs[0], stage="long", steps=args.long_iters))
        self.assertIn("--no_best_model", screen)
        self.assertNotIn("--no_best_model", long)
        self.assertEqual(long[long.index("--warmup_iters") + 1], "189")
        self.assertEqual(screen[screen.index("--warmup_iters") + 1], "126")

    def completed(self, root, job, val):
        directory = root / job["stage"] / job["name"]
        directory.mkdir(parents=True)
        result = dict(status="completed", step=job["steps"], best_eval={"step": job["steps"], "val_ppl": val},
                      data_order_sha256="same")
        (directory / "result.json").write_text(json.dumps(result))
        (directory / "config.json").write_text(json.dumps(dict(init_sha256="same", data_sha256={"train": "same"})))
        # A deliberately attractive test score must not select a worse val run.
        (directory / "test_best_result.json").write_text(json.dumps({"test_ppl": 1 / val}))
        return directory

    def test_equal_search_budget_and_validation_only_selection(self):
        jobs = screen_jobs([.0001, .0002, .0004], [.005, .01, .02], 3150)
        self.assertEqual(len(jobs), 9)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, job in enumerate(jobs):
                self.completed(root, job, 100 - i)
            selected = choose_long_jobs(jobs, root, 2, 6300)
            self.assertEqual(len(selected), 6)
            self.assertTrue(all(j["steps"] == 6300 and j["stage"] == "long" for j in selected))
            for opt in ("adam", "adam_s", "adam_s_dynamic"):
                points = [j["lr"] for j in selected if j["optimizer"] == opt]
                self.assertEqual(set(points), {.0002, .0004} if opt == "adam" else {.01, .02})

    def test_long_winner_selection_and_comparability_checks(self):
        jobs = screen_jobs([.0001, .0002], [.005, .01], 6300)
        jobs = [dict(job, stage="long") for job in jobs]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "long_jobs.json").write_text(json.dumps(jobs))
            for i, job in enumerate(jobs):
                self.completed(root, job, 100 - i)
            selected = select_finalists(root)
            self.assertEqual(len(selected), 3)
            self.assertEqual(selected[0]["lr"], .0002)
            path = root / "long" / selected[0]["name"] / "config.json"
            path.write_text(json.dumps(dict(init_sha256="different", data_sha256={"train": "same"})))
            with self.assertRaisesRegex(RuntimeError, "differs"):
                select_finalists(root)

    def test_commands_use_fresh_long_schedule_and_sampled_diagnostics(self):
        args = argparse.Namespace(python="python", data_dir=Path("data"), out_dir=Path("runs"),
            warmup_fraction=.02, eval_interval=500, seed=1337, stats_interval=1,
            stats_count=16, stats_seed=2026, device="cuda", tiny=False, resume=False)
        jobs = screen_jobs([.0001], [.005], 3150)
        screen = training_command(args, jobs[0])
        long = training_command(args, dict(jobs[0], stage="long", steps=6300))
        self.assertEqual(screen[screen.index("--warmup_iters") + 1], "63")
        self.assertEqual(long[long.index("--warmup_iters") + 1], "126")
        self.assertEqual(screen[screen.index("--tensor_stats_interval") + 1], "0")
        self.assertEqual(long[long.index("--tensor_stats_interval") + 1], "1")
        self.assertNotIn("--resume", long)


if __name__ == "__main__":
    unittest.main()
