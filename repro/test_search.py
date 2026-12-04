import argparse
import json
from pathlib import Path
import tempfile
import unittest

from repro.run_search import choose_long_jobs, screen_jobs, training_command
from repro.search_report import select_finalists, valid_best_test


class SearchTests(unittest.TestCase):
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
