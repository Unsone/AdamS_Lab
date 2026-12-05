import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from repro.prune_runs import apply_cleanup, discard_completed_weights, plan_cleanup


class PruneTests(unittest.TestCase):
    def make_run(self, project, name="runs/a", status="completed"):
        run = project / name
        run.mkdir(parents=True)
        files = {
            "config.json": dict(model={}, args={}), "result.json": dict(status=status),
            "test_result.json": dict(test_ppl=20),
        }
        for name, value in files.items():
            (run / name).write_text(json.dumps(value))
        for name in ("checkpoint.pt", "best_model.pt", "tensor_stats.jsonl", "scales.jsonl",
                     "relative_updates.jsonl", "metrics.jsonl", "s_table.csv"):
            (run / name).write_text("fixture")
        return run

    def test_only_named_large_files_removed_and_incomplete_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            run = self.make_run(project)
            incomplete = self.make_run(project, "runs/incomplete", "running")
            data = project / "data"
            data.mkdir()
            (data / "train.bin").write_bytes(b"keep")
            report = project / "runs/report"
            report.mkdir()
            (report / "summary.md").write_text("summary")
            plan = plan_cleanup(project, ["runs"])
            self.assertEqual(len(plan["files"]), 5)
            self.assertTrue((run / "checkpoint.pt").exists())  # Planning is read-only.
            result = apply_cleanup(project, plan)
            self.assertEqual(result["bytes_freed"], 5 * len("fixture"))
            for name in ("config.json", "result.json", "test_result.json", "metrics.jsonl", "s_table.csv"):
                self.assertTrue((run / name).exists())
            self.assertTrue((incomplete / "checkpoint.pt").exists())
            self.assertTrue((data / "train.bin").exists())
            self.assertTrue((report / "summary.md").exists())
            self.assertTrue((project / "cleanup_summary.json").exists())

    def test_rejects_escape_dataset_and_live_jobs_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            run = self.make_run(project)
            for target in ("..", "data", ".git", "repro"):
                with self.assertRaises(ValueError):
                    plan_cleanup(project, [target])
            with patch("repro.prune_runs.active_outputs", return_value=[run.resolve()]):
                with self.assertRaisesRegex(ValueError, "active"):
                    plan_cleanup(project, ["runs"])
            (project / "runs/search_status.json").write_text('{"status":"running"}')
            with self.assertRaisesRegex(ValueError, "running"):
                plan_cleanup(project, ["runs"])
            self.assertTrue((run / "checkpoint.pt").exists())

    def test_export_container_and_revalidation_before_any_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            directory = project / "exports/old"
            directory.mkdir(parents=True)
            (directory / "manifest.json").write_text('{"csv":"parameter_steps.csv.gz","runs":{}}')
            for name in ("parameter_steps.csv.gz", "training_diagnostics.tar.gz", "summary.md"):
                (directory / name).write_text("keep until applied")
            plan = plan_cleanup(project, [], ["exports"])
            self.assertEqual(len(plan["files"]), 2)
            plan["files"].append(dict(path=str(project.parent / "outside.pt"), bytes=1))
            with self.assertRaises(ValueError):
                apply_cleanup(project, plan)
            self.assertTrue((directory / "parameter_steps.csv.gz").exists())
            plan["files"].pop()
            apply_cleanup(project, plan)
            self.assertTrue((directory / "manifest.json").exists())
            self.assertTrue((directory / "summary.md").exists())
            self.assertFalse((directory / "parameter_steps.csv.gz").exists())

    def test_rejects_symlink_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            run = self.make_run(project)
            weight = run / "checkpoint.pt"
            weight.unlink()
            try:
                weight.symlink_to(run / "metrics.jsonl")
            except OSError:
                self.skipTest("symlink creation unavailable on this host")
            with self.assertRaises(ValueError):
                plan_cleanup(project, ["runs"])
            self.assertTrue((run / "metrics.jsonl").exists())

    def test_compact_completed_jobs_keep_long_best_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            run = self.make_run(project)
            discard_completed_weights(run, keep_best=True)
            self.assertFalse((run / "checkpoint.pt").exists())
            self.assertTrue((run / "best_model.pt").exists())
            self.assertTrue((run / "tensor_stats.jsonl").exists())
            discard_completed_weights(run, keep_best=False)
            self.assertFalse((run / "best_model.pt").exists())
            incomplete = self.make_run(project, "runs/interrupted", "failed")
            discard_completed_weights(incomplete, keep_best=False)
            self.assertTrue((incomplete / "checkpoint.pt").exists())


if __name__ == "__main__":
    unittest.main()
