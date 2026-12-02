import json
import csv
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import p2_report


class P2ReportTests(unittest.TestCase):
    def campaign(self, root, complete=True, campaign_type="formal-p2"):
        root.mkdir()
        pair_hashes = {
            f"confirm-{block:02d}-128": hashlib.sha256(
                f"prompt-{block}".encode()
            ).hexdigest()
            for block in (1, 2)
        }
        manifest = {
            "schema_version": 1,
            "campaign": "p2-llama-local",
            "complete": complete,
            "campaign_type": campaign_type,
            "protocol": {
                "one_request_at_a_time": True,
                "prompt_content_token_counts": [128],
                "confirmation_blocks": 2,
            },
            "baseline_config": {"threads": 8},
            "selected_config": {"threads": 4},
            "confirmation_pair_hashes": pair_hashes,
        }
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return root

    def write_jsonl(self, path, rows):
        for index, row in enumerate(rows):
            row.setdefault("request_id", f"request-{index}")
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    def test_partial_campaign_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.campaign(Path(tmp) / "partial", complete=False)
            with self.assertRaisesRegex(ValueError, "complete"):
                p2_report.load_campaign(path)

    def test_campaign_pair_identity_and_prompt_hash_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.campaign(Path(tmp) / "campaign")
            self.write_jsonl(root / "tuning.jsonl", [])
            rows = [
                {
                    "valid": True,
                    "pair_id": f"confirm-{block:02d}-128",
                    "block": block,
                    "condition": condition,
                    "context_bucket": 128,
                    "prompt_sha256": hashlib.sha256(
                        f"prompt-{block}".encode()
                    ).hexdigest(),
                }
                for block in (1, 2)
                for condition in ("A", "B")
            ]
            rows[0]["context_bucket"] = 1024
            self.write_jsonl(root / "confirmation.jsonl", rows)
            with self.assertRaisesRegex(ValueError, "unexpected confirmation"):
                p2_report.load_campaign(root)

    def test_confirm_pairs_and_metrics_preserve_failures_and_missing_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.campaign(Path(tmp) / "campaign")
            self.write_jsonl(root / "tuning.jsonl", [])
            rows = [
                {
                    "valid": True,
                    "pair_id": "confirm-01-128",
                    "block": 1,
                    "condition": "A",
                    "context_bucket": 128,
                    "prompt_sha256": hashlib.sha256(b"prompt-1").hexdigest(),
                    "ttft_s": 1.0,
                    "decode_tokens_s": 12.0,
                    "server_timings": {"prompt_ms": 12.5, "predicted_ms": 5.0},
                },
                {
                    "valid": True,
                    "pair_id": "confirm-01-128",
                    "block": 1,
                    "condition": "B",
                    "context_bucket": 128,
                    "prompt_sha256": hashlib.sha256(b"prompt-1").hexdigest(),
                    "ttft_s": 0.8,
                    "decode_tokens_s": 15.0,
                },
                {
                    "valid": False,
                    "pair_id": "confirm-02-128",
                    "block": 2,
                    "condition": "A",
                    "context_bucket": 128,
                    "prompt_sha256": hashlib.sha256(b"prompt-2").hexdigest(),
                    "ttft_s": None,
                    "error": "HTTP 500",
                },
                {
                    "valid": True,
                    "pair_id": "confirm-02-128",
                    "block": 2,
                    "condition": "B",
                    "context_bucket": 128,
                    "prompt_sha256": hashlib.sha256(b"prompt-2").hexdigest(),
                    "ttft_s": 0.7,
                    "decode_tokens_s": 14.0,
                },
            ]
            self.write_jsonl(root / "confirmation.jsonl", rows)
            loaded = p2_report.load_campaign(root)
            summary = p2_report.summarize(loaded[2], ("condition", "context_bucket"))
            a = next(row for row in summary if row["condition"] == "A")
            self.assertEqual((a["attempts"], a["valid"], a["failed"]), (2, 1, 1))
            self.assertEqual(a["metrics"]["server_prompt_s"]["n"], 0)
            pairs = p2_report.paired_differences(rows)
            pair_summary = p2_report.paired_difference_summary(pairs)
            self.assertEqual(len(pairs), 2)
            self.assertEqual(pair_summary[0]["valid_pairs"], 1)
            self.assertEqual(pair_summary[0]["attempted_pairs"], 2)
            self.assertAlmostEqual(pair_summary[0]["metrics"]["ttft_s"]["median"], -0.2)
            p1 = next(row for row in pairs if row["block"] == 1)
            p2 = next(row for row in pairs if row["block"] == 2)
            self.assertAlmostEqual(p1["ttft_s_delta_B_minus_A"], -0.2)
            self.assertFalse(p2["valid_pair"])
            self.assertIsNone(p2["ttft_s_delta_B_minus_A"])
            report = p2_report.build(root, Path(tmp) / "out")
            self.assertEqual(
                report["native_server_prefill_decode_fields"],
                ["server_prompt_s", "server_predicted_s"],
            )
            first_summary = report["confirmation_by_condition_context"][0]
            self.assertEqual(first_summary["metrics"]["server_prompt_s"]["n"], 1)
            with (Path(tmp) / "out" / "requests.csv").open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fields = set(reader.fieldnames or [])
                request_csv = list(reader)
            self.assertEqual(len(request_csv), 4)
            self.assertIn("ttft_s", fields)
            self.assertNotIn("messages", fields)
            self.assertNotIn("output", fields)

    def test_build_emits_report_without_fabricating_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.campaign(Path(tmp) / "campaign")
            self.write_jsonl(root / "tuning.jsonl", [])
            self.write_jsonl(root / "startup.jsonl", [
                {"success": True, "phase": "baseline_startup", "ready_latency_s": 1.25},
                {"success": True, "phase": "tuning_startup", "ready_latency_s": 0.8},
            ])
            rows = []
            for block in (1, 2):
                for condition in ("A", "B"):
                    rows.append(
                        {
                            "valid": True,
                            "pair_id": f"confirm-{block:02d}-128",
                            "block": block,
                            "condition": condition,
                            "context_bucket": 128,
                            "prompt_sha256": hashlib.sha256(
                                f"prompt-{block}".encode()
                            ).hexdigest(),
                            "ttft_s": 1.0,
                            "decode_tokens_s": 12.0,
                        }
                    )
            self.write_jsonl(root / "confirmation.jsonl", rows)
            self.write_jsonl(
                root / "diagnostics.jsonl",
                [
                    {
                        "valid": True,
                        "phase": "first_response",
                        "content_tokens": 128,
                        "ttft_s": 2.0,
                        "e2e_s": 3.0,
                    },
                    {
                        "valid": True,
                        "phase": "warmup",
                        "content_tokens": 128,
                        "ttft_s": 1.0,
                        "e2e_s": 2.0,
                    },
                ],
            )
            out = Path(tmp) / "report"
            result = p2_report.build(root, out)
            self.assertFalse(result["telemetry"]["available"])
            self.assertEqual(result["telemetry"]["rows"], 0)
            self.assertTrue((out / "report.json").is_file())
            self.assertTrue((out / "paired-differences.csv").is_file())
            self.assertIn(
                "ausente (n=0)", (out / "report.md").read_text(encoding="utf-8")
            )
            if result["figure_status"]["matplotlib_available"]:
                self.assertTrue((out / "ttft-by-context.png").is_file())
            else:
                self.assertIn(
                    "matplotlib ausente", result["figure_status"]["skipped"][1]
                )
            self.assertFalse(result["native_server_prefill_decode_available"])
            self.assertFalse((out / "telemetry-timeseries.png").exists())
            self.assertEqual(result["initialization_readiness_duration_s"], 1.25)
            self.assertEqual(
                {r["phase"] for r in result["phase_summary"]},
                {"first_response", "warmup"},
            )

    def test_smoke_report_is_marked_non_academic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.campaign(
                Path(tmp) / "smoke", campaign_type="technical-smoke-validation-only"
            )
            self.write_jsonl(root / "tuning.jsonl", [])
            rows = []
            for block in (1, 2):
                for condition in ("A", "B"):
                    rows.append(
                        {
                            "valid": True,
                            "pair_id": f"confirm-{block:02d}-128",
                            "block": block,
                            "condition": condition,
                            "context_bucket": 128,
                            "prompt_sha256": hashlib.sha256(
                                f"prompt-{block}".encode()
                            ).hexdigest(),
                        }
                    )
            self.write_jsonl(root / "confirmation.jsonl", rows)
            out = Path(tmp) / "report"
            report = p2_report.build(root, out)
            self.assertFalse(report["academic_result"])
            self.assertIn(
                "não é resultado acadêmico",
                (out / "report.md").read_text(encoding="utf-8"),
            )

    def test_partial_telemetry_plot_pairs_each_time_with_its_own_metric(self):
        try:
            import matplotlib
        except ImportError:
            self.skipTest("matplotlib not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "campaign"
            root.mkdir()
            with (root / "telemetry.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=[
                    "monotonic_s", "cpu_util_pct", "apple_gpu_device_util_pct",
                    "apple_gpu_alloc_system_memory_bytes",
                ])
                writer.writeheader()
                writer.writerows([
                    {"monotonic_s": "100", "cpu_util_pct": "10", "apple_gpu_device_util_pct": "",
                     "apple_gpu_alloc_system_memory_bytes": "5242880000"},
                    {"monotonic_s": "101", "cpu_util_pct": "", "apple_gpu_device_util_pct": "42",
                     "apple_gpu_alloc_system_memory_bytes": ""},
                    {"monotonic_s": "102", "cpu_util_pct": "30", "apple_gpu_device_util_pct": "",
                     "apple_gpu_alloc_system_memory_bytes": "6291456000"},
                ])
            output = Path(tmp) / "figures"
            output.mkdir()
            result = p2_report.make_figures({"telemetry": {"available": True}}, output, root, [])
            self.assertIn("telemetry-timeseries.png", result["generated"])
            self.assertTrue((output / "telemetry-timeseries.png").is_file())


if __name__ == "__main__":
    unittest.main()
