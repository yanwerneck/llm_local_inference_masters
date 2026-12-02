from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest
from contextlib import nullcontext
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("p2_campaign", ROOT / "scripts" / "p2_campaign.py")
p2 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(p2)


class P2CampaignTests(unittest.TestCase):
    def test_prompt_is_exactly_calibrated_using_server_token_count(self):
        original = p2.http_json
        try:
            p2.http_json = lambda _url, payload, timeout=15: {"tokens": payload["content"].split()}
            prompt = p2.make_prompt("http://localhost:8080", 7, "uno dos tres ")
            self.assertEqual(len(prompt.split()), 7)
        finally:
            p2.http_json = original

    def test_candidates_change_one_parameter_only(self):
        class Args:
            total_layers = 40
            initial_layers = 999

        base = {"layers": 40, "threads": 8, "batch": 256, "ubatch": 128, "flash_attention": False}
        rows = p2.candidates(Args(), base)
        self.assertTrue(rows)
        for factor, cfg in rows:
            changed = [key for key in base if cfg[key] != base[key]]
            self.assertEqual(changed, [factor])

    def test_median_and_selection_require_three_valid_repetitions(self):
        baseline = {"layers": 40, "threads": 8, "batch": 256, "ubatch": 128, "flash_attention": False}
        candidate = {**baseline, "threads": 4}
        rows = []
        for cfg, ttft, decode in [(baseline, .9, 21), (candidate, .5, 24)]:
            for block in range(1, 4):
                for n in (128, 1024, 4096):
                    rows.append({"config": cfg, "context_bucket": n, "valid": True,
                                 "ttft_s": ttft, "decode_tokens_s": decode})
        self.assertEqual(p2.median([3, 1, 2]), 2)
        self.assertEqual(p2.choose_factor(rows, "threads", baseline, [candidate]), candidate)
        incomplete = [row for row in rows if not (row["config"] == candidate and row["context_bucket"] == 128)]
        self.assertEqual(p2.choose_factor(incomplete, "threads", baseline, [candidate]), baseline)

    def test_reads_layer_count_from_gguf_metadata_without_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.gguf"
            key = b"qwen2.block_count"
            with path.open("wb") as f:
                f.write(b"GGUF")
                f.write(struct.pack("<IQQ", 3, 0, 1))
                f.write(struct.pack("<Q", len(key)))
                f.write(key)
                f.write(struct.pack("<II", 4, 28))
            self.assertEqual(p2.read_gguf_block_count(path), 28)

    def test_campaign_layout_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            args = p2.parse_args(["--model-path", str(path / "missing.gguf"), "--server-bin", "missing-server",
                                 "--no-require-gpu", "--output", str(path / "existing")])
            args.output.mkdir()
            (args.output / "manifest.json").write_text("{}")
            with self.assertRaises(FileExistsError):
                p2.check_preflight(args)

    def test_smoke_is_explicitly_reduced(self):
        args = p2.parse_args(["--model-path", "model.gguf", "--smoke", "--no-require-gpu"])
        self.assertTrue(args.smoke)
        self.assertFalse(args.require_gpu)

    def test_cpu_quota_caps_threads_and_unlimited_uses_affinity(self):
        self.assertEqual(p2.effective_cpu_count(32, 5.1), 5)
        self.assertEqual(p2.effective_cpu_count(32, None), 32)
        self.assertEqual(p2.effective_cpu_count(32, 0.5), 1)
        self.assertEqual(p2.effective_cpu_count(4, 8.0), 4)

    def test_reads_cgroup_v2_and_v1_cpu_quota(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cpu.max").write_text("510000 100000\n")
            self.assertAlmostEqual(p2.cgroup_cpu_quota_cores(root), 5.1)
            (root / "cpu.max").write_text("max 100000\n")
            self.assertIsNone(p2.cgroup_cpu_quota_cores(root))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cpu = root / "cpu"
            cpu.mkdir()
            (cpu / "cpu.cfs_quota_us").write_text("250000")
            (cpu / "cpu.cfs_period_us").write_text("100000")
            self.assertAlmostEqual(p2.cgroup_cpu_quota_cores(root), 2.5)

    def test_server_sets_generation_and_batch_threads_together(self):
        args = p2.parse_args(["--model-path", "model.gguf"])
        cfg = {"layers": 28, "threads": 5, "batch": 256, "ubatch": 128, "flash_attention": False}
        argv = p2.server_args(args, cfg)
        self.assertEqual(argv[argv.index("-t") + 1], "5")
        self.assertEqual(argv[argv.index("-tb") + 1], "5")
        self.assertEqual(argv[argv.index("--device") + 1], "CUDA0")
        self.assertEqual(argv[argv.index("-lv") + 1], "4")
        smoke = p2.parse_args(["--model-path", "model.gguf", "--smoke", "--no-require-gpu"])
        self.assertNotIn("--device", p2.server_args(smoke, cfg))

    def test_confirmation_startup_uses_its_cuda_log_when_gpu_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            log = output / "server-confirm-b1-A.log"
            log.write_text("CUDA0: NVIDIA GeForce RTX 4090\noffloaded 29/29 layers to GPU\n")
            args = p2.parse_args(["--model-path", "model.gguf", "--require-gpu"])

            class FakeTelemetry:
                def sample(self, *_args, **_kwargs):
                    return nullcontext()

            proc = object()
            rows = []
            cfg = {"layers": 999, "threads": 5, "batch": 256,
                   "ubatch": 128, "flash_attention": False}
            with patch.object(p2, "wait_ready", return_value=0.25) as wait_ready:
                row = p2.start_confirmation(args, proc, FakeTelemetry(), 1, "A", cfg,
                                            rows, output, 28)
            wait_ready.assert_called_once_with(args.url, proc, args.startup_timeout)
            self.assertTrue(row["success"])
            self.assertTrue(row["gpu_backend_verified"])
            self.assertEqual(row["offloaded_layers"], 29)
            self.assertEqual(rows, [row])
            saved = [json.loads(line) for line in (output / "startup.jsonl").read_text().splitlines()]
            self.assertEqual(saved, [row])


if __name__ == "__main__":
    unittest.main()
