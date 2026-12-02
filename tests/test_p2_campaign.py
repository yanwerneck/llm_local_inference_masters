from __future__ import annotations

import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest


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


if __name__ == "__main__":
    unittest.main()
