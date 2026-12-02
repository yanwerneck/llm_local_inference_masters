import hashlib
import json
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from contextlib import contextmanager
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import p2_default_compare as compare


class _FakeProcess:
    pid = 12345
    returncode = None

    def poll(self):
        return None


class _FakeLog:
    def close(self):
        pass


class _FakeTelemetry:
    def __init__(self, *_args, **_kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    @contextmanager
    def sample(self, *_args, **_kwargs):
        yield


def _campaign_fixture(path, blocks=3):
    path.mkdir()
    contexts = [128, 1024, 4096]
    confirmation = []
    hashes = []
    for block in range(blocks):
        prompts = {str(context): f"fixed prompt block={block + 1} context={context}"
                   for context in contexts}
        confirmation.append(prompts)
        hashes.append({context: hashlib.sha256(prompt.encode()).hexdigest()
                       for context, prompt in prompts.items()})
    tuning = {"128": "warmup 128", "1024": "warmup 1024"}
    manifest = {"campaign": "p2-llama-local", "campaign_type": "formal-p2", "complete": True,
                "preflight": {"model_sha256": "source-hash"},
                "protocol": {"academic_result": True, "one_request_at_a_time": True,
                             "prompt_content_token_counts": contexts, "confirmation_blocks": blocks,
                             "max_new_tokens": 128},
                "confirmation_prompt_hashes": hashes,
                "prompt_hashes": {key: hashlib.sha256(value.encode()).hexdigest()
                                  for key, value in tuning.items()}}
    prompts = {"confirmation": confirmation, "tuning": tuning}
    (path / "manifest.json").write_text(json.dumps(manifest))
    (path / "prompts.json").write_text(json.dumps(prompts))
    source_rows = []
    for block_number, block_prompts in enumerate(confirmation, 1):
        for context in contexts:
            for condition in ("A", "B"):
                source_rows.append({"pair_id": f"confirm-{block_number:02d}-{context}",
                                    "block": block_number, "context_bucket": context,
                                    "condition": condition, "valid": True,
                                    "prompt_sha256": hashlib.sha256(block_prompts[str(context)].encode()).hexdigest(),
                                    "prompt_tokens": 99, "completion_tokens": 128})
    (path / "confirmation.jsonl").write_text("".join(json.dumps(row) + "\n" for row in source_rows))


def _runtime_config(path, source_model_path, source_sha256):
    runtimes = {}
    for runtime in compare.RUNTIMES:
        runtimes[runtime] = {"url": f"http://127.0.0.1:{8000 + len(runtimes)}",
                             "model": "local-model", "launch": ["dummy-server"],
                             "artifact_id": "local-model-q8", "artifact_sha256": "same-hash",
                             "source_model_path": str(source_model_path),
                             "source_model_sha256": source_sha256,
                             "weights_prepared": True}
    runtimes["ollama"]["local_model_tag"] = "local-model:latest"
    path.write_text(json.dumps({"runtimes": runtimes}))


class DefaultCompareTests(unittest.TestCase):
    def test_balanced_schedule_gives_each_runtime_each_position(self):
        first = compare.balanced_schedule(9, seed=17)
        self.assertEqual(first, compare.balanced_schedule(9, seed=17))
        for offset in (0, 3, 6):
            triplet = first[offset:offset + 3]
            for position in range(3):
                self.assertEqual({order[position] for order in triplet}, set(compare.RUNTIMES))

    def test_rejects_nondefault_runtime_tuning_flags_and_env(self):
        with tempfile.TemporaryDirectory() as temporary:
            model = Path(temporary) / "source.gguf"
            model.write_bytes(b"fixture")
            digest = hashlib.sha256(model.read_bytes()).hexdigest()
            config = {"runtimes": {name: {"url": f"http://127.0.0.1:{8000 + index}", "model": "m",
                        "launch": ["server"], "artifact_id": "artifact",
                        "source_model_path": str(model), "source_model_sha256": digest,
                        "weights_prepared": True}
                        for index, name in enumerate(compare.RUNTIMES)}}
            config["runtimes"]["ollama"]["local_model_tag"] = "m:latest"
            config["runtimes"]["llama_cpp"]["launch"].append("--ctx-size")
            with self.assertRaisesRegex(ValueError, "altera tuning"):
                compare.validate_runtime_config(config, digest)
            config["runtimes"]["llama_cpp"]["launch"] = ["server"]
            config["runtimes"]["ollama"]["env"] = {"OLLAMA_NUM_PARALLEL": "1"}
            with self.assertRaisesRegex(ValueError, "altera tuning"):
                compare.validate_runtime_config(config, digest)
            config["runtimes"]["ollama"]["env"] = {}
            config["runtimes"]["vllm"]["launch"].extend(
                ["--load-format", "gguf", "--quantization", "gguf", "--tokenizer", "/local/tokenizer"])
            self.assertEqual(set(compare.validate_runtime_config(config, digest)), set(compare.RUNTIMES))
            config["runtimes"]["llama_cpp"]["launch"].extend(["--ctx-size", "8192"])
            config["runtimes"]["ollama"]["env"]["OLLAMA_CONTEXT_LENGTH"] = "8192"
            config["runtimes"]["vllm"]["launch"].extend(["--max-model-len", "8192"])
            with self.assertRaisesRegex(ValueError, "altera tuning"):
                compare.validate_runtime_config(config, digest, "defaults")
            self.assertEqual(set(compare.validate_runtime_config(config, digest,
                                                                 "common-context-8192")),
                             set(compare.RUNTIMES))

    def test_preexisting_local_port_is_rejected(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        try:
            with self.assertRaisesRegex(RuntimeError, "preexistente"):
                compare._assert_port_free(f"http://127.0.0.1:{port}")
        finally:
            listener.close()

    def test_smoke_records_all_requests_serially_and_only_completes_full_valid_workload(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            campaign = root / "campaign"
            _campaign_fixture(campaign)
            model_path = root / "source.gguf"
            model_path.write_bytes(b"private GGUF fixture")
            source_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
            source_manifest = json.loads((campaign / "manifest.json").read_text())
            source_manifest["preflight"]["model_sha256"] = source_sha256
            (campaign / "manifest.json").write_text(json.dumps(source_manifest))
            runtimes_file = root / "runtimes.json"
            _runtime_config(runtimes_file, model_path, source_sha256)
            output = root / "output"
            seen = []

            def fake_measure(url, model, messages, max_tokens, **kwargs):
                seen.append((url, messages, max_tokens, kwargs))
                return {"request_id": kwargs["request_id"], "request_sha256": "same-load",
                        "valid": True, "prompt_tokens": 99, "completion_tokens": 128,
                        "ttft_s": .1, "generation_s": .4, "decode_tokens_s": 10,
                        "effective_tokens_s": 5, "e2e_s": 1, "output": "done"}

            with patch.object(compare, "Telemetry", _FakeTelemetry), \
                 patch.object(compare, "measure", side_effect=fake_measure), \
                 patch.object(compare, "_start_runtime", return_value=(_FakeProcess(), _FakeLog())), \
                 patch.object(compare, "_stop_runtime"), \
                 patch.object(compare, "_assert_port_free"), \
                 patch.object(compare, "host_snapshot", return_value={"gpu_rows": []}), \
                 patch.object(compare, "runtime_versions", return_value={}):
                compare.run_comparison(campaign, runtimes_file, output, blocks=3)

            rows = [json.loads(line) for line in (output / "requests.jsonl").read_text().splitlines()]
            manifest = json.loads((output / "manifest.json").read_text())
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(len(rows), 27)
            self.assertTrue(manifest["schedule_finished"])
            self.assertTrue(manifest["workload_match"])
            self.assertTrue(manifest["complete"])
            self.assertTrue(all(call[3]["llama_cpp_extensions"] is False for call in seen))
            self.assertTrue({call[2] for call in seen} >= {8, 16, 128})
            self.assertTrue(all(call[2] == 128 for call in seen
                                if call[3]["request_id"].startswith("default-")))
            self.assertTrue(all(summary["runtimes"][runtime]["coverage"] == 1 for runtime in compare.RUNTIMES))
            self.assertEqual(len(summary["pairwise_by_block_context"]), 27)
            self.assertTrue(all(row["output_at_token_cap"] for row in rows))
            self.assertEqual(len((output / "first-response.jsonl").read_text().splitlines()), 9)
            self.assertEqual(len((output / "warmup.jsonl").read_text().splitlines()), 9)

    def test_invalid_request_keeps_schedule_finished_but_not_complete(self):
        rows = [{"runtime": runtime, "block": 1, "context_bucket": 128,
                 "valid": runtime != "ollama", "prompt_tokens": 100,
                 "completion_tokens": 2, "ttft_s": .1}
                for runtime in compare.RUNTIMES]
        summary = compare.make_summary(rows, 1)
        self.assertEqual(summary["runtimes"]["ollama"]["failed"], 1)
        self.assertEqual(summary["runtimes"]["llama_cpp"]["by_context"]["128"]["metrics"]["prompt_tokens"]["median"], 100)

    def test_completion_requires_all_valid_and_identical_payload_fingerprints(self):
        rows = []
        for block in range(1, 4):
            for context in compare.CONTEXTS:
                for runtime in compare.RUNTIMES:
                    rows.append({"request_id": f"default-b{block:02d}-{context}-{runtime}",
                                 "block": block, "context_bucket": context, "runtime": runtime,
                                 "request_sha256": f"hash-{block}-{context}",
                                 "prompt_sha256": f"prompt-{block}-{context}", "valid": True,
                                 "comparability": "comparable", "input_comparable": True, "prompt_tokens": 100,
                                 "completion_tokens": 2})
        state = compare.completion_state(rows, 3)
        self.assertTrue(state["schedule_finished"])
        self.assertTrue(state["workload_match"])
        self.assertTrue(state["complete"])
        rows[0]["valid"] = False
        self.assertFalse(compare.completion_state(rows, 3)["complete"])
        rows[0]["valid"] = True
        rows[0]["request_sha256"] = "different-payload"
        self.assertFalse(compare.completion_state(rows, 3)["workload_match"])

    def test_natural_output_length_difference_keeps_ttft_pair_but_blocks_strict_deltas(self):
        rows = []
        for runtime, completion, ttft in (("llama_cpp", 128, .10), ("ollama", 96, .12), ("vllm", 128, .08)):
            rows.append({"runtime": runtime, "block": 1, "context_bucket": 128,
                         "valid": True, "input_comparable": True,
                         "prompt_tokens": 157, "completion_tokens": completion,
                         "completion_tokens_match_source": completion == 128,
                         "prompt_sha256": "same-prompt", "ttft_s": ttft,
                         "e2e_s": 2.0, "prompt_tokens_match_source": True,
                         "prompt_token_delta_vs_source_llama": 0,
                         "generation_s": 1.0, "decode_tokens_s": 127.0,
                         "effective_tokens_s": completion / 2.0})
        report = compare.make_summary(rows, 1)
        pair = next(row for row in report["pairwise_by_block_context"]
                    if row["runtime_a"] == "llama_cpp" and row["runtime_b"] == "ollama"
                    and row["context_bucket"] == 128)
        self.assertTrue(pair["input_comparable"])
        self.assertTrue(pair["output_length_discordant"])
        self.assertAlmostEqual(pair["ttft_s_delta_b_minus_a"], .02)
        self.assertIsNone(pair["e2e_s_delta_b_minus_a"])


if __name__ == "__main__":
    unittest.main()
