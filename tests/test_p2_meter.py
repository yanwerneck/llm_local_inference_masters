import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p2_meter import measure


class _ServerState:
    active = 0
    maximum = 0
    bodies = []
    send_usage = True
    send_done = True
    single_content_chunk = False
    lock = threading.Lock()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def do_POST(self):
        self.assert_path = self.path == "/v1/chat/completions"
        if not self.assert_path:
            self.send_error(404)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with _ServerState.lock:
            _ServerState.active += 1
            _ServerState.maximum = max(_ServerState.maximum, _ServerState.active)
            _ServerState.bodies.append(body)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            chunks = (("Classificação concluída",) if _ServerState.single_content_chunk
                      else ("Class", "ificação", " concluída"))
            for content in chunks:
                chunk = {"id": "mock-id", "choices": [{"delta": {"content": content}}]}
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                self.wfile.flush()
            final = {"choices": [], "timings": {"prompt_n": 7, "prompt_ms": 2.5,
                                                    "predicted_n": 3, "predicted_ms": 5.0,
                                                    "predicted_per_second": 400.0},
                     "usage": {"prompt_tokens": 7, "completion_tokens": 3,
                               "total_tokens": 10}}
            if not _ServerState.send_usage:
                final.pop("usage")
            terminator = "data: [DONE]\n\n" if _ServerState.send_done else ""
            self.wfile.write(("data: " + json.dumps(final) + "\n\n" + terminator).encode())
            self.wfile.flush()
        finally:
            with _ServerState.lock:
                _ServerState.active -= 1
            self.close_connection = True


class P2MeterContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _ServerState.active = _ServerState.maximum = 0
        _ServerState.bodies = []
        _ServerState.send_usage = True
        _ServerState.send_done = True
        _ServerState.single_content_chunk = False

    def test_openai_sse_contract_and_request_metrics(self):
        messages = [{"role": "system", "content": "Classifique."},
                    {"role": "user", "content": "Texto."}]
        row = measure(self.url, "mock-qwen", messages, 32, request_id="p2-001")
        self.assertTrue(row["valid"], row)
        self.assertEqual(row["request_id"], "p2-001")
        self.assertEqual(row["prompt_tokens"], 7)
        self.assertEqual(row["completion_tokens"], 3)
        self.assertEqual(row["output"], "Classificação concluída")
        self.assertEqual(row["content_event_count"], 3)
        self.assertGreaterEqual(row["request_start_time"], 0)
        self.assertLessEqual(row["request_start_time"], row["first_token_time"])
        self.assertLessEqual(row["first_token_time"], row["last_token_time"])
        self.assertLessEqual(row["last_token_time"], row["request_end_time"])
        self.assertGreater(row["ttft_s"], 0)
        self.assertGreater(row["e2e_s"], row["ttft_s"])
        self.assertIsNotNone(row["decode_tokens_s"])
        self.assertIsNotNone(row["effective_tokens_s"])
        self.assertEqual(_ServerState.maximum, 1)
        body = _ServerState.bodies[0]
        self.assertEqual(body["messages"], messages)
        self.assertTrue(body["stream"])
        self.assertTrue(body["stream_options"]["include_usage"])
        self.assertIs(body["cache_prompt"], False)
        self.assertIs(body["timings_per_token"], True)
        self.assertTrue(row["stream_complete"])
        self.assertEqual(row["server_timings"]["predicted_per_second"], 400.0)

    def test_portable_mode_omits_llama_cpp_only_extensions(self):
        row = measure(self.url, "mock-qwen", [{"role": "user", "content": "x"}], 8,
                      llama_cpp_extensions=False)
        self.assertTrue(row["valid"], row)
        body = _ServerState.bodies[0]
        self.assertNotIn("cache_prompt", body)
        self.assertNotIn("timings_per_token", body)
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["top_p"], 1)

    def test_usage_absence_is_missing_not_zero(self):
        _ServerState.send_usage = False
        row = measure(self.url, "mock-qwen", [{"role": "user", "content": "x"}], 8)
        self.assertFalse(row["valid"])
        self.assertIsNone(row["completion_tokens"])
        self.assertIsNone(row["prompt_tokens"])
        self.assertIsNone(row["effective_tokens_s"])
        self.assertIn("usage", row["error"])

    def test_missing_done_is_invalid_even_with_usage(self):
        _ServerState.send_done = False
        row = measure(self.url, "mock-qwen", [{"role": "user", "content": "x"}], 8)
        self.assertFalse(row["valid"])
        self.assertFalse(row["stream_complete"])
        self.assertIsNone(row["completion_tokens"])
        self.assertIn("[DONE]", row["error"])

    def test_single_content_chunk_does_not_fabricate_decode_duration(self):
        _ServerState.single_content_chunk = True
        row = measure(self.url, "mock-qwen", [{"role": "user", "content": "x"}], 8)
        self.assertTrue(row["valid"], row)
        self.assertEqual(row["completion_tokens"], 3)
        self.assertEqual(row["content_event_count"], 1)
        self.assertIsNone(row["generation_s"])
        self.assertIsNone(row["itl_s"])
        self.assertIsNone(row["decode_tokens_s"])
        self.assertGreater(row["effective_tokens_s"], 0)


if __name__ == "__main__":
    unittest.main()
