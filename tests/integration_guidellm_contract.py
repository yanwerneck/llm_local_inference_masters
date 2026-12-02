"""Contrat real GuideLLM 0.7.4 contra Chat Completions SSE simulado.

Executar com um ambiente que tenha requirements.txt instalado. Não usa GPU.
"""
import importlib.metadata
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p2_meter import measure_batch


class State:
    active = 0
    maximum = 0
    requests = []
    prompts = [
        "P2_PROMPT_A: classifique como positivo ou negativo: Produto excelente.",
        "P2_PROMPT_B: classifique como positivo ou negativo: Serviço péssimo.",
    ]
    send_usage = True
    send_done = True
    lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with State.lock:
            State.active += 1
            State.maximum = max(State.maximum, State.active)
            State.requests.append(body)
            request_index = len(State.requests) - 1
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            # Explicitly test a role-only event before the first non-empty content.
            expected_output = "positivo" if request_index == 0 else "negativo"
            events = [
                {"id": "mock-r", "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
                {"id": "mock-r", "choices": [{"index": 0, "delta": {"content": expected_output}, "finish_reason": None}]},
                {"id": "mock-r", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                {"id": "mock-r", "choices": [], "timings": {"prompt_n": 11, "prompt_ms": 1.5,
                    "prompt_per_second": 7333.3, "predicted_n": 1, "predicted_ms": 2.0,
                    "predicted_per_second": 500.0},
                 "usage": {"prompt_tokens": 11, "completion_tokens": 1, "total_tokens": 12}},
            ]
            if not State.send_usage:
                events[-1].pop("usage")
            for event in events:
                self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
                self.wfile.flush()
            if State.send_done:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
        finally:
            with State.lock:
                State.active -= 1
            self.close_connection = True


def main():
    version = importlib.metadata.version("guidellm")
    assert version == "0.7.4", f"Esperado guidellm==0.7.4, encontrado {version}"
    State.active = State.maximum = 0
    State.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory(prefix="guidellm-contract-") as temp:
            root = Path(temp)
            report_path = root / "guidellm.json"
            dataset_path = root / "p2-prompts.jsonl"
            with dataset_path.open("w", encoding="utf-8") as dataset_file:
                for prompt in State.prompts:
                    dataset_file.write(json.dumps({"prompt": prompt, "output_tokens_count": 3},
                                                  ensure_ascii=False) + "\n")
            target = f"http://127.0.0.1:{server.server_port}"
            command = [sys.executable, "-m", "guidellm", "run",
                       "--backend", json.dumps({"kind": "openai_http", "target": target,
                           "model": "mock-model", "request_format": "/v1/chat/completions",
                           "stream": True, "validate_backend": False,
                           "extras": {"body": {"temperature": 0, "top_p": 1,
                                                 "cache_prompt": False, "timings_per_token": True}}}),
                       "--profile", json.dumps({"kind": "synchronous", "warmup": 0, "cooldown": 0}),
                       "--constraint", "kind=max_requests,count=2",
                       "--data", json.dumps({"kind": "json_file", "path": str(dataset_path),
                                             "load_kwargs": {"split": "train"}}),
                       "--data-column-mapper", json.dumps({"kind": "generative_column_mapper",
                           "column_mappings": {
                               "text_column": "prompt",
                               "output_tokens_count_column": "output_tokens_count"}}),
                       "--data-loader", "kind=pytorch,samples=2,num_workers=0,shuffle=false",
                       "--seed", "kind=static,value=42",
                       "--metrics", "kind=generative,sample_size=null,prefer_response_metrics=true",
                       "--output", f"kind=json,path={report_path}", "--disable-console"]
            proc = subprocess.run(command, text=True, capture_output=True, timeout=90)
            if proc.returncode:
                raise AssertionError(proc.stdout + "\n" + proc.stderr)
            report = json.loads(report_path.read_text())
            # Assert raw data and metrics exist, but do not assume IDs supplied by us
            # can be injected: GuideLLM creates its own per-request IDs.
            requests = []
            def visit(value):
                if isinstance(value, dict):
                    if value.get("type_") == "generative_request_stats":
                        requests.append(value)
                    for child in value.values():
                        visit(child)
                elif isinstance(value, list):
                    for child in value:
                        visit(child)
            visit(report)
            assert len(State.requests) == 2, len(State.requests)
            assert State.maximum == 1, State.maximum
            def content_text(content):
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    return "".join(item.get("text", "") for item in content if isinstance(item, dict))
                return ""
            assert [content_text(request["messages"][0]["content"])
                    for request in State.requests] == State.prompts, State.requests
            assert all(request.get("stream") is True for request in State.requests)
            # GuideLLM 0.7.4 serializes output_tokens_count as max_completion_tokens
            # (the llama.cpp API schema aliases this request field to max_tokens).
            assert all(request.get("max_completion_tokens") == 3 for request in State.requests), State.requests
            assert all("max_tokens" not in request for request in State.requests), State.requests
            assert all(request.get("cache_prompt") is False for request in State.requests), State.requests
            assert all(request.get("timings_per_token") is True for request in State.requests), State.requests
            assert all(request.get("temperature") == 0 and request.get("top_p") == 1
                       for request in State.requests), State.requests
            assert all(request.get("stream_options", {}).get("include_usage") is True for request in State.requests)
            assert len(requests) == 2, len(requests)
            for request in requests:
                assert request.get("request_id"), request
                assert request.get("request_args"), request
                assert request.get("input_metrics", {}).get("total_tokens") == 11, request
                assert request.get("output_metrics", {}).get("total_tokens") == 1, request
                assert request.get("info", {}).get("timings", {}).get("request_start") is not None, request
                assert request.get("info", {}).get("timings", {}).get("request_end") is not None, request
                # One output token has no defined inter-token interval.
                assert request.get("inter_token_latency_ms") is None, request
            # Raw GuideLLM request arguments must retain both prompt bodies so the
            # generated request IDs can be joined to source prompts after the run.
            raw_args = [request["request_args"] for request in requests]
            raw_text = " ".join(str(value) for value in raw_args)
            assert all(prompt in raw_text for prompt in State.prompts), raw_args
            assert all(request_id for request_id in (row.get("request_id") for row in requests))
            assert all("server_timings" not in request for request in requests), requests
            # Unmodified GuideLLM treats clean HTTP EOF as successful even when
            # the required SSE [DONE] sentinel was omitted after usage/content.
            State.requests = []
            State.active = State.maximum = 0
            State.send_done = False
            raw_cli = subprocess.run(command, text=True, capture_output=True, timeout=90)
            assert raw_cli.returncode == 0, raw_cli.stderr
            raw_report = json.loads(report_path.read_text())
            raw_groups = raw_report["benchmarks"][0]["requests"]
            assert len(raw_groups["successful"]) == 2 and not raw_groups["errored"], raw_groups
            State.requests = []
            State.active = State.maximum = 0
            State.send_usage = State.send_done = True
            batch = measure_batch(target, "mock-model", [
                {"request_id": "p2-a", "messages": [{"role": "user", "content": State.prompts[0]}],
                 "max_tokens": 3, "metadata": {"condition": "A"}},
                {"request_id": "p2-b", "messages": [{"role": "user", "content": State.prompts[1]}],
                 "max_tokens": 3, "metadata": {"condition": "B"}},
            ])
            assert [row["request_id"] for row in batch] == ["p2-a", "p2-b"], batch
            assert all(row["valid"] for row in batch), batch
            assert all(row["prompt_tokens"] == 11 and row["completion_tokens"] == 1 for row in batch), batch
            assert all(row["metadata"]["condition"] in {"A", "B"} for row in batch), batch
            assert State.maximum == 1, State.maximum
            # Direct HTTPX fallback retains llama.cpp native timings that
            # GuideLLM 0.7.4 request_stats drops.
            assert all(row["server_timings"]["predicted_per_second"] == 500.0
                       for row in batch), batch
            State.requests = []
            State.active = State.maximum = 0
            State.send_done = False
            truncated = measure_batch(target, "mock-model", [
                {"request_id": "truncated", "messages": [{"role": "user", "content": State.prompts[0]}],
                 "max_tokens": 3},
            ])
            assert len(truncated) == 1, truncated
            assert not truncated[0]["valid"], truncated
            assert "[DONE]" in truncated[0]["error"], truncated
            State.requests = []
            State.active = State.maximum = 0
            State.send_done = True
            State.send_usage = False
            missing_usage = measure_batch(target, "mock-model", [
                {"request_id": "no-usage", "messages": [{"role": "user", "content": State.prompts[0]}],
                 "max_tokens": 3},
            ])
            assert len(missing_usage) == 1, missing_usage
            assert not missing_usage[0]["valid"] and missing_usage[0]["prompt_tokens"] is None, missing_usage
            print("PASS: GuideLLM 0.7.4 contract reproduced; raw CLI accepted EOF without [DONE] and drops native timings. P2 HTTPX batches are serial, preserve server timings, and reject truncated SSE/missing usage.")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
