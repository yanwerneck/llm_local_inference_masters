# Código completo: referência linha a linha

Leia junto com [a explicação detalhada](codigo-explicado.md). Gerado dos arquivos reais; não é um segundo programa. Os números não pertencem ao Python.

## bench.py

SHA-256: `58d7d51cfa538cf4d7587d8d61b5af4718438b7fe185f999e0a2c4f33a1d02b2`.

| Função/classe | Linhas |
|---|---|
| `_synthetic_prompt` | 34–41 |
| `estimate_messages_tokens` | 44–55 |
| `request_sha256` | 58–60 |
| `stream_messages_request` | 63–129 |
| `stream_request` | 132–133 |
| `stream_metrics` | 136–157 |
| `run_stream_batch` | 160–178 |
| `load_conversation_fixture` | 181–194 |
| `validate_conversation_fixture_for_mode` | 197–202 |
| `fixture_messages_for_turn` | 205–219 |
| `run_conversational_batch` | 222–273 |
| `local_model_check` | 276–296 |
| `write_json` | 299–300 |
| `redact` | 303–311 |
| `capture` | 314–319 |
| `load_config` | 322–338 |
| `validate_run` | 341–354 |
| `tokenizer_digest` | 357–366 |
| `prepare_tokenizer` | 369–381 |
| `scenario_config` | 384–403 |
| `Monitor` | 406–581 |
| `percentile` | 584–590 |
| `summarize` | 593–657 |
| `requests_digest` | 660–667 |
| `turn_manifest` | 670–680 |
| `conversation_artifact` | 683–705 |
| `write_requests_csv` | 708–727 |
| `write_summary` | 730–740 |
| `run` | 743–916 |
| `positive` | 919–923 |
| `nonnegative` | 926–930 |
| `rebuild_report` | 933–947 |
| `main` | 950–1017 |
| `__init__` | 408–415 |
| `set_phase` | 417–425 |
| `start` | 427–437 |
| `log` | 439–443 |
| `kv_loop` | 445–469 |
| `loop` | 471–519 |
| `stop` | 521–532 |
| `write_telemetry_summary` | 534–581 |
| `read_rows` | 536–541 |

```text
0001 | #!/usr/bin/env python3
0002 | """Um usuário: inicialização, primeira resposta, aquecimento e GuideLLM sequencial."""
0003 | from __future__ import annotations
0004 |
0005 | import argparse
0006 | import asyncio
0007 | import csv
0008 | import hashlib
0009 | import importlib.metadata
0010 | import json
0011 | import math
0012 | import os
0013 | from pathlib import Path
0014 | import platform
0015 | import re
0016 | import subprocess
0017 | import sys
0018 | import threading
0019 | import time
0020 | from datetime import datetime, timezone
0021 | from urllib.parse import urlsplit
0022 |
0023 | from results_layout import artifact, execution_label, href, locate, prepare, runtime_root, slug
0024 |
0025 | ROOT = Path(__file__).resolve().parent
0026 | VERSION = "0.4.0"
0027 | GUIDELLM_VERSION = "0.7.4"
0028 | WORKLOADS = {"short": 256, "medium": 2048, "long": 8192}
0029 | OUTPUT_TOKENS = 128
0030 | DEFAULT_CONVERSATION_FIXTURE = ROOT / "workloads" / "conversations" / "qwen_chat_bench_v2.json"
0031 | DEFAULT_WARMUP_CONVERSATION_FIXTURE = ROOT / "workloads" / "conversations" / "qwen_chat_warmup_v1.json"
0032 |
0033 |
0034 | def _synthetic_prompt(tokenizer, target_tokens: int, seed: str | None = None) -> str:
0035 |     """Cria texto localmente; nenhuma chamada de servidor participa do relógio."""
0036 |     seed = seed or "Explique de forma objetiva este conceito para um estudante de estatística. "
0037 |     text = seed
0038 |     while len(tokenizer.encode(text, add_special_tokens=False)) < target_tokens:
0039 |         text += seed
0040 |     ids = tokenizer.encode(text, add_special_tokens=False)[:target_tokens]
0041 |     return tokenizer.decode(ids, skip_special_tokens=False)
0042 |
0043 |
0044 | def estimate_messages_tokens(tokenizer, messages) -> int:
0045 |     try:
0046 |         encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
0047 |         if hasattr(encoded, "input_ids"):
0048 |             encoded = encoded.input_ids
0049 |         elif isinstance(encoded, dict):
0050 |             encoded = encoded["input_ids"]
0051 |         if encoded and isinstance(encoded[0], (list, tuple)):
0052 |             encoded = encoded[0]
0053 |         return len(encoded)
0054 |     except Exception:
0055 |         return sum(len(tokenizer.encode(m.get("content", ""), add_special_tokens=False)) for m in messages)
0056 |
0057 |
0058 | def request_sha256(body) -> str:
0059 |     payload = {k: body.get(k) for k in ("messages", "max_tokens")}
0060 |     return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
0061 |
0062 |
0063 | def stream_messages_request(cfg, messages, timeout, secret="", max_tokens=OUTPUT_TOKENS, metadata=None):
0064 |     """Mede uma requisição SSE com ``time.perf_counter`` por requisição.
0065 |
0066 |     ``first_token_time``/``last_token_time`` são os instantes do primeiro/último
0067 |     evento SSE com conteúdo. A API OpenAI não promete um evento por token; por
0068 |     isso a resolução é a do evento de conteúdo, enquanto ``completion_tokens``
0069 |     vem exclusivamente de ``usage`` quando o servidor o fornece.
0070 |     """
0071 |     import httpx
0072 |     body = {"model": cfg["model"], "messages": messages,
0073 |             "temperature": 0, "top_p": 1, "max_tokens": max_tokens,
0074 |             "stream": True, "stream_options": {"include_usage": True}}
0075 |     headers = {"Authorization": f"Bearer {secret}"} if secret else {}
0076 |     client = httpx.Client(timeout=timeout, headers=headers, follow_redirects=False)
0077 |     started = time.perf_counter()
0078 |     first = last = None
0079 |     chunks = 0
0080 |     content = ""
0081 |     usage = None
0082 |     stream_complete = False
0083 |     with client:
0084 |         with client.stream("POST", cfg["base_url"] + "/v1/chat/completions", json=body) as response:
0085 |             response.raise_for_status()
0086 |             if "text/event-stream" not in response.headers.get("content-type", ""):
0087 |                 raise ValueError("A API não respondeu com SSE.")
0088 |             for line in response.iter_lines():
0089 |                 if not line.startswith("data:"):
0090 |                     continue
0091 |                 value = line[5:].strip()
0092 |                 if value == "[DONE]":
0093 |                     stream_complete = True
0094 |                     break
0095 |                 event = json.loads(value)
0096 |                 if "error" in event:
0097 |                     raise ValueError(f"Erro no stream: {event['error']}")
0098 |                 if event.get("usage"):
0099 |                     usage = event["usage"]
0100 |                 text = "".join(c.get("delta", {}).get("content") or "" for c in event.get("choices", []))
0101 |                 if text:
0102 |                     now = time.perf_counter()
0103 |                     first = first or now
0104 |                     last = now
0105 |                     chunks += 1
0106 |                     content += text
0107 |     ended = time.perf_counter()
0108 |     e2e = ended - started
0109 |     metrics = stream_metrics(started, first, last, ended, usage)
0110 |     complete_tokens = metrics["completion_tokens"]
0111 |     prompt_tokens = metrics["prompt_tokens"]
0112 |     valid = (stream_complete and prompt_tokens is not None and prompt_tokens > 0
0113 |              and complete_tokens is not None and complete_tokens > 0 and chunks > 0)
0114 |     validation_error = None
0115 |     if not stream_complete:
0116 |         validation_error = "SSE terminou sem evento [DONE]"
0117 |     elif prompt_tokens is None or complete_tokens is None:
0118 |         validation_error = "usage com contagens positivas de prompt/completion ausente"
0119 |     elif chunks == 0:
0120 |         validation_error = "nenhum conteúdo de geração SSE observado"
0121 |     metadata = dict(metadata or {})
0122 |     if "history_tokens_estimate" in metadata:
0123 |         metadata["history_tokens"] = metrics["prompt_tokens"] if metrics["prompt_tokens"] is not None else metadata["history_tokens_estimate"]
0124 |     return {**metrics,
0125 |             "valid": valid, "validation_error": validation_error,
0126 |             "stream_content_event_count": chunks, "output": content, "usage_observed": usage is not None,
0127 |             "stream_complete": stream_complete,
0128 |             "request_sha256": request_sha256(body),
0129 |             "request_args": json.dumps({"body": body}, ensure_ascii=False), **metadata}
0130 |
0131 |
0132 | def stream_request(cfg, prompt, timeout, secret=""):
0133 |     return stream_messages_request(cfg, [{"role": "user", "content": prompt}], timeout, secret)
0134 |
0135 |
0136 | def stream_metrics(request_start_time, first_token_time, last_token_time, request_end_time, usage):
0137 |     """Calcula métricas exclusivamente de timestamps monotônicos do cliente."""
0138 |     usage = usage if isinstance(usage, dict) else {}
0139 |     completion = usage.get("completion_tokens") if type(usage.get("completion_tokens")) is int else None
0140 |     prompt_tokens = usage.get("prompt_tokens") if type(usage.get("prompt_tokens")) is int else None
0141 |     total = usage.get("total_tokens") if type(usage.get("total_tokens")) is int else None
0142 |     ttft = first_token_time - request_start_time if first_token_time is not None else None
0143 |     e2e = request_end_time - request_start_time
0144 |     generation = (last_token_time - first_token_time) if first_token_time is not None and last_token_time is not None and completion is not None and completion > 1 else None
0145 |     inter = generation / (completion - 1) if generation is not None else None
0146 |     # generation spans N-1 intervals (first content through last content).
0147 |     decode = ((completion - 1) / generation
0148 |               if completion is not None and completion > 1 and generation and generation > 0 else None)
0149 |     effective = completion / e2e if completion is not None and e2e > 0 else None
0150 |     return {"request_start_time": request_start_time, "first_token_time": first_token_time,
0151 |             "request_end_time": request_end_time, "time_to_first_token_seconds": ttft,
0152 |             "generation_time_seconds": generation, "end_to_end_latency_seconds": e2e,
0153 |             "completion_tokens": completion, "prompt_tokens": prompt_tokens, "total_tokens": total,
0154 |             "decode_tokens_per_second": decode, "end_to_end_tokens_per_second": effective,
0155 |             "inter_token_latency_seconds": inter, "time_to_first_token_ms": ttft * 1000 if ttft is not None else None,
0156 |             "request_latency": e2e, "inter_token_latency_ms": inter * 1000 if inter is not None else None,
0157 |             "output_tokens": completion, "decode_tokens_s": decode, "effective_tokens_s": effective}
0158 |
0159 |
0160 | def run_stream_batch(cfg, tokenizer, scenario, count, timeout, secret="", warmup=False):
0161 |     seed = ("Esta é uma requisição descartável de aquecimento. Explique de forma objetiva "
0162 |             "um conceito operacional de inferência local. ") if warmup else None
0163 |     prompt = _synthetic_prompt(tokenizer, WORKLOADS[scenario], seed)
0164 |     successful, errored = [], []
0165 |     for index in range(count):
0166 |         try:
0167 |             row = stream_request(cfg, prompt, timeout, secret)
0168 |             row.update({"mode": "independent", "request_id": f"{scenario}-independent-{index+1}"})
0169 |             if row.get("valid"):
0170 |                 row["status"] = "successful"
0171 |                 successful.append(row)
0172 |             else:
0173 |                 row.update({"status": "errored", "error": row.get("validation_error")})
0174 |                 errored.append(row)
0175 |         except Exception as exc:
0176 |             errored.append({"status": "errored", "mode": "independent",
0177 |                             "request_id": f"{scenario}-independent-{index+1}", "error": str(exc)})
0178 |     return {"benchmarks": [{"requests": {"successful": successful, "errored": errored, "incomplete": []}}]}
0179 |
0180 |
0181 | def load_conversation_fixture(path):
0182 |     path = Path(path)
0183 |     data = json.loads(path.read_text(encoding="utf-8"))
0184 |     if not isinstance(data.get("system"), str) or not data["system"].strip():
0185 |         raise ValueError("Fixture conversacional precisa de campo system textual nao vazio.")
0186 |     if not isinstance(data.get("turns"), list) or not data["turns"]:
0187 |         raise ValueError("Fixture conversacional precisa de lista nao vazia em turns.")
0188 |     for index, turn in enumerate(data["turns"], 1):
0189 |         if not isinstance(turn, dict) or not isinstance(turn.get("user"), str) or not turn["user"].strip():
0190 |             raise ValueError(f"Turno {index} do fixture precisa de user textual.")
0191 |         if "assistant" in turn and (not isinstance(turn["assistant"], str) or not turn["assistant"].strip()):
0192 |             raise ValueError(f"Turno {index} do fixture tem assistant vazio/invalido.")
0193 |     digest = hashlib.sha256(path.read_bytes()).hexdigest()
0194 |     return {"path": str(path), "sha256": digest, "data": data}
0195 |
0196 |
0197 | def validate_conversation_fixture_for_mode(fixture, loop_mode, turns):
0198 |     if loop_mode == "replay":
0199 |         missing = [index for index, turn in enumerate(fixture["data"]["turns"], 1)
0200 |                    if "assistant" not in turn]
0201 |         if missing:
0202 |             raise ValueError(f"--mode replay exige assistant fixo em cada turno usado do fixture; ausente em: {missing}.")
0203 |
0204 |
0205 | def fixture_messages_for_turn(fixture, turn_index, prior_assistant_outputs, loop_mode):
0206 |     data = fixture["data"]
0207 |     messages = []
0208 |     if data.get("system"):
0209 |         messages.append({"role": "system", "content": data["system"]})
0210 |     for index, turn in enumerate(data["turns"][:turn_index], 1):
0211 |         messages.append({"role": "user", "content": turn["user"]})
0212 |         if index < turn_index:
0213 |             if loop_mode == "closed-loop":
0214 |                 messages.append({"role": "assistant", "content": prior_assistant_outputs[index - 1]})
0215 |             else:
0216 |                 if "assistant" not in turn:
0217 |                     raise ValueError("--mode replay exige assistant fixo nos turnos anteriores do fixture.")
0218 |                 messages.append({"role": "assistant", "content": turn["assistant"]})
0219 |     return messages
0220 |
0221 |
0222 | def run_conversational_batch(cfg, tokenizer, scenario, conversations, turns, timeout, secret="", fixture=None, loop_mode="closed-loop"):
0223 |     if fixture is None:
0224 |         fixture = load_conversation_fixture(DEFAULT_CONVERSATION_FIXTURE)
0225 |     if turns > len(fixture["data"]["turns"]):
0226 |         raise ValueError(f"--conversation-turns={turns} excede turnos disponiveis no fixture ({len(fixture['data']['turns'])}).")
0227 |     validate_conversation_fixture_for_mode(fixture, loop_mode, turns)
0228 |     target = WORKLOADS[scenario]
0229 |     successful, errored = [], []
0230 |     available_turns = max(1, len(fixture["data"]["turns"]) - turns + 1)
0231 |     if turns == 1 and scenario.startswith("ctx"):
0232 |         fitting_turns = []
0233 |         for candidate in range(1, available_turns + 1):
0234 |             candidate_messages = fixture_messages_for_turn(fixture, candidate, [], loop_mode)
0235 |             if estimate_messages_tokens(tokenizer, candidate_messages) <= target:
0236 |                 fitting_turns.append(candidate)
0237 |         if not fitting_turns:
0238 |             raise ValueError(f"Nenhum turno da fixture cabe em ctx{target} tokens.")
0239 |         available_turns = len(fitting_turns)
0240 |     else:
0241 |         fitting_turns = list(range(1, available_turns + 1))
0242 |     for conversation_index in range(1, conversations + 1):
0243 |         assistant_outputs = []
0244 |         # Com turns=1, percorremos a fixture em vez de repetir sempre a primeira
0245 |         # pergunta. Cada request continua sendo uma conversa nova e determinística,
0246 |         # mas pode carregar um histórico de tamanho diferente.
0247 |         if turns == 1:
0248 |             final_turn = fitting_turns[(conversation_index - 1) % available_turns]
0249 |         else:
0250 |             final_turn = turns
0251 |         for turn_index in range(final_turn - turns + 1, final_turn + 1):
0252 |             messages = fixture_messages_for_turn(fixture, turn_index, assistant_outputs, loop_mode)
0253 |             estimate = estimate_messages_tokens(tokenizer, messages)
0254 |             metadata = {"mode": loop_mode, "conversation_index": conversation_index,
0255 |                         "fixture_sha256": fixture["sha256"],
0256 |                         "fixture_name": fixture["data"].get("name"),
0257 |                         "turn_index": turn_index, "history_tokens_estimate": estimate,
0258 |                         "target_history_tokens": target, "messages_count": len(messages),
0259 |                         "request_id": f"{scenario}-c{conversation_index}-t{turn_index}"}
0260 |             try:
0261 |                 row = stream_messages_request(cfg, messages, timeout, secret, metadata=metadata)
0262 |                 if row.get("valid"):
0263 |                     row["status"] = "successful"
0264 |                     successful.append(row)
0265 |                     assistant_outputs.append(row.get("output") or "")
0266 |                 else:
0267 |                     errored.append({**row, "status": "errored", **metadata,
0268 |                                     "error": row.get("validation_error")})
0269 |                     break
0270 |             except Exception as exc:
0271 |                 errored.append({"status": "errored", **metadata, "history_tokens": estimate, "error": str(exc)})
0272 |                 break
0273 |     return {"benchmarks": [{"requests": {"successful": successful, "errored": errored, "incomplete": []}}]}
0274 |
0275 |
0276 | def local_model_check(value):
0277 |     """Checa presença, não lê pesos nem aquece o page cache deliberadamente."""
0278 |     path = Path(value).expanduser().resolve()
0279 |     if path.is_file():
0280 |         if path.suffix not in {".safetensors", ".gguf", ".bin", ".pt", ".pth"} and not path.name.startswith("sha256-"):
0281 |             raise ValueError("Informe um arquivo de pesos (não configuração/texto) ou blob sha256- do Ollama.")
0282 |         files = [path]
0283 |     elif path.is_dir():
0284 |         files = [f for f in path.rglob("*") if f.is_file() and f.suffix in {".safetensors", ".gguf", ".bin", ".pt", ".pth"}]
0285 |         for index in path.glob("*.index.json"):
0286 |             data = json.loads(index.read_text())
0287 |             missing = [name for name in set(data.get("weight_map", {}).values()) if not (path / name).is_file()]
0288 |             if missing:
0289 |                 raise ValueError(f"Shards ausentes: {missing}")
0290 |     else:
0291 |         files = []
0292 |     if not files or any(f.stat().st_size == 0 for f in files):
0293 |         raise ValueError("Pesos locais ausentes/vazios. Prepare o modelo antes do benchmark; downloads não são permitidos na medição.")
0294 |     return {"policy": "Pesos locais obrigatórios; download excluído do protocolo.", "path": str(path),
0295 |             "files": len(files), "bytes": sum(f.stat().st_size for f in files),
0296 |             "validation": "presença/tamanho e shards declarados; não verifica conteúdo, SSD físico ou vínculo com API"}
0297 |
0298 |
0299 | def write_json(path, data):
0300 |     Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
0301 |
0302 |
0303 | def redact(value, secret):
0304 |     if isinstance(value, dict):
0305 |         return {k: ("[REDACTED]" if k.lower() in {"api_key", "authorization"} else redact(v, secret))
0306 |                 for k, v in value.items()}
0307 |     if isinstance(value, list):
0308 |         return [redact(v, secret) for v in value]
0309 |     if isinstance(value, str) and secret:
0310 |         return value.replace(secret, "[REDACTED]")
0311 |     return value
0312 |
0313 |
0314 | def capture(command):
0315 |     try:
0316 |         proc = subprocess.run(command, capture_output=True, text=True, timeout=15)
0317 |         return {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}
0318 |     except (OSError, subprocess.TimeoutExpired) as exc:
0319 |         return {"unavailable": str(exc)}
0320 |
0321 |
0322 | def load_config(path):
0323 |     cfg = json.loads(Path(path).read_text(encoding="utf-8"))
0324 |     required = {"runtime", "base_url", "model", "tokenizer", "context_window", "cache_policy",
0325 |                 "runtime_version", "model_artifact", "server_command", "notes"}
0326 |     if set(cfg) != required:
0327 |         raise ValueError(f"Campos da configuração devem ser exatamente: {sorted(required)}")
0328 |     if any(not isinstance(cfg[k], str) or not cfg[k].strip() for k in required - {"context_window"}):
0329 |         raise ValueError("Os campos textuais da configuração devem estar preenchidos.")
0330 |     if type(cfg["context_window"]) is not int or cfg["context_window"] < 512:
0331 |         raise ValueError("context_window deve ser um inteiro >= 512.")
0332 |     url = urlsplit(cfg["base_url"])
0333 |     if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password or url.query or url.fragment:
0334 |         raise ValueError("URL inválida: use http(s), sem credenciais, query ou fragmento.")
0335 |     if url.path not in {"", "/", "/v1", "/v1/"}:
0336 |         raise ValueError("Use a raiz do servidor (ex.: http://127.0.0.1:8000), sem endpoint.")
0337 |     cfg["base_url"] = f"{url.scheme}://{url.netloc}"
0338 |     return cfg
0339 |
0340 |
0341 | def validate_run(cfg, scenarios, smoke):
0342 |     for scenario in scenarios:
0343 |         # Margem para o template; o servidor continua sendo a autoridade final.
0344 |         needed = WORKLOADS[scenario] + OUTPUT_TOKENS + 256
0345 |         if cfg["context_window"] < needed:
0346 |             raise ValueError(f"{scenario} precisa de contexto declarado >= {needed}; "
0347 |                              "altere o servidor e depois o JSON, ou retire esse cenário.")
0348 |     if not smoke:
0349 |         if any("PREENCHER" in cfg[k] or "SUBSTITUA" in cfg[k]
0350 |                for k in ("model", "runtime_version", "model_artifact", "server_command")):
0351 |             raise ValueError("Preencha modelo, versão, artefato e comando antes da medição formal; --smoke permite rascunhos.")
0352 |         if cfg["cache_policy"] == "runtime-default-unverified":
0353 |             raise ValueError("Registre cache_policy após verificar o servidor. Ex.: disabled-confirmed ou enabled-recorded. "
0354 |                              "O script NÃO altera nem comprova a política de cache.")
0355 |
0356 |
0357 | def tokenizer_digest(path):
0358 |     path = Path(path)
0359 |     if not path.is_dir() or not (path / "tokenizer_config.json").exists():
0360 |         raise ValueError("Tokenizer local ausente. Execute: python bench.py prepare-tokenizer")
0361 |     hashes = {}
0362 |     for file in sorted(path.rglob("*")):
0363 |         if file.is_file() and not file.name.startswith("."):
0364 |             hashes[str(file.relative_to(path))] = hashlib.sha256(file.read_bytes()).hexdigest()
0365 |     digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
0366 |     return {"sha256": digest, "files": hashes}
0367 |
0368 |
0369 | def prepare_tokenizer(args):
0370 |     from huggingface_hub import HfApi
0371 |     from transformers import AutoTokenizer
0372 |     path = Path(args.output)
0373 |     if path.exists():
0374 |         raise ValueError(f"{path} já existe; não será sobrescrito. Use outro --output.")
0375 |     revision = HfApi().model_info(args.model, revision=args.revision).sha
0376 |     tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision, trust_remote_code=False)
0377 |     path.mkdir(parents=True)
0378 |     tokenizer.save_pretrained(path)
0379 |     write_json(path / "source.json", {"model": args.model, "revision": revision})
0380 |     print(f"Tokenizer salvo em {path}; revisão {revision}. Não foram baixados pesos.")
0381 |     print("Compartilhe esta pasta com o grupo para usar os mesmos arquivos.")
0382 |
0383 |
0384 | def scenario_config(cfg, name, count, seed, secret, timeout):
0385 |     return {
0386 |         "spec": {
0387 |             "backend": {"kind": "openai_http", "target": cfg["base_url"], "model": cfg["model"],
0388 |                         "request_format": "/v1/chat/completions", "stream": True,
0389 |                         "validate_backend": False, "verify": True, "follow_redirects": False,
0390 |                         "timeout": timeout, "api_key": secret or None,
0391 |                         "extras": {"body": {"temperature": 0, "top_p": 1}}},
0392 |             "profile": {"kind": "synchronous", "warmup": 0, "cooldown": 0},
0393 |             "constraints": [{"kind": "max_requests", "count": count}, {"kind": "max_errors", "count": 1}],
0394 |             "tokenizer": {"kind": "huggingface_auto", "model": str(Path(cfg["tokenizer"]).resolve()),
0395 |                           "load_kwargs": {"local_files_only": True, "trust_remote_code": False}},
0396 |             "data": [{"kind": "synthetic_text", "prompt_tokens": WORKLOADS[name],
0397 |                       "output_tokens": OUTPUT_TOKENS}],
0398 |             "data_loader": {"kind": "pytorch", "samples": count, "num_workers": 0, "shuffle": False},
0399 |             "seed": {"kind": "static", "value": seed},
0400 |             "metrics": {"kind": "generative", "sample_size": None, "prefer_response_metrics": True},
0401 |             "outputs": [],
0402 |         }
0403 |     }
0404 |
0405 |
0406 | class Monitor:
0407 |     """Amostragem contínua e marcação de fases; não é um profiler PCIe."""
0408 |     def __init__(self, output, cfg=None, secret="", collect_kv=False):
0409 |         self.output = Path(output)
0410 |         self.stop_event = threading.Event()
0411 |         self.thread = None
0412 |         self.phase = "setup"
0413 |         self.cfg, self.secret, self.collect_kv = cfg, secret, collect_kv
0414 |         self.kv_thread = None
0415 |         self.started_monotonic = None
0416 |
0417 |     def set_phase(self, phase, event=None):
0418 |         self.phase = phase
0419 |         utc = datetime.now(timezone.utc).isoformat()
0420 |         elapsed = (time.monotonic() - self.started_monotonic) if self.started_monotonic else 0.0
0421 |         self.log(f"[telemetria] utc={utc} decorrido={elapsed:.3f}s fase={phase} evento={event or 'phase_change'}")
0422 |         if hasattr(self, "events_handle"):
0423 |             writer = csv.writer(self.events_handle)
0424 |             writer.writerow([utc, time.monotonic(), elapsed, phase, event or "phase_change"])
0425 |             self.events_handle.flush()
0426 |
0427 |     def start(self):
0428 |         self.started_monotonic = time.monotonic()
0429 |         self.telemetry_handle = artifact(self.output, "telemetry.log").open("a", encoding="utf-8")
0430 |         self.events_handle = artifact(self.output, "events.csv").open("w", newline="", encoding="utf-8")
0431 |         csv.writer(self.events_handle).writerow(["utc", "monotonic_s", "elapsed_s", "phase", "event"])
0432 |         self.set_phase(self.phase, "monitor_started")
0433 |         self.thread = threading.Thread(target=self.loop, daemon=True)
0434 |         self.thread.start()
0435 |         if self.collect_kv:
0436 |             self.kv_thread = threading.Thread(target=self.kv_loop, daemon=True)
0437 |             self.kv_thread.start()
0438 |
0439 |     def log(self, message):
0440 |         print(message, flush=True)
0441 |         if hasattr(self, "telemetry_handle"):
0442 |             self.telemetry_handle.write(message + "\n")
0443 |             self.telemetry_handle.flush()
0444 |
0445 |     def kv_loop(self):
0446 |         import httpx
0447 |         headers = {"Authorization": f"Bearer {self.secret}"} if self.secret else {}
0448 |         pattern = re.compile(r'^(vllm:(?:kv_cache_usage_perc|gpu_cache_usage_perc))(\{[^}]*\})?\s+([0-9.eE+\-]+)(?:\s|$)')
0449 |         with artifact(self.output, "kv-cache.csv").open("w", newline="") as handle, httpx.Client(timeout=1, headers=headers, follow_redirects=False) as client:
0450 |             writer = csv.writer(handle)
0451 |             writer.writerow(["utc", "elapsed_s", "phase", "series", "fraction"])
0452 |             while not self.stop_event.is_set():
0453 |                 phase = self.phase
0454 |                 try:
0455 |                     response = client.get(self.cfg["base_url"] + "/metrics")
0456 |                     response.raise_for_status()
0457 |                     matches = [m for line in response.text.splitlines() if (m := pattern.match(line))]
0458 |                     modern = any(m[1] == "vllm:kv_cache_usage_perc" for m in matches)
0459 |                     for m in matches:
0460 |                         if modern and m[1] != "vllm:kv_cache_usage_perc":
0461 |                             continue
0462 |                         value = float(m[3])
0463 |                         if math.isfinite(value) and 0 <= value <= 1:
0464 |                             writer.writerow([datetime.now(timezone.utc).isoformat(), time.monotonic() - self.started_monotonic,
0465 |                                              phase, redact(m[1] + (m[2] or ""), self.secret), value])
0466 |                     handle.flush()
0467 |                 except (httpx.HTTPError, ValueError):
0468 |                     pass  # Serveur inicializando/endpoint ausente: nunca inventar zeros.
0469 |                 self.stop_event.wait(1)
0470 |
0471 |     def loop(self):
0472 |         try:
0473 |             import psutil
0474 |         except ImportError:
0475 |             psutil = None
0476 |         with artifact(self.output, "gpu.csv").open("w", newline="", encoding="utf-8") as handle, \
0477 |              artifact(self.output, "system.csv").open("w", newline="", encoding="utf-8") as system_handle:
0478 |             writer = csv.writer(handle)
0479 |             writer.writerow(["utc", "elapsed_s", "sample_index", "phase", "index", "name", "used_mib", "total_mib", "used_gib", "total_gib",
0480 |                              "vram_used_pct", "gpu_util_pct", "memory_util_pct", "temperature_c", "power_w"])
0481 |             system_writer = csv.writer(system_handle)
0482 |             system_writer.writerow(["utc", "elapsed_s", "sample_index", "phase", "cpu_util_pct", "ram_used_mib", "ram_available_mib", "ram_total_mib",
0483 |                                     "load1", "root_disk_used_mib", "root_disk_free_mib", "disk_read_bytes", "disk_write_bytes"])
0484 |             if psutil:
0485 |                 psutil.cpu_percent(interval=None)
0486 |             sample_number = 0
0487 |             while not self.stop_event.is_set():
0488 |                 sample_number += 1
0489 |                 phase = self.phase
0490 |                 utc = datetime.now(timezone.utc).isoformat()
0491 |                 result = capture(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,utilization.memory,temperature.gpu,power.draw",
0492 |                                   "--format=csv,noheader,nounits"])
0493 |                 if result.get("returncode") != 0:
0494 |                     write_json(artifact(self.output, "gpu-unavailable.json"), result)
0495 |                 else:
0496 |                     gpu_rows = list(csv.reader(result["stdout"].splitlines(), skipinitialspace=True))
0497 |                     for row in gpu_rows:
0498 |                         used_mib, total_mib = float(row[2]), float(row[3])
0499 |                         vram_pct = (100 * used_mib / total_mib) if total_mib else None
0500 |                         writer.writerow([utc, time.monotonic() - self.started_monotonic, sample_number, phase, row[0], row[1], row[2], row[3],
0501 |                                          used_mib / 1024, total_mib / 1024, vram_pct, *row[4:]])
0502 |                     if sample_number == 1 or sample_number % 10 == 0:
0503 |                         compact = "; ".join(f"GPU{row[0]} VRAM={float(row[2]) / 1024:.2f}/{float(row[3]) / 1024:.2f} GiB "
0504 |                                              f"ocupada={100 * float(row[2]) / float(row[3]):.1f}% "
0505 |                                              f"atividade_gpu={row[4]}% atividade_leitura_escrita_memoria={row[5]}%" for row in gpu_rows)
0506 |                         elapsed = time.monotonic() - self.started_monotonic
0507 |                         utc_log = datetime.now(timezone.utc).isoformat()
0508 |                         self.log(f"[telemetria] utc={utc_log} decorrido={elapsed:.3f}s fase={phase} {compact or 'GPU sem amostra'}")
0509 |                 handle.flush()
0510 |                 if psutil:
0511 |                     vm = psutil.virtual_memory()
0512 |                     du = psutil.disk_usage(str(self.output.anchor or "/"))
0513 |                     io = psutil.disk_io_counters()
0514 |                     system_writer.writerow([utc, time.monotonic() - self.started_monotonic, sample_number, phase, psutil.cpu_percent(interval=None), vm.used / 1048576,
0515 |                                              vm.available / 1048576, vm.total / 1048576, os.getloadavg()[0],
0516 |                                              du.used / 1048576, du.free / 1048576,
0517 |                                              getattr(io, "read_bytes", None), getattr(io, "write_bytes", None)])
0518 |                     system_handle.flush()
0519 |                 self.stop_event.wait(1)
0520 |
0521 |     def stop(self):
0522 |         self.stop_event.set()
0523 |         if self.thread:
0524 |             self.thread.join(timeout=17)
0525 |         if self.kv_thread:
0526 |             self.kv_thread.join(timeout=3)
0527 |         self.set_phase("stopped", "monitor_stopped")
0528 |         if hasattr(self, "events_handle"):
0529 |             self.events_handle.close()
0530 |         if hasattr(self, "telemetry_handle"):
0531 |             self.telemetry_handle.close()
0532 |         self.write_telemetry_summary()
0533 |
0534 |     def write_telemetry_summary(self):
0535 |         """Agrega telemetria por fase para relacionar picos com eventos do benchmark."""
0536 |         def read_rows(name):
0537 |             path = locate(self.output, name)
0538 |             if not path.exists():
0539 |                 return []
0540 |             with path.open() as handle:
0541 |                 return list(csv.DictReader(handle))
0542 |         sources = {"gpu": read_rows("gpu.csv"), "system": read_rows("system.csv"), "kv": read_rows("kv-cache.csv")}
0543 |         # Arquivo de entrada simples para gráficos: uma observação por linha,
0544 |         # com UTC, tempo desde o início do monitor e fase experimental.
0545 |         if sources["gpu"]:
0546 |             import shutil
0547 |             shutil.copyfile(artifact(self.output, "gpu.csv"), artifact(self.output, "telemetry-timeseries.csv"))
0548 |         phases = sorted({r.get("phase") for rows in sources.values() for r in rows if r.get("phase")})
0549 |         output = {"definition": "Amostras observadas por fase; não são bytes nem tempos de transferência PCIe.", "phases": {}}
0550 |         for phase in phases:
0551 |             entry = {"gpu_samples": 0, "system_samples": 0, "kv_samples": 0}
0552 |             grows = [r for r in sources["gpu"] if r.get("phase") == phase]
0553 |             for key in ("used_mib", "total_mib", "used_gib", "total_gib", "vram_used_pct", "gpu_util_pct", "memory_util_pct", "temperature_c", "power_w"):
0554 |                 vals = []
0555 |                 for r in grows:
0556 |                     try: vals.append(float(r[key]))
0557 |                     except (ValueError, TypeError, KeyError): pass
0558 |                 entry[f"gpu_{key}_mean"] = sum(vals) / len(vals) if vals else None
0559 |                 entry[f"gpu_{key}_max"] = max(vals) if vals else None
0560 |                 if key in {"used_mib", "used_gib", "vram_used_pct"}:
0561 |                     entry[f"gpu_{key}_min"] = min(vals) if vals else None
0562 |             entry["gpu_samples"] = len(grows)
0563 |             srows = [r for r in sources["system"] if r.get("phase") == phase]
0564 |             for key in ("cpu_util_pct", "ram_used_mib", "ram_available_mib", "root_disk_used_mib", "root_disk_free_mib"):
0565 |                 vals = []
0566 |                 for r in srows:
0567 |                     try: vals.append(float(r[key]))
0568 |                     except (ValueError, TypeError, KeyError): pass
0569 |                 entry[f"{key}_mean"] = sum(vals) / len(vals) if vals else None
0570 |                 entry[f"{key}_max"] = max(vals) if vals else None
0571 |             entry["system_samples"] = len(srows)
0572 |             krows = [r for r in sources["kv"] if r.get("phase") == phase]
0573 |             vals = []
0574 |             for r in krows:
0575 |                 try: vals.append(float(r["fraction"]) * 100)
0576 |                 except (ValueError, TypeError, KeyError): pass
0577 |             entry["kv_occupancy_pct_mean"] = sum(vals) / len(vals) if vals else None
0578 |             entry["kv_occupancy_pct_max"] = max(vals) if vals else None
0579 |             entry["kv_samples"] = len(vals)
0580 |             output["phases"][phase] = entry
0581 |         write_json(artifact(self.output, "telemetry-summary.json"), output)
0582 |
0583 |
0584 | def percentile(values, q):
0585 |     values = sorted(v for v in values if v is not None and math.isfinite(v))
0586 |     if not values:
0587 |         return None
0588 |     pos = (len(values) - 1) * q
0589 |     lo, hi = math.floor(pos), math.ceil(pos)
0590 |     return values[lo] + (values[hi] - values[lo]) * (pos - lo)
0591 |
0592 |
0593 | def summarize(report):
0594 |     """Métricas por requisição, sem misturar warmup ou erros com sucessos."""
0595 |     benchmarks = report["benchmarks"]
0596 |     if len(benchmarks) != 1:
0597 |         raise ValueError("Esperado exatamente um benchmark sequencial.")
0598 |     requests = benchmarks[0]["requests"]
0599 |     from reporting import derived
0600 |     good = [{**r, **derived(r)} for r in requests["successful"]]
0601 |     result = {
0602 |         "successful_request_count": len(good),
0603 |         "errored_request_count": len(requests["errored"]),
0604 |         "incomplete_request_count": len(requests["incomplete"]),
0605 |     }
0606 |     # Os nomes são deliberadamente longos: summary.json é um artefato de
0607 |     # análise, e não uma API em que economizar alguns bytes melhora algo.
0608 |     metrics = {
0609 |         "request_first_token_latency_milliseconds": "time_to_first_token_ms",
0610 |         "request_latency_seconds": "request_latency",
0611 |         "within_response_next_token_latency_milliseconds": "inter_token_latency_ms",
0612 |         "output_completion_token_count": "output_tokens",
0613 |         "input_prompt_token_count": "prompt_tokens",
0614 |         "decode_generation_tokens_per_second": "decode_tokens_s",
0615 |         "effective_output_tokens_per_second": "effective_tokens_s",
0616 |     }
0617 |     for label, key in metrics.items():
0618 |         vals = [r.get(key) for r in good]
0619 |         result[label + "_sample_count"] = sum(v is not None for v in vals)
0620 |         result[label + "_p50"] = percentile(vals, .5)
0621 |         result[label + "_p95"] = percentile(vals, .95)
0622 |         result[label + "_p99"] = percentile(vals, .99)
0623 |     # Nomes canônicos para a comparação entre runtimes. Os campos históricos
0624 |     # acima permanecem para compatibilidade com relatórios já gerados.
0625 |     ttft = [r.get("time_to_first_token_ms") for r in good]
0626 |     tokens_s = [r.get("decode_tokens_s") for r in good]
0627 |     result["time_to_first_token_milliseconds_sample_count"] = sum(v is not None for v in ttft)
0628 |     result["tokens_per_second_sample_count"] = sum(v is not None for v in tokens_s)
0629 |     for suffix, q in (("p50", .50), ("p95", .95), ("p99", .99)):
0630 |         result[f"time_to_first_token_milliseconds_{suffix}"] = percentile(ttft, q)
0631 |         result[f"tokens_per_second_{suffix}"] = percentile(tokens_s, q)
0632 |     for label, key in {
0633 |         "time_to_first_token_seconds": "time_to_first_token_seconds",
0634 |         "generation_time_seconds": "generation_time_seconds",
0635 |         "end_to_end_latency_seconds": "end_to_end_latency_seconds",
0636 |         "decode_tokens_per_second": "decode_tokens_per_second",
0637 |         "end_to_end_tokens_per_second": "end_to_end_tokens_per_second",
0638 |     }.items():
0639 |         values = [r.get(key) for r in good]
0640 |         result[label + "_sample_count"] = sum(v is not None for v in values)
0641 |         result[label + "_p50"] = percentile(values, .50)
0642 |         result[label + "_p95"] = percentile(values, .95)
0643 |         result[label + "_p99"] = percentile(values, .99)
0644 |     result["metric_definitions"] = {
0645 |         "Time To First Token": "milissegundos entre o envio da requisição e o primeiro token/conteúdo observado; há um valor por requisição.",
0646 |         "Tokens/s": "tokens de saída por segundo durante o decode, calculado por requisição a partir do intervalo entre tokens; não inclui TTFT.",
0647 |     }
0648 |     result["requests_sha256"] = requests_digest(report)
0649 |     turns = sorted({r.get("turn_index") for r in good if r.get("turn_index") is not None})
0650 |     result["turn_indices"] = turns
0651 |     result["history_tokens_by_turn"] = [{"turn_index": turn,
0652 |                                          "history_tokens_p50": percentile([r.get("history_tokens") for r in good if r.get("turn_index") == turn], .50),
0653 |                                          "history_tokens_p95": percentile([r.get("history_tokens") for r in good if r.get("turn_index") == turn], .95)}
0654 |                                         for turn in turns]
0655 |     result["percentiles_are_exploratory"] = len(good) < 100
0656 |     result["percentile_definition"] = "Empirical linear interpolation over successful requests in this phase/scenario/repetition block."
0657 |     return result
0658 |
0659 |
0660 | def requests_digest(report):
0661 |     # O hash exclui aliases do modelo e chaves: apenas carga de entrada e limite de saída.
0662 |     bodies = []
0663 |     for row in report["benchmarks"][0]["requests"]["successful"]:
0664 |         args = json.loads(row["request_args"])
0665 |         body = args.get("body", {})
0666 |         bodies.append({k: body.get(k) for k in ("messages", "max_tokens")})
0667 |     return hashlib.sha256(json.dumps(bodies, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
0668 |
0669 |
0670 | def turn_manifest(report):
0671 |     rows = report["benchmarks"][0]["requests"]["successful"]
0672 |     turns = []
0673 |     for row in rows:
0674 |         turns.append({"request_id": row.get("request_id"), "conversation_index": row.get("conversation_index"),
0675 |                       "turn_index": row.get("turn_index"), "mode": row.get("mode"),
0676 |                       "fixture_sha256": row.get("fixture_sha256"), "history_tokens": row.get("history_tokens"),
0677 |                       "history_tokens_estimate": row.get("history_tokens_estimate"),
0678 |                       "prompt_tokens": row.get("prompt_tokens"), "total_tokens": row.get("total_tokens"),
0679 |                       "request_sha256": row.get("request_sha256")})
0680 |     return turns
0681 |
0682 |
0683 | def conversation_artifact(report, fixture=None):
0684 |     requests = report["benchmarks"][0]["requests"]
0685 |     rows = []
0686 |     for status in ("successful", "errored", "incomplete"):
0687 |         for row in requests[status]:
0688 |             body = {}
0689 |             if row.get("request_args"):
0690 |                 body = json.loads(row["request_args"]).get("body", {})
0691 |             rows.append({"status": status, "request_id": row.get("request_id"),
0692 |                          "conversation_index": row.get("conversation_index"),
0693 |                          "turn_index": row.get("turn_index"), "mode": row.get("mode"),
0694 |                          "messages": body.get("messages"),
0695 |                          "assistant_output": row.get("output") if status == "successful" else None,
0696 |                          "error": row.get("error") if status != "successful" else None,
0697 |                          "request_sha256": row.get("request_sha256"),
0698 |                          "history_tokens": row.get("history_tokens"),
0699 |                          "history_tokens_estimate": row.get("history_tokens_estimate")})
0700 |     artifact = {"mode": rows[0].get("mode") if rows else None, "turns": rows}
0701 |     if fixture:
0702 |         artifact["fixture"] = {"path": fixture["path"], "sha256": fixture["sha256"],
0703 |                                "name": fixture["data"].get("name"),
0704 |                                "version": fixture["data"].get("version")}
0705 |     return artifact
0706 |
0707 |
0708 | def write_requests_csv(path, report):
0709 |     """Amostras individuais para análise no R/Python, incluindo status de erro."""
0710 |     from reporting import derived
0711 |     fields = ["status", "error", "mode", "request_id", "conversation_index", "turn_index",
0712 |               "fixture_name", "fixture_sha256",
0713 |               "history_tokens", "history_tokens_estimate", "target_history_tokens", "messages_count",
0714 |               "request_sha256", "request_start_time", "first_token_time", "request_end_time",
0715 |               "time_to_first_token_seconds", "generation_time_seconds", "end_to_end_latency_seconds",
0716 |               "completion_tokens", "prompt_tokens", "total_tokens", "decode_tokens_per_second",
0717 |               "end_to_end_tokens_per_second", "inter_token_latency_seconds", "request_latency",
0718 |               "time_to_first_token_ms", "inter_token_latency_ms", "output_tokens", "decode_tokens_s", "effective_tokens_s",
0719 |               "context_start_tokens", "context_end_tokens", "context_band"]
0720 |     with Path(path).open("w", newline="", encoding="utf-8") as handle:
0721 |         writer = csv.DictWriter(handle, fieldnames=fields)
0722 |         writer.writeheader()
0723 |         for status in ("successful", "errored", "incomplete"):
0724 |             for row in report["benchmarks"][0]["requests"][status]:
0725 |                 if status == "successful":
0726 |                     row = {**row, **derived(row)}
0727 |                 writer.writerow({"status": status, **{key: row.get(key) for key in fields[1:]}})
0728 |
0729 |
0730 | def write_summary(output, rows):
0731 |     from reporting import render
0732 |     write_json(artifact(output, "summary.json"), rows)
0733 |     if not rows:
0734 |         render(output, rows)
0735 |         return
0736 |     with artifact(output, "summary.csv").open("w", newline="", encoding="utf-8") as handle:
0737 |         writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
0738 |         writer.writeheader()
0739 |         writer.writerows(rows)
0740 |     render(output, rows)
0741 |
0742 |
0743 | def run(args):
0744 |     import fcntl
0745 |     from lifecycle import DEFAULT_PROMPT, Launch, lifecycle_report, timed_request, wait_models
0746 |     if importlib.metadata.version("guidellm") != GUIDELLM_VERSION:
0747 |         raise ValueError(f"Este projeto exige guidellm=={GUIDELLM_VERSION}; reinstale requirements.txt.")
0748 |     cfg = load_config(args.config)
0749 |     validate_run(cfg, args.scenarios, args.smoke)
0750 |     availability = local_model_check(args.local_model_path)
0751 |     availability["kv_bytes_per_token"] = args.kv_bytes_per_token
0752 |     availability["launch_hf_offline"] = bool(args.launch)
0753 |     digest = tokenizer_digest(cfg["tokenizer"])
0754 |     from transformers import AutoTokenizer
0755 |     measurement_tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"], local_files_only=True, trust_remote_code=False)
0756 |     count, repetitions = (3, 1) if args.smoke else (args.requests, args.repetitions)
0757 |     secret = os.environ.get("BENCH_API_KEY", "")
0758 |     prompt = Path(args.first_prompt_file).read_text(encoding="utf-8") if args.first_prompt_file else DEFAULT_PROMPT
0759 |     if not prompt.strip():
0760 |         raise ValueError("O prompt inicial não pode estar vazio.")
0761 |     conversation_mode = args.mode in {"closed-loop", "replay"}
0762 |     if not conversation_mode and args.conversation_turns != 1:
0763 |         raise ValueError("--conversation-turns só pode ser maior que 1 com --mode closed-loop ou --mode replay.")
0764 |     conversation_fixture = load_conversation_fixture(args.conversation_fixture) if conversation_mode else None
0765 |     warmup_conversation_fixture = load_conversation_fixture(args.warmup_conversation_fixture) if conversation_mode else None
0766 |     if conversation_fixture:
0767 |         validate_conversation_fixture_for_mode(conversation_fixture, args.mode, args.conversation_turns)
0768 |     base = Path(args.results)
0769 |     base.mkdir(parents=True, exist_ok=True)
0770 |     with (base / ".benchmark.lock").open("a") as lock:
0771 |         try:
0772 |             fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
0773 |         except BlockingIOError:
0774 |             raise ValueError("Já existe um benchmark usando esta pasta results. Não execute dois ao mesmo tempo.") from None
0775 |         stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
0776 |         label = execution_label(smoke=args.smoke, scenarios=args.scenarios,
0777 |                                 input_tokens=args.input_tokens, result_name=args.result_name)
0778 |         output = runtime_root(base, cfg["runtime"], stamp, label)
0779 |         prepare(output)
0780 |         manifest = {"project_version": VERSION, "guidellm_version": GUIDELLM_VERSION, "started_utc": stamp,
0781 |                     "results_layout": "runtime/timestamp/human-name/{html,json,csv,logs,text}",
0782 |                     "result_name": label, "runtime_directory": slug(cfg["runtime"]),
0783 |                     "config": cfg, "tokenizer": digest, "smoke": args.smoke, "requests": count,
0784 |                     "repetitions": repetitions, "warmup_requests_per_case": args.warmup,
0785 |                     "scenarios": args.scenarios, "seed": args.seed, "profile": "synchronous",
0786 |                     "mode": args.mode, "conversation_turns": args.conversation_turns,
0787 |                     "conversation_fixture": {"path": conversation_fixture["path"], "sha256": conversation_fixture["sha256"],
0788 |                                              "name": conversation_fixture["data"].get("name"),
0789 |                                              "version": conversation_fixture["data"].get("version")} if conversation_fixture else None,
0790 |                     "warmup_conversation_fixture": {"path": warmup_conversation_fixture["path"],
0791 |                                                      "sha256": warmup_conversation_fixture["sha256"],
0792 |                                                      "name": warmup_conversation_fixture["data"].get("name"),
0793 |                                                      "version": warmup_conversation_fixture["data"].get("version")} if warmup_conversation_fixture else None,
0794 |                     "conversation_first_request": "first-request.json is a separate single-turn lifecycle probe; closed-loop/replay measured histories start empty per conversation and per block",
0795 |                     "blocks": [],
0796 |                     "model_availability": availability,
0797 |                     "guidellm_compat": "0.7.4 bounded drain of real late completion updates (5s); no request retry",
0798 |                     "telemetry": {"gpu_source": "local nvidia-smi", "system_source": "psutil host CPU/RAM/disk counters",
0799 |                                   "event_source": "events.csv phase markers", "kv_metrics_requested": args.collect_kv_metrics,
0800 |                                   "sampling": "approximately 1 Hz; not per-token; PCIe copy time is not directly measured"},
0801 |                     "python": sys.version, "platform": platform.platform(),
0802 |                     "git": capture(["git", "rev-parse", "HEAD"]), "status": "running"}
0803 |         write_json(artifact(output, "manifest.json"), redact(manifest, secret))
0804 |         write_json(artifact(output, "client-packages.json"), {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()})
0805 |         write_json(artifact(output, "gpu-before.json"), capture(["nvidia-smi"]))
0806 |         monitor, rows = Monitor(output, cfg, secret, args.collect_kv_metrics), []
0807 |         launch, origin, cleanup_error = None, None, None
0808 |         lifecycle = {"mode": "new-process" if args.launch else "existing-server-state-unknown",
0809 |                      "status": "running", "initial_state_note": args.initial_state,
0810 |                      "startup_timeout_s": args.startup_timeout}
0811 |         print(f"Resultados: {output.resolve()}", flush=True)
0812 |         try:
0813 |             monitor.start()
0814 |             if args.launch:
0815 |                 launch = Launch(cfg, args.launch, output, args.launch_extra_args, args.launch_executable)
0816 |                 lifecycle["argv"] = redact(launch.argv, secret)
0817 |                 monitor.set_phase("process_startup")
0818 |                 origin = launch.start()
0819 |                 lifecycle["pid"] = launch.process.pid
0820 |             lifecycle_report(output, redact(lifecycle, secret))
0821 |             monitor.set_phase("server_readiness")
0822 |             lifecycle["readiness"] = wait_models(cfg, secret, args.startup_timeout, launch)
0823 |             lifecycle_report(output, redact(lifecycle, secret))
0824 |             monitor.set_phase("first_request")
0825 |             print("Primeiro POST: medição da primeira resposta (nenhuma geração prévia enviada pelo cliente).", flush=True)
0826 |             lifecycle["first_request"] = timed_request(cfg, secret, args.timeout, prompt,
0827 |                                                        artifact(output, "first-request.json"), origin)
0828 |             lifecycle_report(output, redact(lifecycle, secret))
0829 |             for rep in range(repetitions):
0830 |                 # Rotação balanceia parcialmente a posição dos cenários entre repetições.
0831 |                 names = args.scenarios[rep % len(args.scenarios):] + args.scenarios[:rep % len(args.scenarios)]
0832 |                 for name in names:
0833 |                     for phase, n in (("warmup", args.warmup), ("measure", count)):
0834 |                         if not n:
0835 |                             continue
0836 |                         seed = args.seed + rep * 100 + list(WORKLOADS).index(name)
0837 |                         if phase == "warmup":
0838 |                             seed += 1_000_000
0839 |                         prefix = f"r{rep+1}-{name}-{phase}"
0840 |                         monitor.set_phase(prefix)
0841 |                         config = scenario_config(cfg, name, n, seed, secret, args.timeout)
0842 |                         config["mode"] = args.mode
0843 |                         active_fixture = warmup_conversation_fixture if phase == "warmup" else conversation_fixture
0844 |                         if conversation_mode:
0845 |                             config["conversation_turns"] = args.conversation_turns
0846 |                             config["conversation_fixture_sha256"] = active_fixture["sha256"]
0847 |                             config["spec_note"] = "Warmup usa fixture separada; medição usa fixture replay versionada com perguntas variadas e histórico determinístico."
0848 |                         write_json(artifact(output, f"{prefix}-config.json"), redact(config, secret))
0849 |                         expected = n * args.conversation_turns if conversation_mode else n
0850 |                         unit = "conversas" if conversation_mode else "requisições"
0851 |                         print(f"{prefix}: {n} {unit}, uma chamada por vez", flush=True)
0852 |                         if conversation_mode:
0853 |                             report = run_conversational_batch(cfg, measurement_tokenizer, name, n, args.conversation_turns,
0854 |                                                               args.timeout, secret, active_fixture, args.mode)
0855 |                         else:
0856 |                             report = run_stream_batch(cfg, measurement_tokenizer, name, n, args.timeout, secret,
0857 |                                                       warmup=phase == "warmup")
0858 |                         raw = redact(report, secret)
0859 |                         write_json(artifact(output, f"{prefix}.json"), raw)
0860 |                         turns = turn_manifest(raw) if conversation_mode else []
0861 |                         conversation_file = None
0862 |                         if conversation_mode:
0863 |                             write_json(artifact(output, f"{prefix}-turns.json"), turns)
0864 |                             conversation_file = f"{prefix}-conversation.json"
0865 |                             write_json(artifact(output, conversation_file), conversation_artifact(raw, conversation_fixture))
0866 |                         write_requests_csv(artifact(output, f"{prefix}-requests.csv"), raw)
0867 |                         summary = summarize(raw)
0868 |                         summary["expected"] = expected
0869 |                         summary["missing_request_count"] = max(0, expected - sum(summary[k] for k in ("successful_request_count", "errored_request_count", "incomplete_request_count")))
0870 |                         manifest["blocks"].append({"prefix": prefix, "mode": args.mode, "phase": phase,
0871 |                                                    "scenario": name, "repetition": rep+1,
0872 |                                                    "conversations": n if conversation_mode else None,
0873 |                                                    "conversation_turns": args.conversation_turns if conversation_mode else None,
0874 |                                                    "expected_requests": expected,
0875 |                                                    "requests_sha256": summary["requests_sha256"],
0876 |                                                    "conversation_artifact": conversation_file,
0877 |                                                    "turns": turns if conversation_mode else None})
0878 |                         write_json(artifact(output, "manifest.json"), redact(manifest, secret))
0879 |                         rows.append({"runtime": cfg["runtime"], "model": cfg["model"],
0880 |                                      "cache_policy": cfg["cache_policy"], "tokenizer_sha256": digest["sha256"],
0881 |                                      "mode": args.mode, "phase": phase, "scenario": name, "repetition": rep+1, **summary})
0882 |                         write_summary(output, rows)
0883 |                         if summary["successful_request_count"] != expected or summary["errored_request_count"] or summary["incomplete_request_count"]:
0884 |                             raise RuntimeError(f"{prefix}: requisições falharam ou execução incompleta. Veja o JSON; não compare como sucesso.")
0885 |             monitor.set_phase("warm_reference")
0886 |             lifecycle["warm_reference"] = timed_request(cfg, secret, args.timeout, prompt,
0887 |                                                          artifact(output, "warm-reference.json"))
0888 |             manifest["status"] = lifecycle["status"] = "complete"
0889 |         except BaseException as exc:
0890 |             manifest["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
0891 |             manifest["error"] = redact(str(exc), secret)
0892 |             lifecycle["status"] = manifest["status"]
0893 |             lifecycle["error"] = manifest["error"]
0894 |             raise
0895 |         finally:
0896 |             for key, filename in (("first_request", "first-request.json"), ("warm_reference", "warm-reference.json")):
0897 |                 if artifact(output, filename).exists():
0898 |                     lifecycle[key] = json.loads(artifact(output, filename).read_text(encoding="utf-8"))
0899 |             if launch is not None:
0900 |                 monitor.set_phase("server_shutdown")
0901 |                 try:
0902 |                     launch.close()
0903 |                     lifecycle["server_cleanup"] = "stopped owned process group only"
0904 |                 except Exception as exc:
0905 |                     cleanup_error = redact(str(exc), secret)
0906 |                     lifecycle["server_cleanup_error"] = cleanup_error
0907 |                     lifecycle["status"] = manifest["status"] = "failed"
0908 |             lifecycle_report(output, redact(lifecycle, secret))
0909 |             monitor.stop()
0910 |             manifest["ended_utc"] = datetime.now(timezone.utc).isoformat()
0911 |             write_json(artifact(output, "manifest.json"), redact(manifest, secret))
0912 |             write_json(artifact(output, "gpu-after.json"), capture(["nvidia-smi"]))
0913 |             write_summary(output, rows)
0914 |         if cleanup_error:
0915 |             raise RuntimeError(f"Falha ao encerrar processo criado: {cleanup_error}. Confira o PID no lifecycle.json.")
0916 |         print(f"Concluído. Abra {artifact(output, 'lifecycle.html')} e {artifact(output, 'summary.html')}")
0917 |
0918 |
0919 | def positive(value):
0920 |     number = int(value)
0921 |     if number <= 0:
0922 |         raise argparse.ArgumentTypeError("Use um inteiro positivo.")
0923 |     return number
0924 |
0925 |
0926 | def nonnegative(value):
0927 |     number = int(value)
0928 |     if number < 0:
0929 |         raise argparse.ArgumentTypeError("Use zero ou um inteiro positivo.")
0930 |     return number
0931 |
0932 |
0933 | def rebuild_report(args):
0934 |     """Atualiza apenas derivados, preservando relatórios brutos e manifesto original."""
0935 |     output = Path(args.output)
0936 |     rows = json.loads(locate(output, "summary.json").read_text())
0937 |     manifest = json.loads(locate(output, "manifest.json").read_text())
0938 |     for row in rows:
0939 |         prefix = f"r{row['repetition']}-{row['scenario']}-{row['phase']}"
0940 |         raw = json.loads(locate(output, f"{prefix}.json").read_text())
0941 |         row.update(summarize(raw))
0942 |         expected = manifest.get("warmup_requests_per_case") if row["phase"] == "warmup" else manifest.get("requests")
0943 |         row["expected"] = expected
0944 |         row["missing_request_count"] = max(0, expected - sum(row[k] for k in ("successful_request_count", "errored_request_count", "incomplete_request_count"))) if expected is not None else None
0945 |         write_requests_csv(artifact(output, f"{prefix}-requests.csv"), raw)
0946 |     write_summary(output, rows)
0947 |     print(f"Relatório atualizado: {artifact(output, 'summary.html')}; dados brutos preservados.")
0948 |
0949 |
0950 | def main():
0951 |     parser = argparse.ArgumentParser(description=__doc__)
0952 |     commands = parser.add_subparsers(dest="command", required=True)
0953 |     report = commands.add_parser("report", help="Regenera derivados de uma execução existente, sem nova inferência.")
0954 |     report.add_argument("--output", required=True)
0955 |     report.set_defaults(func=rebuild_report)
0956 |     prep = commands.add_parser("prepare-tokenizer", help="Baixa apenas tokenizer; fixa revisão e guarda origem.")
0957 |     prep.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
0958 |     prep.add_argument("--revision", default="main")
0959 |     prep.add_argument("--output", default="tokenizer")
0960 |     prep.set_defaults(func=prepare_tokenizer)
0961 |     cmd = commands.add_parser("run", help="Mede primeiro acesso, aquecimento e GuideLLM; lançamento do servidor é opcional.")
0962 |     cmd.add_argument("--config", required=True)
0963 |     cmd.add_argument("--local-model-path", required=True, help="Pesos já no SSD: pasta HF, arquivo GGUF ou blob local do Ollama. Não baixa arquivos.")
0964 |     cmd.add_argument("--collect-kv-metrics", action="store_true", help="Amostra /metrics do vLLM (~1 Hz); ocupação do pool KV, não bytes.")
0965 |     cmd.add_argument("--kv-bytes-per-token", type=positive, help="Opcional: bytes de KV lógico por token, calculados para arquitetura/dtype reais. Estimativa, não VRAM medida.")
0966 |     cmd.add_argument("--input-tokens", nargs="+", type=positive, help="Substitui --scenarios por uma grade de comprimentos sintéticos, ex.: 256 512 1024 2048 3072.")
0967 |     cmd.add_argument("--scenarios", nargs="+", choices=list(WORKLOADS), default=["short", "medium", "long"])
0968 |     cmd.add_argument("--requests", type=positive, default=50, help="Requisições de medição por cenário e repetição; replay percorre perguntas distintas da fixture.")
0969 |     cmd.add_argument("--repetitions", type=positive, default=1)
0970 |     cmd.add_argument("--warmup", type=nonnegative, default=3)
0971 |     cmd.add_argument("--mode", choices=["independent", "closed-loop", "replay"], default="replay",
0972 |                      help="independent preserva uma requisição sem histórico; closed-loop acumula respostas reais; replay usa assistant fixo do fixture.")
0973 |     cmd.add_argument("--conversation-turns", type=positive, default=1,
0974 |                      help="Turnos por conversa em --mode closed-loop ou replay; cada turno envia o histórico completo.")
0975 |     cmd.add_argument("--conversation-fixture", default=str(DEFAULT_CONVERSATION_FIXTURE),
0976 |                      help="Fixture JSON versionado com system e lista fixa de user turns; replay tambem exige assistant nos turnos anteriores.")
0977 |     cmd.add_argument("--warmup-conversation-fixture", default=str(DEFAULT_WARMUP_CONVERSATION_FIXTURE),
0978 |                      help="Fixture separada para warmup; nunca é usada na medição formal.")
0979 |     cmd.add_argument("--seed", type=positive, default=42)
0980 |     cmd.add_argument("--timeout", type=positive, default=300)
0981 |     cmd.add_argument("--results", default="results")
0982 |     cmd.add_argument("--result-name", help="Nome humano da execução na pasta timestamp; sem isso é derivado do modo/cenário.")
0983 |     cmd.add_argument("--smoke", action="store_true", help="3 medições e 1 repetição; não vale como resultado final.")
0984 |     cmd.add_argument("--launch", help="Arquivo JSON com argv para iniciar um runtime LOCAL; encerra só esse processo ao final.")
0985 |     cmd.add_argument("--launch-extra-args", nargs="*", default=[],
0986 |                      help="Argumentos experimentais acrescentados ao argv do launch, sem editar o JSON; registrados no lifecycle.")
0987 |     cmd.add_argument("--launch-executable", help="Substitui argv[0] do launch pelo executável resolvido no ambiente do runtime.")
0988 |     cmd.add_argument("--launch-extra-args-json", default="[]", help="Array JSON de argumentos do runtime, preservando flags e espaços.")
0989 |     cmd.add_argument("--startup-timeout", type=positive, default=1800, help="Limite da espera pela API com --launch, em segundos.")
0990 |     cmd.add_argument("--first-prompt-file", help="Texto UTF-8 para a primeira requisição e referência final; default: pergunta sobre RAM/VRAM.")
0991 |     cmd.add_argument("--initial-state", default="weights local; OS/compilation caches not controlled", help="Descreva SSD e caches existentes; apenas registra, não limpa.")
0992 |     cmd.set_defaults(func=run)
0993 |     args = parser.parse_args()
0994 |     if hasattr(args, "launch_extra_args_json"):
0995 |         extra = json.loads(args.launch_extra_args_json)
0996 |         if not isinstance(extra, list) or any(not isinstance(x, str) for x in extra):
0997 |             parser.error("--launch-extra-args-json deve ser array de strings")
0998 |         args.launch_extra_args.extend(extra)
0999 |     if getattr(args, "input_tokens", None):
1000 |         if len(set(args.input_tokens)) != len(args.input_tokens):
1001 |             parser.error("Não repita comprimentos em --input-tokens.")
1002 |         args.scenarios = []
1003 |         for size in args.input_tokens:
1004 |             name = f"ctx{size}"
1005 |             WORKLOADS[name] = size
1006 |             args.scenarios.append(name)
1007 |     if hasattr(args, "scenarios") and len(set(args.scenarios)) != len(args.scenarios):
1008 |         parser.error("Não repita cenários na lista.")
1009 |     try:
1010 |         args.func(args)
1011 |     except KeyboardInterrupt:
1012 |         print("Interrompido; resultados já concluídos foram preservados.", file=sys.stderr)
1013 |         return 130
1014 |     except Exception as exc:
1015 |         print(f"ERRO: {redact(str(exc), os.environ.get('BENCH_API_KEY', ''))}", file=sys.stderr)
1016 |         return 1
1017 |     return 0
1018 |
1019 |
1020 | if __name__ == "__main__":
1021 |     raise SystemExit(main())
```

## lifecycle.py

SHA-256: `5dd1ec843edcda5e82ab4f348790c99156e42431aaaa7ee072f94f76e6639df9`.

| Função/classe | Linhas |
|---|---|
| `Launch` | 25–93 |
| `wait_models` | 96–137 |
| `timed_request` | 140–241 |
| `lifecycle_report` | 244–259 |
| `__init__` | 26–43 |
| `start` | 45–64 |
| `close` | 66–93 |

```text
0001 | """Cronometria de inicialização/primeiro stream, fora das fases GuideLLM.
0002 |
0003 | Nenhum POST de inferência é enviado antes da primeira requisição medida.
0004 | O lançamento é opt-in e usa argv sem shell. Só o processo criado é encerrado.
0005 | """
0006 | import json
0007 | import os
0008 | from pathlib import Path
0009 |
0010 | from results_layout import artifact, href, prepare
0011 | import signal
0012 | import socket
0013 | import subprocess
0014 | import time
0015 | from urllib.parse import urlsplit
0016 |
0017 | import httpx
0018 |
0019 | DEFAULT_PROMPT = (
0020 |     "Explique para um estudante de estatística a diferença entre memória RAM e VRAM. "
0021 |     "Inclua um exemplo de uso de um chatbot e conclua com um resumo em três itens."
0022 | )
0023 |
0024 |
0025 | class Launch:
0026 |     def __init__(self, cfg, command_file, output, extra_args=None, executable=None):
0027 |         url = urlsplit(cfg["base_url"])
0028 |         if url.hostname not in {"127.0.0.1", "localhost", "::1"}:
0029 |             raise ValueError("--launch só aceita servidor local (localhost).")
0030 |         self.host, self.port = url.hostname, url.port or (443 if url.scheme == "https" else 80)
0031 |         self.argv = json.loads(Path(command_file).read_text(encoding="utf-8"))
0032 |         if not isinstance(self.argv, list) or not self.argv or any(not isinstance(x, str) or not x for x in self.argv):
0033 |             raise ValueError("O arquivo --launch deve conter um array JSON não vazio de strings (argv).")
0034 |         if executable:
0035 |             self.argv[0] = executable
0036 |         if extra_args:
0037 |             if any(not isinstance(x, str) or not x for x in extra_args):
0038 |                 raise ValueError("--launch-extra-args aceita somente strings não vazias.")
0039 |             self.argv.extend(extra_args)
0040 |         self.output = Path(output)
0041 |         self.process = None
0042 |         self.log = None
0043 |         self.started = None
0044 |
0045 |     def start(self):
0046 |         # Não interrompe servidores existentes nem tenta tomar uma porta ocupada.
0047 |         try:
0048 |             connection = socket.create_connection((self.host, self.port), timeout=1)
0049 |         except OSError:
0050 |             pass
0051 |         else:
0052 |             connection.close()
0053 |             raise ValueError("A porta já está em uso. Pare o seu servidor manualmente antes de usar --launch.")
0054 |         prepare(self.output)
0055 |         self.log = artifact(self.output, "server.log").open("w", encoding="utf-8")
0056 |         self.started = time.perf_counter()
0057 |         try:
0058 |             self.process = subprocess.Popen(self.argv, stdout=self.log, stderr=subprocess.STDOUT,
0059 |                                             start_new_session=True, shell=False,
0060 |                                             env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
0061 |         except BaseException:
0062 |             self.log.close()
0063 |             raise
0064 |         return self.started
0065 |
0066 |     def close(self):
0067 |         """Encerra exclusivamente o grupo criado por este objeto, inclusive filhos."""
0068 |         if self.process is not None and self.process.poll() is None:
0069 |             try:
0070 |                 os.killpg(self.process.pid, signal.SIGTERM)
0071 |             except ProcessLookupError:
0072 |                 pass
0073 |             try:
0074 |                 self.process.wait(timeout=20)
0075 |             except subprocess.TimeoutExpired:
0076 |                 os.killpg(self.process.pid, signal.SIGKILL)
0077 |                 self.process.wait(timeout=5)
0078 |             # Alguns workers podem sobreviver ao encerramento do processo líder.
0079 |             try:
0080 |                 os.killpg(self.process.pid, signal.SIGKILL)
0081 |             except ProcessLookupError:
0082 |                 pass
0083 |         elif self.process is not None:
0084 |             # O líder pode ter falhado, mas workers/servidor podem ainda
0085 |             # estar no mesmo grupo. Tenta limpar o grupo sem falhar se ele já
0086 |             # tiver desaparecido.
0087 |             try:
0088 |                 os.killpg(self.process.pid, signal.SIGKILL)
0089 |             except ProcessLookupError:
0090 |                 pass
0091 |         if self.log is not None:
0092 |             self.log.close()
0093 |             self.log = None
0094 |
0095 |
0096 | def wait_models(cfg, secret, timeout, launch=None):
0097 |     """Apenas GET. Modelo listado não comprova que seus pesos estão na GPU."""
0098 |     headers = {"Authorization": f"Bearer {secret}"} if secret else {}
0099 |     started = time.perf_counter()
0100 |     probes, last, next_update = 0, None, started + 15
0101 |     with httpx.Client(timeout=2, headers=headers, follow_redirects=False) as client:
0102 |         while True:
0103 |             probes += 1
0104 |             if launch is not None and launch.process.poll() is not None:
0105 |                 raise RuntimeError(f"Servidor encerrou antes de ficar disponível (exit={launch.process.returncode}). Veja server.log.")
0106 |             try:
0107 |                 response = client.get(cfg["base_url"] + "/v1/models")
0108 |                 if response.status_code in {401, 403}:
0109 |                     raise ValueError("API recusou autenticação; confira BENCH_API_KEY.")
0110 |                 response.raise_for_status()
0111 |                 models = [m["id"] for m in response.json().get("data", [])]
0112 |                 expected = cfg["model"]
0113 |                 accepted = {expected}
0114 |                 if cfg.get("runtime") == "ollama" and ":" not in expected:
0115 |                     accepted.add(expected + ":latest")
0116 |                 if accepted.intersection(models):
0117 |                     observed = time.perf_counter()
0118 |                     return {"models": models, "get_probes": probes,
0119 |                             "wait_wall_s": observed - started,
0120 |                             "process_to_api_observed_s": observed - launch.started if launch else None,
0121 |                             "criterion": "GET /v1/models retornou o ID; não é prova de pesos residentes"}
0122 |                 last = f"API respondeu, mas modelo esperado={expected!r}; disponíveis={models!r}"
0123 |                 if models:
0124 |                     raise RuntimeError(last + ". Confira --alias/--served-model-name e config.model.")
0125 |             except (httpx.HTTPError, json.JSONDecodeError, KeyError, TypeError) as exc:
0126 |                 last = str(exc)
0127 |             elapsed = time.perf_counter() - started
0128 |             if not launch or elapsed >= timeout:
0129 |                 raise RuntimeError(f"API/modelo não disponível após {elapsed:.1f}s: {last}")
0130 |             if time.perf_counter() >= next_update:
0131 |                 print(f"[inicialização] runtime={cfg.get('runtime', 'não informado')} "
0132 |                       f"PID={launch.process.pid if launch else 'externo'} decorrido={elapsed:.1f}s "
0133 |                       f"limite={timeout}s; verificando GET {cfg['base_url']}/v1/models "
0134 |                       f"para modelo={cfg['model']!r}; última observação: {last}. "
0135 |                       f"Log do servidor: {artifact(launch.output, 'server.log') if launch else 'externo'}", flush=True)
0136 |                 next_update = time.perf_counter() + 15
0137 |             time.sleep(min(.5, max(0, timeout - elapsed)))
0138 |
0139 |
0140 | def timed_request(cfg, secret, timeout, prompt, output, process_origin=None):
0141 |     """Primeiro POST é simultaneamente medição e validação, sem pré-aquecimento oculto.
0142 |
0143 |     Grava resultado parcial inclusive em timeout, stream inválido ou usage ausente.
0144 |     TTFT aqui é primeiro conteúdo não vazio recebido (não mero cabeçalho/role).
0145 |     """
0146 |     path = Path(output)
0147 |     body = {"model": cfg["model"], "messages": [{"role": "user", "content": prompt}],
0148 |             "temperature": 0, "top_p": 1, "max_tokens": 128, "stream": True,
0149 |             "stream_options": {"include_usage": True}}
0150 |     result = {"status": "running", "body": body, "stream_usage": None,
0151 |               "content_event_offsets_s": [], "output": "", "done": False,
0152 |               "ttft_ms": None, "e2e_s": None, "mean_itl_ms": None,
0153 |               "usage_observed": False, "request_start_time": None,
0154 |               "first_token_time": None, "request_end_time": None,
0155 |               "time_to_first_token_seconds": None, "generation_time_seconds": None,
0156 |               "end_to_end_latency_seconds": None, "completion_tokens": None,
0157 |               "prompt_tokens": None, "total_tokens": None,
0158 |               "decode_tokens_per_second": None, "end_to_end_tokens_per_second": None,
0159 |               "process_to_first_content_s": None, "process_to_response_end_s": None}
0160 |     headers = {"Authorization": f"Bearer {secret}"} if secret else {}
0161 |     started = None
0162 |     try:
0163 |         with httpx.Client(timeout=timeout, headers=headers, follow_redirects=False) as client:
0164 |             started = time.perf_counter()
0165 |             result["request_start_time"] = started
0166 |             with client.stream("POST", cfg["base_url"] + "/v1/chat/completions", json=body) as stream:
0167 |                 result["headers_ms"] = (time.perf_counter() - started) * 1000
0168 |                 stream.raise_for_status()
0169 |                 if "text/event-stream" not in stream.headers.get("content-type", ""):
0170 |                     raise ValueError("A API não respondeu com SSE.")
0171 |                 for line in stream.iter_lines():
0172 |                     if not line.startswith("data:"):
0173 |                         continue
0174 |                     value = line[5:].strip()
0175 |                     if value == "[DONE]":
0176 |                         result["done"] = True
0177 |                         break
0178 |                     event = json.loads(value)
0179 |                     if "error" in event:
0180 |                         raise ValueError(f"Erro no stream: {event['error']}")
0181 |                     result["stream_usage"] = event.get("usage") or result["stream_usage"]
0182 |                     text = "".join(c.get("delta", {}).get("content") or "" for c in event.get("choices", []))
0183 |                     if text:
0184 |                         now = time.perf_counter()
0185 |                         result["content_event_offsets_s"].append(now - started)
0186 |                         result["output"] += text
0187 |                         result["first_token_time"] = result["first_token_time"] or now
0188 |                         result["last_token_time"] = now
0189 |                         if result["ttft_ms"] is None:
0190 |                             result["ttft_ms"] = (now - started) * 1000
0191 |                             if process_origin is not None:
0192 |                                 result["process_to_first_content_s"] = now - process_origin
0193 |             ended = time.perf_counter()
0194 |             result["request_end_time"] = ended
0195 |             result["e2e_s"] = ended - started
0196 |             result["end_to_end_latency_seconds"] = ended - started
0197 |             if process_origin is not None:
0198 |                 result["process_to_response_end_s"] = ended - process_origin
0199 |             if not result["done"] or not result["output"]:
0200 |                 raise ValueError("Stream incompleto ou sem conteúdo.")
0201 |             usage = result["stream_usage"]
0202 |             valid_usage = isinstance(usage, dict) and all(
0203 |                 type(usage.get(k)) is int and usage[k] > 0
0204 |                 for k in ("prompt_tokens", "completion_tokens"))
0205 |             result["usage_observed"] = valid_usage
0206 |             if not valid_usage:
0207 |                 raise ValueError("Usage ausente ou sem contagens positivas de prompt/completion/total.")
0208 |             if valid_usage:
0209 |                 result["completion_tokens"] = usage["completion_tokens"]
0210 |                 result["prompt_tokens"] = usage["prompt_tokens"]
0211 |                 result["total_tokens"] = (
0212 |                     usage.get("total_tokens")
0213 |                     if type(usage.get("total_tokens")) is int and usage["total_tokens"] > 0
0214 |                     else usage["prompt_tokens"] + usage["completion_tokens"]
0215 |                 )
0216 |                 result["time_to_first_token_seconds"] = ((result["first_token_time"] - started)
0217 |                                                            if result["first_token_time"] is not None else None)
0218 |                 if result["completion_tokens"] > 1 and result.get("last_token_time") is not None:
0219 |                     result["generation_time_seconds"] = result["last_token_time"] - result["first_token_time"]
0220 |                     result["mean_itl_ms"] = 1000 * result["generation_time_seconds"] / (result["completion_tokens"] - 1)
0221 |                 if result["generation_time_seconds"] and result["generation_time_seconds"] > 0:
0222 |                     result["decode_tokens_per_second"] = ((result["completion_tokens"] - 1) /
0223 |                                                             result["generation_time_seconds"])
0224 |                 if result["end_to_end_latency_seconds"] > 0:
0225 |                     result["end_to_end_tokens_per_second"] = result["completion_tokens"] / result["end_to_end_latency_seconds"]
0226 |                 from reporting import derived
0227 |                 result.update(derived({"output_tokens": usage["completion_tokens"], "prompt_tokens": usage["prompt_tokens"],
0228 |                                        "inter_token_latency_ms": result["mean_itl_ms"], "request_latency": result["e2e_s"]}))
0229 |             result["status"] = "complete"
0230 |     except BaseException as exc:
0231 |         result["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
0232 |         result["error"] = str(exc)
0233 |         if started is not None:
0234 |             result["elapsed_until_exit_s"] = time.perf_counter() - started
0235 |         raise
0236 |     finally:
0237 |         serialized = json.dumps(result, ensure_ascii=False, indent=2)
0238 |         if secret:
0239 |             serialized = serialized.replace(secret, "[REDACTED]")
0240 |         path.write_text(serialized + "\n", encoding="utf-8")
0241 |     return result
0242 |
0243 |
0244 | def lifecycle_report(output, lifecycle):
0245 |     import html
0246 |     output = Path(output)
0247 |     artifact(output, "lifecycle.json").write_text(json.dumps(lifecycle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
0248 |     rows = []
0249 |     readiness = lifecycle.get("readiness", {})
0250 |     rows.append(("Processo → API observada (s)", readiness.get("process_to_api_observed_s")))
0251 |     for phase in ("first_request", "warm_reference"):
0252 |         req = lifecycle.get(phase, {})
0253 |         for metric in ("ttft_ms", "decode_tokens_s", "effective_tokens_s", "e2e_s", "mean_itl_ms", "process_to_first_content_s", "process_to_response_end_s"):
0254 |             if phase == "warm_reference" and metric.startswith("process_"):
0255 |                 continue
0256 |             rows.append((phase + " · " + metric, req.get(metric)))
0257 |     table = "".join(f"<tr><th>{html.escape(label)}</th><td>{html.escape(str(value)) if value is not None else 'Não medido'}</td></tr>" for label, value in rows)
0258 |     page = f'''<!doctype html><html lang="pt-BR"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ciclo de vida</title><style>body{{font:17px/1.7 system-ui;background:#f6f3ec;color:#193835;margin:25px}}td,th{{padding:12px;border-bottom:1px solid #ccd6cc;text-align:left}}table{{width:100%;overflow-wrap:anywhere}}a{{color:#136d58}}</style><h1>Inicialização e primeira resposta</h1><p>Modo: {html.escape(lifecycle['mode'])}. Status: {html.escape(lifecycle['status'])}.</p><p>API disponível não implica modelo na GPU. O primeiro POST é cronometrado, sem teste de geração anterior. Processo novo não implica caches de disco/CUDA frios. A referência final repete o prompt e pode aproveitar prefix caching.</p><table>{table}</table><p><a href="{href('summary.html')}">Aquecimento e blocos GuideLLM</a> · <a href="{href('lifecycle.json')}">Dados do ciclo de vida</a></p></html>'''
0259 |     artifact(output, "lifecycle.html").write_text(page, encoding="utf-8")
```

## reporting.py

SHA-256: `42f9c070134b30a7cbb25e758cc25a6e11f675904096848c34b9457b611de02d`.

| Função/classe | Linhas |
|---|---|
| `ratio` | 12–15 |
| `percentile` | 18–25 |
| `derived` | 28–38 |
| `context_band` | 41–48 |
| `table` | 51–58 |
| `context_summary` | 61–100 |
| `gpu_summary` | 103–125 |
| `_timeseries` | 128–143 |
| `_chart` | 146–168 |
| `render` | 171–242 |
| `fmt` | 52–55 |

```text
0001 | """Métricas derivadas e relatório offline; não confunde contexto com VRAM."""
0002 | import csv
0003 | import html
0004 | import json
0005 | import math
0006 | from collections import defaultdict
0007 | from pathlib import Path
0008 |
0009 | from results_layout import artifact, href, locate
0010 |
0011 |
0012 | def ratio(a, b):
0013 |     if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
0014 |         return None
0015 |     return a / b if math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0 else None
0016 |
0017 |
0018 | def percentile(values, q):
0019 |     """Percentil empírico com interpolação linear; ausências não viram zero."""
0020 |     values = sorted(v for v in values if v is not None and math.isfinite(v))
0021 |     if not values:
0022 |         return None
0023 |     position = (len(values) - 1) * q
0024 |     lower, upper = math.floor(position), math.ceil(position)
0025 |     return values[lower] + (values[upper] - values[lower]) * (position - lower)
0026 |
0027 |
0028 | def derived(row):
0029 |     n, p = row.get("output_tokens"), row.get("prompt_tokens")
0030 |     itl = row.get("inter_token_latency_ms")
0031 |     return {
0032 |         "decode_tokens_s": ratio(1000, itl) if n is not None and n > 1 else None,
0033 |         "effective_tokens_s": ratio(n, row.get("request_latency")),
0034 |         "context_start_tokens": p,
0035 |         # Comprimento lógico final; não é o número exato de posições materializadas.
0036 |         "context_end_tokens": p + n if p is not None and n is not None else None,
0037 |         "context_band": context_band(p),
0038 |     }
0039 |
0040 |
0041 | def context_band(p):
0042 |     if p is None:
0043 |         return "não informado"
0044 |     for limit in (512, 1024, 2048, 4096, 8192, 16384):
0045 |         if p < limit:
0046 |             lower = 0 if limit == 512 else limit // 2
0047 |             return f"[{lower}, {limit})"
0048 |     return "[16384, +∞)"
0049 |
0050 |
0051 | def table(rows, columns):
0052 |     def fmt(v):
0053 |         if v is None:
0054 |             return "Não disponível"
0055 |         return f"{v:.3f}" if isinstance(v, float) else str(v)
0056 |     head = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
0057 |     body = "".join("<tr>" + "".join(f"<td>{html.escape(fmt(r.get(k)))}</td>" for k, _ in columns) + "</tr>" for r in rows)
0058 |     return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
0059 |
0060 |
0061 | def context_summary(output, kv_bytes_per_token=None):
0062 |     groups = defaultdict(list)
0063 |     csv_dir = Path(output) / "csv"
0064 |     files = csv_dir.glob("r*-*-requests.csv") if csv_dir.exists() else Path(output).glob("r*-*-requests.csv")
0065 |     for file in sorted(files):
0066 |         rep, scenario, phase, _ = file.stem.split("-", 3)
0067 |         with file.open() as handle:
0068 |             for row in csv.DictReader(handle):
0069 |                 if row["status"] != "successful":
0070 |                     continue
0071 |                 for key in ("prompt_tokens", "output_tokens", "inter_token_latency_ms", "request_latency", "time_to_first_token_ms"):
0072 |                     row[key] = float(row[key]) if row.get(key) else None
0073 |                 row.update(derived(row))
0074 |                 # Preservamos o cenário mesmo quando dois cenários caem na
0075 |                 # mesma faixa de contexto. Isso evita que short/medium/long
0076 |                 # apareçam como uma única população no JSON derivado.
0077 |                 groups[(phase, rep, scenario, row["context_band"])].append(row)
0078 |     result = []
0079 |     for (phase, rep, scenario, band), rows in groups.items():
0080 |         entry = {"phase": phase, "repetition": rep, "scenario": scenario,
0081 |                  "context_band": band, "successful_request_count": len(rows)}
0082 |         context_metrics = {
0083 |             "decode_generation_tokens_per_second": "decode_tokens_s",
0084 |             "effective_output_tokens_per_second": "effective_tokens_s",
0085 |             "request_first_token_latency_milliseconds": "time_to_first_token_ms",
0086 |             "initial_context_input_token_count": "context_start_tokens",
0087 |             "final_logical_context_token_count": "context_end_tokens",
0088 |         }
0089 |         for label, key in context_metrics.items():
0090 |             values = [r[key] for r in rows if r[key] is not None and math.isfinite(r[key])]
0091 |             entry[label + "_sample_count"] = len(values)
0092 |             entry[label + "_p50"] = percentile(values, .50)
0093 |             entry[label + "_p95"] = percentile(values, .95)
0094 |             entry[label + "_p99"] = percentile(values, .99)
0095 |         result.append(entry)
0096 |         for edge in ("start", "end"):
0097 |             tokens_key = "initial_context_input_token_count_p50" if edge == "start" else "final_logical_context_token_count_p50"
0098 |             tokens = entry[tokens_key]
0099 |             entry[f"estimated_{edge}_logical_kv_cache_mebibytes"] = tokens * kv_bytes_per_token / 1048576 if tokens is not None and kv_bytes_per_token else None
0100 |     return result
0101 |
0102 |
0103 | def gpu_summary(output):
0104 |     groups = defaultdict(list)
0105 |     path = locate(Path(output), "gpu.csv")
0106 |     if path.exists():
0107 |         with path.open() as handle:
0108 |             for row in csv.DictReader(handle):
0109 |                 groups[(row["phase"], row["index"], row["name"])].append(row)
0110 |     result = []
0111 |     for (phase, index, name), rows in groups.items():
0112 |         entry = {"phase": phase, "gpu": index, "name": name, "samples": len(rows)}
0113 |         for key in ("used_mib", "total_mib", "gpu_util_pct", "temperature_c", "power_w"):
0114 |             values = []
0115 |             for row in rows:
0116 |                 try:
0117 |                     value = float(row[key])
0118 |                     if math.isfinite(value):
0119 |                         values.append(value)
0120 |                 except (ValueError, TypeError, KeyError):
0121 |                     pass
0122 |             entry[key + "_mean"] = sum(values) / len(values) if values else None
0123 |             entry[key + "_max"] = max(values) if values else None
0124 |         result.append(entry)
0125 |     return result
0126 |
0127 |
0128 | def _timeseries(output):
0129 |     path = locate(Path(output), "gpu.csv")
0130 |     if not path.exists():
0131 |         return []
0132 |     with path.open() as handle:
0133 |         rows = []
0134 |         for row in csv.DictReader(handle):
0135 |             try:
0136 |                 elapsed = float(row["elapsed_s"])
0137 |                 used = float(row["used_mib"])
0138 |                 util = float(row["gpu_util_pct"])
0139 |                 if all(math.isfinite(value) for value in (elapsed, used, util)):
0140 |                     rows.append({"elapsed_s": elapsed, "used_mib": used, "gpu_util_pct": util})
0141 |             except (KeyError, TypeError, ValueError):
0142 |                 continue
0143 |         return rows
0144 |
0145 |
0146 | def _chart(rows, key, title, ylabel, color, maximum=None):
0147 |     """Gera SVG autônomo para abrir no navegador sem dependências externas."""
0148 |     if not rows:
0149 |         return f'<p class="chart-empty">Sem amostras válidas para {html.escape(title.lower())}.</p>'
0150 |     width, height, pad = 920, 260, 42
0151 |     xmax = max(row["elapsed_s"] for row in rows) or 1.0
0152 |     ymax = maximum or max(row[key] for row in rows) or 1.0
0153 |     points = []
0154 |     for row in rows:
0155 |         x = pad + (width - 2 * pad) * row["elapsed_s"] / xmax
0156 |         y = height - pad - (height - 2 * pad) * row[key] / ymax
0157 |         points.append(f"{x:.1f},{y:.1f}")
0158 |     polyline = " ".join(points)
0159 |     svg = (f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">'
0160 |            f'<rect width="100%" height="100%" fill="#fbfaf5"/><line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" stroke="#789"/>'
0161 |            f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height-pad}" stroke="#789"/>'
0162 |            f'<polyline points="{polyline}" fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round"/>'
0163 |            f'<text x="{pad}" y="20" fill="#193835">{html.escape(title)}</text>'
0164 |            f'<text x="{pad}" y="{height-8}" fill="#526">0 s</text>'
0165 |            f'<text x="{width-pad-55}" y="{height-8}" fill="#526">{xmax:.1f} s</text>'
0166 |            f'<text x="6" y="{pad+5}" fill="#526">{ymax:.0f}</text>'
0167 |            f'<text x="6" y="{height-pad+5}" fill="#526">0</text></svg>')
0168 |     return svg
0169 |
0170 |
0171 | def render(output, rows):
0172 |     output = Path(output)
0173 |     lifecycle_path, manifest_path = locate(output, "lifecycle.json"), locate(output, "manifest.json")
0174 |     lifecycle = json.loads(lifecycle_path.read_text()) if lifecycle_path.exists() else {}
0175 |     manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
0176 |     kv_bytes = manifest.get("model_availability", {}).get("kv_bytes_per_token")
0177 |     context, gpu = context_summary(output, kv_bytes), gpu_summary(output)
0178 |     artifact(output, "context-summary.json").write_text(json.dumps(context, ensure_ascii=False, indent=2) + "\n")
0179 |     artifact(output, "gpu-summary.json").write_text(json.dumps(gpu, ensure_ascii=False, indent=2) + "\n")
0180 |     startup = lifecycle.get("readiness", {}).get("process_to_api_observed_s")
0181 |     initial = []
0182 |     for key, label in (("first_request", "Primeira resposta"), ("warm_reference", "Referência final")):
0183 |         req = lifecycle.get(key, {})
0184 |         usage = req.get("stream_usage") or {}
0185 |         d = derived({"output_tokens": usage.get("completion_tokens"), "prompt_tokens": usage.get("prompt_tokens"),
0186 |                      "inter_token_latency_ms": req.get("mean_itl_ms"), "request_latency": req.get("e2e_s")})
0187 |         initial.append({"phase": label, "ttft": req.get("ttft_ms"), "e2e": req.get("e2e_s"), **d})
0188 |     metrics = table(rows, [("phase", "Fase"), ("scenario", "Cenário"), ("repetition", "Repetição"),
0189 |         ("expected", "Requisições previstas"), ("successful_request_count", "Requisições bem-sucedidas"),
0190 |         ("errored_request_count", "Requisições com erro"), ("incomplete_request_count", "Requisições incompletas"),
0191 |         ("missing_request_count", "Requisições ausentes do relatório bruto"),
0192 |         ("time_to_first_token_milliseconds_p50", "Time To First Token p50 (ms)"),
0193 |         ("time_to_first_token_milliseconds_p95", "Time To First Token p95 (ms)"),
0194 |         ("time_to_first_token_milliseconds_p99", "Time To First Token p99 (ms)"),
0195 |         ("generation_time_seconds_p50", "Tempo de geração p50 (s)"),
0196 |         ("decode_tokens_per_second_p50", "Tokens/s de decodificação p50"),
0197 |         ("end_to_end_tokens_per_second_p50", "Tokens/s ponta a ponta p50"),
0198 |         ("end_to_end_latency_seconds_p50", "Latência ponta a ponta p50 (s)"),
0199 |         ("input_prompt_token_count_p50", "Tokens de entrada p50"),
0200 |         ("output_completion_token_count_p50", "Tokens de saída p50")])
0201 |     by_context = table(context, [("phase", "Fase"), ("repetition", "Repetição"), ("scenario", "Cenário"), ("context_band", "Faixa de entrada (tokens)"),
0202 |         ("successful_request_count", "Requisições bem-sucedidas"),
0203 |         ("initial_context_input_token_count_p50", "Tokens de entrada inicial p50"),
0204 |         ("final_logical_context_token_count_p50", "Tokens de contexto lógico final p50"),
0205 |         ("estimated_start_logical_kv_cache_mebibytes", "KV lógico inicial estimado (MiB)"),
0206 |         ("estimated_end_logical_kv_cache_mebibytes", "KV lógico final estimado (MiB)"),
0207 |         ("request_first_token_latency_milliseconds_p50", "Latência da requisição até primeiro token p50 (ms)"),
0208 |         ("decode_generation_tokens_per_second_p50", "Velocidade de geração p50 (tokens/s)"),
0209 |         ("effective_output_tokens_per_second_p50", "Velocidade efetiva p50 (tokens/s)")])
0210 |     hardware = table(gpu, [("phase", "Fase"), ("gpu", "GPU"), ("name", "Nome"), ("samples", "Amostras"),
0211 |         ("used_mib_max", "Memória máx. (MiB)"), ("total_mib_max", "Memória total (MiB)"),
0212 |         ("gpu_util_pct_mean", "Utilização média (%)"), ("gpu_util_pct_max", "Utilização máx. (%)"),
0213 |         ("temperature_c_max", "Temperatura máx. (°C)"), ("power_w_mean", "Potência média (W)"), ("power_w_max", "Potência máx. (W)")]) if gpu else "<p>Não disponível: nenhuma amostra NVIDIA válida. Em Apple/Metal este coletor não mede GPU; isso não significa utilização zero.</p>"
0214 |     kvfile = locate(output, "kv-cache.csv")
0215 |     kvrows = []
0216 |     if kvfile.exists():
0217 |         with kvfile.open() as handle:
0218 |             groups = defaultdict(list)
0219 |             for r in csv.DictReader(handle):
0220 |                 groups[(r["phase"], r["series"])].append(float(r["fraction"]) * 100)
0221 |             kvrows = [{"phase": p, "series": s, "n": len(v), "mean": sum(v)/len(v), "max": max(v)} for (p, s), v in groups.items()]
0222 |     kv = table(kvrows, [("phase", "Fase"), ("series", "Série do servidor"), ("n", "Amostras"), ("mean", "Ocupação média (%)"), ("max", "Ocupação máx. (%)")]) if kvrows else "<p>Ocupação real de KV não disponível nesta execução. Não foi estimada a partir da VRAM.</p>"
0223 |     first = table(initial, [("phase", "Fase"), ("ttft", "TTFT (ms)"), ("decode_tokens_s", "Geração (tokens/s)"), ("effective_tokens_s", "Efetiva (tokens/s)"), ("e2e", "Total (s)")])
0224 |     policy = manifest.get("model_availability", {}).get("policy", "Execução anterior: veja o estado inicial; ausência de download não verificada por esta versão.")
0225 |     failure = f'<p class="note">Execução não concluída: {html.escape(str(manifest["error"]))}. Dados parciais não constituem uma bateria válida.</p>' if manifest.get("error") else ""
0226 |     series = _timeseries(output)
0227 |     memory_chart = _chart(series, "used_mib", "Memória da GPU ocupada (MiB)", "MiB", "#b54e27")
0228 |     util_chart = _chart(series, "gpu_util_pct", "Utilização computacional da GPU (%)", "%", "#136d58", 100)
0229 |     artifact(output, "telemetry-memory.svg").write_text(memory_chart, encoding="utf-8") if series else None
0230 |     artifact(output, "telemetry-gpu-util.svg").write_text(util_chart, encoding="utf-8") if series else None
0231 |     page = f'''<!doctype html><html lang="pt-BR"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Benchmark · latência, geração e GPU</title>
0232 | <style>body{{font:16px/1.7 system-ui;margin:32px;background:#f6f3ec;color:#193835}}main{{max-width:1400px;margin:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:10px;border:1px solid #ccd6cc;text-align:left}}th{{background:#e0e9df}}.scroll{{overflow:auto}}h2{{margin-top:38px}}a{{color:#136d58}}.note{{padding:16px;background:#fff0de;border-left:4px solid #b54e27}}.chart{{width:100%;max-height:280px;border:1px solid #ccd6cc;margin:10px 0 22px}}.chart-empty{{padding:16px;background:#fff0de}}</style><main>
0233 | <h1>Um usuário · latência, geração e GPU</h1><p>Status: <strong>{html.escape(manifest.get('status', 'desconhecido'))}</strong>. {html.escape(policy)}</p>{failure}
0234 | <p class="note">TTFT = espera pelo primeiro token/conteúdo observado. Geração = (tokens de saída − 1)/(tempo entre primeiro e último token). Efetiva = tokens de saída/tempo total da requisição, incluindo TTFT. São taxas por requisição, não throughput agregado de usuários.</p>
0235 | <h2>1. Inicialização e primeira resposta</h2><p>Processo → API disponível: {html.escape(str(startup)) if startup is not None else 'não medido'} s. <a href="lifecycle.html">Ver ciclo de vida completo</a>.</p>{first}
0236 | <h2>2. Aquecimento e operação posterior</h2><p>Percentis entre requisições bem-sucedidas. Warmup e measure separados; p95 com menos de 100 sucessos é exploratório. Geração indisponível com menos de dois tokens ou intervalo não positivo.</p>{metrics}
0237 | <h2>3. Tokens/s por faixa de contexto — proxy da carga de KV</h2><p>Faixa definida pela entrada real, incluindo template, antes do decode. O contexto cresce durante a saída; mostramos também seu comprimento lógico final. Esta é uma comparação de velocidades médias de respostas iniciadas em cada faixa, não uma medição token a token dentro de faixas de ocupação física do cache.</p>{by_context}
0238 | <p>Para atenção completa, mantendo modelo, dtype de KV e uma sequência: KV lógico ≈ 2 × camadas × cabeças KV × dimensão da cabeça × bytes por elemento × tokens. Pesos 4/8 bits não determinam o dtype do KV. Blocos, reserva, prefix caching e sliding window impedem tratar essa fórmula como medição de VRAM. MiB estimados só aparecem com --kv-bytes-per-token informado e verificado pelo operador; caso contrário, ficam indisponíveis.</p>
0239 | <h2>4. GPU, CPU, RAM e SSD por fase</h2><p>O monitor amostra aproximadamente 1 vez/s e relaciona cada amostra a eventos/fases. GPU vem do nvidia-smi; CPU, RAM e I/O de disco vêm do host. Máximos amostrados podem perder picos e não há atribuição por processo. N/A é ausência de dado, não zero.</p><h3>Memória e utilização ao longo da execução</h3>{memory_chart}{util_chart}<p><a href="{href('telemetry-memory.svg')}">SVG da memória</a> · <a href="{href('telemetry-gpu-util.svg')}">SVG da GPU-util</a> · <a href="{href('telemetry-summary.json')}">Resumo de telemetria</a> · <a href="{href('events.csv')}">Eventos</a> · <a href="{href('system.csv')}">CPU/RAM/SSD</a></p>{hardware}
0240 | <h2>5. Ocupação real do pool KV — vLLM</h2><p>Coleta opcional de /metrics via --collect-kv-metrics. Percentual de blocos ocupados do pool, não percentual de VRAM nem bytes. Séries/engines separados. Amostragem e atualização do servidor podem perder transientes; não sincronizada por token.</p>{kv}
0241 | <p><a href="{href('summary.json')}">Resumo JSON</a> · <a href="{href('context-summary.json')}">Faixas JSON</a> · <a href="{href('gpu-summary.json')}">GPU JSON</a> · <a href="{href('manifest.json')}">Manifesto</a></p></main></html>'''
0242 |     artifact(output, "summary.html").write_text(page, encoding="utf-8")
```

## guidellm_compat.py

SHA-256: `44ca9b6f443b04d7021323eb8584a6d29721d50c32b5f39bc549f371be70a5a7`.

| Função/classe | Linhas |
|---|---|
| `_is_incomplete` | 16–22 |
| `completion_drain` | 26–87 |

```text
0001 | """Narrow compatibility workarounds for the pinned GuideLLM release."""
0002 |
0003 | from __future__ import annotations
0004 |
0005 | import asyncio
0006 | from collections.abc import Iterator
0007 | from contextlib import contextmanager
0008 | from importlib.metadata import version
0009 | import time
0010 | from typing import Any
0011 |
0012 |
0013 | GUIDELLM_VERSION = "0.7.4"
0014 |
0015 |
0016 | def _is_incomplete(state: Any) -> bool:
0017 |     """Return whether a scheduler snapshot still has non-terminal requests."""
0018 |     return (
0019 |         state is not None
0020 |         and state.created_requests > state.processed_requests
0021 |         and state.processing_requests > 0
0022 |     )
0023 |
0024 |
0025 | @contextmanager
0026 | def completion_drain(timeout: float = 5.0) -> Iterator[None]:
0027 |     """Drain a late final scheduler update affected by GuideLLM 0.7.4's race.
0028 |
0029 |     GuideLLM 0.7.4 may set ``shutdown_event`` in its receive callback immediately
0030 |     before that callback's final update reaches the local receive buffer.  The
0031 |     stock iterator can observe the event during its timeout and return first.
0032 |
0033 |     This context manager temporarily wraps ``WorkerProcessGroup.request_updates``.
0034 |     After the stock iterator returns, the wrapper reads only genuine messages from
0035 |     GuideLLM's receive queue for at most ``timeout`` seconds, and only if the last
0036 |     yielded snapshot is demonstrably incomplete and shutdown has been signalled.
0037 |     If no update arrives, it returns the incomplete result unchanged so the
0038 |     caller's existing completeness guard remains authoritative.
0039 |
0040 |     This is a process-global monkey patch; do not overlap benchmark runs or use the
0041 |     context manager concurrently from multiple threads.
0042 |     """
0043 |     if timeout <= 0:
0044 |         raise ValueError("timeout must be greater than zero")
0045 |     installed = version("guidellm")
0046 |     if installed != GUIDELLM_VERSION:
0047 |         raise RuntimeError(
0048 |             f"completion_drain supports guidellm=={GUIDELLM_VERSION}, found {installed}"
0049 |         )
0050 |
0051 |     from guidellm.scheduler.worker_group import WorkerProcessGroup
0052 |
0053 |     original = WorkerProcessGroup.request_updates
0054 |
0055 |     async def request_updates_with_completion_drain(self):
0056 |         last_state = None
0057 |         async for update in original(self):
0058 |             last_state = update[3]
0059 |             yield update
0060 |
0061 |         shutdown_event = self.shutdown_event
0062 |         messaging = self.messaging
0063 |         if (
0064 |             not _is_incomplete(last_state)
0065 |             or shutdown_event is None
0066 |             or not shutdown_event.is_set()
0067 |             or messaging is None
0068 |         ):
0069 |             return
0070 |
0071 |         deadline = time.monotonic() + timeout
0072 |         while _is_incomplete(last_state):
0073 |             remaining = deadline - time.monotonic()
0074 |             if remaining <= 0:
0075 |                 return
0076 |             try:
0077 |                 update = await messaging.get(timeout=remaining)
0078 |             except asyncio.TimeoutError:
0079 |                 return
0080 |             last_state = update[3]
0081 |             yield update
0082 |
0083 |     WorkerProcessGroup.request_updates = request_updates_with_completion_drain
0084 |     try:
0085 |         yield
0086 |     finally:
0087 |         WorkerProcessGroup.request_updates = original
```

## p2_meter.py

SHA-256: `e0fbcd8d2848373d759485ae4c672b61607f6dcd4f28694d33fa640c6f77ec54`.

| Função/classe | Linhas |
|---|---|
| `_none_or_number` | 18–19 |
| `measure_batch` | 22–48 |
| `measure` | 51–169 |

```text
0001 | """Cliente SSE de uma requisição para o experimento P2.
0002 |
0003 | Mede apenas tempos observados no cliente. `decode_tokens_s` usa os timestamps
0004 | do primeiro/último evento de conteúdo e usage do servidor: (N-1)/(último-primeiro).
0005 | O serviço deve ser OpenAI Chat Completions compatível e devolver usage no stream.
0006 | `cache_prompt=False` desativa cache de prefixo e `timings_per_token=True` solicita
0007 | timings nativos opcionais do llama.cpp; o objeto é preservado em `server_timings`.
0008 | """
0009 | from __future__ import annotations
0010 |
0011 | import hashlib
0012 | import json
0013 | import math
0014 | import time
0015 | from urllib.parse import urlsplit
0016 |
0017 |
0018 | def _none_or_number(value):
0019 |     return value if isinstance(value, (int, float)) and math.isfinite(value) else None
0020 |
0021 |
0022 | def measure_batch(url, model, requests, *, timeout=300, api_key=""):
0023 |     """Mede lote P2 com HTTPX, uma requisição por vez.
0024 |
0025 |     GuideLLM 0.7.4 foi testado contra o servidor simulado, mas seu request_stats
0026 |     aceita EOF limpo sem [DONE] e em alguns runs omite uma requisição concluída.
0027 |     Portanto, lotes que alimentam resultados usam o cliente SSE direto, que
0028 |     valida o terminador antes de aceitar usage ou tempos.
0029 |     """
0030 |     parsed = urlsplit(url)
0031 |     if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
0032 |         raise ValueError("url deve ser HTTP(S) sem credenciais embutidas")
0033 |     if not isinstance(requests, list) or not requests:
0034 |         raise ValueError("requests precisa ser lista não vazia")
0035 |     rows = []
0036 |     for item in requests:
0037 |         if not isinstance(item, dict) or not isinstance(item.get("request_id"), str) or not item["request_id"]:
0038 |             raise ValueError("cada request precisa de request_id textual")
0039 |         if type(item.get("max_tokens")) is not int or item["max_tokens"] <= 0:
0040 |             raise ValueError("cada request precisa de max_tokens inteiro positivo")
0041 |         messages = item.get("messages")
0042 |         if not isinstance(messages, list) or not messages:
0043 |             raise ValueError("cada request precisa de messages não vazias")
0044 |         row = measure(url, model, messages, item["max_tokens"], timeout=timeout,
0045 |                       api_key=api_key, request_id=item["request_id"])
0046 |         row["metadata"] = item.get("metadata", {})
0047 |         rows.append(row)
0048 |     return rows
0049 |
0050 |
0051 | def measure(url, model, messages, max_tokens, *, timeout=300, api_key="", request_id=None,
0052 |             llama_cpp_extensions=True):
0053 |     """Mede uma chamada `POST /v1/chat/completions`; sempre retorna JSON-serializável.
0054 |
0055 |     Ausência de usage não é convertida em zero: retorna `valid=False`, mantendo os
0056 |     tempos e a saída observados para diagnóstico. Erros HTTP/SSE também são dados.
0057 |     """
0058 |     import httpx
0059 |
0060 |     parsed = urlsplit(url)
0061 |     if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
0062 |         raise ValueError("url deve ser HTTP(S) sem credenciais embutidas")
0063 |     if not isinstance(messages, list) or not messages:
0064 |         raise ValueError("messages precisa ser uma lista não vazia")
0065 |     if type(max_tokens) is not int or max_tokens <= 0:
0066 |         raise ValueError("max_tokens precisa ser inteiro positivo")
0067 |
0068 |     body = {"model": model, "messages": messages, "temperature": 0, "top_p": 1,
0069 |             "max_tokens": max_tokens, "stream": True,
0070 |             "stream_options": {"include_usage": True}}
0071 |     if llama_cpp_extensions:
0072 |         body.update(cache_prompt=False, timings_per_token=True)
0073 |     fingerprint = hashlib.sha256(json.dumps(
0074 |         {"messages": messages, "max_tokens": max_tokens},
0075 |         sort_keys=True, ensure_ascii=False, separators=(",", ":")
0076 |     ).encode()).hexdigest()
0077 |     headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
0078 |     started = None
0079 |     first = last = None
0080 |     output = []
0081 |     usage = None
0082 |     server_timings = None
0083 |     event_count = 0
0084 |     stream_complete = False
0085 |     try:
0086 |         client = httpx.Client(timeout=timeout, headers=headers, follow_redirects=False)
0087 |         with client:
0088 |             started = time.perf_counter()
0089 |             with client.stream("POST", url.rstrip("/") + "/v1/chat/completions", json=body) as response:
0090 |                 response.raise_for_status()
0091 |                 if "text/event-stream" not in response.headers.get("content-type", ""):
0092 |                     raise ValueError("API não respondeu com text/event-stream")
0093 |                 for line in response.iter_lines():
0094 |                     if not line.startswith("data:"):
0095 |                         continue
0096 |                     data = line[5:].strip()
0097 |                     if data == "[DONE]":
0098 |                         stream_complete = True
0099 |                         ended = time.perf_counter()
0100 |                         break
0101 |                     event = json.loads(data)
0102 |                     if event.get("error"):
0103 |                         raise ValueError(f"Erro SSE: {event['error']}")
0104 |                     if isinstance(event.get("usage"), dict):
0105 |                         usage = event["usage"]
0106 |                     if isinstance(event.get("timings"), dict):
0107 |                         server_timings = event["timings"]
0108 |                     for choice in event.get("choices", []):
0109 |                         if isinstance(choice.get("timings"), dict):
0110 |                             server_timings = choice["timings"]
0111 |                     content = "".join(
0112 |                         choice.get("delta", {}).get("content") or ""
0113 |                         for choice in event.get("choices", [])
0114 |                     )
0115 |                     if content:
0116 |                         stamp = time.perf_counter()
0117 |                         first = stamp if first is None else first
0118 |                         last = stamp
0119 |                         event_count += 1
0120 |                         output.append(content)
0121 |         if not stream_complete:
0122 |             raise ValueError("SSE terminou sem evento [DONE]")
0123 |         p = usage.get("prompt_tokens") if usage else None
0124 |         n = usage.get("completion_tokens") if usage else None
0125 |         total = usage.get("total_tokens") if usage else None
0126 |         p = p if type(p) is int and p > 0 else None
0127 |         n = n if type(n) is int and n > 0 else None
0128 |         total = total if type(total) is int and total > 0 else None
0129 |         ttft = first - started if first is not None else None
0130 |         e2e = ended - started
0131 |         generation_delta = last - first if first is not None and last is not None and n is not None and n > 1 else None
0132 |         generation = generation_delta if generation_delta is not None and generation_delta > 0 else None
0133 |         itl = generation / (n - 1) if generation is not None else None
0134 |         decode = (n - 1) / generation if generation and generation > 0 else None
0135 |         effective = n / e2e if n is not None and e2e > 0 else None
0136 |         valid = (usage is not None and p is not None and n is not None
0137 |                  and event_count > 0 and stream_complete)
0138 |         return {
0139 |             "request_id": request_id, "valid": valid,
0140 |             "error": None if valid else ("usage/contagens ausentes ou nenhum conteúdo SSE observado"),
0141 |             "request_sha256": fingerprint, "messages": messages,
0142 |             "prompt_tokens": p, "completion_tokens": n, "total_tokens": total,
0143 |             "ttft_s": _none_or_number(ttft), "generation_s": _none_or_number(generation),
0144 |             "e2e_s": _none_or_number(e2e), "itl_s": _none_or_number(itl),
0145 |             "decode_tokens_s": _none_or_number(decode),
0146 |             "effective_tokens_s": _none_or_number(effective),
0147 |             "request_start_time": started, "first_token_time": first,
0148 |             "last_token_time": last, "request_end_time": ended,
0149 |             "content_event_count": event_count, "usage_observed": usage is not None,
0150 |             "stream_complete": stream_complete, "server_timings": server_timings,
0151 |             "timings_note": "Se a resposta vier em um único fragmento, tempos do cliente não separam tokens; horários nativos ficam preservados em server_timings.",
0152 |             "output": "".join(output),
0153 |         }
0154 |     except Exception as exc:
0155 |         ended = time.perf_counter()
0156 |         started = started if started is not None else ended
0157 |         return {
0158 |             "request_id": request_id, "valid": False, "error": str(exc),
0159 |             "request_sha256": fingerprint, "messages": messages,
0160 |             "prompt_tokens": None, "completion_tokens": None, "total_tokens": None,
0161 |             "ttft_s": first - started if first is not None else None,
0162 |             "generation_s": None, "e2e_s": ended - started, "itl_s": None,
0163 |             "decode_tokens_s": None, "effective_tokens_s": None,
0164 |             "request_start_time": started, "first_token_time": first,
0165 |             "last_token_time": last, "request_end_time": ended,
0166 |             "content_event_count": event_count, "usage_observed": usage is not None,
0167 |             "stream_complete": stream_complete, "server_timings": server_timings,
0168 |             "output": "".join(output),
0169 |         }
```

## scripts/p2_campaign.py

SHA-256: `e4ff120ca25414b4d900b15abedf1c993c5861224c5320dc50e3849870c707b9`.

| Função/classe | Linhas |
|---|---|
| `_read_gguf_string` | 48–56 |
| `_skip_gguf_value` | 59–74 |
| `read_gguf_block_count` | 77–94 |
| `http_json` | 97–101 |
| `tokenize` | 104–109 |
| `make_prompt` | 112–142 |
| `server_args` | 145–158 |
| `wait_ready` | 161–173 |
| `start_and_wait` | 176–208 |
| `baseline` | 211–213 |
| `candidates` | 216–240 |
| `affinity_cpu_count` | 243–256 |
| `cgroup_cpu_quota_cores` | 259–276 |
| `effective_cpu_count` | 279–285 |
| `write_jsonl` | 288–291 |
| `check_preflight` | 294–415 |
| `run_request` | 418–434 |
| `run_batch` | 437–448 |
| `collect_diagnostics` | 451–459 |
| `start_server` | 462–473 |
| `start_confirmation` | 476–484 |
| `stop_server` | 487–495 |
| `execute` | 498–705 |
| `median` | 708–713 |
| `choose_factor` | 716–740 |
| `make_demo` | 743–750 |
| `parse_args` | 753–782 |

```text
0001 | #!/usr/bin/env python3
0002 | """Reproducible llama.cpp P2 campaign: preflight, tuning, confirmation, report inputs."""
0003 | from __future__ import annotations
0004 |
0005 | import argparse
0006 | import csv
0007 | import hashlib
0008 | import json
0009 | import os
0010 | from pathlib import Path
0011 | import platform
0012 | import re
0013 | import random
0014 | import shutil
0015 | import socket
0016 | import struct
0017 | import subprocess
0018 | import sys
0019 | import time
0020 | from urllib.error import URLError
0021 | from urllib.request import Request, urlopen
0022 | from urllib.parse import urlsplit
0023 |
0024 | ROOT = Path(__file__).resolve().parents[1]
0025 | sys.path.insert(0, str(ROOT))
0026 | sys.path.insert(0, str(ROOT / "scripts"))
0027 | from p2_telemetry import Telemetry
0028 |
0029 | try:
0030 |     from p2_meter import measure
0031 | except ImportError:
0032 |     measure = None
0033 |
0034 | PROMPT_SEEDS = [
0035 |     "Explique com precisão, em português, a relação entre largura de banda de memória e geração autorregressiva de texto. ",
0036 |     "Descreva um procedimento verificável para diagnosticar latência em um serviço local de inferência. ",
0037 |     "Compare prefill e decode em um modelo Transformer causal, usando exemplos técnicos e sem extrapolar os dados. ",
0038 |     "Explique como o tamanho do contexto altera o uso do KV cache e o custo de cada token gerado. ",
0039 |     "Apresente uma análise objetiva de como CPU, GPU, RAM e PCIe podem limitar um runtime local. ",
0040 |     "Descreva um experimento controlado para comparar duas configurações de inferência em uma única máquina. ",
0041 |     "Explique os limites de usar tokens por segundo como única medida de experiência do usuário. ",
0042 |     "Resuma como observar paginação e atividade de memória durante uma execução de inferência. ",
0043 |     "Discuta o efeito de threads e offload de camadas em um runtime de modelo de linguagem local. ",
0044 |     "Explique como relatar resultados de benchmark com baseline, variação e unidades claras. ",
0045 | ]
0046 |
0047 |
0048 | def _read_gguf_string(f):
0049 |     size_raw = f.read(8)
0050 |     if len(size_raw) != 8:
0051 |         raise ValueError("unexpected end of GGUF string length")
0052 |     size = struct.unpack("<Q", size_raw)[0]
0053 |     raw = f.read(size)
0054 |     if len(raw) != size:
0055 |         raise ValueError("unexpected end of GGUF string")
0056 |     return raw.decode("utf-8")
0057 |
0058 |
0059 | def _skip_gguf_value(f, kind):
0060 |     sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
0061 |     if kind == 8:
0062 |         return _read_gguf_string(f)
0063 |     if kind == 9:
0064 |         element_type, count = struct.unpack("<IQ", f.read(12))
0065 |         for _ in range(count):
0066 |             _skip_gguf_value(f, element_type)
0067 |         return None
0068 |     if kind in sizes:
0069 |         raw = f.read(sizes[kind])
0070 |         if len(raw) != sizes[kind]:
0071 |             raise ValueError("unexpected end of GGUF value")
0072 |         return struct.unpack({0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<B",
0073 |                               10:"<Q",11:"<q",12:"<d"}[kind], raw)[0]
0074 |     raise ValueError(f"unsupported GGUF metadata type {kind}")
0075 |
0076 |
0077 | def read_gguf_block_count(path):
0078 |     """Read the architecture's layer count from GGUF metadata without loading weights."""
0079 |     with Path(path).open("rb") as f:
0080 |         if f.read(4) != b"GGUF":
0081 |             raise ValueError("not a GGUF file")
0082 |         version, _tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
0083 |         if version not in (2, 3):
0084 |             raise ValueError(f"unsupported GGUF version {version}")
0085 |         found = []
0086 |         for _ in range(kv_count):
0087 |             key = _read_gguf_string(f)
0088 |             kind = struct.unpack("<I", f.read(4))[0]
0089 |             value = _skip_gguf_value(f, kind)
0090 |             if key.endswith(".block_count") and isinstance(value, int) and value > 0:
0091 |                 found.append((key, value))
0092 |         if not found:
0093 |             raise ValueError("GGUF metadata does not contain *.block_count")
0094 |         return found[0][1]
0095 |
0096 |
0097 | def http_json(url, payload=None, timeout=15):
0098 |     data = json.dumps(payload).encode() if payload is not None else None
0099 |     req = Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
0100 |     with urlopen(req, timeout=timeout) as response:
0101 |         return json.loads(response.read())
0102 |
0103 |
0104 | def tokenize(url, text):
0105 |     result = http_json(url.rstrip("/") + "/tokenize", {"content": text, "add_special": True})
0106 |     tokens = result.get("tokens")
0107 |     if not isinstance(tokens, list):
0108 |         raise RuntimeError("/tokenize não retornou lista tokens")
0109 |     return len(tokens)
0110 |
0111 |
0112 | def make_prompt(url, target, seed):
0113 |     text = seed
0114 |     # Calibrate against the live llama.cpp tokenizer. Chat-template overhead is
0115 |     # separately audited from usage.prompt_tokens in each measured response.
0116 |     for _ in range(2048):
0117 |         count = tokenize(url, text)
0118 |         if count >= target:
0119 |             break
0120 |         text += seed
0121 |     else:
0122 |         raise RuntimeError(f"tokenizer calibration did not reach {target} tokens")
0123 |     # Binary search a prefix boundary so content token count is exact when
0124 |     # the tokenizer endpoint has a stable prefix behavior.
0125 |     lo, hi = 1, len(text)
0126 |     best = text
0127 |     while lo <= hi:
0128 |         mid = (lo + hi) // 2
0129 |         candidate = text[:mid]
0130 |         count = tokenize(url, candidate)
0131 |         if count == target:
0132 |             best = candidate
0133 |             break
0134 |         if count < target:
0135 |             lo = mid + 1
0136 |         else:
0137 |             best = candidate
0138 |             hi = mid - 1
0139 |     actual = tokenize(url, best)
0140 |     if actual != target:
0141 |         raise RuntimeError(f"não foi possível produzir exatamente {target} tokens de conteúdo (obtido {actual})")
0142 |     return best
0143 |
0144 |
0145 | def server_args(args, cfg):
0146 |     command = [args.server_bin, "-m", str(args.model_path), "--host", args.host, "--port", str(args.port),
0147 |                "--ctx-size", str(args.context), "--parallel", "1", "--jinja",
0148 |                "--alias", args.model_alias,
0149 |                "-lv", "4",
0150 |                "--n-gpu-layers", str(cfg["layers"]), "-t", str(cfg["threads"]),
0151 |                "-tb", str(cfg["threads"]),
0152 |                "-b", str(cfg["batch"]), "-ub", str(cfg["ubatch"]),
0153 |                "--flash-attn", "on" if cfg["flash_attention"] else "off"]
0154 |     # CUDA_VISIBLE_DEVICES remaps the selected physical GPU to CUDA0 in this
0155 |     # process. Recent llama.cpp builds require --device to enable offload.
0156 |     if args.require_gpu:
0157 |         command.extend(["--device", "CUDA0"])
0158 |     return command + args.server_extra
0159 |
0160 |
0161 | def wait_ready(url, proc, timeout):
0162 |     deadline = time.monotonic() + timeout
0163 |     last = None
0164 |     while time.monotonic() < deadline:
0165 |         if proc.poll() is not None:
0166 |             raise RuntimeError(f"llama-server terminou antes de ficar pronto (code={proc.returncode})")
0167 |         try:
0168 |             http_json(url.rstrip("/") + "/health", timeout=3)
0169 |             return time.monotonic() - (deadline - timeout)
0170 |         except Exception as exc:
0171 |             last = exc
0172 |             time.sleep(.5)
0173 |     raise TimeoutError(f"llama-server não ficou pronto em {timeout}s: {last}")
0174 |
0175 |
0176 | def start_and_wait(url, proc, timeout, telemetry, metadata, rows, output, log_path=None,
0177 |                    require_gpu=False, model_block_count=None):
0178 |     if require_gpu and log_path is None:
0179 |         raise ValueError("log_path is required to verify CUDA/offload in formal mode")
0180 |     started = time.monotonic()
0181 |     try:
0182 |         with telemetry.sample("startup", metadata):
0183 |             elapsed = wait_ready(url, proc, timeout)
0184 |         backend_info = {"gpu_backend_verified": None, "offloaded_layers": None}
0185 |         if require_gpu:
0186 |             log_text = Path(log_path).read_text(encoding="utf-8", errors="replace") if log_path else ""
0187 |             offloaded = [int(match.group(1)) for match in
0188 |                          re.finditer(r"offloaded\s+(\d+)\s*/\s*\d+\s+layers\s+to\s+GPU", log_text, re.I)]
0189 |             cuda_visible = bool(re.search(r"CUDA", log_text, re.I))
0190 |             offloaded_count = max(offloaded) if offloaded else 0
0191 |             requested = metadata.get("config", {}).get("layers", 0)
0192 |             expected = min(requested, model_block_count or requested)
0193 |             if not cuda_visible or offloaded_count < expected or offloaded_count < 1:
0194 |                 raise RuntimeError(f"CUDA/offload validation failed: CUDA={cuda_visible}, "
0195 |                                    f"offloaded={offloaded_count}, expected_at_least={expected}")
0196 |             backend_info = {"gpu_backend_verified": True, "offloaded_layers": offloaded_count}
0197 |         row = {"success": True, "ready_latency_s": elapsed, "startup_monotonic_s": started,
0198 |                "ready_monotonic_s": time.monotonic(), **backend_info, **metadata}
0199 |     except Exception as exc:
0200 |         row = {"success": False, "ready_latency_s": None, "startup_monotonic_s": started,
0201 |                "ready_monotonic_s": time.monotonic(), "gpu_backend_verified": False if require_gpu else None,
0202 |                "offloaded_layers": None, "error": f"{type(exc).__name__}: {exc}", **metadata}
0203 |         rows.append(row)
0204 |         write_jsonl(output, rows)
0205 |         raise
0206 |     rows.append(row)
0207 |     write_jsonl(output, rows)
0208 |     return row
0209 |
0210 |
0211 | def baseline(args):
0212 |     cores = effective_cpu_count()
0213 |     return {"layers": args.initial_layers, "threads": cores, "batch": 256, "ubatch": 128, "flash_attention": False}
0214 |
0215 |
0216 | def candidates(args, base):
0217 |     total = args.total_layers
0218 |     max_layers = total if total is not None else read_gguf_block_count(args.model_path)
0219 |     half_layers = max(1, max_layers // 2)
0220 |     cores = effective_cpu_count()
0221 |     half_threads = max(1, cores // 2)
0222 |     options = [
0223 |         ("layers", [half_layers, max_layers]),
0224 |         ("threads", [half_threads, cores]),
0225 |         ("batch", [256, 512]),
0226 |         ("ubatch", [128, 256]),
0227 |         ("flash_attention", [False, True]),
0228 |     ]
0229 |     rows = []
0230 |     seen = set()
0231 |     for factor, values in options:
0232 |         for value in values:
0233 |             cfg = dict(base)
0234 |             cfg[factor] = value
0235 |             fingerprint = tuple(sorted(cfg.items()))
0236 |             if fingerprint in seen or cfg == base:
0237 |                 continue
0238 |             seen.add(fingerprint)
0239 |             rows.append((factor, cfg))
0240 |     return rows
0241 |
0242 |
0243 | def affinity_cpu_count():
0244 |     if hasattr(os, "sched_getaffinity"):
0245 |         try:
0246 |             return max(1, len(os.sched_getaffinity(0)))
0247 |         except OSError:
0248 |             pass
0249 |     try:
0250 |         import psutil
0251 |         affinity = psutil.Process().cpu_affinity()
0252 |         if affinity:
0253 |             return len(affinity)
0254 |     except (ImportError, OSError, AttributeError, NotImplementedError):
0255 |         pass
0256 |     return max(1, os.cpu_count() or 1)
0257 |
0258 |
0259 | def cgroup_cpu_quota_cores(cgroup_root=Path("/sys/fs/cgroup")):
0260 |     """Return a finite cgroup CPU quota in cores, or None when unlimited."""
0261 |     try:
0262 |         quota, period = (cgroup_root / "cpu.max").read_text().split()[:2]
0263 |         if quota != "max":
0264 |             quota_value, period_value = int(quota), int(period)
0265 |             return quota_value / period_value if quota_value > 0 and period_value > 0 else None
0266 |     except (OSError, ValueError, IndexError):
0267 |         pass
0268 |     for directory in (cgroup_root / "cpu", cgroup_root):
0269 |         try:
0270 |             quota_value = int((directory / "cpu.cfs_quota_us").read_text().strip())
0271 |             period_value = int((directory / "cpu.cfs_period_us").read_text().strip())
0272 |             if quota_value > 0 and period_value > 0:
0273 |                 return quota_value / period_value
0274 |         except (OSError, ValueError):
0275 |             continue
0276 |     return None
0277 |
0278 |
0279 | def effective_cpu_count(affinity_count=None, quota_cores=None):
0280 |     """Cap affinity CPUs by the floor of quota, retaining at least one CPU."""
0281 |     affinity_count = affinity_count if affinity_count is not None else affinity_cpu_count()
0282 |     quota_cores = cgroup_cpu_quota_cores() if quota_cores is None else quota_cores
0283 |     if quota_cores is None:
0284 |         return max(1, affinity_count)
0285 |     return max(1, min(affinity_count, int(quota_cores)))
0286 |
0287 |
0288 | def write_jsonl(path, rows):
0289 |     with path.open("w", encoding="utf-8") as f:
0290 |         for row in rows:
0291 |             f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
0292 |
0293 |
0294 | def check_preflight(args):
0295 |     if args.output.exists() and any(args.output.iterdir()):
0296 |         raise FileExistsError(f"refusing to overwrite non-empty campaign directory: {args.output}")
0297 |     if not args.model_path.is_file():
0298 |         raise FileNotFoundError(f"modelo local não encontrado: {args.model_path}; preflight não baixa pesos")
0299 |     if not os.access(args.model_path, os.R_OK):
0300 |         raise PermissionError(f"modelo sem permissão de leitura: {args.model_path}")
0301 |     if not shutil.which(args.server_bin) and not Path(args.server_bin).is_file():
0302 |         raise FileNotFoundError(f"llama-server ausente: {args.server_bin}")
0303 |     if measure is None:
0304 |         raise RuntimeError("p2_meter.measure indisponível; prepare o cliente HTTPX local")
0305 |     if args.require_gpu and not shutil.which("nvidia-smi"):
0306 |         raise RuntimeError("nvidia-smi ausente e REQUIRE_GPU=1")
0307 |     nvidia_info = []
0308 |     if shutil.which("nvidia-smi"):
0309 |         query = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,clocks.current.graphics,clocks.current.memory",
0310 |                                "--format=csv,noheader,nounits"], text=True, capture_output=True, timeout=10)
0311 |         if query.returncode == 0:
0312 |             for fields in csv.reader(query.stdout.splitlines(), skipinitialspace=True):
0313 |                 if len(fields) >= 5:
0314 |                     nvidia_info.append({"index": int(fields[0]), "name": fields[1], "driver_version": fields[2],
0315 |                                         "graphics_clock_mhz": fields[3], "memory_clock_mhz": fields[4]})
0316 |     if args.require_gpu:
0317 |         if not nvidia_info:
0318 |             raise RuntimeError("nvidia-smi não retornou GPU utilizável")
0319 |         gpu_ids = {item["index"] for item in nvidia_info}
0320 |         if args.gpu_index is None:
0321 |             if len(gpu_ids) != 1:
0322 |                 raise RuntimeError("mais de uma GPU NVIDIA disponível; selecione P2_GPU_INDEX explicitamente")
0323 |             args.gpu_index = next(iter(gpu_ids))
0324 |         if args.gpu_index not in gpu_ids:
0325 |             raise RuntimeError(f"GPU selecionada {args.gpu_index} não está em nvidia-smi: {sorted(gpu_ids)}")
0326 |     controlled = {"-m", "--model", "--ctx-size", "-c", "--n-gpu-layers", "-ngl", "--parallel",
0327 |                   "-t", "--threads", "-b", "--batch-size", "-ub", "--ubatch-size", "--flash-attn",
0328 |                   "--alias", "--host", "--port", "--device", "-dev", "-lv", "--verbosity",
0329 |                   "--log-verbosity"}
0330 |     conflicts = [flag for flag in args.server_extra if flag in controlled]
0331 |     if conflicts:
0332 |         raise ValueError(f"--server-extra não pode substituir opções controladas da campanha: {conflicts}")
0333 |     parsed = urlsplit(args.url)
0334 |     if parsed.scheme != "http" or parsed.hostname != args.host or parsed.port != args.port or parsed.path not in ("", "/"):
0335 |         raise ValueError("--url deve corresponder ao host/porta locais lançados e não conter path")
0336 |     with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
0337 |         probe.settimeout(.3)
0338 |         if probe.connect_ex((args.host, args.port)) == 0:
0339 |             raise RuntimeError(f"porta {args.host}:{args.port} já está atendendo; recusando medir servidor alheio")
0340 |     digest = hashlib.sha256()
0341 |     with args.model_path.open("rb") as model_file:
0342 |         for chunk in iter(lambda: model_file.read(8 * 1024 * 1024), b""):
0343 |             digest.update(chunk)
0344 |     gguf_block_count = read_gguf_block_count(args.model_path)
0345 |     if args.total_layers is not None and args.total_layers != gguf_block_count:
0346 |         raise ValueError(f"--total-layers={args.total_layers} diverge do GGUF block_count={gguf_block_count}")
0347 |     block_count = gguf_block_count
0348 |     binary = shutil.which(args.server_bin) or args.server_bin
0349 |     binary_digest = hashlib.sha256()
0350 |     with Path(binary).open("rb") as executable:
0351 |         for chunk in iter(lambda: executable.read(1024 * 1024), b""):
0352 |             binary_digest.update(chunk)
0353 |     try:
0354 |         version_result = subprocess.run([binary, "--version"], text=True, capture_output=True, timeout=10)
0355 |         version_text = "\n".join((version_result.stdout, version_result.stderr)).strip()
0356 |         match = __import__("re").search(r"(?im)^version:\s*(.+)$", version_text)
0357 |         version = match.group(1).strip() if match else (version_text.splitlines()[0] if version_text else None)
0358 |     except (OSError, subprocess.SubprocessError):
0359 |         version = None
0360 |     affinity_count = affinity_cpu_count()
0361 |     quota_cores = cgroup_cpu_quota_cores()
0362 |     equipment = {"platform": platform.platform(), "cpu_model": platform.processor() or None,
0363 |                  "logical_cpu_count": os.cpu_count(), "allowed_cpu_ids": None,
0364 |                  "cpu_affinity_method": None, "cgroup_cpu_quota_cores": quota_cores,
0365 |                  "gpu": None}
0366 |     try:
0367 |         if hasattr(os, "sched_getaffinity"):
0368 |             equipment["allowed_cpu_ids"] = sorted(os.sched_getaffinity(0))
0369 |             equipment["cpu_affinity_method"] = "os.sched_getaffinity"
0370 |         else:
0371 |             import psutil
0372 |             try:
0373 |                 equipment["allowed_cpu_ids"] = psutil.Process().cpu_affinity()
0374 |                 equipment["cpu_affinity_method"] = "psutil.Process.cpu_affinity"
0375 |             except (OSError, AttributeError, NotImplementedError):
0376 |                 equipment["allowed_cpu_ids"] = list(range(os.cpu_count() or 0))
0377 |                 equipment["cpu_affinity_method"] = "all visible CPUs; OS did not expose process affinity"
0378 |     except (OSError, AttributeError, ImportError, NotImplementedError):
0379 |         equipment["cpu_affinity_method"] = "unavailable"
0380 |     if platform.system() == "Darwin":
0381 |         try:
0382 |             report = subprocess.run(["system_profiler", "-json", "SPHardwareDataType", "SPDisplaysDataType"],
0383 |                                     text=True, capture_output=True, timeout=20, check=True)
0384 |             info = json.loads(report.stdout)
0385 |             hardware = (info.get("SPHardwareDataType") or [{}])[0]
0386 |             displays = info.get("SPDisplaysDataType") or []
0387 |             equipment["hardware"] = {key: hardware.get(key) for key in
0388 |                                       ("machine_name", "machine_model", "chip_type", "physical_memory")
0389 |                                       if hardware.get(key) is not None}
0390 |             equipment["gpu"] = [{key: display.get(key) for key in
0391 |                                   ("sppci_model", "spdisplays_vendor", "spdisplays_vram")
0392 |                                   if display.get(key) is not None} for display in displays]
0393 |         except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
0394 |             equipment["hardware_capture_error"] = "system_profiler unavailable or timed out"
0395 |     elif shutil.which("nvidia-smi"):
0396 |         try:
0397 |             raw = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,clocks.current.graphics,clocks.current.memory",
0398 |                                   "--format=csv,noheader,nounits"], text=True, capture_output=True, timeout=10, check=True)
0399 |             equipment["gpu"] = nvidia_info
0400 |         except (OSError, subprocess.SubprocessError):
0401 |             equipment["gpu_capture_error"] = "nvidia-smi query failed"
0402 |     equipment["profilers"] = {name: shutil.which(name) for name in ("nsys", "ncu", "nvprof", "powermetrics")}
0403 |     equipment["selected_gpu_index"] = args.gpu_index
0404 |     equipment["allowed_cpu_count"] = (len(equipment["allowed_cpu_ids"])
0405 |                                        if equipment["allowed_cpu_ids"] is not None else None)
0406 |     equipment["effective_cpu_count_for_benchmark"] = effective_cpu_count(
0407 |         equipment["allowed_cpu_count"] or affinity_count, quota_cores)
0408 |     return {"host": platform.node(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
0409 |             "model_path": str(args.model_path), "model_bytes": args.model_path.stat().st_size,
0410 |             "model_sha256": digest.hexdigest(), "model_block_count": block_count,
0411 |             "server_bin": binary, "server_binary_sha256": binary_digest.hexdigest(), "server_version": version,
0412 |             "nvidia_smi": shutil.which("nvidia-smi"), "url": args.url,
0413 |             "equipment": equipment, "require_gpu": args.require_gpu, "selected_gpu_index": args.gpu_index,
0414 |             "request_concurrency": 1,
0415 |             "preflight_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
0416 |
0417 |
0418 | def run_request(args, telemetry, url, model, prompt, n_prompt, max_tokens, phase, cfg, index):
0419 |     messages = [{"role": "user", "content": prompt}]
0420 |     metadata = {"phase": phase, "config": cfg, "request_index": index, "content_tokens": n_prompt,
0421 |                 "max_tokens": max_tokens, "one_request_at_a_time": True}
0422 |     try:
0423 |         with telemetry.sample(phase, metadata):
0424 |             row = measure(url, model, messages, max_tokens, request_id=f"{phase}-{index}")
0425 |     except Exception as exc:
0426 |         row = {"valid": False, "error": f"{type(exc).__name__}: {exc}", "prompt_tokens": None,
0427 |                "completion_tokens": None, "ttft_s": None, "e2e_s": None,
0428 |                "decode_tokens_s": None, "effective_tokens_s": None}
0429 |     row.update(metadata)
0430 |     row["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
0431 |     row["content_token_count"] = n_prompt
0432 |     row["prompt_token_delta_template_usage"] = (row.get("prompt_tokens") - n_prompt
0433 |                                                   if isinstance(row.get("prompt_tokens"), int) else None)
0434 |     return row
0435 |
0436 |
0437 | def run_batch(args, telemetry, url, model, prompts, max_tokens, phase, cfg, start_index, block_metadata):
0438 |     """Measure a fixed three-context block with serial HTTPX requests."""
0439 |     ordered = []
0440 |     for position, (prompt, n_prompt) in enumerate(prompts):
0441 |         context = dict(block_metadata)
0442 |         context.update({"phase": phase, "config": cfg, "context_bucket": n_prompt,
0443 |                         "content_tokens": n_prompt, "one_request_at_a_time": True})
0444 |         row = run_request(args, telemetry, url, model, prompt, n_prompt, max_tokens,
0445 |                           phase, cfg, start_index + position + 1)
0446 |         row.update(context)
0447 |         ordered.append(row)
0448 |     return ordered
0449 |
0450 |
0451 | def collect_diagnostics(args, telemetry, prompts, cfg, metadata, start_index):
0452 |     rows = [run_request(args, telemetry, args.url, args.model_alias, prompts[128], 128,
0453 |                         16, "first_response", cfg, start_index)]
0454 |     for n in (128, 1024, 4096):
0455 |         rows.append(run_request(args, telemetry, args.url, args.model_alias, prompts[n], n,
0456 |                                 16, "warmup", cfg, start_index + len(rows)))
0457 |     for row in rows:
0458 |         row.update(metadata)
0459 |     return rows
0460 |
0461 |
0462 | def start_server(args, cfg, log_path):
0463 |     log = log_path.open("ab")
0464 |     log.write(("P2_EFFECTIVE_THREADS " + json.dumps(
0465 |         {"threads_generation": cfg["threads"], "threads_batch": cfg["threads"],
0466 |          "cgroup_cpu_quota_cores": cgroup_cpu_quota_cores()}, sort_keys=True) + "\n").encode())
0467 |     log.flush()
0468 |     env = os.environ.copy()
0469 |     if args.require_gpu and args.gpu_index is not None:
0470 |         env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_index)
0471 |     proc = subprocess.Popen(server_args(args, cfg), stdout=log, stderr=subprocess.STDOUT,
0472 |                             start_new_session=True, env=env)
0473 |     return proc, log
0474 |
0475 |
0476 | def start_confirmation(args, proc, telemetry, block, condition, cfg, startup_rows,
0477 |                        output_dir, model_block_count):
0478 |     """Validate confirmation server startup using its own log file."""
0479 |     log_path = output_dir / f"server-confirm-b{block}-{condition}.log"
0480 |     metadata = {"phase": "confirmation_startup", "block": block,
0481 |                 "condition": condition, "config": cfg}
0482 |     return start_and_wait(args.url, proc, args.startup_timeout, telemetry, metadata,
0483 |                           startup_rows, output_dir / "startup.jsonl", log_path=log_path,
0484 |                           require_gpu=args.require_gpu, model_block_count=model_block_count)
0485 |
0486 |
0487 | def stop_server(proc, log):
0488 |     if proc.poll() is None:
0489 |         proc.terminate()
0490 |         try:
0491 |             proc.wait(timeout=25)
0492 |         except subprocess.TimeoutExpired:
0493 |             proc.kill()
0494 |             proc.wait(timeout=5)
0495 |     log.close()
0496 |
0497 |
0498 | def execute(args):
0499 |     if not args.smoke and not args.require_gpu:
0500 |         raise ValueError("campanha formal exige GPU NVIDIA verificada; use --smoke para validação técnica local")
0501 |     args.output.mkdir(parents=True, exist_ok=True)
0502 |     pre = check_preflight(args)
0503 |     base = baseline(args)
0504 |     tuning_block_count = 1 if args.smoke else 3
0505 |     confirmation_block_count = 2 if args.smoke else 10
0506 |     max_tokens = 16 if args.smoke else args.max_tokens
0507 |     manifest = {"schema_version": 1, "campaign": "p2-llama-local",
0508 |                 "campaign_type": "technical-smoke-validation-only" if args.smoke else "formal-p2",
0509 |                 "complete": False, "measurement_client": "p2_meter.measure HTTPX per request",
0510 |                 "preflight": pre,
0511 |                 "protocol": {"context_tokens": [128, 1024, 4096], "max_new_tokens": max_tokens,
0512 |                              "server_context": args.context, "startup_warmup_separate": True,
0513 |                              "tuning_blocks": tuning_block_count, "confirmation_blocks": confirmation_block_count,
0514 |                              "confirmation_order": "AB/BA balanced; A/B prompts disjoint from tuning",
0515 |                              "one_request_at_a_time": True, "target_ttft_s_at_1024": 1.0,
0516 |                              "target_decode_tokens_s": 20.0, "prompt_content_token_counts": [128, 1024, 4096],
0517 |                              "measurement_client": "HTTPX SSE; serial one request per call",
0518 |                              "reduced_smoke": args.smoke, "academic_result": not args.smoke},
0519 |                 "baseline_config": base, "factorial_grid": []}
0520 |     (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
0521 |
0522 |     tuning_rows, confirmation_rows, diagnostic_rows, startup_rows = [], [], [], []
0523 |     with Telemetry(args.output, args.telemetry_interval, args.gpu_index) as telemetry:
0524 |         # Start baseline once; tokenizer calibration must happen with the local
0525 |         # model server alive. All tuning and confirmation prompts are made here.
0526 |         proc, log = start_server(args, base, args.output / "llama-server-startup.log")
0527 |         try:
0528 |             start_and_wait(args.url, proc, args.startup_timeout, telemetry,
0529 |                            {"phase": "baseline_startup", "config": base}, startup_rows,
0530 |                            args.output / "startup.jsonl", log_path=args.output / "llama-server-startup.log",
0531 |                            require_gpu=args.require_gpu, model_block_count=pre["model_block_count"])
0532 |             prompts = {n: make_prompt(args.url, n, PROMPT_SEEDS[(n // 128) % len(PROMPT_SEEDS)])
0533 |                        for n in (128, 1024, 4096)}
0534 |             confirmation_prompts = []
0535 |             for i in range(10):
0536 |                 block = {n: make_prompt(args.url, n, PROMPT_SEEDS[i % len(PROMPT_SEEDS)] +
0537 |                                         f" Experimento de confirmação {i + 1}, contexto {n}: ")
0538 |                          for n in (128, 1024, 4096)}
0539 |                 confirmation_prompts.append(block)
0540 |             demo_prompt = make_prompt(args.url, 1024,
0541 |                                       "Demonstração ao vivo, mesma pergunta para baseline e configuração escolhida. ")
0542 |             manifest["prompt_hashes"] = {str(n): hashlib.sha256(p.encode()).hexdigest() for n, p in prompts.items()}
0543 |             manifest["confirmation_prompt_hashes"] = [
0544 |                 {str(n): hashlib.sha256(p.encode()).hexdigest() for n, p in block.items()}
0545 |                 for block in confirmation_prompts]
0546 |             manifest["demo_prompt_sha256"] = hashlib.sha256(demo_prompt.encode()).hexdigest()
0547 |             manifest["launch"] = {"host": args.host, "port": args.port, "context": args.context,
0548 |                                    "server_bin": shutil.which(args.server_bin) or args.server_bin,
0549 |                                    "model_path": str(args.model_path), "model_alias": args.model_alias,
0550 |                                    "server_extra": args.server_extra,
0551 |                                    "startup_timeout": args.startup_timeout,
0552 |                                    "require_gpu": args.require_gpu,
0553 |                                    "selected_gpu_index": args.gpu_index}
0554 |             (args.output / "prompts.json").write_text(json.dumps({
0555 |                 "tuning": {str(n): p for n, p in prompts.items()},
0556 |                 "confirmation": [{str(n): p for n, p in block.items()} for block in confirmation_prompts],
0557 |                 "demo": demo_prompt}, ensure_ascii=False), encoding="utf-8")
0558 |             (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
0559 |             warmups = []
0560 |             first_response = run_request(args, telemetry, args.url, args.model_alias, prompts[128], 128,
0561 |                                          16, "first_response", base, 0)
0562 |             if not first_response.get("valid"):
0563 |                 write_jsonl(args.output / "first-response.jsonl", [first_response])
0564 |                 raise RuntimeError(f"baseline first response invalid: {first_response.get('error')}")
0565 |             write_jsonl(args.output / "first-response.jsonl", [first_response])
0566 |             warmups = [run_request(args, telemetry, args.url, args.model_alias, prompts[n], n,
0567 |                                    16, "warmup", base, n) for n in (128, 1024, 4096)]
0568 |             write_jsonl(args.output / "warmup.jsonl", warmups)
0569 |             if not all(row.get("valid") for row in warmups):
0570 |                 raise RuntimeError("baseline warmup request invalid; consult warmup.jsonl")
0571 |         finally:
0572 |             stop_server(proc, log)
0573 |
0574 |         # For each factor, compare current vs. candidates in three paired blocks
0575 |         # with AB/BA/AB order; select by medians, then carry the winner forward.
0576 |         grid = candidates(args, base)
0577 |         manifest["factorial_grid"] = [{"factor": k, **v} for k, v in grid]
0578 |         rng = random.Random(args.seed)
0579 |         current = dict(base)
0580 |         grouped = {}
0581 |         for factor, cfg in grid:
0582 |             grouped.setdefault(factor, []).append(cfg)
0583 |         for factor, base_cfgs in grouped.items():
0584 |             factor_values = list(dict.fromkeys(cfg[factor] for cfg in base_cfgs))
0585 |             candidates_now = []
0586 |             for value in factor_values:
0587 |                 candidate = dict(current)
0588 |                 candidate[factor] = value
0589 |                 if candidate != current and candidate not in candidates_now:
0590 |                     candidates_now.append(candidate)
0591 |             choices = [current] + candidates_now
0592 |             factor_rows = []
0593 |             for block in range(1, tuning_block_count + 1):
0594 |                 block_choices = list(enumerate(choices))
0595 |                 if block % 2 == 0:
0596 |                     block_choices.reverse()
0597 |                 for choice_index, cfg in block_choices:
0598 |                     config_id = "current" if choice_index == 0 else f"{factor}-{choice_index}"
0599 |                     proc, log = start_server(args, cfg, args.output / f"server-tuning-{factor}-b{block}-{config_id}.log")
0600 |                     try:
0601 |                         start_and_wait(args.url, proc, args.startup_timeout, telemetry,
0602 |                                        {"phase": "tuning_startup", "block": block,
0603 |                                         "factor": factor, "config": cfg}, startup_rows,
0604 |                                        args.output / "startup.jsonl", log_path=args.output / f"server-tuning-{factor}-b{block}-{config_id}.log",
0605 |                                        require_gpu=args.require_gpu, model_block_count=pre["model_block_count"])
0606 |                         diagnostics = collect_diagnostics(args, telemetry, prompts, cfg,
0607 |                                                           {"block": block, "factor": factor,
0608 |                                                            "config_id": config_id,
0609 |                                                            "condition": "current" if choice_index == 0 else "candidate"},
0610 |                                                           len(diagnostic_rows) + 1)
0611 |                         diagnostic_rows.extend(diagnostics)
0612 |                         write_jsonl(args.output / "diagnostics.jsonl", diagnostic_rows)
0613 |                         if not all(row.get("valid") for row in diagnostics):
0614 |                             raise RuntimeError("first response/warmup diagnostic invalid")
0615 |                         measured = run_batch(args, telemetry, args.url, args.model_alias,
0616 |                                              [(prompts[n], n) for n in (128, 1024, 4096)],
0617 |                                              max_tokens, "tuning", cfg, len(tuning_rows),
0618 |                                              {"block": block, "factor": factor, "config_id": config_id,
0619 |                                               "condition": "current" if choice_index == 0 else "candidate"})
0620 |                         for row in measured:
0621 |                             tuning_rows.append(row)
0622 |                             factor_rows.append(row)
0623 |                         write_jsonl(args.output / "tuning.jsonl", tuning_rows)
0624 |                         if choice_index == 0 and not all(row.get("valid") for row in measured):
0625 |                             raise RuntimeError("current tuning batch invalid")
0626 |                     except Exception as exc:
0627 |                         if choice_index == 0:
0628 |                             raise
0629 |                         for n in (128, 1024, 4096):
0630 |                             row = {"valid": False, "error": f"{type(exc).__name__}: {exc}",
0631 |                                    "prompt_tokens": None, "completion_tokens": None,
0632 |                                    "ttft_s": None, "decode_tokens_s": None, "effective_tokens_s": None,
0633 |                                    "config": cfg, "block": block, "factor": factor,
0634 |                                    "config_id": config_id, "condition": "candidate", "context_bucket": n}
0635 |                             tuning_rows.append(row)
0636 |                             factor_rows.append(row)
0637 |                             write_jsonl(args.output / "tuning.jsonl", tuning_rows)
0638 |                     finally:
0639 |                         stop_server(proc, log)
0640 |             current = choose_factor(factor_rows, factor, current, candidates_now,
0641 |                                     min_repetitions=1 if args.smoke else 3)
0642 |         write_jsonl(args.output / "tuning.jsonl", tuning_rows)
0643 |         winner = current
0644 |         manifest["selected_config"] = winner
0645 |         (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
0646 |
0647 |         # Confirmation: ten disjoint prompt blocks, each with all three lengths;
0648 |         # A/B reuse the same prompt within a pair, and block order is balanced.
0649 |         for block in range(1, confirmation_block_count + 1):
0650 |             order = [("A", base), ("B", winner)] if block % 2 else [("B", winner), ("A", base)]
0651 |             for position, (condition, cfg) in enumerate(order):
0652 |                 proc, log = start_server(args, cfg, args.output / f"server-confirm-b{block}-{condition}.log")
0653 |                 try:
0654 |                     start_confirmation(args, proc, telemetry, block, condition, cfg,
0655 |                                        startup_rows, args.output, pre["model_block_count"])
0656 |                     diagnostics = collect_diagnostics(args, telemetry,
0657 |                                                       confirmation_prompts[block - 1], cfg,
0658 |                                                       {"block": block, "condition": condition,
0659 |                                                        "order": position + 1},
0660 |                                                       len(diagnostic_rows) + 1)
0661 |                     diagnostic_rows.extend(diagnostics)
0662 |                     write_jsonl(args.output / "diagnostics.jsonl", diagnostic_rows)
0663 |                     if not all(row.get("valid") for row in diagnostics):
0664 |                         raise RuntimeError(f"{condition} first response/warmup invalid in confirmation block {block}")
0665 |                     prompts_for_batch = [(confirmation_prompts[block - 1][n], n) for n in (128, 1024, 4096)]
0666 |                     hashes = manifest.setdefault("confirmation_pair_hashes", {})
0667 |                     for prompt, n in prompts_for_batch:
0668 |                         key = f"confirm-{block:02d}-{n}"
0669 |                         digest = hashlib.sha256(prompt.encode()).hexdigest()
0670 |                         if key in hashes and hashes[key] != digest:
0671 |                             raise RuntimeError(f"A/B prompt mismatch: {key}")
0672 |                         hashes[key] = digest
0673 |                     measured = run_batch(args, telemetry, args.url, args.model_alias,
0674 |                                          prompts_for_batch, max_tokens, "confirmation", cfg,
0675 |                                          len(confirmation_rows),
0676 |                                          {"block": block, "condition": condition, "order": position + 1})
0677 |                     for row in measured:
0678 |                         n = row["context_bucket"]
0679 |                         row.update({"block": block, "condition": condition, "order": position + 1,
0680 |                                     "context_bucket": n, "pair_id": f"confirm-{block:02d}-{n}"})
0681 |                         confirmation_rows.append(row)
0682 |                     write_jsonl(args.output / "confirmation.jsonl", confirmation_rows)
0683 |                     (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
0684 |                 finally:
0685 |                     stop_server(proc, log)
0686 |         write_jsonl(args.output / "confirmation.jsonl", confirmation_rows)
0687 |     expected_confirmation_requests = confirmation_block_count * 3 * 2
0688 |     if len(confirmation_rows) != expected_confirmation_requests or not all(r.get("valid") for r in confirmation_rows):
0689 |         raise RuntimeError("confirmation incomplete/invalid; campaign retained with complete=false")
0690 |     confirm_index = {(row.get("pair_id"), row.get("context_bucket"), row.get("condition")): row
0691 |                      for row in confirmation_rows}
0692 |     for block in range(1, confirmation_block_count + 1):
0693 |         for context in (128, 1024, 4096):
0694 |             pair_id = f"confirm-{block:02d}-{context}"
0695 |             a = confirm_index[(pair_id, context, "A")]
0696 |             b = confirm_index[(pair_id, context, "B")]
0697 |             if (not isinstance(a.get("prompt_tokens"), int) or a["prompt_tokens"] <= 0
0698 |                     or a.get("prompt_tokens") != b.get("prompt_tokens")
0699 |                     or a.get("prompt_sha256") != b.get("prompt_sha256")):
0700 |                 raise RuntimeError(f"confirmation A/B prompt mismatch or missing usage: {pair_id}")
0701 |     manifest["complete"] = True
0702 |     manifest["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
0703 |     (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
0704 |     make_demo(args.output)
0705 |     return args.output
0706 |
0707 |
0708 | def median(values):
0709 |     values = sorted(values)
0710 |     if not values:
0711 |         return None
0712 |     n = len(values)
0713 |     return values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2
0714 |
0715 |
0716 | def choose_factor(rows, factor, current, candidates_cfg, min_repetitions=3):
0717 |     configs = [current] + candidates_cfg
0718 |     scores = []
0719 |     for cfg in configs:
0720 |         selected = [r for r in rows if r.get("config") == cfg]
0721 |         by_context = {n: [r for r in selected if r.get("context_bucket") == n] for n in (128, 1024, 4096)}
0722 |         valid = all(len(by_context[n]) == min_repetitions and all(r.get("valid") for r in by_context[n])
0723 |                     for n in by_context)
0724 |         ttft1024 = median([r.get("ttft_s") for r in by_context[1024]
0725 |                            if isinstance(r.get("ttft_s"), (int, float))])
0726 |         decode1024 = median([r.get("decode_tokens_s") for r in by_context[1024]
0727 |                              if isinstance(r.get("decode_tokens_s"), (int, float))])
0728 |         stable = valid and all(isinstance(by_context[n][i].get("decode_tokens_s"), (int, float))
0729 |                                for n in by_context for i in range(min_repetitions))
0730 |         qualifies = stable and isinstance(ttft1024, (int, float)) and ttft1024 <= 1.0 \
0731 |             and isinstance(decode1024, (int, float)) and decode1024 >= 20
0732 |         scores.append((qualifies, stable, ttft1024 if isinstance(ttft1024, (int, float)) else float("inf"),
0733 |                        decode1024 or 0, cfg))
0734 |     eligible = [s for s in scores if s[0]]
0735 |     if eligible:
0736 |         return min(eligible, key=lambda x: (x[2], x[4] != current, -x[3]))[-1]
0737 |     stable = [s for s in scores if s[1]]
0738 |     if stable:
0739 |         return max(stable, key=lambda x: (x[3], x[4] == current))[-1]
0740 |     return dict(current)
0741 |
0742 |
0743 | def make_demo(output):
0744 |     rows = [json.loads(line) for line in (output / "confirmation.jsonl").read_text().splitlines() if line]
0745 |     result = {"confirmation_requests": len(rows), "valid_requests": sum(bool(r.get("valid")) for r in rows),
0746 |               "ttft_s": [r.get("ttft_s") for r in rows], "decode_tokens_s": [r.get("decode_tokens_s") for r in rows],
0747 |               "effective_tokens_s": [r.get("effective_tokens_s") for r in rows],
0748 |               "context_tokens": [r.get("context_bucket") for r in rows],
0749 |               "note": "resumo da confirmação; ver protocolo no manifest.json"}
0750 |     (output / "demo-summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
0751 |
0752 |
0753 | def parse_args(argv=None):
0754 |     p = argparse.ArgumentParser(description=__doc__)
0755 |     p.add_argument("--model-path", type=Path, required=True)
0756 |     p.add_argument("--model-alias", default="p2-local")
0757 |     p.add_argument("--server-bin", default="llama-server")
0758 |     p.add_argument("--server-extra", nargs="*", default=[])
0759 |     p.add_argument("--server-extra-json", default="[]")
0760 |     p.add_argument("--host", default="127.0.0.1")
0761 |     p.add_argument("--port", type=int, default=8080)
0762 |     p.add_argument("--url", default="http://127.0.0.1:8080")
0763 |     p.add_argument("--context", type=int, default=8192)
0764 |     p.add_argument("--initial-layers", type=int, default=999)
0765 |     p.add_argument("--total-layers", type=int)
0766 |     p.add_argument("--max-tokens", type=int, default=128)
0767 |     p.add_argument("--startup-timeout", type=int, default=1800)
0768 |     p.add_argument("--telemetry-interval", type=float, default=1.0)
0769 |     p.add_argument("--gpu-index", type=int)
0770 |     p.add_argument("--require-gpu", action=argparse.BooleanOptionalAction, default=True)
0771 |     p.add_argument("--smoke", action="store_true", help="reduced technical validation; never an academic result")
0772 |     p.add_argument("--seed", type=int, default=20261201)
0773 |     p.add_argument("--output", type=Path, default=ROOT / "results" / "p2-campaign")
0774 |     args = p.parse_args(argv)
0775 |     try:
0776 |         extras = json.loads(args.server_extra_json)
0777 |         if not isinstance(extras, list) or not all(isinstance(v, str) for v in extras):
0778 |             raise ValueError("must be a JSON string array")
0779 |         args.server_extra = extras + args.server_extra
0780 |     except (json.JSONDecodeError, ValueError) as exc:
0781 |         p.error(f"invalid --server-extra-json: {exc}")
0782 |     return args
0783 |
0784 |
0785 | if __name__ == "__main__":
0786 |     try:
0787 |         print(execute(parse_args()))
0788 |     except Exception as exc:
0789 |         print(f"p2 campaign failed: {exc}", file=sys.stderr)
0790 |         sys.exit(2)
```

## scripts/p2_telemetry.py

SHA-256: `e516289a9112d281502de8882ebe4de1ee5add6f49e17d893347d8c0169987a0`.

| Função/classe | Linhas |
|---|---|
| `_read_proc_meminfo` | 17–27 |
| `_read_vmstat` | 30–55 |
| `_apple_gpu_stats` | 58–79 |
| `_gpu_rows` | 82–112 |
| `Telemetry` | 115–214 |
| `__init__` | 116–127 |
| `_sample` | 129–167 |
| `_run` | 169–179 |
| `sample` | 182–198 |
| `close` | 200–207 |
| `__enter__` | 209–211 |
| `__exit__` | 213–214 |
| `value` | 69–72 |
| `number` | 99–103 |

```text
0001 | #!/usr/bin/env python3
0002 | """Low-overhead host/GPU telemetry sampler for the single-request P2 campaign."""
0003 | from __future__ import annotations
0004 |
0005 | import csv
0006 | import json
0007 | import os
0008 | import platform
0009 | from pathlib import Path
0010 | import shutil
0011 | import subprocess
0012 | import threading
0013 | import time
0014 | from contextlib import contextmanager
0015 |
0016 |
0017 | def _read_proc_meminfo():
0018 |     result = {}
0019 |     try:
0020 |         for line in Path("/proc/meminfo").read_text().splitlines():
0021 |             key, _, rest = line.partition(":")
0022 |             fields = rest.split()
0023 |             if fields and fields[0].isdigit():
0024 |                 result[key] = int(fields[0]) * 1024
0025 |     except OSError:
0026 |         pass
0027 |     return result
0028 |
0029 |
0030 | def _read_vmstat():
0031 |     result = {}
0032 |     try:
0033 |         for line in Path("/proc/vmstat").read_text().splitlines():
0034 |             key, _, value = line.partition(" ")
0035 |             if value.isdigit() and key in {"pswpin", "pswpout", "pgfault", "pgmajfault"}:
0036 |                 result[key] = int(value)
0037 |     except OSError:
0038 |         pass
0039 |     if not result and platform.system() == "Darwin":
0040 |         try:
0041 |             raw = subprocess.check_output(["vm_stat"], text=True, stderr=subprocess.DEVNULL, timeout=2)
0042 |             for line in raw.splitlines():
0043 |                 key, sep, value = line.partition(":")
0044 |                 if not sep:
0045 |                     continue
0046 |                 digits = "".join(ch for ch in value if ch.isdigit())
0047 |                 if digits:
0048 |                     counter = {"Translation faults": "vm_translation_faults",
0049 |                                "Pageins": "vm_pageins", "Pageouts": "vm_pageouts",
0050 |                                "Swapins": "vm_swapins", "Swapouts": "vm_swapouts"}.get(key.strip())
0051 |                     if counter:
0052 |                         result[counter] = int(digits)
0053 |         except (OSError, subprocess.SubprocessError):
0054 |             pass
0055 |     return result
0056 |
0057 |
0058 | def _apple_gpu_stats():
0059 |     if platform.system() != "Darwin":
0060 |         return {}
0061 |     try:
0062 |         raw = subprocess.check_output(["ioreg", "-r", "-c", "IOAccelerator", "-d", "1"],
0063 |                                       text=True, stderr=subprocess.DEVNULL, timeout=2)
0064 |         start = raw.find('"PerformanceStatistics" = {')
0065 |         if start < 0:
0066 |             return {}
0067 |         end = raw.find("}", start)
0068 |         blob = raw[start:end]
0069 |         def value(key):
0070 |             import re
0071 |             match = re.search(r'"' + re.escape(key) + r'"\s*=\s*(\d+)', blob)
0072 |             return int(match.group(1)) if match else None
0073 |         return {"apple_gpu_device_util_pct": value("Device Utilization %"),
0074 |                 "apple_gpu_renderer_util_pct": value("Renderer Utilization %"),
0075 |                 "apple_gpu_tiler_util_pct": value("Tiler Utilization %"),
0076 |                 "apple_gpu_alloc_system_memory_bytes": value("Alloc system memory"),
0077 |                 "apple_gpu_in_use_system_memory_bytes": value("In use system memory")}
0078 |     except (OSError, subprocess.SubprocessError):
0079 |         return {}
0080 |
0081 |
0082 | def _gpu_rows(device_index=None):
0083 |     binary = shutil.which("nvidia-smi")
0084 |     if not binary:
0085 |         return []
0086 |     query = ("index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,"
0087 |              "clocks.current.graphics,clocks.current.memory,driver_version,name")
0088 |     try:
0089 |         raw = subprocess.check_output([binary, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
0090 |                                       text=True, stderr=subprocess.DEVNULL, timeout=2)
0091 |         rows = []
0092 |         for line in raw.splitlines():
0093 |             fields = [x.strip() for x in line.split(",")]
0094 |             if len(fields) != 11:
0095 |                 continue
0096 |             idx = int(fields[0])
0097 |             if device_index is not None and idx != device_index:
0098 |                 continue
0099 |             def number(s):
0100 |                 try:
0101 |                     return float(s)
0102 |                 except ValueError:
0103 |                     return None
0104 |             rows.append({"gpu_index": idx, "gpu_util_pct": number(fields[1]),
0105 |                          "gpu_memory_util_pct": number(fields[2]), "gpu_memory_used_mib": number(fields[3]),
0106 |                          "gpu_memory_total_mib": number(fields[4]), "gpu_power_w": number(fields[5]),
0107 |                          "gpu_temperature_c": number(fields[6]), "gpu_clock_graphics_mhz": number(fields[7]),
0108 |                          "gpu_clock_memory_mhz": number(fields[8]), "gpu_driver_version": fields[9],
0109 |                          "gpu_name": fields[10]})
0110 |         return rows
0111 |     except (OSError, subprocess.SubprocessError):
0112 |         return []
0113 |
0114 |
0115 | class Telemetry:
0116 |     def __init__(self, output_dir, interval_s=1.0, device_index=None):
0117 |         self.output_dir = Path(output_dir)
0118 |         self.interval_s = interval_s
0119 |         self.device_index = device_index
0120 |         self.path = self.output_dir / "telemetry.csv"
0121 |         self._stop = threading.Event()
0122 |         self._thread = None
0123 |         self._writer = None
0124 |         self._file = None
0125 |         self._lock = threading.Lock()
0126 |         self._phase = "idle"
0127 |         self._metadata = {}
0128 |
0129 |     def _sample(self):
0130 |         mem = _read_proc_meminfo()
0131 |         vm = _read_vmstat()
0132 |         row = {"timestamp_unix": time.time(), "monotonic_s": time.monotonic(), "phase": self._phase,
0133 |                "metadata_json": json.dumps(self._metadata, sort_keys=True),
0134 |                "host_mem_total_bytes": mem.get("MemTotal"), "host_mem_available_bytes": mem.get("MemAvailable"),
0135 |                "swap_total_bytes": mem.get("SwapTotal"), "swap_free_bytes": mem.get("SwapFree"),
0136 |                "pswpin": None, "pswpout": None, "pgfault": None, "pgmajfault": None,
0137 |                "vm_translation_faults": None, "vm_pageins": None, "vm_pageouts": None,
0138 |                "vm_swapins": None, "vm_swapouts": None, "cpu_util_pct": None, "cpu_count": None,
0139 |                "disk_read_bytes": None, "disk_write_bytes": None,
0140 |                "gpu_index": None, "gpu_util_pct": None, "gpu_memory_util_pct": None,
0141 |                "gpu_memory_used_mib": None, "gpu_memory_total_mib": None, "gpu_power_w": None,
0142 |                "gpu_temperature_c": None, "gpu_clock_graphics_mhz": None, "gpu_clock_memory_mhz": None,
0143 |                "gpu_driver_version": None, "gpu_name": None, "apple_gpu_device_util_pct": None,
0144 |                "apple_gpu_renderer_util_pct": None, "apple_gpu_tiler_util_pct": None,
0145 |                "apple_gpu_alloc_system_memory_bytes": None, "apple_gpu_in_use_system_memory_bytes": None, **vm}
0146 |         for gpu in _gpu_rows(self.device_index):
0147 |             row.update(gpu)
0148 |             break
0149 |         row.update(_apple_gpu_stats())
0150 |         try:
0151 |             import psutil
0152 |             cpu = psutil.cpu_percent(interval=None)
0153 |             row["cpu_util_pct"] = cpu
0154 |             row["cpu_count"] = psutil.cpu_count()
0155 |             memory = psutil.virtual_memory()
0156 |             row["host_mem_total_bytes"] = row.get("host_mem_total_bytes") or memory.total
0157 |             row["host_mem_available_bytes"] = row.get("host_mem_available_bytes") or memory.available
0158 |             swap = psutil.swap_memory()
0159 |             row["swap_total_bytes"] = row.get("swap_total_bytes") or swap.total
0160 |             row["swap_free_bytes"] = row.get("swap_free_bytes") or max(0, swap.total - swap.used)
0161 |             io = psutil.disk_io_counters()
0162 |             if io:
0163 |                 row["disk_read_bytes"] = io.read_bytes
0164 |                 row["disk_write_bytes"] = io.write_bytes
0165 |         except ImportError:
0166 |             pass
0167 |         return row
0168 |
0169 |     def _run(self):
0170 |         while not self._stop.is_set():
0171 |             row = self._sample()
0172 |             with self._lock:
0173 |                 if self._writer is None:
0174 |                     self._file = self.path.open("w", newline="", encoding="utf-8")
0175 |                     self._writer = csv.DictWriter(self._file, fieldnames=list(row))
0176 |                     self._writer.writeheader()
0177 |                 self._writer.writerow(row)
0178 |                 self._file.flush()
0179 |             self._stop.wait(self.interval_s)
0180 |
0181 |     @contextmanager
0182 |     def sample(self, label, metadata=None):
0183 |         with self._lock:
0184 |             if self._thread and self._thread.is_alive():
0185 |                 raise RuntimeError("telemetry sample blocks cannot overlap")
0186 |             self._phase = label
0187 |             self._metadata = metadata or {}
0188 |         self._stop.clear()
0189 |         self._thread = threading.Thread(target=self._run, daemon=True)
0190 |         self._thread.start()
0191 |         try:
0192 |             yield
0193 |         finally:
0194 |             self._stop.set()
0195 |             self._thread.join(timeout=max(2.0, self.interval_s * 2))
0196 |             with self._lock:
0197 |                 self._phase = "idle"
0198 |                 self._metadata = {}
0199 |
0200 |     def close(self):
0201 |         if self._thread and self._thread.is_alive():
0202 |             self._stop.set()
0203 |             self._thread.join(timeout=2)
0204 |         if self._file:
0205 |             self._file.close()
0206 |             self._file = None
0207 |             self._writer = None
0208 |
0209 |     def __enter__(self):
0210 |         self.output_dir.mkdir(parents=True, exist_ok=True)
0211 |         return self
0212 |
0213 |     def __exit__(self, *_):
0214 |         self.close()
```

## scripts/p2_report.py

SHA-256: `c5380a339d12f9e6e9da1e76cd31df75db9fa87f1a4fe5d606450e34b7dca04c`.

| Função/classe | Linhas |
|---|---|
| `read_jsonl` | 32–46 |
| `expected_diagnostic_count` | 49–71 |
| `load_campaign` | 74–97 |
| `validate_confirmation` | 100–158 |
| `stats` | 161–172 |
| `include_server_timings` | 175–189 |
| `summarize` | 192–208 |
| `paired_differences` | 211–245 |
| `paired_difference_summary` | 248–274 |
| `telemetry_summary` | 277–334 |
| `write_csv` | 337–342 |
| `render_markdown` | 345–472 |
| `make_figures` | 475–643 |
| `build` | 646–742 |
| `main` | 745–759 |
| `fmt` | 405–411 |
| `delta` | 443–455 |

```text
0001 | #!/usr/bin/env python3
0002 | """Build a private, evidence-only report from one completed P2 campaign."""
0003 |
0004 | from __future__ import annotations
0005 | import argparse, csv, json, math, statistics, sys
0006 | from pathlib import Path
0007 |
0008 | METRICS = (
0009 |     "ttft_s",
0010 |     "generation_s",
0011 |     "decode_tokens_s",
0012 |     "effective_tokens_s",
0013 |     "e2e_s",
0014 |     "server_prompt_s",
0015 |     "server_predicted_s",
0016 |     "prompt_tokens",
0017 |     "completion_tokens",
0018 |     "ready_latency_s",
0019 | )
0020 |
0021 | REQUEST_CSV_FIELDS = (
0022 |     "request_id", "guidellm_request_id", "phase", "block", "factor", "config_id",
0023 |     "condition", "order", "context_bucket", "content_token_count", "prompt_sha256",
0024 |     "request_sha256", "valid", "prompt_tokens", "completion_tokens", "total_tokens",
0025 |     "prompt_token_delta_template_usage", "ttft_s", "generation_s", "itl_s", "decode_tokens_s",
0026 |     "effective_tokens_s", "e2e_s", "request_start_time", "first_token_time", "last_token_time",
0027 |     "request_end_time", "content_event_count", "stream_complete", "usage_observed",
0028 |     "server_timings", "layers", "threads", "batch", "ubatch", "flash_attention",
0029 | )
0030 |
0031 |
0032 | def read_jsonl(path):
0033 |     if not path.is_file():
0034 |         return []
0035 |     rows = []
0036 |     for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
0037 |         if not line.strip():
0038 |             continue
0039 |         try:
0040 |             value = json.loads(line)
0041 |         except json.JSONDecodeError as exc:
0042 |             raise ValueError(f"{path}:{number}: invalid JSONL: {exc}") from exc
0043 |         if not isinstance(value, dict):
0044 |             raise ValueError(f"{path}:{number}: expected object")
0045 |         rows.append(value)
0046 |     return rows
0047 |
0048 |
0049 | def expected_diagnostic_count(manifest):
0050 |     protocol = manifest.get("protocol", {})
0051 |     tuning_blocks = protocol.get("tuning_blocks")
0052 |     confirmation_blocks = protocol.get("confirmation_blocks")
0053 |     grid = manifest.get("factorial_grid")
0054 |     if (
0055 |         type(tuning_blocks) is not int
0056 |         or type(confirmation_blocks) is not int
0057 |         or not isinstance(grid, list)
0058 |     ):
0059 |         return None
0060 |     candidate_counts = {}
0061 |     for item in grid:
0062 |         factor = item.get("factor")
0063 |         if factor is not None:
0064 |             candidate_counts.setdefault(factor, set()).add(
0065 |                 json.dumps(
0066 |                     {key: value for key, value in item.items() if key != "factor"},
0067 |                     sort_keys=True,
0068 |                 )
0069 |             )
0070 |     tuning_servers = sum(1 + len(values) for values in candidate_counts.values())
0071 |     return 4 * (tuning_blocks * tuning_servers + confirmation_blocks * 2)
0072 |
0073 |
0074 | def load_campaign(campaign):
0075 |     path = campaign / "manifest.json"
0076 |     if not path.is_file():
0077 |         raise FileNotFoundError(f"missing {path}")
0078 |     manifest = json.loads(path.read_text(encoding="utf-8"))
0079 |     if manifest.get("complete") is not True:
0080 |         raise ValueError(
0081 |             "manifest.complete must be true; partial campaigns are not summarized"
0082 |         )
0083 |     if manifest.get("campaign") != "p2-llama-local":
0084 |         raise ValueError("unexpected campaign identifier")
0085 |     if manifest.get("protocol", {}).get("one_request_at_a_time") is not True:
0086 |         raise ValueError(
0087 |             "campaign does not declare sequential single-request execution"
0088 |         )
0089 |     tuning = read_jsonl(campaign / "tuning.jsonl")
0090 |     confirmation = read_jsonl(campaign / "confirmation.jsonl")
0091 |     validate_confirmation(manifest, confirmation)
0092 |     contexts = manifest["protocol"]["prompt_content_token_counts"]
0093 |     for row in tuning:
0094 |         context = row.get("context_bucket")
0095 |         if context is not None and context not in contexts:
0096 |             raise ValueError(f"tuning row has context outside manifest: {context}")
0097 |     return manifest, tuning, confirmation
0098 |
0099 |
0100 | def validate_confirmation(manifest, rows):
0101 |     protocol = manifest.get("protocol", {})
0102 |     contexts = protocol.get(
0103 |         "prompt_content_token_counts", protocol.get("context_tokens")
0104 |     )
0105 |     blocks = protocol.get("confirmation_blocks")
0106 |     if (
0107 |         not isinstance(contexts, list)
0108 |         or not contexts
0109 |         or not all(type(n) is int for n in contexts)
0110 |     ):
0111 |         raise ValueError("manifest must declare integer prompt_content_token_counts")
0112 |     if type(blocks) is not int or blocks < 1:
0113 |         raise ValueError("manifest must declare positive confirmation_blocks")
0114 |     expected = {
0115 |         (f"confirm-{block:02d}-{context}", block, condition, context)
0116 |         for block in range(1, blocks + 1)
0117 |         for context in contexts
0118 |         for condition in ("A", "B")
0119 |     }
0120 |     if len(rows) != len(expected):
0121 |         raise ValueError(
0122 |             f"confirmation row count {len(rows)} does not match manifest count {len(expected)}"
0123 |         )
0124 |     seen = set()
0125 |     request_ids = set()
0126 |     hashes = manifest.get("confirmation_pair_hashes")
0127 |     if not isinstance(hashes, dict):
0128 |         raise ValueError("manifest lacks confirmation_pair_hashes")
0129 |     for row in rows:
0130 |         key = (
0131 |             row.get("pair_id"),
0132 |             row.get("block"),
0133 |             row.get("condition"),
0134 |             row.get("context_bucket"),
0135 |         )
0136 |         if key not in expected:
0137 |             raise ValueError(
0138 |                 f"unexpected confirmation pair/block/condition/context: {key}"
0139 |             )
0140 |         if key in seen:
0141 |             raise ValueError(f"duplicate confirmation request identity: {key}")
0142 |         seen.add(key)
0143 |         request_id = row.get("request_id")
0144 |         if not isinstance(request_id, str) or not request_id:
0145 |             raise ValueError(f"confirmation request lacks request_id: {key}")
0146 |         if request_id in request_ids:
0147 |             raise ValueError(f"duplicate confirmation request_id: {request_id}")
0148 |         request_ids.add(request_id)
0149 |         expected_hash = hashes.get(key[0])
0150 |         actual_hash = row.get("prompt_sha256")
0151 |         if not expected_hash or not actual_hash or actual_hash != expected_hash:
0152 |             raise ValueError(
0153 |                 f"prompt hash missing or inconsistent with manifest for {key[0]}"
0154 |             )
0155 |     if seen != expected:
0156 |         raise ValueError(
0157 |             f"confirmation identities do not cover manifest; missing {len(expected - seen)}"
0158 |         )
0159 |
0160 |
0161 | def stats(rows, metric):
0162 |     values = [
0163 |         float(r[metric])
0164 |         for r in rows
0165 |         if isinstance(r.get(metric), (int, float)) and math.isfinite(r[metric])
0166 |     ]
0167 |     return {
0168 |         "n": len(values),
0169 |         "mean": statistics.mean(values) if values else None,
0170 |         "median": statistics.median(values) if values else None,
0171 |         "stdev_sample": statistics.stdev(values) if len(values) > 1 else None,
0172 |     }
0173 |
0174 |
0175 | def include_server_timings(rows):
0176 |     normalized = []
0177 |     for original in rows:
0178 |         row = dict(original)
0179 |         timings = row.get("server_timings")
0180 |         if isinstance(timings, dict):
0181 |             for source, target in (
0182 |                 ("prompt_ms", "server_prompt_s"),
0183 |                 ("predicted_ms", "server_predicted_s"),
0184 |             ):
0185 |                 value = timings.get(source)
0186 |                 if isinstance(value, (int, float)) and math.isfinite(value):
0187 |                     row[target] = value / 1000.0
0188 |         normalized.append(row)
0189 |     return normalized
0190 |
0191 |
0192 | def summarize(rows, fields):
0193 |     groups = {}
0194 |     for row in rows:
0195 |         groups.setdefault(tuple(row.get(f) for f in fields), []).append(row)
0196 |     result = []
0197 |     for key, group in sorted(groups.items(), key=lambda x: str(x[0])):
0198 |         valid = [r for r in group if r.get("valid") is True]
0199 |         item = dict(zip(fields, key))
0200 |         item.update(
0201 |             attempts=len(group),
0202 |             valid=len(valid),
0203 |             failed=len(group) - len(valid),
0204 |             coverage=len(valid) / len(group) if group else None,
0205 |         )
0206 |         item["metrics"] = {m: stats(valid, m) for m in METRICS}
0207 |         result.append(item)
0208 |     return result
0209 |
0210 |
0211 | def paired_differences(rows):
0212 |     lookup = {
0213 |         (row.get("pair_id"), row.get("context_bucket"), row.get("condition")): row
0214 |         for row in rows
0215 |         if row.get("pair_id") is not None
0216 |     }
0217 |     keys = sorted(
0218 |         {
0219 |             (row.get("pair_id"), row.get("context_bucket"))
0220 |             for row in rows
0221 |             if row.get("pair_id")
0222 |         }
0223 |     )
0224 |     out = []
0225 |     for pair_id, context in keys:
0226 |         a, b = lookup.get((pair_id, context, "A")), lookup.get((pair_id, context, "B"))
0227 |         valid = bool(a and b and a.get("valid") is True and b.get("valid") is True)
0228 |         item = {
0229 |             "pair_id": pair_id,
0230 |             "block": (a or b or {}).get("block"),
0231 |             "context_bucket": context,
0232 |             "valid_pair": valid,
0233 |         }
0234 |         for metric in METRICS:
0235 |             av, bv = (a or {}).get(metric), (b or {}).get(metric)
0236 |             item[metric + "_A"], item[metric + "_B"] = av, bv
0237 |             item[metric + "_delta_B_minus_A"] = (
0238 |                 bv - av
0239 |                 if valid
0240 |                 and isinstance(av, (int, float))
0241 |                 and isinstance(bv, (int, float))
0242 |                 else None
0243 |             )
0244 |         out.append(item)
0245 |     return out
0246 |
0247 |
0248 | def paired_difference_summary(pairs):
0249 |     contexts = sorted({row.get("context_bucket") for row in pairs})
0250 |     result = []
0251 |     for context in contexts:
0252 |         rows = [row for row in pairs if row.get("context_bucket") == context]
0253 |         valid = [row for row in rows if row.get("valid_pair")]
0254 |         item = {
0255 |             "context_bucket": context,
0256 |             "attempted_pairs": len(rows),
0257 |             "valid_pairs": len(valid),
0258 |             "failed_or_incomplete_pairs": len(rows) - len(valid),
0259 |         }
0260 |         item["metrics"] = {}
0261 |         for metric in METRICS:
0262 |             values = [
0263 |                 row[metric + "_delta_B_minus_A"]
0264 |                 for row in valid
0265 |                 if isinstance(row.get(metric + "_delta_B_minus_A"), (int, float))
0266 |             ]
0267 |             item["metrics"][metric] = {
0268 |                 "n": len(values),
0269 |                 "mean": statistics.mean(values) if values else None,
0270 |                 "median": statistics.median(values) if values else None,
0271 |                 "stdev_sample": statistics.stdev(values) if len(values) > 1 else None,
0272 |             }
0273 |         result.append(item)
0274 |     return result
0275 |
0276 |
0277 | def telemetry_summary(path):
0278 |     if not path.is_file():
0279 |         return {"available": False, "rows": 0, "metrics": {}}
0280 |     with path.open(newline="", encoding="utf-8") as f:
0281 |         rows = list(csv.DictReader(f))
0282 |     names = (
0283 |         "gpu_util_pct",
0284 |         "gpu_memory_util_pct",
0285 |         "gpu_memory_used_mib",
0286 |         "gpu_memory_total_mib",
0287 |         "gpu_power_w",
0288 |         "gpu_temperature_c",
0289 |         "gpu_clock_graphics_mhz",
0290 |         "gpu_clock_memory_mhz",
0291 |         "apple_gpu_device_util_pct",
0292 |         "apple_gpu_renderer_util_pct",
0293 |         "apple_gpu_tiler_util_pct",
0294 |         "apple_gpu_alloc_system_memory_bytes",
0295 |         "cpu_util_pct",
0296 |         "host_mem_available_bytes",
0297 |         "swap_free_bytes",
0298 |         "pgmajfault",
0299 |         "pswpin",
0300 |         "pswpout",
0301 |         "vm_translation_faults",
0302 |         "vm_pageins",
0303 |         "vm_pageouts",
0304 |         "vm_swapins",
0305 |         "vm_swapouts",
0306 |     )
0307 |     metrics = {}
0308 |     for name in names:
0309 |         values = []
0310 |         for row in rows:
0311 |             try:
0312 |                 value = float(row[name])
0313 |                 if math.isfinite(value):
0314 |                     values.append(value)
0315 |             except (KeyError, TypeError, ValueError):
0316 |                 pass
0317 |         if values:
0318 |             metrics[name] = {
0319 |                 "n": len(values),
0320 |                 "mean": statistics.mean(values),
0321 |                 "median": statistics.median(values),
0322 |                 "min": min(values),
0323 |                 "max": max(values),
0324 |             }
0325 |     phases = {}
0326 |     for row in rows:
0327 |         phase = row.get("phase") or "unknown"
0328 |         phases[phase] = phases.get(phase, 0) + 1
0329 |     return {
0330 |         "available": bool(rows),
0331 |         "rows": len(rows),
0332 |         "phase_sample_counts": phases,
0333 |         "metrics": metrics,
0334 |     }
0335 |
0336 |
0337 | def write_csv(path, rows, fields=None):
0338 |     fields = fields or sorted({k for r in rows for k in r})
0339 |     with path.open("w", newline="", encoding="utf-8") as f:
0340 |         writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
0341 |         writer.writeheader()
0342 |         writer.writerows(rows)
0343 |
0344 |
0345 | def render_markdown(report):
0346 |     lines = ["# Relatório P2 — tuning sequencial llama.cpp", ""]
0347 |     if report.get("campaign_type") == "technical-smoke-validation-only":
0348 |         lines += ["**Validação técnica reduzida: não é resultado acadêmico.**", ""]
0349 |     lines += [
0350 |         "Gerado apenas de campanha completa. Uma requisição por vez. Valores ausentes não são substituídos por zero.",
0351 |         "",
0352 |         f"- Campanha: {report['campaign_id']}",
0353 |         f"- Baseline: {json.dumps(report['baseline_config'], ensure_ascii=False, sort_keys=True)}",
0354 |         f"- Selecionada: {json.dumps(report['selected_config'], ensure_ascii=False, sort_keys=True)}",
0355 |         f"- Tentativas: tuning={report['attempts']['tuning']}, confirmação={report['attempts']['confirmation']}",
0356 |         "",
0357 |         "## Inicialização, primeira resposta e warm-up",
0358 |         "",
0359 |         f"Duração de prontidão do servidor: {'ausente' if report['initialization_readiness_duration_s'] is None else report['initialization_readiness_duration_s']}.",
0360 |         f"Diagnósticos após reinícios: {report['restart_diagnostic_coverage']['observed']}/"
0361 |         f"{report['restart_diagnostic_coverage']['expected'] if report['restart_diagnostic_coverage']['expected'] is not None else 'esperado ausente'} tentativas esperadas; "
0362 |         f"{report['restart_diagnostic_coverage']['valid']} válidas e "
0363 |         f"{report['restart_diagnostic_coverage']['failed']} falhas.",
0364 |         "Essas fases ficam separadas das chamadas formais de tuning e confirmação.",
0365 |         "",
0366 |         "| Partida | Tentativas | Prontas | Falhas | Prontidão mediana (s) |",
0367 |         "|---|---:|---:|---:|---:|",
0368 |     ]
0369 |     for row in report["startup_readiness_by_phase"]:
0370 |         values = row["metrics"]["ready_latency_s"]
0371 |         readiness = "ausente (n=0)" if not values["n"] else f"{values['median']:.4g} (n={values['n']})"
0372 |         lines.append(f"| {row.get('phase')} | {row['attempts']} | {row['valid']} | {row['failed']} | {readiness} |")
0373 |     lines += [
0374 |         "",
0375 |         "| Fase | Tentativas | Válidas | Falhas | TTFT mediana (média ± DP) | E2E mediana (média ± DP) |",
0376 |         "|---|---:|---:|---:|---:|---:|",
0377 |     ]
0378 |     for row in report["phase_summary"]:
0379 |         metric_cells = []
0380 |         for metric in ("ttft_s", "e2e_s"):
0381 |             summary = row["metrics"][metric]
0382 |             if not summary["n"]:
0383 |                 metric_cells.append("ausente (n=0)")
0384 |                 continue
0385 |             deviation = summary["stdev_sample"]
0386 |             deviation_text = "ausente" if deviation is None else f"{deviation:.4g}"
0387 |             metric_cells.append(
0388 |                 f"{summary['median']:.4g} "
0389 |                 f"({summary['mean']:.4g} ± {deviation_text}; n={summary['n']})"
0390 |             )
0391 |         lines.append(
0392 |             f"| {row.get('phase') or 'desconhecida'} | {row['attempts']} | "
0393 |             f"{row['valid']} | {row['failed']} | {metric_cells[0]} | "
0394 |             f"{metric_cells[1]} |"
0395 |         )
0396 |     lines += [
0397 |         "",
0398 |         "## Resumos",
0399 |         "",
0400 |         "| Condição | Contexto | Tentativas | Válidas | Falhas | Cobertura | TTFT mediana (média ± DP) | Decode mediana (média ± DP) | Efetiva mediana (média ± DP) | E2E mediana (média ± DP) | Prefill nativo (s) | Decode nativo (s) |",
0401 |         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
0402 |     ]
0403 |     for row in report["confirmation_by_condition_context"]:
0404 |
0405 |         def fmt(metric):
0406 |             s = row["metrics"][metric]
0407 |             n = s["n"]
0408 |             if not n:
0409 |                 return "ausente (n=0)"
0410 |             sd = "ausente" if s["stdev_sample"] is None else f"{s['stdev_sample']:.4g}"
0411 |             return f"{s['median']:.4g} ({s['mean']:.4g} ± {sd}; n={n})"
0412 |
0413 |         coverage = (
0414 |             "ausente" if row["coverage"] is None else f"{100 * row['coverage']:.1f}%"
0415 |         )
0416 |         lines.append(
0417 |             f"| {row['condition']} | {row['context_bucket']} | {row['attempts']} | {row['valid']} | {row['failed']} | {coverage} | {fmt('ttft_s')} | {fmt('decode_tokens_s')} | {fmt('effective_tokens_s')} | {fmt('e2e_s')} | {fmt('server_prompt_s')} | {fmt('server_predicted_s')} |"
0418 |         )
0419 |     lines += [
0420 |         "",
0421 |         "## Diferenças pareadas",
0422 |         "",
0423 |         "Cada diferença B−A usa o mesmo prompt por bloco/contexto; a ordem AB/BA é balanceada. A tabela agrega diferenças válidas. CSV conserva as linhas pareadas individuais; pares inválidos não recebem diferença.",
0424 |         "",
0425 |         "| Bloco | Contexto | Par válido | Δ TTFT B−A (s) | Δ decode B−A (tokens/s) |",
0426 |         "|---:|---:|:---:|---:|---:|",
0427 |     ]
0428 |     for row in report["paired_confirmation_differences_B_minus_A"]:
0429 |         ttft = row["ttft_s_delta_B_minus_A"]
0430 |         decode = row["decode_tokens_s_delta_B_minus_A"]
0431 |         lines.append(
0432 |             f"| {row['block']} | {row['context_bucket']} | {'sim' if row['valid_pair'] else 'não'} | {ttft if ttft is not None else 'ausente'} | {decode if decode is not None else 'ausente'} |"
0433 |         )
0434 |     lines += [
0435 |         "",
0436 |         "Agregação dos deltas pareados válidos por contexto (média, mediana e desvio-padrão amostral):",
0437 |         "",
0438 |         "| Contexto | Pares válidos/tentados | Δ TTFT mediana (média ± DP), s | Δ decode mediana (média ± DP), tokens/s |",
0439 |         "|---:|---:|---:|---:|",
0440 |     ]
0441 |     for row in report["paired_confirmation_summary_by_context"]:
0442 |
0443 |         def delta(metric):
0444 |             summary = row["metrics"][metric]
0445 |             if not summary["n"]:
0446 |                 return "ausente (n=0)"
0447 |             deviation = (
0448 |                 "ausente"
0449 |                 if summary["stdev_sample"] is None
0450 |                 else f"{summary['stdev_sample']:.4g}"
0451 |             )
0452 |             return (
0453 |                 f"{summary['median']:.4g} "
0454 |                 f"({summary['mean']:.4g} ± {deviation}; n={summary['n']})"
0455 |             )
0456 |
0457 |         lines.append(
0458 |             f"| {row['context_bucket']} | {row['valid_pairs']}/{row['attempted_pairs']} | "
0459 |             f"{delta('ttft_s')} | {delta('decode_tokens_s')} |"
0460 |         )
0461 |     lines += [
0462 |         "",
0463 |         "## Telemetria",
0464 |         "",
0465 |         f"Amostras: {report['telemetry']['rows']}; são amostras do sampler, não perfis por token.",
0466 |         "",
0467 |         "Prefill/decode internos só aparecem quando os campos existem nos dados de origem; ausências permanecem explícitas.",
0468 |         "",
0469 |         f"Figuras geradas: {', '.join(report['figure_status']['generated']) or 'nenhuma'}. Itens sem dados: {', '.join(report['figure_status']['skipped']) or 'nenhum'}. A ausência de uma série não identifica um gargalo.",
0470 |         "",
0471 |     ]
0472 |     return "\n".join(lines)
0473 |
0474 |
0475 | def make_figures(report, output, campaign, confirmation_rows):
0476 |     try:
0477 |         import matplotlib
0478 |
0479 |         matplotlib.use("Agg")
0480 |         import matplotlib.pyplot as plt
0481 |     except ImportError:
0482 |         return {
0483 |             "matplotlib_available": False,
0484 |             "generated": [],
0485 |             "skipped": ["figuras de métricas", "telemetria; matplotlib ausente"],
0486 |         }
0487 |     all_rows = confirmation_rows
0488 |     contexts = sorted({row["context_bucket"] for row in all_rows})
0489 |     generated, skipped = [], []
0490 |     plots = (
0491 |         ("ttft_s", "TTFT observado no cliente (s)", "ttft-by-context.png"),
0492 |         (
0493 |             "decode_tokens_s",
0494 |             "Decode observado no cliente (tokens/s)",
0495 |             "decode-by-context.png",
0496 |         ),
0497 |         (
0498 |             "effective_tokens_s",
0499 |             "Taxa efetiva observada (tokens/s)",
0500 |             "effective-by-context.png",
0501 |         ),
0502 |     )
0503 |     for metric, ylabel, name in plots:
0504 |         fig, ax = plt.subplots(figsize=(6.4, 3.8))
0505 |         plotted = False
0506 |         for condition in ("A", "B"):
0507 |             means, deviations, observed_contexts = [], [], []
0508 |             for context in contexts:
0509 |                 selected = [
0510 |                     row[metric]
0511 |                     for row in all_rows
0512 |                     if row.get("condition") == condition
0513 |                     and row.get("context_bucket") == context
0514 |                     and row.get("valid") is True
0515 |                     and isinstance(row.get(metric), (int, float))
0516 |                     and math.isfinite(row[metric])
0517 |                 ]
0518 |                 if not selected:
0519 |                     continue
0520 |                 observed_contexts.append(context)
0521 |                 means.append(statistics.mean(selected))
0522 |                 deviations.append(
0523 |                     statistics.stdev(selected) if len(selected) > 1 else None
0524 |                 )
0525 |             if observed_contexts:
0526 |                 ax.plot(observed_contexts, means, marker="o", label=condition)
0527 |                 for context, mean, deviation in zip(
0528 |                     observed_contexts, means, deviations
0529 |                 ):
0530 |                     if deviation is not None:
0531 |                         ax.errorbar(
0532 |                             context,
0533 |                             mean,
0534 |                             yerr=deviation,
0535 |                             fmt="none",
0536 |                             capsize=3,
0537 |                             color="C0" if condition == "A" else "C1",
0538 |                         )
0539 |                 plotted = True
0540 |         ax.set(xlabel="Tokens de conteúdo do prompt", ylabel=ylabel)
0541 |         ax.grid(True, alpha=0.25)
0542 |         if plotted:
0543 |             ax.legend(title="Condição")
0544 |             fig.tight_layout()
0545 |             fig.savefig(output / name, dpi=160)
0546 |             generated.append(name)
0547 |         else:
0548 |             skipped.append(name + ": sem valores medidos")
0549 |         plt.close(fig)
0550 |
0551 |     for metric, ylabel, name in (
0552 |         ("ttft_s", "TTFT observado no cliente (s)", "ttft-boxplot.png"),
0553 |         (
0554 |             "decode_tokens_s",
0555 |             "Decode observado no cliente (tokens/s)",
0556 |             "decode-boxplot.png",
0557 |         ),
0558 |     ):
0559 |         fig, ax = plt.subplots(figsize=(7.2, 4.2))
0560 |         positions, data, labels, colors = [], [], [], []
0561 |         for context_index, context in enumerate(contexts):
0562 |             for condition_index, condition in enumerate(("A", "B")):
0563 |                 values = [
0564 |                     row[metric]
0565 |                     for row in all_rows
0566 |                     if row.get("condition") == condition
0567 |                     and row.get("context_bucket") == context
0568 |                     and row.get("valid") is True
0569 |                     and isinstance(row.get(metric), (int, float))
0570 |                     and math.isfinite(row[metric])
0571 |                 ]
0572 |                 if values:
0573 |                     positions.append(context_index * 3 + condition_index + 1)
0574 |                     data.append(values)
0575 |                     labels.append(f"{context}\n{condition}")
0576 |                     colors.append("C0" if condition == "A" else "C1")
0577 |         if data:
0578 |             boxes = ax.boxplot(
0579 |                 data, positions=positions, patch_artist=True, manage_ticks=False
0580 |             )
0581 |             for box, color in zip(boxes["boxes"], colors):
0582 |                 box.set_facecolor(color)
0583 |                 box.set_alpha(0.35)
0584 |             ax.set_xticks(positions, labels)
0585 |             ax.set_ylabel(ylabel)
0586 |             ax.set_xlabel("Tokens do prompt / condição")
0587 |             ax.grid(True, axis="y", alpha=0.25)
0588 |             fig.tight_layout()
0589 |             fig.savefig(output / name, dpi=160)
0590 |             generated.append(name)
0591 |         else:
0592 |             skipped.append(name + ": sem valores medidos")
0593 |         plt.close(fig)
0594 |     tele = report["telemetry"]
0595 |     if tele.get("available"):
0596 |         with (campaign / "telemetry.csv").open(newline="", encoding="utf-8") as f:
0597 |             raw = list(csv.DictReader(f))
0598 |         origin = next((float(r["monotonic_s"]) for r in raw
0599 |                        if r.get("monotonic_s") not in (None, "")), None)
0600 |         gpu_util_field = next((name for name in ("gpu_util_pct", "apple_gpu_device_util_pct")
0601 |                                if any(r.get(name) not in (None, "") for r in raw)), None)
0602 |         gpu_mem_field = next((name for name in ("gpu_memory_used_mib", "apple_gpu_alloc_system_memory_bytes")
0603 |                               if any(r.get(name) not in (None, "") for r in raw)), None)
0604 |         fig, axes = plt.subplots(3, 1, figsize=(9, 7.2), sharex=True)
0605 |         panel_specs = [
0606 |             ("cpu_util_pct", "CPU utilization (%)", 1.0),
0607 |             (gpu_util_field, "GPU utilization (%)", 1.0),
0608 |             (gpu_mem_field,
0609 |              "Apple GPU allocation\nshared system memory (MiB)" if gpu_mem_field == "apple_gpu_alloc_system_memory_bytes"
0610 |              else "GPU memory used (MiB)",
0611 |              1 / (1024 * 1024) if gpu_mem_field == "apple_gpu_alloc_system_memory_bytes" else 1.0),
0612 |         ]
0613 |         available_series = 0
0614 |         for ax, (field, ylabel, scale) in zip(axes, panel_specs):
0615 |             points = []
0616 |             if field and origin is not None:
0617 |                 for row in raw:
0618 |                     try:
0619 |                         x = float(row["monotonic_s"]) - origin
0620 |                         y = float(row[field]) * scale
0621 |                         if math.isfinite(x) and math.isfinite(y):
0622 |                             points.append((x, y))
0623 |                     except (ValueError, TypeError, KeyError):
0624 |                         continue
0625 |             if points:
0626 |                 xs, ys = zip(*points)
0627 |                 ax.plot(xs, ys, linewidth=1.1)
0628 |                 available_series += 1
0629 |             else:
0630 |                 ax.text(.5, .5, "amostra ausente", transform=ax.transAxes, ha="center", va="center")
0631 |             ax.set_ylabel(ylabel)
0632 |             ax.grid(True, alpha=.25)
0633 |         axes[-1].set_xlabel("Tempo relativo desde a primeira amostra (s)")
0634 |         fig.tight_layout()
0635 |         if available_series:
0636 |             fig.savefig(output / "telemetry-timeseries.png", dpi=160)
0637 |             generated.append("telemetry-timeseries.png")
0638 |         else:
0639 |             skipped.append("telemetry-timeseries.png: sem série temporal utilizável")
0640 |         plt.close(fig)
0641 |     else:
0642 |         skipped.append("telemetry-timeseries.png: telemetria ausente")
0643 |     return {"matplotlib_available": True, "generated": generated, "skipped": skipped}
0644 |
0645 |
0646 | def build(campaign, output):
0647 |     manifest, tuning, confirm = load_campaign(campaign)
0648 |     tuning = include_server_timings(tuning)
0649 |     confirm = include_server_timings(confirm)
0650 |     diagnostics = include_server_timings(read_jsonl(campaign / "diagnostics.jsonl"))
0651 |     first_response = include_server_timings(
0652 |         read_jsonl(campaign / "first-response.jsonl")
0653 |     )
0654 |     initial_warmup = include_server_timings(read_jsonl(campaign / "warmup.jsonl"))
0655 |     startup = read_jsonl(campaign / "startup.jsonl")
0656 |     startup_summary_rows = [{**row, "valid": row.get("success") is True} for row in startup]
0657 |     contexts = manifest["protocol"].get(
0658 |         "prompt_content_token_counts", manifest["protocol"].get("context_tokens")
0659 |     )
0660 |     for row in tuning + diagnostics + first_response + initial_warmup:
0661 |         context = row.get("context_bucket", row.get("content_tokens"))
0662 |         if context is not None and context not in contexts:
0663 |             raise ValueError(f"campaign row has context outside manifest: {context}")
0664 |     output.mkdir(parents=True, exist_ok=True)
0665 |     pairs = paired_differences(confirm)
0666 |     report = {
0667 |         "schema_version": 1,
0668 |         "source_campaign": str(campaign.resolve()),
0669 |         "campaign_id": manifest.get("campaign"),
0670 |         "campaign_type": manifest.get("campaign_type", "formal-p2"),
0671 |         "academic_result": manifest.get("campaign_type", "formal-p2")
0672 |         != "technical-smoke-validation-only",
0673 |         "manifest_complete": True,
0674 |         "sequential_single_request": True,
0675 |         "preflight": manifest.get("preflight", {}),
0676 |         "protocol": manifest.get("protocol", {}),
0677 |         "baseline_config": manifest.get("baseline_config"),
0678 |         "selected_config": manifest.get("selected_config"),
0679 |         "attempts": {"tuning": len(tuning), "confirmation": len(confirm)},
0680 |         "initialization_readiness_duration_s": next(
0681 |             (row.get("ready_latency_s") for row in startup
0682 |              if row.get("phase") == "baseline_startup" and row.get("success") is True), None),
0683 |         "startup_readiness_by_phase": summarize(startup_summary_rows, ("phase",)),
0684 |         "startup_attempts": {"observed": len(startup),
0685 |                              "successful": sum(row.get("success") is True for row in startup),
0686 |                              "failed": sum(row.get("success") is not True for row in startup)},
0687 |         "startup_first_response": summarize(
0688 |             first_response, ("phase", "content_tokens")
0689 |         ),
0690 |         "initial_warmup": summarize(initial_warmup, ("phase", "content_tokens")),
0691 |         "restart_diagnostics": summarize(
0692 |             diagnostics,
0693 |             ("phase", "condition", "block", "factor", "config_id", "content_tokens"),
0694 |         ),
0695 |         "phase_summary": summarize(
0696 |             first_response + initial_warmup + diagnostics, ("phase",)
0697 |         ),
0698 |         "restart_diagnostic_coverage": {
0699 |             "expected": expected_diagnostic_count(manifest),
0700 |             "observed": len(diagnostics),
0701 |             "valid": sum(row.get("valid") is True for row in diagnostics),
0702 |             "failed": sum(row.get("valid") is not True for row in diagnostics),
0703 |         },
0704 |         "tuning_by_block_factor_condition_context": summarize(
0705 |             tuning, ("block", "factor", "config_id", "condition", "context_bucket")
0706 |         ),
0707 |         "confirmation_by_condition_context": summarize(
0708 |             confirm, ("condition", "context_bucket")
0709 |         ),
0710 |         "paired_confirmation_differences_B_minus_A": pairs,
0711 |         "paired_confirmation_summary_by_context": paired_difference_summary(pairs),
0712 |         "telemetry": telemetry_summary(campaign / "telemetry.csv"),
0713 |     }
0714 |     native_fields = [
0715 |         m
0716 |         for m in ("server_prompt_s", "server_predicted_s")
0717 |         if any(
0718 |             isinstance(r.get(m), (int, float))
0719 |             for r in tuning + confirm + diagnostics + first_response + initial_warmup
0720 |         )
0721 |     ]
0722 |     report["native_server_prefill_decode_fields"] = native_fields
0723 |     report["native_server_prefill_decode_available"] = bool(native_fields)
0724 |     report["figure_status"] = make_figures(report, output, campaign, confirm)
0725 |     (output / "report.json").write_text(
0726 |         json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
0727 |         encoding="utf-8",
0728 |     )
0729 |     (output / "report.md").write_text(render_markdown(report), encoding="utf-8")
0730 |     request_rows = []
0731 |     for row in tuning + confirm:
0732 |         clean = {field: row.get(field) for field in REQUEST_CSV_FIELDS}
0733 |         config = row.get("config") if isinstance(row.get("config"), dict) else {}
0734 |         clean.update({key: config.get(key) for key in
0735 |                       ("layers", "threads", "batch", "ubatch", "flash_attention")})
0736 |         request_rows.append(clean)
0737 |     write_csv(output / "requests.csv", request_rows, REQUEST_CSV_FIELDS)
0738 |     write_csv(
0739 |         output / "paired-differences.csv",
0740 |         report["paired_confirmation_differences_B_minus_A"],
0741 |     )
0742 |     return report
0743 |
0744 |
0745 | def main(argv=None):
0746 |     parser = argparse.ArgumentParser(description=__doc__)
0747 |     parser.add_argument("campaign", type=Path)
0748 |     parser.add_argument("--output", type=Path)
0749 |     args = parser.parse_args(argv)
0750 |     try:
0751 |         target = args.output or args.campaign / "report"
0752 |         report = build(args.campaign, target)
0753 |         print(
0754 |             f"report generated: {target.resolve()} ({report['attempts']['confirmation']} confirmation attempts)"
0755 |         )
0756 |         return 0
0757 |     except Exception as exc:
0758 |         print(f"p2 report failed: {exc}", file=sys.stderr)
0759 |         return 2
0760 |
0761 |
0762 | if __name__ == "__main__":
0763 |     raise SystemExit(main())
```

## scripts/p2_demo.py

SHA-256: `55fbf06f565cf3ed6e9113af4749f312ccf8a81efdcb35452fdd35524b039286`.

| Função/classe | Linhas |
|---|---|
| `run` | 21–70 |
| `main` | 73–84 |

```text
0001 | #!/usr/bin/env python3
0002 | """Run a small live A/B demonstration using a completed P2 campaign manifest."""
0003 | from __future__ import annotations
0004 |
0005 | import argparse
0006 | import hashlib
0007 | import json
0008 | from pathlib import Path
0009 | import socket
0010 | import sys
0011 | import time
0012 |
0013 | ROOT = Path(__file__).resolve().parents[1]
0014 | sys.path.insert(0, str(ROOT))
0015 | sys.path.insert(0, str(ROOT / "scripts"))
0016 | from p2_campaign import start_and_wait, start_server, stop_server, write_jsonl
0017 | from p2_meter import measure
0018 | from p2_telemetry import Telemetry
0019 |
0020 |
0021 | def run(campaign_dir: Path):
0022 |     campaign_dir = campaign_dir.resolve()
0023 |     manifest = json.loads((campaign_dir / "manifest.json").read_text(encoding="utf-8"))
0024 |     if not manifest.get("complete"):
0025 |         raise RuntimeError("campanha incompleta: demo live A/B recusada")
0026 |     launch = manifest["launch"]
0027 |     preflight = manifest.get("preflight", {})
0028 |     prompts = json.loads((campaign_dir / "prompts.json").read_text(encoding="utf-8"))
0029 |     prompt = prompts["demo"]
0030 |     if hashlib.sha256(prompt.encode()).hexdigest() != manifest.get("demo_prompt_sha256"):
0031 |         raise RuntimeError("hash do prompt de demonstração não confere com o manifesto")
0032 |     host, port = launch["host"], int(launch["port"])
0033 |     with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
0034 |         probe.settimeout(.3)
0035 |         if probe.connect_ex((host, port)) == 0:
0036 |             raise RuntimeError(f"porta {host}:{port} já está atendendo; recusando usar servidor alheio")
0037 |     args = argparse.Namespace(server_bin=launch["server_bin"], model_path=Path(launch["model_path"]),
0038 |                               host=host, port=port, context=int(launch["context"]),
0039 |                               server_extra=launch.get("server_extra", []), model_alias=launch["model_alias"],
0040 |                               require_gpu=bool(launch.get("require_gpu", preflight.get("require_gpu", True))),
0041 |                               gpu_index=launch.get("selected_gpu_index", preflight.get("selected_gpu_index")))
0042 |     url = f"http://{host}:{port}"
0043 |     rows = []
0044 |     startup_rows = []
0045 |     for condition, cfg in (("A baseline", manifest["baseline_config"]),
0046 |                            ("B selecionada", manifest["selected_config"])):
0047 |         log_path = campaign_dir / f"live-demo-{condition.split()[0]}.log"
0048 |         proc, log = start_server(args, cfg, log_path)
0049 |         try:
0050 |             telemetry_dir = campaign_dir / "live-demo-telemetry" / condition.split()[0]
0051 |             with Telemetry(telemetry_dir, 1.0, args.gpu_index) as telemetry:
0052 |                 ready = start_and_wait(url, proc, int(launch.get("startup_timeout", 1800)),
0053 |                                        telemetry, {"phase": "demo_startup", "condition": condition,
0054 |                                                    "config": cfg}, startup_rows,
0055 |                                        campaign_dir / "live-demo-startup.jsonl", log_path=log_path,
0056 |                                        require_gpu=args.require_gpu,
0057 |                                        model_block_count=preflight.get("model_block_count"))
0058 |                 print(f"\n=== {condition}: servidor pronto; mesma pergunta calibrada a 1024 tokens ===", flush=True)
0059 |                 with telemetry.sample("demo_live_request", {"condition": condition, "config": cfg}):
0060 |                     result = measure(url, launch["model_alias"], [{"role": "user", "content": prompt}], 128)
0061 |                 rows.append({"condition": condition, "ready_latency_s": ready["ready_latency_s"], **result})
0062 |                 print(json.dumps({k: result.get(k) for k in
0063 |                                   ("valid", "ttft_s", "decode_tokens_s", "effective_tokens_s", "error")},
0064 |                                  ensure_ascii=False), flush=True)
0065 |                 if result.get("output"):
0066 |                     print(result["output"], flush=True)
0067 |         finally:
0068 |             stop_server(proc, log)
0069 |     (campaign_dir / "live-demo.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
0070 |     return rows
0071 |
0072 |
0073 | def main():
0074 |     p = argparse.ArgumentParser(description=__doc__)
0075 |     p.add_argument("campaign_dir", type=Path)
0076 |     args = p.parse_args()
0077 |     try:
0078 |         rows = run(args.campaign_dir)
0079 |         if not all(row.get("valid") for row in rows):
0080 |             raise RuntimeError("uma ou mais chamadas live foram inválidas; consulte live-demo.json")
0081 |     except Exception as exc:
0082 |         print(f"p2 live demo failed: {exc}", file=sys.stderr)
0083 |         return 2
0084 |     return 0
0085 |
0086 |
0087 | if __name__ == "__main__":
0088 |     raise SystemExit(main())
```

## scripts/p2_default_compare.py

SHA-256: `b35ebf99df410b9fe2fa8dd8da5e08ff47ad40e7f4d69213b54b7316e07fd95b`.

| Função/classe | Linhas |
|---|---|
| `_sha256` | 48–53 |
| `_read_json` | 56–57 |
| `_read_jsonl` | 60–69 |
| `load_fixture` | 72–153 |
| `_flag_values` | 156–165 |
| `validate_runtime_config` | 168–245 |
| `balanced_schedule` | 248–254 |
| `_append_jsonl` | 257–260 |
| `_http_ready` | 263–278 |
| `_check_ollama_model` | 281–290 |
| `_start_runtime` | 293–315 |
| `_assert_port_free` | 318–330 |
| `_cpu_quota_cores` | 333–345 |
| `host_snapshot` | 348–359 |
| `runtime_versions` | 362–374 |
| `_stop_runtime` | 377–391 |
| `_stats` | 394–399 |
| `make_summary` | 402–478 |
| `completion_state` | 481–509 |
| `run_comparison` | 512–749 |
| `_write_summary` | 752–763 |
| `parse_args` | 766–781 |
| `main` | 784–794 |

```text
0001 | #!/usr/bin/env python3
0002 | """Compare runtime defaults serially on the same private P2 prompt fixture."""
0003 | from __future__ import annotations
0004 |
0005 | import argparse
0006 | import hashlib
0007 | import json
0008 | import math
0009 | import os
0010 | from pathlib import Path
0011 | import platform
0012 | import random
0013 | import signal
0014 | import socket
0015 | import statistics
0016 | import subprocess
0017 | import sys
0018 | import time
0019 | from urllib.error import HTTPError, URLError
0020 | from urllib.parse import urljoin, urlsplit
0021 | from urllib.request import Request, urlopen
0022 |
0023 | ROOT = Path(__file__).resolve().parents[1]
0024 | sys.path.insert(0, str(ROOT))
0025 | sys.path.insert(0, str(ROOT / "scripts"))
0026 | from p2_meter import measure
0027 | from p2_telemetry import Telemetry
0028 |
0029 | RUNTIMES = ("llama_cpp", "ollama", "vllm")
0030 | CONTEXTS = (128, 1024, 4096)
0031 | LLAMA_TUNING_FLAGS = {
0032 |     "--parallel", "-np", "--n-gpu-layers", "-ngl",
0033 |     "-t", "--threads", "-tb", "--threads-batch", "-b", "--batch-size",
0034 |     "-ub", "--ubatch-size", "--flash-attn", "--cache-type-k", "--cache-type-v",
0035 |     "--device", "--tensor-split", "--override-tensor", "--cache-reuse",
0036 | }
0037 | OLLAMA_TUNING_ENV = {
0038 |     "OLLAMA_NUM_PARALLEL", "OLLAMA_MAX_LOADED_MODELS", "OLLAMA_FLASH_ATTENTION",
0039 |     "OLLAMA_KV_CACHE_TYPE", "OLLAMA_GPU_OVERHEAD",
0040 | }
0041 | VLLM_TUNING_FLAGS = {
0042 |     "--tensor-parallel-size", "--pipeline-parallel-size",
0043 |     "--gpu-memory-utilization", "--max-num-seqs", "--max-num-batched-tokens",
0044 |     "--dtype", "--kv-cache-dtype", "--enforce-eager",
0045 | }
0046 |
0047 |
0048 | def _sha256(path: Path) -> str:
0049 |     digest = hashlib.sha256()
0050 |     with path.open("rb") as stream:
0051 |         for chunk in iter(lambda: stream.read(1024 * 1024), b""):
0052 |             digest.update(chunk)
0053 |     return digest.hexdigest()
0054 |
0055 |
0056 | def _read_json(path):
0057 |     return json.loads(Path(path).read_text(encoding="utf-8"))
0058 |
0059 |
0060 | def _read_jsonl(path):
0061 |     rows = []
0062 |     for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
0063 |         if not line.strip():
0064 |             continue
0065 |         row = json.loads(line)
0066 |         if not isinstance(row, dict):
0067 |             raise ValueError(f"{path}:{number}: esperava objeto JSON")
0068 |         rows.append(row)
0069 |     return rows
0070 |
0071 |
0072 | def load_fixture(campaign_dir, block_count):
0073 |     campaign_dir = Path(campaign_dir).resolve()
0074 |     manifest_path = campaign_dir / "manifest.json"
0075 |     prompts_path = campaign_dir / "prompts.json"
0076 |     if not manifest_path.is_file() or not prompts_path.is_file():
0077 |         raise ValueError("campanha P2 deve conter manifest.json e prompts.json privados")
0078 |     manifest, prompts = _read_json(manifest_path), _read_json(prompts_path)
0079 |     if manifest.get("campaign") != "p2-llama-local" or manifest.get("complete") is not True:
0080 |         raise ValueError("a fonte precisa ser uma campanha P2 llama completa")
0081 |     protocol = manifest.get("protocol", {})
0082 |     if manifest.get("campaign_type") != "formal-p2" or protocol.get("academic_result") is not True:
0083 |         raise ValueError("smoke/reduzido não pode ser fonte de comparação formal")
0084 |     if protocol.get("one_request_at_a_time") is not True:
0085 |         raise ValueError("manifesto P2 fonte não declara execução serial")
0086 |     contexts = tuple(protocol.get("prompt_content_token_counts", ()))
0087 |     if contexts != CONTEXTS:
0088 |         raise ValueError(f"contextos no manifesto devem ser {CONTEXTS}, encontrados {contexts}")
0089 |     total_blocks = protocol.get("confirmation_blocks")
0090 |     if type(total_blocks) is not int or block_count < 3 or block_count > total_blocks:
0091 |         raise ValueError("blocos precisa ser >=3 e não pode exceder confirmação do manifesto")
0092 |     confirmation = prompts.get("confirmation")
0093 |     declared_hashes = manifest.get("confirmation_prompt_hashes")
0094 |     if not isinstance(confirmation, list) or len(confirmation) != total_blocks:
0095 |         raise ValueError("prompts.json não corresponde ao número de blocos do manifesto")
0096 |     if not isinstance(declared_hashes, list) or len(declared_hashes) != total_blocks:
0097 |         raise ValueError("manifesto não contém hashes para cada bloco de confirmação")
0098 |     for index, block in enumerate(confirmation):
0099 |         if not isinstance(block, dict):
0100 |             raise ValueError(f"bloco de prompt {index + 1} inválido")
0101 |         for context in CONTEXTS:
0102 |             prompt = block.get(str(context))
0103 |             expected = declared_hashes[index].get(str(context))
0104 |             actual = hashlib.sha256(prompt.encode()).hexdigest() if isinstance(prompt, str) else None
0105 |             if not actual or actual != expected:
0106 |                 raise ValueError(f"prompt/hash divergente no bloco {index + 1}, contexto {context}")
0107 |     source_rows = _read_jsonl(campaign_dir / "confirmation.jsonl")
0108 |     expected_source_rows = total_blocks * len(CONTEXTS) * 2
0109 |     if len(source_rows) != expected_source_rows:
0110 |         raise ValueError(f"confirmation.jsonl precisa ter {expected_source_rows} tentativas válidas")
0111 |     source_prompt_tokens, source_completion_tokens = {}, {}
0112 |     seen_source = set()
0113 |     expected_source_ids = {
0114 |         (f"confirm-{block:02d}-{context}", block, context, condition)
0115 |         for block in range(1, total_blocks + 1) for context in CONTEXTS
0116 |         for condition in ("A", "B")
0117 |     }
0118 |     for row in source_rows:
0119 |         key = (row.get("pair_id"), row.get("block"), row.get("context_bucket"), row.get("condition"))
0120 |         if key not in expected_source_ids or key in seen_source or row.get("valid") is not True:
0121 |             raise ValueError(f"confirmation.jsonl inválido/duplicado: {key}")
0122 |         seen_source.add(key)
0123 |         pair, block_number, context, _condition = key
0124 |         expected_hash = hashlib.sha256(confirmation[block_number - 1][str(context)].encode()).hexdigest()
0125 |         prompt_tokens, completion_tokens = row.get("prompt_tokens"), row.get("completion_tokens")
0126 |         if row.get("prompt_sha256") != expected_hash or type(prompt_tokens) is not int or prompt_tokens <= 0:
0127 |             raise ValueError(f"usage/hash de prompt fonte inválido: {pair}")
0128 |         source_key = f"{block_number}-{context}"
0129 |         if source_key in source_prompt_tokens and source_prompt_tokens[source_key] != prompt_tokens:
0130 |             raise ValueError(f"contagens prompt A/B de P2 divergem: {source_key}")
0131 |         source_prompt_tokens[source_key] = prompt_tokens
0132 |         if type(completion_tokens) is int and completion_tokens > 0:
0133 |             previous = source_completion_tokens.get(source_key, completion_tokens)
0134 |             source_completion_tokens[source_key] = previous if previous == completion_tokens else None
0135 |     if seen_source != expected_source_ids:
0136 |         raise ValueError("confirmation.jsonl não cobre A/B por bloco/contexto")
0137 |     warmup = prompts.get("tuning", {}).get("128")
0138 |     warmup_prompt = prompts.get("tuning", {}).get("1024")
0139 |     expected_tuning_hashes = manifest.get("prompt_hashes", {})
0140 |     if (not isinstance(warmup, str) or not warmup
0141 |             or hashlib.sha256(warmup.encode()).hexdigest() != expected_tuning_hashes.get("128")):
0142 |         raise ValueError("prompts.json tuning.128 não confere com hash do manifesto")
0143 |     if (not isinstance(warmup_prompt, str) or not warmup_prompt
0144 |             or hashlib.sha256(warmup_prompt.encode()).hexdigest() != expected_tuning_hashes.get("1024")):
0145 |         raise ValueError("prompts.json tuning.1024 não confere com hash do manifesto")
0146 |     max_tokens = protocol.get("max_new_tokens")
0147 |     if type(max_tokens) is not int or max_tokens <= 0:
0148 |         raise ValueError("manifesto precisa declarar max_new_tokens positivo")
0149 |     source_model_sha256 = manifest.get("preflight", {}).get("model_sha256")
0150 |     if not isinstance(source_model_sha256, str) or len(source_model_sha256) != 64:
0151 |         raise ValueError("P2 manifest precisa declarar SHA-256 do artefato local")
0152 |     return (campaign_dir, manifest, prompts, block_count, max_tokens,
0153 |             source_model_sha256, source_prompt_tokens, source_completion_tokens)
0154 |
0155 |
0156 | def _flag_values(argv, names):
0157 |     found = []
0158 |     for index, arg in enumerate(argv):
0159 |         if arg in names and index + 1 < len(argv):
0160 |             found.append(argv[index + 1])
0161 |         else:
0162 |             for name in names:
0163 |                 if arg.startswith(name + "="):
0164 |                     found.append(arg.split("=", 1)[1])
0165 |     return found
0166 |
0167 |
0168 | def validate_runtime_config(config, source_model_sha256, mode="defaults"):
0169 |     if not isinstance(config, dict) or not isinstance(config.get("runtimes"), dict):
0170 |         raise ValueError("config runtimes precisa ser objeto JSON keyed by runtime")
0171 |     if set(config["runtimes"]) != set(RUNTIMES):
0172 |         raise ValueError(f"runtimes exigidos: {', '.join(RUNTIMES)}")
0173 |     if mode not in {"defaults", "common-context-8192"}:
0174 |         raise ValueError(f"modo de comparação inválido: {mode}")
0175 |     checked_paths = {}
0176 |     for runtime in RUNTIMES:
0177 |         item = config["runtimes"][runtime]
0178 |         if not isinstance(item, dict):
0179 |             raise ValueError(f"config de {runtime} inválida")
0180 |         url = item.get("url")
0181 |         parsed = urlsplit(url or "")
0182 |         if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
0183 |             raise ValueError(f"URL inválida para {runtime}")
0184 |         if parsed.path not in {"", "/"}:
0185 |             raise ValueError(f"url deve ser base do servidor, sem path de API: {runtime}")
0186 |         if not isinstance(item.get("model"), str) or not item["model"]:
0187 |             raise ValueError(f"model obrigatório para {runtime}")
0188 |         command = item.get("launch")
0189 |         if not isinstance(command, list) or not command or not all(isinstance(arg, str) for arg in command):
0190 |             raise ValueError(f"launch deve ser argv não vazio (sem shell) para {runtime}")
0191 |         env = item.get("env", {})
0192 |         if not isinstance(env, dict) or not all(isinstance(key, str) and isinstance(value, str)
0193 |                                                 for key, value in env.items()):
0194 |             raise ValueError(f"env deve mapear strings para strings para {runtime}")
0195 |         api_key_env = item.get("api_key_env")
0196 |         if api_key_env is not None and (not isinstance(api_key_env, str) or not api_key_env):
0197 |             raise ValueError(f"api_key_env deve nomear variável de ambiente para {runtime}")
0198 |         if runtime == "llama_cpp":
0199 |             flags = {arg.split("=", 1)[0] for arg in command}
0200 |             forbidden = sorted(flags & LLAMA_TUNING_FLAGS)
0201 |             context_values = _flag_values(command, {"--ctx-size", "-c"})
0202 |             if mode == "defaults" and flags & {"--ctx-size", "-c"}:
0203 |                 forbidden.extend(["--ctx-size=" + value for value in context_values] or ["--ctx-size"])
0204 |             elif mode == "common-context-8192" and context_values != ["8192"]:
0205 |                 raise ValueError("common-context-8192 exige llama_cpp --ctx-size 8192")
0206 |             if forbidden:
0207 |                 raise ValueError(f"llama_cpp launch altera tuning fora de DEFAULT: {forbidden}")
0208 |         if runtime == "ollama":
0209 |             env = item.get("env", {})
0210 |             forbidden = sorted(set(env) & OLLAMA_TUNING_ENV)
0211 |             context = env.get("OLLAMA_CONTEXT_LENGTH")
0212 |             if mode == "defaults" and context is not None:
0213 |                 forbidden.append("OLLAMA_CONTEXT_LENGTH")
0214 |             elif mode == "common-context-8192" and context != "8192":
0215 |                 raise ValueError("common-context-8192 exige OLLAMA_CONTEXT_LENGTH=8192")
0216 |             if forbidden:
0217 |                 raise ValueError(f"ollama env altera tuning fora de DEFAULT: {forbidden}")
0218 |         if runtime == "vllm":
0219 |             flags = {arg.split("=", 1)[0] for arg in command}
0220 |             forbidden = sorted(flags & VLLM_TUNING_FLAGS)
0221 |             context_values = _flag_values(command, {"--max-model-len"})
0222 |             if mode == "defaults" and "--max-model-len" in flags:
0223 |                 forbidden.extend(["--max-model-len=" + value for value in context_values]
0224 |                                   or ["--max-model-len"])
0225 |             elif mode == "common-context-8192" and context_values != ["8192"]:
0226 |                 raise ValueError("common-context-8192 exige vllm --max-model-len 8192")
0227 |             if forbidden:
0228 |                 raise ValueError(f"vllm launch altera tuning fora de DEFAULT: {forbidden}")
0229 |         if not isinstance(item.get("artifact_id"), str) or not item["artifact_id"]:
0230 |             raise ValueError(f"artifact_id é obrigatório para documentar pesos de {runtime}")
0231 |         source_path = item.get("source_model_path")
0232 |         if not isinstance(source_path, str) or not Path(source_path).is_file():
0233 |             raise ValueError(f"source_model_path local e existente é obrigatório para {runtime}")
0234 |         if source_path not in checked_paths:
0235 |             checked_paths[source_path] = _sha256(Path(source_path))
0236 |         if checked_paths[source_path] != source_model_sha256:
0237 |             raise ValueError(f"GGUF de {runtime} não corresponde ao SHA-256 da campanha P2")
0238 |         if item.get("source_model_sha256") != source_model_sha256:
0239 |             raise ValueError(f"source_model_sha256 de {runtime} difere do manifesto P2")
0240 |         if item.get("weights_prepared") is not True:
0241 |             raise ValueError(f"weights_prepared=true é obrigatório para impedir downloads em {runtime}")
0242 |         if runtime == "ollama" and (not isinstance(item.get("local_model_tag"), str)
0243 |                                      or not item["local_model_tag"]):
0244 |             raise ValueError("ollama precisa de local_model_tag para conferir modelo já importado")
0245 |     return config["runtimes"]
0246 |
0247 |
0248 | def balanced_schedule(blocks, seed=42):
0249 |     """Cyclic Latin order: each runtime occupies every position per 3 blocks."""
0250 |     if type(blocks) is not int or blocks < 3:
0251 |         raise ValueError("são necessários pelo menos três blocos")
0252 |     base = list(RUNTIMES)
0253 |     random.Random(seed).shuffle(base)
0254 |     return [base[index % 3:] + base[:index % 3] for index in range(blocks)]
0255 |
0256 |
0257 | def _append_jsonl(path, row):
0258 |     with Path(path).open("a", encoding="utf-8") as stream:
0259 |         stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
0260 |         stream.flush()
0261 |
0262 |
0263 | def _http_ready(url, health_path, process, timeout, runtime_item=None):
0264 |     target = urljoin(url.rstrip("/") + "/", health_path.lstrip("/"))
0265 |     deadline = time.monotonic() + timeout
0266 |     while time.monotonic() < deadline:
0267 |         if process.poll() is not None:
0268 |             raise RuntimeError(f"servidor terminou durante startup (code={process.returncode})")
0269 |         try:
0270 |             request = Request(target, headers={"Accept": "application/json"})
0271 |             with urlopen(request, timeout=2) as response:
0272 |                 if 200 <= response.status < 300:
0273 |                     if health_path == "/api/tags":
0274 |                         _check_ollama_model(runtime_item)
0275 |                     return True
0276 |         except (OSError, HTTPError, URLError):
0277 |             time.sleep(.5)
0278 |     raise TimeoutError(f"endpoint não ficou pronto em {timeout}s: {target}")
0279 |
0280 |
0281 | def _check_ollama_model(item):
0282 |     tag = item.get("local_model_tag")
0283 |     if not isinstance(tag, str) or not tag:
0284 |         raise ValueError("ollama precisa de local_model_tag para provar que o modelo já está no disco")
0285 |     target = urljoin(item["url"].rstrip("/") + "/", "api/tags")
0286 |     with urlopen(Request(target, headers={"Accept": "application/json"}), timeout=5) as response:
0287 |         available = json.loads(response.read()).get("models", [])
0288 |     names = {model.get("name") or model.get("model") for model in available if isinstance(model, dict)}
0289 |     if tag not in names:
0290 |         raise RuntimeError(f"modelo Ollama {tag!r} não consta em /api/tags; não será baixado pela campanha")
0291 |
0292 |
0293 | def _start_runtime(runtime, item, log_path, timeout, gpu_index=None):
0294 |     env = os.environ.copy()
0295 |     env.update(item.get("env", {}))
0296 |     # Keep launch and request phases offline where the supported toolchains honor
0297 |     # the standard Hugging Face switches; operator config still attests that the
0298 |     # model artifact is already present for each runtime.
0299 |     env["HF_HUB_OFFLINE"] = "1"
0300 |     env["TRANSFORMERS_OFFLINE"] = "1"
0301 |     if gpu_index is not None:
0302 |         env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
0303 |     log = Path(log_path).open("ab")
0304 |     try:
0305 |         process = subprocess.Popen(item["launch"], stdout=log, stderr=subprocess.STDOUT,
0306 |                                    start_new_session=True, env=env)
0307 |     except Exception:
0308 |         log.close()
0309 |         raise
0310 |     try:
0311 |         _http_ready(item["url"], item.get("health_path", "/health"), process, timeout, item)
0312 |     except Exception:
0313 |         _stop_runtime(process, log)
0314 |         raise
0315 |     return process, log
0316 |
0317 |
0318 | def _assert_port_free(url):
0319 |     parsed = urlsplit(url)
0320 |     host = parsed.hostname
0321 |     if host not in {"127.0.0.1", "::1"}:
0322 |         raise ValueError("runtimes lançados devem escutar em localhost para o guard de porta")
0323 |     port = parsed.port or (443 if parsed.scheme == "https" else 80)
0324 |     family = socket.AF_INET6 if host == "::1" else socket.AF_INET
0325 |     bind_host = "::1" if family == socket.AF_INET6 else "127.0.0.1"
0326 |     with socket.socket(family, socket.SOCK_STREAM) as sock:
0327 |         sock.settimeout(.25)
0328 |         code = sock.connect_ex((bind_host, port))
0329 |     if code == 0:
0330 |         raise RuntimeError(f"porta {port} já possui listener; servidor preexistente não será substituído")
0331 |
0332 |
0333 | def _cpu_quota_cores():
0334 |     try:
0335 |         quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
0336 |         if quota != "max":
0337 |             return int(quota) / int(period)
0338 |     except (OSError, ValueError, ZeroDivisionError):
0339 |         pass
0340 |     try:
0341 |         quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
0342 |         period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
0343 |         return quota / period if quota > 0 and period > 0 else None
0344 |     except (OSError, ValueError, ZeroDivisionError):
0345 |         return None
0346 |
0347 |
0348 | def host_snapshot(gpu_index=None):
0349 |     snapshot = {"hostname": socket.gethostname(), "platform": platform.platform(),
0350 |                 "logical_cpu_count": os.cpu_count(), "cpu_quota_cores": _cpu_quota_cores(),
0351 |                 "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}
0352 |     try:
0353 |         import psutil
0354 |         snapshot["physical_cpu_count"] = psutil.cpu_count(logical=False)
0355 |     except ImportError:
0356 |         snapshot["physical_cpu_count"] = None
0357 |     from p2_telemetry import _gpu_rows
0358 |     snapshot["gpu_rows"] = _gpu_rows(gpu_index)
0359 |     return snapshot
0360 |
0361 |
0362 | def runtime_versions(runtime_items):
0363 |     versions = {}
0364 |     for runtime, item in runtime_items.items():
0365 |         executable = item["launch"][0]
0366 |         try:
0367 |             result = subprocess.run([executable, "--version"], text=True, capture_output=True,
0368 |                                     timeout=10, check=False)
0369 |             versions[runtime] = {"argv": [executable, "--version"], "returncode": result.returncode,
0370 |                                  "stdout": result.stdout[-2000:], "stderr": result.stderr[-2000:]}
0371 |         except (OSError, subprocess.SubprocessError) as exc:
0372 |             versions[runtime] = {"argv": [executable, "--version"],
0373 |                                  "error": f"{type(exc).__name__}: {exc}"}
0374 |     return versions
0375 |
0376 |
0377 | def _stop_runtime(process, log):
0378 |     if process.poll() is None:
0379 |         try:
0380 |             os.killpg(process.pid, signal.SIGTERM)
0381 |         except (OSError, ProcessLookupError):
0382 |             process.terminate()
0383 |         try:
0384 |             process.wait(timeout=20)
0385 |         except subprocess.TimeoutExpired:
0386 |             try:
0387 |                 os.killpg(process.pid, signal.SIGKILL)
0388 |             except (OSError, ProcessLookupError):
0389 |                 process.kill()
0390 |             process.wait(timeout=5)
0391 |     log.close()
0392 |
0393 |
0394 | def _stats(values):
0395 |     values = [float(value) for value in values
0396 |               if isinstance(value, (int, float)) and math.isfinite(value)]
0397 |     return {"n": len(values), "mean": statistics.mean(values) if values else None,
0398 |             "median": statistics.median(values) if values else None,
0399 |             "stdev_sample": statistics.stdev(values) if len(values) > 1 else None}
0400 |
0401 |
0402 | def make_summary(rows, expected_blocks):
0403 |     result = {"expected_blocks": expected_blocks, "expected_requests_per_runtime": expected_blocks * len(CONTEXTS),
0404 |               "metrics": ["prompt_tokens", "completion_tokens", "ttft_s", "generation_s",
0405 |                           "decode_tokens_s", "effective_tokens_s", "e2e_s",
0406 |                           "prompt_token_delta_vs_source_llama"],
0407 |               "runtimes": {}}
0408 |     for runtime in RUNTIMES:
0409 |         runtime_rows = [row for row in rows if row.get("runtime") == runtime]
0410 |         by_context = {}
0411 |         for context in CONTEXTS:
0412 |             group = [row for row in runtime_rows if row.get("context_bucket") == context]
0413 |             valid = [row for row in group if row.get("valid") is True]
0414 |             by_context[str(context)] = {
0415 |                 "attempts": len(group), "valid": len(valid), "failed": len(group) - len(valid),
0416 |                 "coverage": len(valid) / (expected_blocks) if expected_blocks else None,
0417 |                 "at_token_cap": sum(row.get("output_at_token_cap") is True for row in group),
0418 |                 "requires_review": sum(row.get("comparability") == "requires_review" for row in group),
0419 |                 "review_rows": [{"request_id": row.get("request_id"),
0420 |                                  "reasons": row.get("comparability_reasons", [])}
0421 |                                 for row in group if row.get("comparability") == "requires_review"],
0422 |                 "errors": [{"request_id": row.get("request_id"), "error": row.get("error")}
0423 |                            for row in group if row.get("valid") is not True],
0424 |                 "metrics": {metric: _stats(row.get(metric) for row in valid)
0425 |                             for metric in result["metrics"]},
0426 |             }
0427 |         all_valid = [row for row in runtime_rows if row.get("valid") is True]
0428 |         result["runtimes"][runtime] = {
0429 |             "attempts": len(runtime_rows), "valid": len(all_valid),
0430 |             "failed": len(runtime_rows) - len(all_valid),
0431 |             "coverage": len(all_valid) / (expected_blocks * len(CONTEXTS))
0432 |             if expected_blocks else None,
0433 |             "at_token_cap": sum(row.get("output_at_token_cap") is True for row in runtime_rows),
0434 |             "requires_review": sum(row.get("comparability") == "requires_review" for row in runtime_rows),
0435 |             "review_rows": [{"request_id": row.get("request_id"),
0436 |                              "context_bucket": row.get("context_bucket"),
0437 |                              "reasons": row.get("comparability_reasons", [])}
0438 |                             for row in runtime_rows if row.get("comparability") == "requires_review"],
0439 |             "by_context": by_context,
0440 |         }
0441 |     pairs = []
0442 |     metric_names = result["metrics"]
0443 |     for block in range(1, expected_blocks + 1):
0444 |         for context in CONTEXTS:
0445 |             cell = {(row.get("runtime")): row for row in rows
0446 |                     if row.get("block") == block and row.get("context_bucket") == context}
0447 |             for first_index, first_runtime in enumerate(RUNTIMES):
0448 |                 for second_runtime in RUNTIMES[first_index + 1:]:
0449 |                     first, second = cell.get(first_runtime), cell.get(second_runtime)
0450 |                     input_comparable = bool(first and second and first.get("valid") is True
0451 |                         and second.get("valid") is True
0452 |                         and first.get("input_comparable") is True
0453 |                         and second.get("input_comparable") is True
0454 |                         and first.get("prompt_sha256") == second.get("prompt_sha256")
0455 |                         and first.get("prompt_tokens") == second.get("prompt_tokens"))
0456 |                     output_lengths_match = bool(input_comparable
0457 |                         and first.get("completion_tokens") == second.get("completion_tokens")
0458 |                         and first.get("completion_tokens_match_source") is True
0459 |                         and second.get("completion_tokens_match_source") is True)
0460 |                     comparison = {"block": block, "context_bucket": context,
0461 |                                   "runtime_a": first_runtime, "runtime_b": second_runtime,
0462 |                                   "valid_pair": output_lengths_match,
0463 |                                   "input_comparable": input_comparable,
0464 |                                   "output_lengths_match": output_lengths_match,
0465 |                                   "output_length_discordant": bool(input_comparable and not output_lengths_match)}
0466 |                     for metric in metric_names:
0467 |                         a = first.get(metric) if first else None
0468 |                         b = second.get(metric) if second else None
0469 |                         comparison[metric + "_a"] = a
0470 |                         comparison[metric + "_b"] = b
0471 |                         metric_comparable = (input_comparable if metric == "ttft_s" else output_lengths_match)
0472 |                         comparison[metric + "_delta_comparable"] = metric_comparable
0473 |                         comparison[metric + "_delta_b_minus_a"] = (
0474 |                             b - a if metric_comparable and isinstance(a, (int, float))
0475 |                             and isinstance(b, (int, float)) else None)
0476 |                     pairs.append(comparison)
0477 |     result["pairwise_by_block_context"] = pairs
0478 |     return result
0479 |
0480 |
0481 | def completion_state(rows, blocks):
0482 |     expected = blocks * len(RUNTIMES) * len(CONTEXTS)
0483 |     expected_ids = {f"default-b{block:02d}-{context}-{runtime}"
0484 |                     for block in range(1, blocks + 1)
0485 |                     for context in CONTEXTS for runtime in RUNTIMES}
0486 |     schedule_finished = ({row.get("request_id") for row in rows} == expected_ids
0487 |                          and len(rows) == expected)
0488 |     lookup = {(row.get("block"), row.get("context_bucket"), row.get("runtime")): row
0489 |               for row in rows}
0490 |     workload_match = True
0491 |     for block in range(1, blocks + 1):
0492 |         for context in CONTEXTS:
0493 |             pair = [lookup.get((block, context, runtime)) for runtime in RUNTIMES]
0494 |             if any(row is None for row in pair):
0495 |                 workload_match = False
0496 |                 continue
0497 |             hashes = {row.get("request_sha256") for row in pair}
0498 |             prompt_hashes = {row.get("prompt_sha256") for row in pair}
0499 |             if len(hashes) != 1 or None in hashes or len(prompt_hashes) != 1:
0500 |                 workload_match = False
0501 |             if any(row.get("input_comparable") is not True for row in pair):
0502 |                 workload_match = False
0503 |     valid = schedule_finished and all(row.get("valid") is True for row in rows)
0504 |     output_lengths_match = all(row.get("completion_tokens_match_source") is True for row in rows)
0505 |     return {"schedule_finished": schedule_finished, "workload_match": workload_match,
0506 |             "output_lengths_match_source": output_lengths_match,
0507 |             "strict_pairwise_ready": workload_match and output_lengths_match,
0508 |             "complete": valid and workload_match, "scheduled_request_rows": expected,
0509 |             "recorded_request_rows": len(rows)}
0510 |
0511 |
0512 | def run_comparison(campaign_dir, runtime_config_path, output_dir, *, blocks=None, mode="defaults",
0513 |                    seed=42, telemetry_interval=1.0, startup_timeout=180, gpu_index=None):
0514 |     campaign_dir = Path(campaign_dir).resolve()
0515 |     runtime_config_path = Path(runtime_config_path).resolve()
0516 |     output_dir = Path(output_dir).resolve()
0517 |     source_manifest, runtime_config = _read_json(campaign_dir / "manifest.json"), _read_json(runtime_config_path)
0518 |     count = blocks if blocks is not None else source_manifest.get("protocol", {}).get("confirmation_blocks")
0519 |     (campaign_dir, source_manifest, prompts, count, max_tokens, source_model_sha256,
0520 |      source_prompt_tokens, source_completion_tokens) = load_fixture(campaign_dir, count)
0521 |     runtime_items = validate_runtime_config(runtime_config, source_model_sha256, mode)
0522 |     if output_dir.exists() and any(output_dir.iterdir()):
0523 |         raise ValueError("output deve estar vazio; não reutilize artefatos de outra execução")
0524 |     output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
0525 |     try:
0526 |         output_dir.chmod(0o700)
0527 |     except OSError:
0528 |         pass
0529 |     old_umask = os.umask(0o077)
0530 |     requests_path, first_response_path, warmup_path, events_path = (output_dir / name for name in
0531 |         ("requests.jsonl", "first-response.jsonl", "warmup.jsonl", "events.jsonl"))
0532 |     for path in (requests_path, first_response_path, warmup_path, events_path):
0533 |         path.write_text("", encoding="utf-8")
0534 |     order = balanced_schedule(count, seed)
0535 |     launch_info = {}
0536 |     for runtime, item in runtime_items.items():
0537 |         launch_info[runtime] = {"url": item["url"], "model": item["model"],
0538 |                                 "artifact_id": item["artifact_id"],
0539 |                                 "artifact_sha256": item.get("artifact_sha256"),
0540 |                                 "source_model_path": item["source_model_path"],
0541 |                                 "source_model_sha256": item["source_model_sha256"],
0542 |                                 "load_format": item.get("load_format"),
0543 |                                 "quantization": item.get("quantization"),
0544 |                                 "launch_argv": item["launch"],
0545 |                                 "health_path": item.get("health_path", "/health"),
0546 |                                 "env_keys": sorted(item.get("env", {}))}
0547 |     machine = host_snapshot(gpu_index)
0548 |     if gpu_index is not None and not machine.get("gpu_rows"):
0549 |         raise RuntimeError(f"nvidia-smi não encontrou GPU física de índice {gpu_index}")
0550 |     comparison_manifest = {
0551 |         "schema_version": 1,
0552 |         "comparison": "p2-runtime-defaults" if mode == "defaults" else "p2-runtime-common-context-8192",
0553 |         "mode": mode, "complete": False,
0554 |         "source_campaign": str(campaign_dir), "source_manifest_sha256": _sha256(campaign_dir / "manifest.json"),
0555 |         "source_prompts_sha256": _sha256(campaign_dir / "prompts.json"),
0556 |         "model_source_sha256": source_manifest.get("preflight", {}).get("model_sha256"),
0557 |         "host": machine, "runtime_versions": runtime_versions(runtime_items),
0558 |         "blocks": count, "contexts_content_tokens": list(CONTEXTS), "max_tokens": max_tokens,
0559 |         "common_context_tokens": 8192 if mode == "common-context-8192" else None,
0560 |         "source_llama_prompt_tokens": source_prompt_tokens,
0561 |         "source_llama_completion_tokens": source_completion_tokens,
0562 |         "telemetry_gpu_index": gpu_index,
0563 |         "sampling": {"temperature": 0, "top_p": 1, "eos": "runtime default; not forced"},
0564 |         "runtime_settings": ("runtime defaults; load_format/quantization identify required artifact formats"
0565 |                              if mode == "defaults" else
0566 |                              "common context 8192 across runtimes; remaining engine settings keep defaults"),
0567 |         "request_concurrency": 1,
0568 |         "first_response": "separate 128-content-token P2 tuning prompt; max_tokens=16",
0569 |         "warmup": "separate shared 1024-content-token P2 tuning prompt; max_tokens=8",
0570 |         "runtime_order_by_block": {str(index + 1): sequence for index, sequence in enumerate(order)},
0571 |         "runtimes": launch_info,
0572 |         "metrics": {"ttft_s": "first non-empty content event minus client request start",
0573 |                      "generation_s": "last minus first content event when N>1 and events distinct",
0574 |                      "decode_tokens_s": "(N-1)/generation_s; unavailable if generation_s unavailable",
0575 |                      "effective_tokens_s": "N/e2e_s; N is observed completion usage, including early EOS",
0576 |                      "e2e_s": "client request start through observing SSE [DONE]"},
0577 |         "limitations": [
0578 |             "identical prompt text and max_tokens are controlled; tokenizer/template prompt-token counts are runtime specific",
0579 |             "artifact_id/hash identify weight/quantization differences; different artifacts confound a pure runtime comparison",
0580 |             "engine defaults differ in context/KV/cache/batching/threads; this is a default-stack comparison, not a controlled kernel comparison",
0581 |             "client timestamps are SSE event resolution, not per-token GPU timestamps",
0582 |         ],
0583 |     }
0584 |     manifest_path = output_dir / "manifest.json"
0585 |     manifest_path.write_text(json.dumps(comparison_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
0586 |     for path in (manifest_path, requests_path, first_response_path, warmup_path, events_path):
0587 |         try:
0588 |             path.chmod(0o600)
0589 |         except OSError:
0590 |             pass
0591 |
0592 |     max_tokens = max(1, max_tokens)
0593 |     warmup_tokens = min(8, max_tokens)
0594 |     first_response_tokens = min(16, max_tokens)
0595 |     measured_rows = []
0596 |     fixture_blocks = prompts["confirmation"]
0597 |     first_response_prompt = prompts["tuning"]["128"]
0598 |     warmup_prompt = prompts["tuning"]["1024"]
0599 |     try:
0600 |         with Telemetry(output_dir / "telemetry", telemetry_interval, gpu_index) as telemetry:
0601 |             for block_index in range(count):
0602 |                 source_block = fixture_blocks[block_index]
0603 |                 for position, runtime in enumerate(order[block_index]):
0604 |                     item = runtime_items[runtime]
0605 |                     block_label = block_index + 1
0606 |                     log_path = output_dir / f"{runtime}-block-{block_label:02d}.log"
0607 |                     started = time.monotonic()
0608 |                     process = log = None
0609 |                     startup_error = None
0610 |                     stop_error = None
0611 |                     recorded_contexts = set()
0612 |                     try:
0613 |                         _assert_port_free(item["url"])
0614 |                         with telemetry.sample("startup", {"runtime": runtime, "block": block_label,
0615 |                                                             "order_position": position + 1}):
0616 |                             process, log = _start_runtime(runtime, item, log_path, startup_timeout, gpu_index)
0617 |                         _append_jsonl(events_path, {"event": "startup", "runtime": runtime,
0618 |                             "block": block_label, "order_position": position + 1,
0619 |                             "startup_s": time.monotonic() - started, "valid": True})
0620 |                     except Exception as exc:
0621 |                         startup_error = f"{type(exc).__name__}: {exc}"
0622 |                         _append_jsonl(events_path, {"event": "startup", "runtime": runtime,
0623 |                             "block": block_label, "order_position": position + 1,
0624 |                             "startup_s": time.monotonic() - started, "valid": False, "error": startup_error})
0625 |                     try:
0626 |                         if startup_error is None:
0627 |                             first_response_id = f"first-response-b{block_label:02d}-{runtime}"
0628 |                             with telemetry.sample("first_response", {"runtime": runtime, "block": block_label}):
0629 |                                 first_response_row = measure(item["url"], item["model"],
0630 |                                     [{"role": "user", "content": first_response_prompt}], first_response_tokens,
0631 |                                     api_key=os.environ.get(item.get("api_key_env", ""), ""),
0632 |                                     request_id=first_response_id, llama_cpp_extensions=False)
0633 |                             first_response_row.update(runtime=runtime, block=block_label,
0634 |                                                       phase="first_response", content_token_count=128)
0635 |                             _append_jsonl(first_response_path, first_response_row)
0636 |                             warmup_id = f"warmup-b{block_label:02d}-{runtime}"
0637 |                             with telemetry.sample("warmup", {"runtime": runtime, "block": block_label}):
0638 |                                 warmup_row = measure(item["url"], item["model"],
0639 |                                     [{"role": "user", "content": warmup_prompt}], warmup_tokens,
0640 |                                     api_key=os.environ.get(item.get("api_key_env", ""), ""),
0641 |                                     request_id=warmup_id, llama_cpp_extensions=False)
0642 |                             warmup_row.update(runtime=runtime, block=block_label,
0643 |                                               phase="warmup", content_token_count=1024)
0644 |                             _append_jsonl(warmup_path, warmup_row)
0645 |                             for context in CONTEXTS:
0646 |                                 prompt = source_block[str(context)]
0647 |                                 request_id = f"default-b{block_label:02d}-{context}-{runtime}"
0648 |                                 metadata = {"runtime": runtime, "block": block_label,
0649 |                                             "order_position": position + 1, "context_bucket": context,
0650 |                                             "content_token_count": context, "request_id": request_id,
0651 |                                             "pair_id": f"default-b{block_label:02d}-{context}",
0652 |                                             "condition": runtime,
0653 |                                             "max_tokens": max_tokens,
0654 |                                             "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
0655 |                                             "source_prompt_tokens_expected": source_prompt_tokens.get(
0656 |                                                 f"{block_label}-{context}"),
0657 |                                             "source_completion_tokens_expected": source_completion_tokens.get(
0658 |                                                 f"{block_label}-{context}"),
0659 |                                             "warmup_valid": warmup_row.get("valid") is True,
0660 |                                             "first_response_valid": first_response_row.get("valid") is True,
0661 |                                             "artifact_id": item["artifact_id"],
0662 |                                             "artifact_sha256": item.get("artifact_sha256")}
0663 |                                 try:
0664 |                                     with telemetry.sample("measure", {key: metadata[key] for key in
0665 |                                             ("runtime", "block", "context_bucket", "request_id")}):
0666 |                                         row = measure(item["url"], item["model"],
0667 |                                             [{"role": "user", "content": prompt}], max_tokens,
0668 |                                             api_key=os.environ.get(item.get("api_key_env", ""), ""),
0669 |                                             request_id=request_id, llama_cpp_extensions=False)
0670 |                                 except Exception as exc:
0671 |                                     row = {"request_id": request_id, "valid": False,
0672 |                                            "error": f"{type(exc).__name__}: {exc}"}
0673 |                                 row.update(metadata)
0674 |                                 row["prompt_token_delta_vs_source_llama"] = (
0675 |                                     row.get("prompt_tokens") - metadata["source_prompt_tokens_expected"]
0676 |                                     if isinstance(row.get("prompt_tokens"), int)
0677 |                                     and isinstance(metadata["source_prompt_tokens_expected"], int) else None)
0678 |                                 row["prompt_tokens_match_source"] = (
0679 |                                     row.get("prompt_tokens") == metadata["source_prompt_tokens_expected"]
0680 |                                     if metadata["source_prompt_tokens_expected"] is not None else False)
0681 |                                 row["completion_tokens_match_source"] = (
0682 |                                     row.get("completion_tokens") == metadata["source_completion_tokens_expected"]
0683 |                                     if metadata["source_completion_tokens_expected"] is not None else False)
0684 |                                 review_reasons = []
0685 |                                 if not row["prompt_tokens_match_source"]:
0686 |                                     review_reasons.append("prompt_tokens diverge from the P2 source template count")
0687 |                                 if not row["completion_tokens_match_source"]:
0688 |                                     review_reasons.append("completion length differs from P2 source; EOS/cap/output needs review")
0689 |                                 row["comparability_reasons"] = review_reasons
0690 |                                 row["input_comparable"] = row["prompt_tokens_match_source"] is True
0691 |                                 row["comparability"] = (
0692 |                                     "comparable" if row["input_comparable"]
0693 |                                     and row["completion_tokens_match_source"] else "requires_review")
0694 |                                 if row.get("valid") is True and (metadata["warmup_valid"] is not True
0695 |                                                                   or metadata["first_response_valid"] is not True):
0696 |                                     row["valid"] = False
0697 |                                     row["error"] = "first-response/warmup inválido; estado de operação não comprovado"
0698 |                                 row["output_at_token_cap"] = (
0699 |                                     isinstance(row.get("completion_tokens"), int)
0700 |                                     and row["completion_tokens"] >= max_tokens)
0701 |                                 measured_rows.append(row)
0702 |                                 _append_jsonl(requests_path, row)
0703 |                                 recorded_contexts.add(context)
0704 |                     except Exception as exc:
0705 |                         startup_error = startup_error or f"{type(exc).__name__}: {exc}"
0706 |                         _append_jsonl(events_path, {"event": "runtime_block", "runtime": runtime,
0707 |                             "block": block_label, "valid": False, "error": startup_error})
0708 |                     finally:
0709 |                         if process is not None and log is not None:
0710 |                             stop_started = time.monotonic()
0711 |                             try:
0712 |                                 _stop_runtime(process, log)
0713 |                                 _append_jsonl(events_path, {"event": "stop", "runtime": runtime,
0714 |                                     "block": block_label, "stop_s": time.monotonic() - stop_started,
0715 |                                     "valid": True})
0716 |                             except Exception as exc:
0717 |                                 stop_error = f"{type(exc).__name__}: {exc}"
0718 |                                 _append_jsonl(events_path, {"event": "stop", "runtime": runtime,
0719 |                                     "block": block_label, "valid": False,
0720 |                                     "error": stop_error})
0721 |                     if startup_error:
0722 |                         for context in CONTEXTS:
0723 |                             if context in recorded_contexts:
0724 |                                 continue
0725 |                             prompt = source_block[str(context)]
0726 |                             row = {"runtime": runtime, "block": block_label,
0727 |                                    "order_position": position + 1, "context_bucket": context,
0728 |                                    "content_token_count": context,
0729 |                                    "request_id": f"default-b{block_label:02d}-{context}-{runtime}",
0730 |                                    "pair_id": f"default-b{block_label:02d}-{context}",
0731 |                                    "condition": runtime,
0732 |                                    "max_tokens": max_tokens,
0733 |                                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
0734 |                                    "valid": False, "error": startup_error,
0735 |                                    "warmup_valid": False}
0736 |                             measured_rows.append(row)
0737 |                             _append_jsonl(requests_path, row)
0738 |                     if stop_error:
0739 |                         raise RuntimeError(f"não foi possível confirmar parada de {runtime}; interrupção para impedir sobreposição")
0740 |                     _write_summary(output_dir, comparison_manifest, measured_rows, count)
0741 |     finally:
0742 |         # complete means every scheduled comparison row has an explicit outcome,
0743 |         # not that every server/request succeeded.
0744 |         comparison_manifest.update(completion_state(measured_rows, count))
0745 |         comparison_manifest["completed_unix"] = time.time()
0746 |         manifest_path.write_text(json.dumps(comparison_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
0747 |         _write_summary(output_dir, comparison_manifest, measured_rows, count)
0748 |         os.umask(old_umask)
0749 |     return output_dir
0750 |
0751 |
0752 | def _write_summary(output_dir, manifest, rows, blocks):
0753 |     summary = make_summary(rows, blocks)
0754 |     artifacts = [manifest.get("runtimes", {}).get(runtime, {}).get("artifact_sha256") for runtime in RUNTIMES]
0755 |     summary["same_artifact_sha256_all_runtimes"] = bool(artifacts and all(artifacts)
0756 |                                                         and len(set(artifacts)) == 1)
0757 |     sources = [manifest.get("runtimes", {}).get(runtime, {}).get("source_model_sha256")
0758 |                for runtime in RUNTIMES]
0759 |     summary["same_source_model_sha256_all_runtimes"] = bool(sources and all(sources)
0760 |                                                             and len(set(sources)) == 1)
0761 |     summary["complete"] = manifest.get("complete") is True
0762 |     (Path(output_dir) / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
0763 |                                                    encoding="utf-8")
0764 |
0765 |
0766 | def parse_args(argv=None):
0767 |     parser = argparse.ArgumentParser(description=__doc__)
0768 |     parser.add_argument("--campaign", required=True, help="diretório privado da campanha P2 formal concluída")
0769 |     parser.add_argument("--runtimes", required=True, help="JSON privado de runtimes, launch argv e artefatos")
0770 |     parser.add_argument("--output", required=True, help="diretório privado novo para esta comparação")
0771 |     parser.add_argument("--blocks", type=int, help="blocos P2; mínimo 3 e limitado pelo manifesto")
0772 |     parser.add_argument("--mode", choices=("defaults", "common-context-8192"), default="defaults",
0773 |                         help="defaults ou suplemento separado com contexto comum de 8192 tokens")
0774 |     parser.add_argument("--seed", type=int, default=42)
0775 |     parser.add_argument("--telemetry-interval", type=float, default=1.0)
0776 |     parser.add_argument("--startup-timeout", type=float, default=180)
0777 |     parser.add_argument("--gpu-index", type=int, help="filtra telemetria e expõe apenas este índice via CUDA_VISIBLE_DEVICES")
0778 |     args = parser.parse_args(argv)
0779 |     if args.telemetry_interval <= 0 or args.startup_timeout <= 0:
0780 |         parser.error("telemetry interval e startup timeout devem ser positivos")
0781 |     return args
0782 |
0783 |
0784 | def main(argv=None):
0785 |     args = parse_args(argv)
0786 |     output = run_comparison(args.campaign, args.runtimes, args.output, blocks=args.blocks, mode=args.mode,
0787 |                             seed=args.seed, telemetry_interval=args.telemetry_interval,
0788 |                             startup_timeout=args.startup_timeout, gpu_index=args.gpu_index)
0789 |     manifest = _read_json(Path(output) / "manifest.json")
0790 |     print(output)
0791 |     if manifest.get("complete") is not True:
0792 |         print("comparação incompleta ou inválida; artefatos privados preservados", file=sys.stderr)
0793 |         return 2
0794 |     return 0
0795 |
0796 |
0797 | if __name__ == "__main__":
0798 |     raise SystemExit(main())
```
