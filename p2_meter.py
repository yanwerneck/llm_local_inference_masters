"""Cliente SSE de uma requisição para o experimento P2.

Mede apenas tempos observados no cliente. `decode_tokens_s` usa os timestamps
do primeiro/último evento de conteúdo e usage do servidor: (N-1)/(último-primeiro).
O serviço deve ser OpenAI Chat Completions compatível e devolver usage no stream.
`cache_prompt=False` desativa cache de prefixo e `timings_per_token=True` solicita
timings nativos opcionais do llama.cpp; o objeto é preservado em `server_timings`.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from urllib.parse import urlsplit


def _none_or_number(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def measure_batch(url, model, requests, *, timeout=300, api_key=""):
    """Mede lote P2 com HTTPX, uma requisição por vez.

    GuideLLM 0.7.4 foi testado contra o servidor simulado, mas seu request_stats
    aceita EOF limpo sem [DONE] e em alguns runs omite uma requisição concluída.
    Portanto, lotes que alimentam resultados usam o cliente SSE direto, que
    valida o terminador antes de aceitar usage ou tempos.
    """
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError("url deve ser HTTP(S) sem credenciais embutidas")
    if not isinstance(requests, list) or not requests:
        raise ValueError("requests precisa ser lista não vazia")
    rows = []
    for item in requests:
        if not isinstance(item, dict) or not isinstance(item.get("request_id"), str) or not item["request_id"]:
            raise ValueError("cada request precisa de request_id textual")
        if type(item.get("max_tokens")) is not int or item["max_tokens"] <= 0:
            raise ValueError("cada request precisa de max_tokens inteiro positivo")
        messages = item.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("cada request precisa de messages não vazias")
        row = measure(url, model, messages, item["max_tokens"], timeout=timeout,
                      api_key=api_key, request_id=item["request_id"])
        row["metadata"] = item.get("metadata", {})
        rows.append(row)
    return rows


def measure(url, model, messages, max_tokens, *, timeout=300, api_key="", request_id=None,
            llama_cpp_extensions=True):
    """Mede uma chamada `POST /v1/chat/completions`; sempre retorna JSON-serializável.

    Ausência de usage não é convertida em zero: retorna `valid=False`, mantendo os
    tempos e a saída observados para diagnóstico. Erros HTTP/SSE também são dados.
    """
    import httpx

    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError("url deve ser HTTP(S) sem credenciais embutidas")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages precisa ser uma lista não vazia")
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("max_tokens precisa ser inteiro positivo")

    body = {"model": model, "messages": messages, "temperature": 0, "top_p": 1,
            "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}}
    if llama_cpp_extensions:
        body.update(cache_prompt=False, timings_per_token=True)
    fingerprint = hashlib.sha256(json.dumps(
        {"messages": messages, "max_tokens": max_tokens},
        sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()).hexdigest()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    started = None
    first = last = None
    output = []
    usage = None
    server_timings = None
    event_count = 0
    stream_complete = False
    try:
        client = httpx.Client(timeout=timeout, headers=headers, follow_redirects=False)
        with client:
            started = time.perf_counter()
            with client.stream("POST", url.rstrip("/") + "/v1/chat/completions", json=body) as response:
                response.raise_for_status()
                if "text/event-stream" not in response.headers.get("content-type", ""):
                    raise ValueError("API não respondeu com text/event-stream")
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        stream_complete = True
                        ended = time.perf_counter()
                        break
                    event = json.loads(data)
                    if event.get("error"):
                        raise ValueError(f"Erro SSE: {event['error']}")
                    if isinstance(event.get("usage"), dict):
                        usage = event["usage"]
                    if isinstance(event.get("timings"), dict):
                        server_timings = event["timings"]
                    for choice in event.get("choices", []):
                        if isinstance(choice.get("timings"), dict):
                            server_timings = choice["timings"]
                    content = "".join(
                        choice.get("delta", {}).get("content") or ""
                        for choice in event.get("choices", [])
                    )
                    if content:
                        stamp = time.perf_counter()
                        first = stamp if first is None else first
                        last = stamp
                        event_count += 1
                        output.append(content)
        if not stream_complete:
            raise ValueError("SSE terminou sem evento [DONE]")
        p = usage.get("prompt_tokens") if usage else None
        n = usage.get("completion_tokens") if usage else None
        total = usage.get("total_tokens") if usage else None
        p = p if type(p) is int and p > 0 else None
        n = n if type(n) is int and n > 0 else None
        total = total if type(total) is int and total > 0 else None
        ttft = first - started if first is not None else None
        e2e = ended - started
        generation_delta = last - first if first is not None and last is not None and n is not None and n > 1 else None
        generation = generation_delta if generation_delta is not None and generation_delta > 0 else None
        itl = generation / (n - 1) if generation is not None else None
        decode = (n - 1) / generation if generation and generation > 0 else None
        effective = n / e2e if n is not None and e2e > 0 else None
        valid = (usage is not None and p is not None and n is not None
                 and event_count > 0 and stream_complete)
        return {
            "request_id": request_id, "valid": valid,
            "error": None if valid else ("usage/contagens ausentes ou nenhum conteúdo SSE observado"),
            "request_sha256": fingerprint, "messages": messages,
            "prompt_tokens": p, "completion_tokens": n, "total_tokens": total,
            "ttft_s": _none_or_number(ttft), "generation_s": _none_or_number(generation),
            "e2e_s": _none_or_number(e2e), "itl_s": _none_or_number(itl),
            "decode_tokens_s": _none_or_number(decode),
            "effective_tokens_s": _none_or_number(effective),
            "request_start_time": started, "first_token_time": first,
            "last_token_time": last, "request_end_time": ended,
            "content_event_count": event_count, "usage_observed": usage is not None,
            "stream_complete": stream_complete, "server_timings": server_timings,
            "timings_note": "Se a resposta vier em um único fragmento, tempos do cliente não separam tokens; horários nativos ficam preservados em server_timings.",
            "output": "".join(output),
        }
    except Exception as exc:
        ended = time.perf_counter()
        started = started if started is not None else ended
        return {
            "request_id": request_id, "valid": False, "error": str(exc),
            "request_sha256": fingerprint, "messages": messages,
            "prompt_tokens": None, "completion_tokens": None, "total_tokens": None,
            "ttft_s": first - started if first is not None else None,
            "generation_s": None, "e2e_s": ended - started, "itl_s": None,
            "decode_tokens_s": None, "effective_tokens_s": None,
            "request_start_time": started, "first_token_time": first,
            "last_token_time": last, "request_end_time": ended,
            "content_event_count": event_count, "usage_observed": usage is not None,
            "stream_complete": stream_complete, "server_timings": server_timings,
            "output": "".join(output),
        }
