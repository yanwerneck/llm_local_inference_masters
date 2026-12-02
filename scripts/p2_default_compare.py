#!/usr/bin/env python3
"""Compare runtime defaults serially on the same private P2 prompt fixture."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import signal
import socket
import statistics
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from p2_meter import measure
from p2_telemetry import Telemetry

RUNTIMES = ("llama_cpp", "ollama", "vllm")
CONTEXTS = (128, 1024, 4096)
LLAMA_TUNING_FLAGS = {
    "--parallel", "-np", "--n-gpu-layers", "-ngl",
    "-t", "--threads", "-tb", "--threads-batch", "-b", "--batch-size",
    "-ub", "--ubatch-size", "--flash-attn", "--cache-type-k", "--cache-type-v",
    "--device", "--tensor-split", "--override-tensor", "--cache-reuse",
}
OLLAMA_TUNING_ENV = {
    "OLLAMA_NUM_PARALLEL", "OLLAMA_MAX_LOADED_MODELS", "OLLAMA_FLASH_ATTENTION",
    "OLLAMA_KV_CACHE_TYPE", "OLLAMA_GPU_OVERHEAD",
}
VLLM_TUNING_FLAGS = {
    "--tensor-parallel-size", "--pipeline-parallel-size",
    "--gpu-memory-utilization", "--max-num-seqs", "--max-num-batched-tokens",
    "--dtype", "--kv-cache-dtype", "--enforce-eager",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_jsonl(path):
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{number}: esperava objeto JSON")
        rows.append(row)
    return rows


def load_fixture(campaign_dir, block_count):
    campaign_dir = Path(campaign_dir).resolve()
    manifest_path = campaign_dir / "manifest.json"
    prompts_path = campaign_dir / "prompts.json"
    if not manifest_path.is_file() or not prompts_path.is_file():
        raise ValueError("campanha P2 deve conter manifest.json e prompts.json privados")
    manifest, prompts = _read_json(manifest_path), _read_json(prompts_path)
    if manifest.get("campaign") != "p2-llama-local" or manifest.get("complete") is not True:
        raise ValueError("a fonte precisa ser uma campanha P2 llama completa")
    protocol = manifest.get("protocol", {})
    if manifest.get("campaign_type") != "formal-p2" or protocol.get("academic_result") is not True:
        raise ValueError("smoke/reduzido não pode ser fonte de comparação formal")
    if protocol.get("one_request_at_a_time") is not True:
        raise ValueError("manifesto P2 fonte não declara execução serial")
    contexts = tuple(protocol.get("prompt_content_token_counts", ()))
    if contexts != CONTEXTS:
        raise ValueError(f"contextos no manifesto devem ser {CONTEXTS}, encontrados {contexts}")
    total_blocks = protocol.get("confirmation_blocks")
    if type(total_blocks) is not int or block_count < 3 or block_count > total_blocks:
        raise ValueError("blocos precisa ser >=3 e não pode exceder confirmação do manifesto")
    confirmation = prompts.get("confirmation")
    declared_hashes = manifest.get("confirmation_prompt_hashes")
    if not isinstance(confirmation, list) or len(confirmation) != total_blocks:
        raise ValueError("prompts.json não corresponde ao número de blocos do manifesto")
    if not isinstance(declared_hashes, list) or len(declared_hashes) != total_blocks:
        raise ValueError("manifesto não contém hashes para cada bloco de confirmação")
    for index, block in enumerate(confirmation):
        if not isinstance(block, dict):
            raise ValueError(f"bloco de prompt {index + 1} inválido")
        for context in CONTEXTS:
            prompt = block.get(str(context))
            expected = declared_hashes[index].get(str(context))
            actual = hashlib.sha256(prompt.encode()).hexdigest() if isinstance(prompt, str) else None
            if not actual or actual != expected:
                raise ValueError(f"prompt/hash divergente no bloco {index + 1}, contexto {context}")
    source_rows = _read_jsonl(campaign_dir / "confirmation.jsonl")
    expected_source_rows = total_blocks * len(CONTEXTS) * 2
    if len(source_rows) != expected_source_rows:
        raise ValueError(f"confirmation.jsonl precisa ter {expected_source_rows} tentativas válidas")
    source_prompt_tokens, source_completion_tokens = {}, {}
    seen_source = set()
    expected_source_ids = {
        (f"confirm-{block:02d}-{context}", block, context, condition)
        for block in range(1, total_blocks + 1) for context in CONTEXTS
        for condition in ("A", "B")
    }
    for row in source_rows:
        key = (row.get("pair_id"), row.get("block"), row.get("context_bucket"), row.get("condition"))
        if key not in expected_source_ids or key in seen_source or row.get("valid") is not True:
            raise ValueError(f"confirmation.jsonl inválido/duplicado: {key}")
        seen_source.add(key)
        pair, block_number, context, _condition = key
        expected_hash = hashlib.sha256(confirmation[block_number - 1][str(context)].encode()).hexdigest()
        prompt_tokens, completion_tokens = row.get("prompt_tokens"), row.get("completion_tokens")
        if row.get("prompt_sha256") != expected_hash or type(prompt_tokens) is not int or prompt_tokens <= 0:
            raise ValueError(f"usage/hash de prompt fonte inválido: {pair}")
        source_key = f"{block_number}-{context}"
        if source_key in source_prompt_tokens and source_prompt_tokens[source_key] != prompt_tokens:
            raise ValueError(f"contagens prompt A/B de P2 divergem: {source_key}")
        source_prompt_tokens[source_key] = prompt_tokens
        if type(completion_tokens) is int and completion_tokens > 0:
            previous = source_completion_tokens.get(source_key, completion_tokens)
            source_completion_tokens[source_key] = previous if previous == completion_tokens else None
    if seen_source != expected_source_ids:
        raise ValueError("confirmation.jsonl não cobre A/B por bloco/contexto")
    warmup = prompts.get("tuning", {}).get("128")
    warmup_prompt = prompts.get("tuning", {}).get("1024")
    expected_tuning_hashes = manifest.get("prompt_hashes", {})
    if (not isinstance(warmup, str) or not warmup
            or hashlib.sha256(warmup.encode()).hexdigest() != expected_tuning_hashes.get("128")):
        raise ValueError("prompts.json tuning.128 não confere com hash do manifesto")
    if (not isinstance(warmup_prompt, str) or not warmup_prompt
            or hashlib.sha256(warmup_prompt.encode()).hexdigest() != expected_tuning_hashes.get("1024")):
        raise ValueError("prompts.json tuning.1024 não confere com hash do manifesto")
    max_tokens = protocol.get("max_new_tokens")
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("manifesto precisa declarar max_new_tokens positivo")
    source_model_sha256 = manifest.get("preflight", {}).get("model_sha256")
    if not isinstance(source_model_sha256, str) or len(source_model_sha256) != 64:
        raise ValueError("P2 manifest precisa declarar SHA-256 do artefato local")
    return (campaign_dir, manifest, prompts, block_count, max_tokens,
            source_model_sha256, source_prompt_tokens, source_completion_tokens)


def _flag_values(argv, names):
    found = []
    for index, arg in enumerate(argv):
        if arg in names and index + 1 < len(argv):
            found.append(argv[index + 1])
        else:
            for name in names:
                if arg.startswith(name + "="):
                    found.append(arg.split("=", 1)[1])
    return found


def validate_runtime_config(config, source_model_sha256, mode="defaults"):
    if not isinstance(config, dict) or not isinstance(config.get("runtimes"), dict):
        raise ValueError("config runtimes precisa ser objeto JSON keyed by runtime")
    if set(config["runtimes"]) != set(RUNTIMES):
        raise ValueError(f"runtimes exigidos: {', '.join(RUNTIMES)}")
    if mode not in {"defaults", "common-context-8192"}:
        raise ValueError(f"modo de comparação inválido: {mode}")
    checked_paths = {}
    for runtime in RUNTIMES:
        item = config["runtimes"][runtime]
        if not isinstance(item, dict):
            raise ValueError(f"config de {runtime} inválida")
        url = item.get("url")
        parsed = urlsplit(url or "")
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError(f"URL inválida para {runtime}")
        if parsed.path not in {"", "/"}:
            raise ValueError(f"url deve ser base do servidor, sem path de API: {runtime}")
        if not isinstance(item.get("model"), str) or not item["model"]:
            raise ValueError(f"model obrigatório para {runtime}")
        command = item.get("launch")
        if not isinstance(command, list) or not command or not all(isinstance(arg, str) for arg in command):
            raise ValueError(f"launch deve ser argv não vazio (sem shell) para {runtime}")
        env = item.get("env", {})
        if not isinstance(env, dict) or not all(isinstance(key, str) and isinstance(value, str)
                                                for key, value in env.items()):
            raise ValueError(f"env deve mapear strings para strings para {runtime}")
        api_key_env = item.get("api_key_env")
        if api_key_env is not None and (not isinstance(api_key_env, str) or not api_key_env):
            raise ValueError(f"api_key_env deve nomear variável de ambiente para {runtime}")
        if runtime == "llama_cpp":
            flags = {arg.split("=", 1)[0] for arg in command}
            forbidden = sorted(flags & LLAMA_TUNING_FLAGS)
            context_values = _flag_values(command, {"--ctx-size", "-c"})
            if mode == "defaults" and flags & {"--ctx-size", "-c"}:
                forbidden.extend(["--ctx-size=" + value for value in context_values] or ["--ctx-size"])
            elif mode == "common-context-8192" and context_values != ["8192"]:
                raise ValueError("common-context-8192 exige llama_cpp --ctx-size 8192")
            if forbidden:
                raise ValueError(f"llama_cpp launch altera tuning fora de DEFAULT: {forbidden}")
        if runtime == "ollama":
            env = item.get("env", {})
            forbidden = sorted(set(env) & OLLAMA_TUNING_ENV)
            context = env.get("OLLAMA_CONTEXT_LENGTH")
            if mode == "defaults" and context is not None:
                forbidden.append("OLLAMA_CONTEXT_LENGTH")
            elif mode == "common-context-8192" and context != "8192":
                raise ValueError("common-context-8192 exige OLLAMA_CONTEXT_LENGTH=8192")
            if forbidden:
                raise ValueError(f"ollama env altera tuning fora de DEFAULT: {forbidden}")
        if runtime == "vllm":
            flags = {arg.split("=", 1)[0] for arg in command}
            forbidden = sorted(flags & VLLM_TUNING_FLAGS)
            context_values = _flag_values(command, {"--max-model-len"})
            if mode == "defaults" and "--max-model-len" in flags:
                forbidden.extend(["--max-model-len=" + value for value in context_values]
                                  or ["--max-model-len"])
            elif mode == "common-context-8192" and context_values != ["8192"]:
                raise ValueError("common-context-8192 exige vllm --max-model-len 8192")
            if forbidden:
                raise ValueError(f"vllm launch altera tuning fora de DEFAULT: {forbidden}")
        if not isinstance(item.get("artifact_id"), str) or not item["artifact_id"]:
            raise ValueError(f"artifact_id é obrigatório para documentar pesos de {runtime}")
        source_path = item.get("source_model_path")
        if not isinstance(source_path, str) or not Path(source_path).is_file():
            raise ValueError(f"source_model_path local e existente é obrigatório para {runtime}")
        if source_path not in checked_paths:
            checked_paths[source_path] = _sha256(Path(source_path))
        if checked_paths[source_path] != source_model_sha256:
            raise ValueError(f"GGUF de {runtime} não corresponde ao SHA-256 da campanha P2")
        if item.get("source_model_sha256") != source_model_sha256:
            raise ValueError(f"source_model_sha256 de {runtime} difere do manifesto P2")
        if item.get("weights_prepared") is not True:
            raise ValueError(f"weights_prepared=true é obrigatório para impedir downloads em {runtime}")
        if runtime == "ollama" and (not isinstance(item.get("local_model_tag"), str)
                                     or not item["local_model_tag"]):
            raise ValueError("ollama precisa de local_model_tag para conferir modelo já importado")
    return config["runtimes"]


def balanced_schedule(blocks, seed=42):
    """Cyclic Latin order: each runtime occupies every position per 3 blocks."""
    if type(blocks) is not int or blocks < 3:
        raise ValueError("são necessários pelo menos três blocos")
    base = list(RUNTIMES)
    random.Random(seed).shuffle(base)
    return [base[index % 3:] + base[:index % 3] for index in range(blocks)]


def _append_jsonl(path, row):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()


def _http_ready(url, health_path, process, timeout, runtime_item=None):
    target = urljoin(url.rstrip("/") + "/", health_path.lstrip("/"))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"servidor terminou durante startup (code={process.returncode})")
        try:
            request = Request(target, headers={"Accept": "application/json"})
            with urlopen(request, timeout=2) as response:
                if 200 <= response.status < 300:
                    if health_path == "/api/tags":
                        _check_ollama_model(runtime_item)
                    return True
        except (OSError, HTTPError, URLError):
            time.sleep(.5)
    raise TimeoutError(f"endpoint não ficou pronto em {timeout}s: {target}")


def _check_ollama_model(item):
    tag = item.get("local_model_tag")
    if not isinstance(tag, str) or not tag:
        raise ValueError("ollama precisa de local_model_tag para provar que o modelo já está no disco")
    target = urljoin(item["url"].rstrip("/") + "/", "api/tags")
    with urlopen(Request(target, headers={"Accept": "application/json"}), timeout=5) as response:
        available = json.loads(response.read()).get("models", [])
    names = {model.get("name") or model.get("model") for model in available if isinstance(model, dict)}
    if tag not in names:
        raise RuntimeError(f"modelo Ollama {tag!r} não consta em /api/tags; não será baixado pela campanha")


def _start_runtime(runtime, item, log_path, timeout, gpu_index=None):
    env = os.environ.copy()
    env.update(item.get("env", {}))
    # Keep launch and request phases offline where the supported toolchains honor
    # the standard Hugging Face switches; operator config still attests that the
    # model artifact is already present for each runtime.
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    if gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    log = Path(log_path).open("ab")
    try:
        process = subprocess.Popen(item["launch"], stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, env=env)
    except Exception:
        log.close()
        raise
    try:
        _http_ready(item["url"], item.get("health_path", "/health"), process, timeout, item)
    except Exception:
        _stop_runtime(process, log)
        raise
    return process, log


def _assert_port_free(url):
    parsed = urlsplit(url)
    host = parsed.hostname
    if host not in {"127.0.0.1", "::1"}:
        raise ValueError("runtimes lançados devem escutar em localhost para o guard de porta")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    family = socket.AF_INET6 if host == "::1" else socket.AF_INET
    bind_host = "::1" if family == socket.AF_INET6 else "127.0.0.1"
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.settimeout(.25)
        code = sock.connect_ex((bind_host, port))
    if code == 0:
        raise RuntimeError(f"porta {port} já possui listener; servidor preexistente não será substituído")


def _cpu_quota_cores():
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            return int(quota) / int(period)
    except (OSError, ValueError, ZeroDivisionError):
        pass
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        return quota / period if quota > 0 and period > 0 else None
    except (OSError, ValueError, ZeroDivisionError):
        return None


def host_snapshot(gpu_index=None):
    snapshot = {"hostname": socket.gethostname(), "platform": platform.platform(),
                "logical_cpu_count": os.cpu_count(), "cpu_quota_cores": _cpu_quota_cores(),
                "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}
    try:
        import psutil
        snapshot["physical_cpu_count"] = psutil.cpu_count(logical=False)
    except ImportError:
        snapshot["physical_cpu_count"] = None
    from p2_telemetry import _gpu_rows
    snapshot["gpu_rows"] = _gpu_rows(gpu_index)
    return snapshot


def runtime_versions(runtime_items):
    versions = {}
    for runtime, item in runtime_items.items():
        executable = item["launch"][0]
        try:
            result = subprocess.run([executable, "--version"], text=True, capture_output=True,
                                    timeout=10, check=False)
            versions[runtime] = {"argv": [executable, "--version"], "returncode": result.returncode,
                                 "stdout": result.stdout[-2000:], "stderr": result.stderr[-2000:]}
        except (OSError, subprocess.SubprocessError) as exc:
            versions[runtime] = {"argv": [executable, "--version"],
                                 "error": f"{type(exc).__name__}: {exc}"}
    return versions


def _stop_runtime(process, log):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except (OSError, ProcessLookupError):
            process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (OSError, ProcessLookupError):
                process.kill()
            process.wait(timeout=5)
    log.close()


def _stats(values):
    values = [float(value) for value in values
              if isinstance(value, (int, float)) and math.isfinite(value)]
    return {"n": len(values), "mean": statistics.mean(values) if values else None,
            "median": statistics.median(values) if values else None,
            "stdev_sample": statistics.stdev(values) if len(values) > 1 else None}


def make_summary(rows, expected_blocks):
    result = {"expected_blocks": expected_blocks, "expected_requests_per_runtime": expected_blocks * len(CONTEXTS),
              "metrics": ["prompt_tokens", "completion_tokens", "ttft_s", "generation_s",
                          "decode_tokens_s", "effective_tokens_s", "e2e_s",
                          "prompt_token_delta_vs_source_llama"],
              "runtimes": {}}
    for runtime in RUNTIMES:
        runtime_rows = [row for row in rows if row.get("runtime") == runtime]
        by_context = {}
        for context in CONTEXTS:
            group = [row for row in runtime_rows if row.get("context_bucket") == context]
            valid = [row for row in group if row.get("valid") is True]
            by_context[str(context)] = {
                "attempts": len(group), "valid": len(valid), "failed": len(group) - len(valid),
                "coverage": len(valid) / (expected_blocks) if expected_blocks else None,
                "at_token_cap": sum(row.get("output_at_token_cap") is True for row in group),
                "requires_review": sum(row.get("comparability") == "requires_review" for row in group),
                "review_rows": [{"request_id": row.get("request_id"),
                                 "reasons": row.get("comparability_reasons", [])}
                                for row in group if row.get("comparability") == "requires_review"],
                "errors": [{"request_id": row.get("request_id"), "error": row.get("error")}
                           for row in group if row.get("valid") is not True],
                "metrics": {metric: _stats(row.get(metric) for row in valid)
                            for metric in result["metrics"]},
            }
        all_valid = [row for row in runtime_rows if row.get("valid") is True]
        result["runtimes"][runtime] = {
            "attempts": len(runtime_rows), "valid": len(all_valid),
            "failed": len(runtime_rows) - len(all_valid),
            "coverage": len(all_valid) / (expected_blocks * len(CONTEXTS))
            if expected_blocks else None,
            "at_token_cap": sum(row.get("output_at_token_cap") is True for row in runtime_rows),
            "requires_review": sum(row.get("comparability") == "requires_review" for row in runtime_rows),
            "review_rows": [{"request_id": row.get("request_id"),
                             "context_bucket": row.get("context_bucket"),
                             "reasons": row.get("comparability_reasons", [])}
                            for row in runtime_rows if row.get("comparability") == "requires_review"],
            "by_context": by_context,
        }
    pairs = []
    metric_names = result["metrics"]
    for block in range(1, expected_blocks + 1):
        for context in CONTEXTS:
            cell = {(row.get("runtime")): row for row in rows
                    if row.get("block") == block and row.get("context_bucket") == context}
            for first_index, first_runtime in enumerate(RUNTIMES):
                for second_runtime in RUNTIMES[first_index + 1:]:
                    first, second = cell.get(first_runtime), cell.get(second_runtime)
                    input_comparable = bool(first and second and first.get("valid") is True
                        and second.get("valid") is True
                        and first.get("input_comparable") is True
                        and second.get("input_comparable") is True
                        and first.get("prompt_sha256") == second.get("prompt_sha256")
                        and first.get("prompt_tokens") == second.get("prompt_tokens"))
                    output_lengths_match = bool(input_comparable
                        and first.get("completion_tokens") == second.get("completion_tokens")
                        and first.get("completion_tokens_match_source") is True
                        and second.get("completion_tokens_match_source") is True)
                    comparison = {"block": block, "context_bucket": context,
                                  "runtime_a": first_runtime, "runtime_b": second_runtime,
                                  "valid_pair": output_lengths_match,
                                  "input_comparable": input_comparable,
                                  "output_lengths_match": output_lengths_match,
                                  "output_length_discordant": bool(input_comparable and not output_lengths_match)}
                    for metric in metric_names:
                        a = first.get(metric) if first else None
                        b = second.get(metric) if second else None
                        comparison[metric + "_a"] = a
                        comparison[metric + "_b"] = b
                        metric_comparable = (input_comparable if metric == "ttft_s" else output_lengths_match)
                        comparison[metric + "_delta_comparable"] = metric_comparable
                        comparison[metric + "_delta_b_minus_a"] = (
                            b - a if metric_comparable and isinstance(a, (int, float))
                            and isinstance(b, (int, float)) else None)
                    pairs.append(comparison)
    result["pairwise_by_block_context"] = pairs
    return result


def completion_state(rows, blocks):
    expected = blocks * len(RUNTIMES) * len(CONTEXTS)
    expected_ids = {f"default-b{block:02d}-{context}-{runtime}"
                    for block in range(1, blocks + 1)
                    for context in CONTEXTS for runtime in RUNTIMES}
    schedule_finished = ({row.get("request_id") for row in rows} == expected_ids
                         and len(rows) == expected)
    lookup = {(row.get("block"), row.get("context_bucket"), row.get("runtime")): row
              for row in rows}
    workload_match = True
    for block in range(1, blocks + 1):
        for context in CONTEXTS:
            pair = [lookup.get((block, context, runtime)) for runtime in RUNTIMES]
            if any(row is None for row in pair):
                workload_match = False
                continue
            hashes = {row.get("request_sha256") for row in pair}
            prompt_hashes = {row.get("prompt_sha256") for row in pair}
            if len(hashes) != 1 or None in hashes or len(prompt_hashes) != 1:
                workload_match = False
            if any(row.get("input_comparable") is not True for row in pair):
                workload_match = False
    valid = schedule_finished and all(row.get("valid") is True for row in rows)
    output_lengths_match = all(row.get("completion_tokens_match_source") is True for row in rows)
    return {"schedule_finished": schedule_finished, "workload_match": workload_match,
            "output_lengths_match_source": output_lengths_match,
            "strict_pairwise_ready": workload_match and output_lengths_match,
            "complete": valid and workload_match, "scheduled_request_rows": expected,
            "recorded_request_rows": len(rows)}


def run_comparison(campaign_dir, runtime_config_path, output_dir, *, blocks=None, mode="defaults",
                   seed=42, telemetry_interval=1.0, startup_timeout=180, gpu_index=None):
    campaign_dir = Path(campaign_dir).resolve()
    runtime_config_path = Path(runtime_config_path).resolve()
    output_dir = Path(output_dir).resolve()
    source_manifest, runtime_config = _read_json(campaign_dir / "manifest.json"), _read_json(runtime_config_path)
    count = blocks if blocks is not None else source_manifest.get("protocol", {}).get("confirmation_blocks")
    (campaign_dir, source_manifest, prompts, count, max_tokens, source_model_sha256,
     source_prompt_tokens, source_completion_tokens) = load_fixture(campaign_dir, count)
    runtime_items = validate_runtime_config(runtime_config, source_model_sha256, mode)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("output deve estar vazio; não reutilize artefatos de outra execução")
    output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        output_dir.chmod(0o700)
    except OSError:
        pass
    old_umask = os.umask(0o077)
    requests_path, first_response_path, warmup_path, events_path = (output_dir / name for name in
        ("requests.jsonl", "first-response.jsonl", "warmup.jsonl", "events.jsonl"))
    for path in (requests_path, first_response_path, warmup_path, events_path):
        path.write_text("", encoding="utf-8")
    order = balanced_schedule(count, seed)
    launch_info = {}
    for runtime, item in runtime_items.items():
        launch_info[runtime] = {"url": item["url"], "model": item["model"],
                                "artifact_id": item["artifact_id"],
                                "artifact_sha256": item.get("artifact_sha256"),
                                "source_model_path": item["source_model_path"],
                                "source_model_sha256": item["source_model_sha256"],
                                "load_format": item.get("load_format"),
                                "quantization": item.get("quantization"),
                                "launch_argv": item["launch"],
                                "health_path": item.get("health_path", "/health"),
                                "env_keys": sorted(item.get("env", {}))}
    machine = host_snapshot(gpu_index)
    if gpu_index is not None and not machine.get("gpu_rows"):
        raise RuntimeError(f"nvidia-smi não encontrou GPU física de índice {gpu_index}")
    comparison_manifest = {
        "schema_version": 1,
        "comparison": "p2-runtime-defaults" if mode == "defaults" else "p2-runtime-common-context-8192",
        "mode": mode, "complete": False,
        "source_campaign": str(campaign_dir), "source_manifest_sha256": _sha256(campaign_dir / "manifest.json"),
        "source_prompts_sha256": _sha256(campaign_dir / "prompts.json"),
        "model_source_sha256": source_manifest.get("preflight", {}).get("model_sha256"),
        "host": machine, "runtime_versions": runtime_versions(runtime_items),
        "blocks": count, "contexts_content_tokens": list(CONTEXTS), "max_tokens": max_tokens,
        "common_context_tokens": 8192 if mode == "common-context-8192" else None,
        "source_llama_prompt_tokens": source_prompt_tokens,
        "source_llama_completion_tokens": source_completion_tokens,
        "telemetry_gpu_index": gpu_index,
        "sampling": {"temperature": 0, "top_p": 1, "eos": "runtime default; not forced"},
        "runtime_settings": ("runtime defaults; load_format/quantization identify required artifact formats"
                             if mode == "defaults" else
                             "common context 8192 across runtimes; remaining engine settings keep defaults"),
        "request_concurrency": 1,
        "first_response": "separate 128-content-token P2 tuning prompt; max_tokens=16",
        "warmup": "separate shared 1024-content-token P2 tuning prompt; max_tokens=8",
        "runtime_order_by_block": {str(index + 1): sequence for index, sequence in enumerate(order)},
        "runtimes": launch_info,
        "metrics": {"ttft_s": "first non-empty content event minus client request start",
                     "generation_s": "last minus first content event when N>1 and events distinct",
                     "decode_tokens_s": "(N-1)/generation_s; unavailable if generation_s unavailable",
                     "effective_tokens_s": "N/e2e_s; N is observed completion usage, including early EOS",
                     "e2e_s": "client request start through observing SSE [DONE]"},
        "limitations": [
            "identical prompt text and max_tokens are controlled; tokenizer/template prompt-token counts are runtime specific",
            "artifact_id/hash identify weight/quantization differences; different artifacts confound a pure runtime comparison",
            "engine defaults differ in context/KV/cache/batching/threads; this is a default-stack comparison, not a controlled kernel comparison",
            "client timestamps are SSE event resolution, not per-token GPU timestamps",
        ],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(comparison_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for path in (manifest_path, requests_path, first_response_path, warmup_path, events_path):
        try:
            path.chmod(0o600)
        except OSError:
            pass

    max_tokens = max(1, max_tokens)
    warmup_tokens = min(8, max_tokens)
    first_response_tokens = min(16, max_tokens)
    measured_rows = []
    fixture_blocks = prompts["confirmation"]
    first_response_prompt = prompts["tuning"]["128"]
    warmup_prompt = prompts["tuning"]["1024"]
    try:
        with Telemetry(output_dir / "telemetry", telemetry_interval, gpu_index) as telemetry:
            for block_index in range(count):
                source_block = fixture_blocks[block_index]
                for position, runtime in enumerate(order[block_index]):
                    item = runtime_items[runtime]
                    block_label = block_index + 1
                    log_path = output_dir / f"{runtime}-block-{block_label:02d}.log"
                    started = time.monotonic()
                    process = log = None
                    startup_error = None
                    stop_error = None
                    recorded_contexts = set()
                    try:
                        _assert_port_free(item["url"])
                        with telemetry.sample("startup", {"runtime": runtime, "block": block_label,
                                                            "order_position": position + 1}):
                            process, log = _start_runtime(runtime, item, log_path, startup_timeout, gpu_index)
                        _append_jsonl(events_path, {"event": "startup", "runtime": runtime,
                            "block": block_label, "order_position": position + 1,
                            "startup_s": time.monotonic() - started, "valid": True})
                    except Exception as exc:
                        startup_error = f"{type(exc).__name__}: {exc}"
                        _append_jsonl(events_path, {"event": "startup", "runtime": runtime,
                            "block": block_label, "order_position": position + 1,
                            "startup_s": time.monotonic() - started, "valid": False, "error": startup_error})
                    try:
                        if startup_error is None:
                            first_response_id = f"first-response-b{block_label:02d}-{runtime}"
                            with telemetry.sample("first_response", {"runtime": runtime, "block": block_label}):
                                first_response_row = measure(item["url"], item["model"],
                                    [{"role": "user", "content": first_response_prompt}], first_response_tokens,
                                    api_key=os.environ.get(item.get("api_key_env", ""), ""),
                                    request_id=first_response_id, llama_cpp_extensions=False)
                            first_response_row.update(runtime=runtime, block=block_label,
                                                      phase="first_response", content_token_count=128)
                            _append_jsonl(first_response_path, first_response_row)
                            warmup_id = f"warmup-b{block_label:02d}-{runtime}"
                            with telemetry.sample("warmup", {"runtime": runtime, "block": block_label}):
                                warmup_row = measure(item["url"], item["model"],
                                    [{"role": "user", "content": warmup_prompt}], warmup_tokens,
                                    api_key=os.environ.get(item.get("api_key_env", ""), ""),
                                    request_id=warmup_id, llama_cpp_extensions=False)
                            warmup_row.update(runtime=runtime, block=block_label,
                                              phase="warmup", content_token_count=1024)
                            _append_jsonl(warmup_path, warmup_row)
                            for context in CONTEXTS:
                                prompt = source_block[str(context)]
                                request_id = f"default-b{block_label:02d}-{context}-{runtime}"
                                metadata = {"runtime": runtime, "block": block_label,
                                            "order_position": position + 1, "context_bucket": context,
                                            "content_token_count": context, "request_id": request_id,
                                            "pair_id": f"default-b{block_label:02d}-{context}",
                                            "condition": runtime,
                                            "max_tokens": max_tokens,
                                            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                            "source_prompt_tokens_expected": source_prompt_tokens.get(
                                                f"{block_label}-{context}"),
                                            "source_completion_tokens_expected": source_completion_tokens.get(
                                                f"{block_label}-{context}"),
                                            "warmup_valid": warmup_row.get("valid") is True,
                                            "first_response_valid": first_response_row.get("valid") is True,
                                            "artifact_id": item["artifact_id"],
                                            "artifact_sha256": item.get("artifact_sha256")}
                                try:
                                    with telemetry.sample("measure", {key: metadata[key] for key in
                                            ("runtime", "block", "context_bucket", "request_id")}):
                                        row = measure(item["url"], item["model"],
                                            [{"role": "user", "content": prompt}], max_tokens,
                                            api_key=os.environ.get(item.get("api_key_env", ""), ""),
                                            request_id=request_id, llama_cpp_extensions=False)
                                except Exception as exc:
                                    row = {"request_id": request_id, "valid": False,
                                           "error": f"{type(exc).__name__}: {exc}"}
                                row.update(metadata)
                                row["prompt_token_delta_vs_source_llama"] = (
                                    row.get("prompt_tokens") - metadata["source_prompt_tokens_expected"]
                                    if isinstance(row.get("prompt_tokens"), int)
                                    and isinstance(metadata["source_prompt_tokens_expected"], int) else None)
                                row["prompt_tokens_match_source"] = (
                                    row.get("prompt_tokens") == metadata["source_prompt_tokens_expected"]
                                    if metadata["source_prompt_tokens_expected"] is not None else False)
                                row["completion_tokens_match_source"] = (
                                    row.get("completion_tokens") == metadata["source_completion_tokens_expected"]
                                    if metadata["source_completion_tokens_expected"] is not None else False)
                                review_reasons = []
                                if not row["prompt_tokens_match_source"]:
                                    review_reasons.append("prompt_tokens diverge from the P2 source template count")
                                if not row["completion_tokens_match_source"]:
                                    review_reasons.append("completion length differs from P2 source; EOS/cap/output needs review")
                                row["comparability_reasons"] = review_reasons
                                row["input_comparable"] = row["prompt_tokens_match_source"] is True
                                row["comparability"] = (
                                    "comparable" if row["input_comparable"]
                                    and row["completion_tokens_match_source"] else "requires_review")
                                if row.get("valid") is True and (metadata["warmup_valid"] is not True
                                                                  or metadata["first_response_valid"] is not True):
                                    row["valid"] = False
                                    row["error"] = "first-response/warmup inválido; estado de operação não comprovado"
                                row["output_at_token_cap"] = (
                                    isinstance(row.get("completion_tokens"), int)
                                    and row["completion_tokens"] >= max_tokens)
                                measured_rows.append(row)
                                _append_jsonl(requests_path, row)
                                recorded_contexts.add(context)
                    except Exception as exc:
                        startup_error = startup_error or f"{type(exc).__name__}: {exc}"
                        _append_jsonl(events_path, {"event": "runtime_block", "runtime": runtime,
                            "block": block_label, "valid": False, "error": startup_error})
                    finally:
                        if process is not None and log is not None:
                            stop_started = time.monotonic()
                            try:
                                _stop_runtime(process, log)
                                _append_jsonl(events_path, {"event": "stop", "runtime": runtime,
                                    "block": block_label, "stop_s": time.monotonic() - stop_started,
                                    "valid": True})
                            except Exception as exc:
                                stop_error = f"{type(exc).__name__}: {exc}"
                                _append_jsonl(events_path, {"event": "stop", "runtime": runtime,
                                    "block": block_label, "valid": False,
                                    "error": stop_error})
                    if startup_error:
                        for context in CONTEXTS:
                            if context in recorded_contexts:
                                continue
                            prompt = source_block[str(context)]
                            row = {"runtime": runtime, "block": block_label,
                                   "order_position": position + 1, "context_bucket": context,
                                   "content_token_count": context,
                                   "request_id": f"default-b{block_label:02d}-{context}-{runtime}",
                                   "pair_id": f"default-b{block_label:02d}-{context}",
                                   "condition": runtime,
                                   "max_tokens": max_tokens,
                                   "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                   "valid": False, "error": startup_error,
                                   "warmup_valid": False}
                            measured_rows.append(row)
                            _append_jsonl(requests_path, row)
                    if stop_error:
                        raise RuntimeError(f"não foi possível confirmar parada de {runtime}; interrupção para impedir sobreposição")
                    _write_summary(output_dir, comparison_manifest, measured_rows, count)
    finally:
        # complete means every scheduled comparison row has an explicit outcome,
        # not that every server/request succeeded.
        comparison_manifest.update(completion_state(measured_rows, count))
        comparison_manifest["completed_unix"] = time.time()
        manifest_path.write_text(json.dumps(comparison_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _write_summary(output_dir, comparison_manifest, measured_rows, count)
        os.umask(old_umask)
    return output_dir


def _write_summary(output_dir, manifest, rows, blocks):
    summary = make_summary(rows, blocks)
    artifacts = [manifest.get("runtimes", {}).get(runtime, {}).get("artifact_sha256") for runtime in RUNTIMES]
    summary["same_artifact_sha256_all_runtimes"] = bool(artifacts and all(artifacts)
                                                        and len(set(artifacts)) == 1)
    sources = [manifest.get("runtimes", {}).get(runtime, {}).get("source_model_sha256")
               for runtime in RUNTIMES]
    summary["same_source_model_sha256_all_runtimes"] = bool(sources and all(sources)
                                                            and len(set(sources)) == 1)
    summary["complete"] = manifest.get("complete") is True
    (Path(output_dir) / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, help="diretório privado da campanha P2 formal concluída")
    parser.add_argument("--runtimes", required=True, help="JSON privado de runtimes, launch argv e artefatos")
    parser.add_argument("--output", required=True, help="diretório privado novo para esta comparação")
    parser.add_argument("--blocks", type=int, help="blocos P2; mínimo 3 e limitado pelo manifesto")
    parser.add_argument("--mode", choices=("defaults", "common-context-8192"), default="defaults",
                        help="defaults ou suplemento separado com contexto comum de 8192 tokens")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--telemetry-interval", type=float, default=1.0)
    parser.add_argument("--startup-timeout", type=float, default=180)
    parser.add_argument("--gpu-index", type=int, help="filtra telemetria e expõe apenas este índice via CUDA_VISIBLE_DEVICES")
    args = parser.parse_args(argv)
    if args.telemetry_interval <= 0 or args.startup_timeout <= 0:
        parser.error("telemetry interval e startup timeout devem ser positivos")
    return args


def main(argv=None):
    args = parse_args(argv)
    output = run_comparison(args.campaign, args.runtimes, args.output, blocks=args.blocks, mode=args.mode,
                            seed=args.seed, telemetry_interval=args.telemetry_interval,
                            startup_timeout=args.startup_timeout, gpu_index=args.gpu_index)
    manifest = _read_json(Path(output) / "manifest.json")
    print(output)
    if manifest.get("complete") is not True:
        print("comparação incompleta ou inválida; artefatos privados preservados", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
