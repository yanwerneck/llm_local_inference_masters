#!/usr/bin/env python3
"""Reproducible llama.cpp P2 campaign: preflight, tuning, confirmation, report inputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import random
import shutil
import socket
import struct
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from p2_telemetry import Telemetry

try:
    from p2_meter import measure
except ImportError:
    measure = None

PROMPT_SEEDS = [
    "Explique com precisão, em português, a relação entre largura de banda de memória e geração autorregressiva de texto. ",
    "Descreva um procedimento verificável para diagnosticar latência em um serviço local de inferência. ",
    "Compare prefill e decode em um modelo Transformer causal, usando exemplos técnicos e sem extrapolar os dados. ",
    "Explique como o tamanho do contexto altera o uso do KV cache e o custo de cada token gerado. ",
    "Apresente uma análise objetiva de como CPU, GPU, RAM e PCIe podem limitar um runtime local. ",
    "Descreva um experimento controlado para comparar duas configurações de inferência em uma única máquina. ",
    "Explique os limites de usar tokens por segundo como única medida de experiência do usuário. ",
    "Resuma como observar paginação e atividade de memória durante uma execução de inferência. ",
    "Discuta o efeito de threads e offload de camadas em um runtime de modelo de linguagem local. ",
    "Explique como relatar resultados de benchmark com baseline, variação e unidades claras. ",
]


def _read_gguf_string(f):
    size_raw = f.read(8)
    if len(size_raw) != 8:
        raise ValueError("unexpected end of GGUF string length")
    size = struct.unpack("<Q", size_raw)[0]
    raw = f.read(size)
    if len(raw) != size:
        raise ValueError("unexpected end of GGUF string")
    return raw.decode("utf-8")


def _skip_gguf_value(f, kind):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if kind == 8:
        return _read_gguf_string(f)
    if kind == 9:
        element_type, count = struct.unpack("<IQ", f.read(12))
        for _ in range(count):
            _skip_gguf_value(f, element_type)
        return None
    if kind in sizes:
        raw = f.read(sizes[kind])
        if len(raw) != sizes[kind]:
            raise ValueError("unexpected end of GGUF value")
        return struct.unpack({0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<B",
                              10:"<Q",11:"<q",12:"<d"}[kind], raw)[0]
    raise ValueError(f"unsupported GGUF metadata type {kind}")


def read_gguf_block_count(path):
    """Read the architecture's layer count from GGUF metadata without loading weights."""
    with Path(path).open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version, _tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {version}")
        found = []
        for _ in range(kv_count):
            key = _read_gguf_string(f)
            kind = struct.unpack("<I", f.read(4))[0]
            value = _skip_gguf_value(f, kind)
            if key.endswith(".block_count") and isinstance(value, int) and value > 0:
                found.append((key, value))
        if not found:
            raise ValueError("GGUF metadata does not contain *.block_count")
        return found[0][1]


def http_json(url, payload=None, timeout=15):
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())


def tokenize(url, text):
    result = http_json(url.rstrip("/") + "/tokenize", {"content": text, "add_special": True})
    tokens = result.get("tokens")
    if not isinstance(tokens, list):
        raise RuntimeError("/tokenize não retornou lista tokens")
    return len(tokens)


def make_prompt(url, target, seed):
    text = seed
    # Calibrate against the live llama.cpp tokenizer. Chat-template overhead is
    # separately audited from usage.prompt_tokens in each measured response.
    for _ in range(2048):
        count = tokenize(url, text)
        if count >= target:
            break
        text += seed
    else:
        raise RuntimeError(f"tokenizer calibration did not reach {target} tokens")
    # Binary search a prefix boundary so content token count is exact when
    # the tokenizer endpoint has a stable prefix behavior.
    lo, hi = 1, len(text)
    best = text
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid]
        count = tokenize(url, candidate)
        if count == target:
            best = candidate
            break
        if count < target:
            lo = mid + 1
        else:
            best = candidate
            hi = mid - 1
    actual = tokenize(url, best)
    if actual != target:
        raise RuntimeError(f"não foi possível produzir exatamente {target} tokens de conteúdo (obtido {actual})")
    return best


def server_args(args, cfg):
    command = [args.server_bin, "-m", str(args.model_path), "--host", args.host, "--port", str(args.port),
               "--ctx-size", str(args.context), "--parallel", "1", "--jinja",
               "--alias", args.model_alias,
               "-lv", "4",
               "--n-gpu-layers", str(cfg["layers"]), "-t", str(cfg["threads"]),
               "-tb", str(cfg["threads"]),
               "-b", str(cfg["batch"]), "-ub", str(cfg["ubatch"]),
               "--flash-attn", "on" if cfg["flash_attention"] else "off"]
    # CUDA_VISIBLE_DEVICES remaps the selected physical GPU to CUDA0 in this
    # process. Recent llama.cpp builds require --device to enable offload.
    if args.require_gpu:
        command.extend(["--device", "CUDA0"])
    return command + args.server_extra


def wait_ready(url, proc, timeout):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server terminou antes de ficar pronto (code={proc.returncode})")
        try:
            http_json(url.rstrip("/") + "/health", timeout=3)
            return time.monotonic() - (deadline - timeout)
        except Exception as exc:
            last = exc
            time.sleep(.5)
    raise TimeoutError(f"llama-server não ficou pronto em {timeout}s: {last}")


def start_and_wait(url, proc, timeout, telemetry, metadata, rows, output, log_path=None,
                   require_gpu=False, model_block_count=None):
    if require_gpu and log_path is None:
        raise ValueError("log_path is required to verify CUDA/offload in formal mode")
    started = time.monotonic()
    try:
        with telemetry.sample("startup", metadata):
            elapsed = wait_ready(url, proc, timeout)
        backend_info = {"gpu_backend_verified": None, "offloaded_layers": None}
        if require_gpu:
            log_text = Path(log_path).read_text(encoding="utf-8", errors="replace") if log_path else ""
            offloaded = [int(match.group(1)) for match in
                         re.finditer(r"offloaded\s+(\d+)\s*/\s*\d+\s+layers\s+to\s+GPU", log_text, re.I)]
            cuda_visible = bool(re.search(r"CUDA", log_text, re.I))
            offloaded_count = max(offloaded) if offloaded else 0
            requested = metadata.get("config", {}).get("layers", 0)
            expected = min(requested, model_block_count or requested)
            if not cuda_visible or offloaded_count < expected or offloaded_count < 1:
                raise RuntimeError(f"CUDA/offload validation failed: CUDA={cuda_visible}, "
                                   f"offloaded={offloaded_count}, expected_at_least={expected}")
            backend_info = {"gpu_backend_verified": True, "offloaded_layers": offloaded_count}
        row = {"success": True, "ready_latency_s": elapsed, "startup_monotonic_s": started,
               "ready_monotonic_s": time.monotonic(), **backend_info, **metadata}
    except Exception as exc:
        row = {"success": False, "ready_latency_s": None, "startup_monotonic_s": started,
               "ready_monotonic_s": time.monotonic(), "gpu_backend_verified": False if require_gpu else None,
               "offloaded_layers": None, "error": f"{type(exc).__name__}: {exc}", **metadata}
        rows.append(row)
        write_jsonl(output, rows)
        raise
    rows.append(row)
    write_jsonl(output, rows)
    return row


def baseline(args):
    cores = effective_cpu_count()
    return {"layers": args.initial_layers, "threads": cores, "batch": 256, "ubatch": 128, "flash_attention": False}


def candidates(args, base):
    total = args.total_layers
    max_layers = total if total is not None else read_gguf_block_count(args.model_path)
    half_layers = max(1, max_layers // 2)
    cores = effective_cpu_count()
    half_threads = max(1, cores // 2)
    options = [
        ("layers", [half_layers, max_layers]),
        ("threads", [half_threads, cores]),
        ("batch", [256, 512]),
        ("ubatch", [128, 256]),
        ("flash_attention", [False, True]),
    ]
    rows = []
    seen = set()
    for factor, values in options:
        for value in values:
            cfg = dict(base)
            cfg[factor] = value
            fingerprint = tuple(sorted(cfg.items()))
            if fingerprint in seen or cfg == base:
                continue
            seen.add(fingerprint)
            rows.append((factor, cfg))
    return rows


def affinity_cpu_count():
    if hasattr(os, "sched_getaffinity"):
        try:
            return max(1, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    try:
        import psutil
        affinity = psutil.Process().cpu_affinity()
        if affinity:
            return len(affinity)
    except (ImportError, OSError, AttributeError, NotImplementedError):
        pass
    return max(1, os.cpu_count() or 1)


def cgroup_cpu_quota_cores(cgroup_root=Path("/sys/fs/cgroup")):
    """Return a finite cgroup CPU quota in cores, or None when unlimited."""
    try:
        quota, period = (cgroup_root / "cpu.max").read_text().split()[:2]
        if quota != "max":
            quota_value, period_value = int(quota), int(period)
            return quota_value / period_value if quota_value > 0 and period_value > 0 else None
    except (OSError, ValueError, IndexError):
        pass
    for directory in (cgroup_root / "cpu", cgroup_root):
        try:
            quota_value = int((directory / "cpu.cfs_quota_us").read_text().strip())
            period_value = int((directory / "cpu.cfs_period_us").read_text().strip())
            if quota_value > 0 and period_value > 0:
                return quota_value / period_value
        except (OSError, ValueError):
            continue
    return None


def effective_cpu_count(affinity_count=None, quota_cores=None):
    """Cap affinity CPUs by the floor of quota, retaining at least one CPU."""
    affinity_count = affinity_count if affinity_count is not None else affinity_cpu_count()
    quota_cores = cgroup_cpu_quota_cores() if quota_cores is None else quota_cores
    if quota_cores is None:
        return max(1, affinity_count)
    return max(1, min(affinity_count, int(quota_cores)))


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def check_preflight(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty campaign directory: {args.output}")
    if not args.model_path.is_file():
        raise FileNotFoundError(f"modelo local não encontrado: {args.model_path}; preflight não baixa pesos")
    if not os.access(args.model_path, os.R_OK):
        raise PermissionError(f"modelo sem permissão de leitura: {args.model_path}")
    if not shutil.which(args.server_bin) and not Path(args.server_bin).is_file():
        raise FileNotFoundError(f"llama-server ausente: {args.server_bin}")
    if measure is None:
        raise RuntimeError("p2_meter.measure indisponível; prepare o cliente HTTPX local")
    if args.require_gpu and not shutil.which("nvidia-smi"):
        raise RuntimeError("nvidia-smi ausente e REQUIRE_GPU=1")
    nvidia_info = []
    if shutil.which("nvidia-smi"):
        query = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,clocks.current.graphics,clocks.current.memory",
                               "--format=csv,noheader,nounits"], text=True, capture_output=True, timeout=10)
        if query.returncode == 0:
            for fields in csv.reader(query.stdout.splitlines(), skipinitialspace=True):
                if len(fields) >= 5:
                    nvidia_info.append({"index": int(fields[0]), "name": fields[1], "driver_version": fields[2],
                                        "graphics_clock_mhz": fields[3], "memory_clock_mhz": fields[4]})
    if args.require_gpu:
        if not nvidia_info:
            raise RuntimeError("nvidia-smi não retornou GPU utilizável")
        gpu_ids = {item["index"] for item in nvidia_info}
        if args.gpu_index is None:
            if len(gpu_ids) != 1:
                raise RuntimeError("mais de uma GPU NVIDIA disponível; selecione P2_GPU_INDEX explicitamente")
            args.gpu_index = next(iter(gpu_ids))
        if args.gpu_index not in gpu_ids:
            raise RuntimeError(f"GPU selecionada {args.gpu_index} não está em nvidia-smi: {sorted(gpu_ids)}")
    controlled = {"-m", "--model", "--ctx-size", "-c", "--n-gpu-layers", "-ngl", "--parallel",
                  "-t", "--threads", "-b", "--batch-size", "-ub", "--ubatch-size", "--flash-attn",
                  "--alias", "--host", "--port", "--device", "-dev", "-lv", "--verbosity",
                  "--log-verbosity"}
    conflicts = [flag for flag in args.server_extra if flag in controlled]
    if conflicts:
        raise ValueError(f"--server-extra não pode substituir opções controladas da campanha: {conflicts}")
    parsed = urlsplit(args.url)
    if parsed.scheme != "http" or parsed.hostname != args.host or parsed.port != args.port or parsed.path not in ("", "/"):
        raise ValueError("--url deve corresponder ao host/porta locais lançados e não conter path")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(.3)
        if probe.connect_ex((args.host, args.port)) == 0:
            raise RuntimeError(f"porta {args.host}:{args.port} já está atendendo; recusando medir servidor alheio")
    digest = hashlib.sha256()
    with args.model_path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    gguf_block_count = read_gguf_block_count(args.model_path)
    if args.total_layers is not None and args.total_layers != gguf_block_count:
        raise ValueError(f"--total-layers={args.total_layers} diverge do GGUF block_count={gguf_block_count}")
    block_count = gguf_block_count
    binary = shutil.which(args.server_bin) or args.server_bin
    binary_digest = hashlib.sha256()
    with Path(binary).open("rb") as executable:
        for chunk in iter(lambda: executable.read(1024 * 1024), b""):
            binary_digest.update(chunk)
    try:
        version_result = subprocess.run([binary, "--version"], text=True, capture_output=True, timeout=10)
        version_text = "\n".join((version_result.stdout, version_result.stderr)).strip()
        match = __import__("re").search(r"(?im)^version:\s*(.+)$", version_text)
        version = match.group(1).strip() if match else (version_text.splitlines()[0] if version_text else None)
    except (OSError, subprocess.SubprocessError):
        version = None
    affinity_count = affinity_cpu_count()
    quota_cores = cgroup_cpu_quota_cores()
    equipment = {"platform": platform.platform(), "cpu_model": platform.processor() or None,
                 "logical_cpu_count": os.cpu_count(), "allowed_cpu_ids": None,
                 "cpu_affinity_method": None, "cgroup_cpu_quota_cores": quota_cores,
                 "gpu": None}
    try:
        if hasattr(os, "sched_getaffinity"):
            equipment["allowed_cpu_ids"] = sorted(os.sched_getaffinity(0))
            equipment["cpu_affinity_method"] = "os.sched_getaffinity"
        else:
            import psutil
            try:
                equipment["allowed_cpu_ids"] = psutil.Process().cpu_affinity()
                equipment["cpu_affinity_method"] = "psutil.Process.cpu_affinity"
            except (OSError, AttributeError, NotImplementedError):
                equipment["allowed_cpu_ids"] = list(range(os.cpu_count() or 0))
                equipment["cpu_affinity_method"] = "all visible CPUs; OS did not expose process affinity"
    except (OSError, AttributeError, ImportError, NotImplementedError):
        equipment["cpu_affinity_method"] = "unavailable"
    if platform.system() == "Darwin":
        try:
            report = subprocess.run(["system_profiler", "-json", "SPHardwareDataType", "SPDisplaysDataType"],
                                    text=True, capture_output=True, timeout=20, check=True)
            info = json.loads(report.stdout)
            hardware = (info.get("SPHardwareDataType") or [{}])[0]
            displays = info.get("SPDisplaysDataType") or []
            equipment["hardware"] = {key: hardware.get(key) for key in
                                      ("machine_name", "machine_model", "chip_type", "physical_memory")
                                      if hardware.get(key) is not None}
            equipment["gpu"] = [{key: display.get(key) for key in
                                  ("sppci_model", "spdisplays_vendor", "spdisplays_vram")
                                  if display.get(key) is not None} for display in displays]
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            equipment["hardware_capture_error"] = "system_profiler unavailable or timed out"
    elif shutil.which("nvidia-smi"):
        try:
            raw = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,clocks.current.graphics,clocks.current.memory",
                                  "--format=csv,noheader,nounits"], text=True, capture_output=True, timeout=10, check=True)
            equipment["gpu"] = nvidia_info
        except (OSError, subprocess.SubprocessError):
            equipment["gpu_capture_error"] = "nvidia-smi query failed"
    equipment["profilers"] = {name: shutil.which(name) for name in ("nsys", "ncu", "nvprof", "powermetrics")}
    equipment["selected_gpu_index"] = args.gpu_index
    equipment["allowed_cpu_count"] = (len(equipment["allowed_cpu_ids"])
                                       if equipment["allowed_cpu_ids"] is not None else None)
    equipment["effective_cpu_count_for_benchmark"] = effective_cpu_count(
        equipment["allowed_cpu_count"] or affinity_count, quota_cores)
    return {"host": platform.node(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "model_path": str(args.model_path), "model_bytes": args.model_path.stat().st_size,
            "model_sha256": digest.hexdigest(), "model_block_count": block_count,
            "server_bin": binary, "server_binary_sha256": binary_digest.hexdigest(), "server_version": version,
            "nvidia_smi": shutil.which("nvidia-smi"), "url": args.url,
            "equipment": equipment, "require_gpu": args.require_gpu, "selected_gpu_index": args.gpu_index,
            "request_concurrency": 1,
            "preflight_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def run_request(args, telemetry, url, model, prompt, n_prompt, max_tokens, phase, cfg, index):
    messages = [{"role": "user", "content": prompt}]
    metadata = {"phase": phase, "config": cfg, "request_index": index, "content_tokens": n_prompt,
                "max_tokens": max_tokens, "one_request_at_a_time": True}
    try:
        with telemetry.sample(phase, metadata):
            row = measure(url, model, messages, max_tokens, request_id=f"{phase}-{index}")
    except Exception as exc:
        row = {"valid": False, "error": f"{type(exc).__name__}: {exc}", "prompt_tokens": None,
               "completion_tokens": None, "ttft_s": None, "e2e_s": None,
               "decode_tokens_s": None, "effective_tokens_s": None}
    row.update(metadata)
    row["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
    row["content_token_count"] = n_prompt
    row["prompt_token_delta_template_usage"] = (row.get("prompt_tokens") - n_prompt
                                                  if isinstance(row.get("prompt_tokens"), int) else None)
    return row


def run_batch(args, telemetry, url, model, prompts, max_tokens, phase, cfg, start_index, block_metadata):
    """Measure a fixed three-context block with serial HTTPX requests."""
    ordered = []
    for position, (prompt, n_prompt) in enumerate(prompts):
        context = dict(block_metadata)
        context.update({"phase": phase, "config": cfg, "context_bucket": n_prompt,
                        "content_tokens": n_prompt, "one_request_at_a_time": True})
        row = run_request(args, telemetry, url, model, prompt, n_prompt, max_tokens,
                          phase, cfg, start_index + position + 1)
        row.update(context)
        ordered.append(row)
    return ordered


def collect_diagnostics(args, telemetry, prompts, cfg, metadata, start_index):
    rows = [run_request(args, telemetry, args.url, args.model_alias, prompts[128], 128,
                        16, "first_response", cfg, start_index)]
    for n in (128, 1024, 4096):
        rows.append(run_request(args, telemetry, args.url, args.model_alias, prompts[n], n,
                                16, "warmup", cfg, start_index + len(rows)))
    for row in rows:
        row.update(metadata)
    return rows


def start_server(args, cfg, log_path):
    log = log_path.open("ab")
    log.write(("P2_EFFECTIVE_THREADS " + json.dumps(
        {"threads_generation": cfg["threads"], "threads_batch": cfg["threads"],
         "cgroup_cpu_quota_cores": cgroup_cpu_quota_cores()}, sort_keys=True) + "\n").encode())
    log.flush()
    env = os.environ.copy()
    if args.require_gpu and args.gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_index)
    proc = subprocess.Popen(server_args(args, cfg), stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True, env=env)
    return proc, log


def start_confirmation(args, proc, telemetry, block, condition, cfg, startup_rows,
                       output_dir, model_block_count):
    """Validate confirmation server startup using its own log file."""
    log_path = output_dir / f"server-confirm-b{block}-{condition}.log"
    metadata = {"phase": "confirmation_startup", "block": block,
                "condition": condition, "config": cfg}
    return start_and_wait(args.url, proc, args.startup_timeout, telemetry, metadata,
                          startup_rows, output_dir / "startup.jsonl", log_path=log_path,
                          require_gpu=args.require_gpu, model_block_count=model_block_count)


def stop_server(proc, log):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    log.close()


def execute(args):
    if not args.smoke and not args.require_gpu:
        raise ValueError("campanha formal exige GPU NVIDIA verificada; use --smoke para validação técnica local")
    args.output.mkdir(parents=True, exist_ok=True)
    pre = check_preflight(args)
    base = baseline(args)
    tuning_block_count = 1 if args.smoke else 3
    confirmation_block_count = 2 if args.smoke else 10
    max_tokens = 16 if args.smoke else args.max_tokens
    manifest = {"schema_version": 1, "campaign": "p2-llama-local",
                "campaign_type": "technical-smoke-validation-only" if args.smoke else "formal-p2",
                "complete": False, "measurement_client": "p2_meter.measure HTTPX per request",
                "preflight": pre,
                "protocol": {"context_tokens": [128, 1024, 4096], "max_new_tokens": max_tokens,
                             "server_context": args.context, "startup_warmup_separate": True,
                             "tuning_blocks": tuning_block_count, "confirmation_blocks": confirmation_block_count,
                             "confirmation_order": "AB/BA balanced; A/B prompts disjoint from tuning",
                             "one_request_at_a_time": True, "target_ttft_s_at_1024": 1.0,
                             "target_decode_tokens_s": 20.0, "prompt_content_token_counts": [128, 1024, 4096],
                             "measurement_client": "HTTPX SSE; serial one request per call",
                             "reduced_smoke": args.smoke, "academic_result": not args.smoke},
                "baseline_config": base, "factorial_grid": []}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    tuning_rows, confirmation_rows, diagnostic_rows, startup_rows = [], [], [], []
    with Telemetry(args.output, args.telemetry_interval, args.gpu_index) as telemetry:
        # Start baseline once; tokenizer calibration must happen with the local
        # model server alive. All tuning and confirmation prompts are made here.
        proc, log = start_server(args, base, args.output / "llama-server-startup.log")
        try:
            start_and_wait(args.url, proc, args.startup_timeout, telemetry,
                           {"phase": "baseline_startup", "config": base}, startup_rows,
                           args.output / "startup.jsonl", log_path=args.output / "llama-server-startup.log",
                           require_gpu=args.require_gpu, model_block_count=pre["model_block_count"])
            prompts = {n: make_prompt(args.url, n, PROMPT_SEEDS[(n // 128) % len(PROMPT_SEEDS)])
                       for n in (128, 1024, 4096)}
            confirmation_prompts = []
            for i in range(10):
                block = {n: make_prompt(args.url, n, PROMPT_SEEDS[i % len(PROMPT_SEEDS)] +
                                        f" Experimento de confirmação {i + 1}, contexto {n}: ")
                         for n in (128, 1024, 4096)}
                confirmation_prompts.append(block)
            demo_prompt = make_prompt(args.url, 1024,
                                      "Demonstração ao vivo, mesma pergunta para baseline e configuração escolhida. ")
            manifest["prompt_hashes"] = {str(n): hashlib.sha256(p.encode()).hexdigest() for n, p in prompts.items()}
            manifest["confirmation_prompt_hashes"] = [
                {str(n): hashlib.sha256(p.encode()).hexdigest() for n, p in block.items()}
                for block in confirmation_prompts]
            manifest["demo_prompt_sha256"] = hashlib.sha256(demo_prompt.encode()).hexdigest()
            manifest["launch"] = {"host": args.host, "port": args.port, "context": args.context,
                                   "server_bin": shutil.which(args.server_bin) or args.server_bin,
                                   "model_path": str(args.model_path), "model_alias": args.model_alias,
                                   "server_extra": args.server_extra,
                                   "startup_timeout": args.startup_timeout,
                                   "require_gpu": args.require_gpu,
                                   "selected_gpu_index": args.gpu_index}
            (args.output / "prompts.json").write_text(json.dumps({
                "tuning": {str(n): p for n, p in prompts.items()},
                "confirmation": [{str(n): p for n, p in block.items()} for block in confirmation_prompts],
                "demo": demo_prompt}, ensure_ascii=False), encoding="utf-8")
            (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
            warmups = []
            first_response = run_request(args, telemetry, args.url, args.model_alias, prompts[128], 128,
                                         16, "first_response", base, 0)
            if not first_response.get("valid"):
                write_jsonl(args.output / "first-response.jsonl", [first_response])
                raise RuntimeError(f"baseline first response invalid: {first_response.get('error')}")
            write_jsonl(args.output / "first-response.jsonl", [first_response])
            warmups = [run_request(args, telemetry, args.url, args.model_alias, prompts[n], n,
                                   16, "warmup", base, n) for n in (128, 1024, 4096)]
            write_jsonl(args.output / "warmup.jsonl", warmups)
            if not all(row.get("valid") for row in warmups):
                raise RuntimeError("baseline warmup request invalid; consult warmup.jsonl")
        finally:
            stop_server(proc, log)

        # For each factor, compare current vs. candidates in three paired blocks
        # with AB/BA/AB order; select by medians, then carry the winner forward.
        grid = candidates(args, base)
        manifest["factorial_grid"] = [{"factor": k, **v} for k, v in grid]
        rng = random.Random(args.seed)
        current = dict(base)
        grouped = {}
        for factor, cfg in grid:
            grouped.setdefault(factor, []).append(cfg)
        for factor, base_cfgs in grouped.items():
            factor_values = list(dict.fromkeys(cfg[factor] for cfg in base_cfgs))
            candidates_now = []
            for value in factor_values:
                candidate = dict(current)
                candidate[factor] = value
                if candidate != current and candidate not in candidates_now:
                    candidates_now.append(candidate)
            choices = [current] + candidates_now
            factor_rows = []
            for block in range(1, tuning_block_count + 1):
                block_choices = list(enumerate(choices))
                if block % 2 == 0:
                    block_choices.reverse()
                for choice_index, cfg in block_choices:
                    config_id = "current" if choice_index == 0 else f"{factor}-{choice_index}"
                    proc, log = start_server(args, cfg, args.output / f"server-tuning-{factor}-b{block}-{config_id}.log")
                    try:
                        start_and_wait(args.url, proc, args.startup_timeout, telemetry,
                                       {"phase": "tuning_startup", "block": block,
                                        "factor": factor, "config": cfg}, startup_rows,
                                       args.output / "startup.jsonl", log_path=args.output / f"server-tuning-{factor}-b{block}-{config_id}.log",
                                       require_gpu=args.require_gpu, model_block_count=pre["model_block_count"])
                        diagnostics = collect_diagnostics(args, telemetry, prompts, cfg,
                                                          {"block": block, "factor": factor,
                                                           "config_id": config_id,
                                                           "condition": "current" if choice_index == 0 else "candidate"},
                                                          len(diagnostic_rows) + 1)
                        diagnostic_rows.extend(diagnostics)
                        write_jsonl(args.output / "diagnostics.jsonl", diagnostic_rows)
                        if not all(row.get("valid") for row in diagnostics):
                            raise RuntimeError("first response/warmup diagnostic invalid")
                        measured = run_batch(args, telemetry, args.url, args.model_alias,
                                             [(prompts[n], n) for n in (128, 1024, 4096)],
                                             max_tokens, "tuning", cfg, len(tuning_rows),
                                             {"block": block, "factor": factor, "config_id": config_id,
                                              "condition": "current" if choice_index == 0 else "candidate"})
                        for row in measured:
                            tuning_rows.append(row)
                            factor_rows.append(row)
                        write_jsonl(args.output / "tuning.jsonl", tuning_rows)
                        if choice_index == 0 and not all(row.get("valid") for row in measured):
                            raise RuntimeError("current tuning batch invalid")
                    except Exception as exc:
                        if choice_index == 0:
                            raise
                        for n in (128, 1024, 4096):
                            row = {"valid": False, "error": f"{type(exc).__name__}: {exc}",
                                   "prompt_tokens": None, "completion_tokens": None,
                                   "ttft_s": None, "decode_tokens_s": None, "effective_tokens_s": None,
                                   "config": cfg, "block": block, "factor": factor,
                                   "config_id": config_id, "condition": "candidate", "context_bucket": n}
                            tuning_rows.append(row)
                            factor_rows.append(row)
                            write_jsonl(args.output / "tuning.jsonl", tuning_rows)
                    finally:
                        stop_server(proc, log)
            current = choose_factor(factor_rows, factor, current, candidates_now,
                                    min_repetitions=1 if args.smoke else 3)
        write_jsonl(args.output / "tuning.jsonl", tuning_rows)
        winner = current
        manifest["selected_config"] = winner
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        # Confirmation: ten disjoint prompt blocks, each with all three lengths;
        # A/B reuse the same prompt within a pair, and block order is balanced.
        for block in range(1, confirmation_block_count + 1):
            order = [("A", base), ("B", winner)] if block % 2 else [("B", winner), ("A", base)]
            for position, (condition, cfg) in enumerate(order):
                proc, log = start_server(args, cfg, args.output / f"server-confirm-b{block}-{condition}.log")
                try:
                    start_confirmation(args, proc, telemetry, block, condition, cfg,
                                       startup_rows, args.output, pre["model_block_count"])
                    diagnostics = collect_diagnostics(args, telemetry,
                                                      confirmation_prompts[block - 1], cfg,
                                                      {"block": block, "condition": condition,
                                                       "order": position + 1},
                                                      len(diagnostic_rows) + 1)
                    diagnostic_rows.extend(diagnostics)
                    write_jsonl(args.output / "diagnostics.jsonl", diagnostic_rows)
                    if not all(row.get("valid") for row in diagnostics):
                        raise RuntimeError(f"{condition} first response/warmup invalid in confirmation block {block}")
                    prompts_for_batch = [(confirmation_prompts[block - 1][n], n) for n in (128, 1024, 4096)]
                    hashes = manifest.setdefault("confirmation_pair_hashes", {})
                    for prompt, n in prompts_for_batch:
                        key = f"confirm-{block:02d}-{n}"
                        digest = hashlib.sha256(prompt.encode()).hexdigest()
                        if key in hashes and hashes[key] != digest:
                            raise RuntimeError(f"A/B prompt mismatch: {key}")
                        hashes[key] = digest
                    measured = run_batch(args, telemetry, args.url, args.model_alias,
                                         prompts_for_batch, max_tokens, "confirmation", cfg,
                                         len(confirmation_rows),
                                         {"block": block, "condition": condition, "order": position + 1})
                    for row in measured:
                        n = row["context_bucket"]
                        row.update({"block": block, "condition": condition, "order": position + 1,
                                    "context_bucket": n, "pair_id": f"confirm-{block:02d}-{n}"})
                        confirmation_rows.append(row)
                    write_jsonl(args.output / "confirmation.jsonl", confirmation_rows)
                    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
                finally:
                    stop_server(proc, log)
        write_jsonl(args.output / "confirmation.jsonl", confirmation_rows)
    expected_confirmation_requests = confirmation_block_count * 3 * 2
    if len(confirmation_rows) != expected_confirmation_requests or not all(r.get("valid") for r in confirmation_rows):
        raise RuntimeError("confirmation incomplete/invalid; campaign retained with complete=false")
    confirm_index = {(row.get("pair_id"), row.get("context_bucket"), row.get("condition")): row
                     for row in confirmation_rows}
    for block in range(1, confirmation_block_count + 1):
        for context in (128, 1024, 4096):
            pair_id = f"confirm-{block:02d}-{context}"
            a = confirm_index[(pair_id, context, "A")]
            b = confirm_index[(pair_id, context, "B")]
            if (not isinstance(a.get("prompt_tokens"), int) or a["prompt_tokens"] <= 0
                    or a.get("prompt_tokens") != b.get("prompt_tokens")
                    or a.get("prompt_sha256") != b.get("prompt_sha256")):
                raise RuntimeError(f"confirmation A/B prompt mismatch or missing usage: {pair_id}")
    manifest["complete"] = True
    manifest["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    make_demo(args.output)
    return args.output


def median(values):
    values = sorted(values)
    if not values:
        return None
    n = len(values)
    return values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2


def choose_factor(rows, factor, current, candidates_cfg, min_repetitions=3):
    configs = [current] + candidates_cfg
    scores = []
    for cfg in configs:
        selected = [r for r in rows if r.get("config") == cfg]
        by_context = {n: [r for r in selected if r.get("context_bucket") == n] for n in (128, 1024, 4096)}
        valid = all(len(by_context[n]) == min_repetitions and all(r.get("valid") for r in by_context[n])
                    for n in by_context)
        ttft1024 = median([r.get("ttft_s") for r in by_context[1024]
                           if isinstance(r.get("ttft_s"), (int, float))])
        decode1024 = median([r.get("decode_tokens_s") for r in by_context[1024]
                             if isinstance(r.get("decode_tokens_s"), (int, float))])
        stable = valid and all(isinstance(by_context[n][i].get("decode_tokens_s"), (int, float))
                               for n in by_context for i in range(min_repetitions))
        qualifies = stable and isinstance(ttft1024, (int, float)) and ttft1024 <= 1.0 \
            and isinstance(decode1024, (int, float)) and decode1024 >= 20
        scores.append((qualifies, stable, ttft1024 if isinstance(ttft1024, (int, float)) else float("inf"),
                       decode1024 or 0, cfg))
    eligible = [s for s in scores if s[0]]
    if eligible:
        return min(eligible, key=lambda x: (x[2], x[4] != current, -x[3]))[-1]
    stable = [s for s in scores if s[1]]
    if stable:
        return max(stable, key=lambda x: (x[3], x[4] == current))[-1]
    return dict(current)


def make_demo(output):
    rows = [json.loads(line) for line in (output / "confirmation.jsonl").read_text().splitlines() if line]
    result = {"confirmation_requests": len(rows), "valid_requests": sum(bool(r.get("valid")) for r in rows),
              "ttft_s": [r.get("ttft_s") for r in rows], "decode_tokens_s": [r.get("decode_tokens_s") for r in rows],
              "effective_tokens_s": [r.get("effective_tokens_s") for r in rows],
              "context_tokens": [r.get("context_bucket") for r in rows],
              "note": "resumo da confirmação; ver protocolo no manifest.json"}
    (output / "demo-summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--model-alias", default="p2-local")
    p.add_argument("--server-bin", default="llama-server")
    p.add_argument("--server-extra", nargs="*", default=[])
    p.add_argument("--server-extra-json", default="[]")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--initial-layers", type=int, default=999)
    p.add_argument("--total-layers", type=int)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--startup-timeout", type=int, default=1800)
    p.add_argument("--telemetry-interval", type=float, default=1.0)
    p.add_argument("--gpu-index", type=int)
    p.add_argument("--require-gpu", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--smoke", action="store_true", help="reduced technical validation; never an academic result")
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--output", type=Path, default=ROOT / "results" / "p2-campaign")
    args = p.parse_args(argv)
    try:
        extras = json.loads(args.server_extra_json)
        if not isinstance(extras, list) or not all(isinstance(v, str) for v in extras):
            raise ValueError("must be a JSON string array")
        args.server_extra = extras + args.server_extra
    except (json.JSONDecodeError, ValueError) as exc:
        p.error(f"invalid --server-extra-json: {exc}")
    return args


if __name__ == "__main__":
    try:
        print(execute(parse_args()))
    except Exception as exc:
        print(f"p2 campaign failed: {exc}", file=sys.stderr)
        sys.exit(2)
