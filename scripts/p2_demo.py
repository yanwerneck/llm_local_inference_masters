#!/usr/bin/env python3
"""Run a small live A/B demonstration using a completed P2 campaign manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from p2_campaign import start_and_wait, start_server, stop_server, write_jsonl
from p2_meter import measure
from p2_telemetry import Telemetry


def run(campaign_dir: Path):
    campaign_dir = campaign_dir.resolve()
    manifest = json.loads((campaign_dir / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("complete"):
        raise RuntimeError("campanha incompleta: demo live A/B recusada")
    launch = manifest["launch"]
    preflight = manifest.get("preflight", {})
    prompts = json.loads((campaign_dir / "prompts.json").read_text(encoding="utf-8"))
    prompt = prompts["demo"]
    if hashlib.sha256(prompt.encode()).hexdigest() != manifest.get("demo_prompt_sha256"):
        raise RuntimeError("hash do prompt de demonstração não confere com o manifesto")
    host, port = launch["host"], int(launch["port"])
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(.3)
        if probe.connect_ex((host, port)) == 0:
            raise RuntimeError(f"porta {host}:{port} já está atendendo; recusando usar servidor alheio")
    args = argparse.Namespace(server_bin=launch["server_bin"], model_path=Path(launch["model_path"]),
                              host=host, port=port, context=int(launch["context"]),
                              server_extra=launch.get("server_extra", []), model_alias=launch["model_alias"],
                              require_gpu=bool(launch.get("require_gpu", preflight.get("require_gpu", True))),
                              gpu_index=launch.get("selected_gpu_index", preflight.get("selected_gpu_index")))
    url = f"http://{host}:{port}"
    rows = []
    startup_rows = []
    for condition, cfg in (("A baseline", manifest["baseline_config"]),
                           ("B selecionada", manifest["selected_config"])):
        log_path = campaign_dir / f"live-demo-{condition.split()[0]}.log"
        proc, log = start_server(args, cfg, log_path)
        try:
            telemetry_dir = campaign_dir / "live-demo-telemetry" / condition.split()[0]
            with Telemetry(telemetry_dir, 1.0, args.gpu_index) as telemetry:
                ready = start_and_wait(url, proc, int(launch.get("startup_timeout", 1800)),
                                       telemetry, {"phase": "demo_startup", "condition": condition,
                                                   "config": cfg}, startup_rows,
                                       campaign_dir / "live-demo-startup.jsonl", log_path=log_path,
                                       require_gpu=args.require_gpu,
                                       model_block_count=preflight.get("model_block_count"))
                print(f"\n=== {condition}: servidor pronto; mesma pergunta calibrada a 1024 tokens ===", flush=True)
                with telemetry.sample("demo_live_request", {"condition": condition, "config": cfg}):
                    result = measure(url, launch["model_alias"], [{"role": "user", "content": prompt}], 128)
                rows.append({"condition": condition, "ready_latency_s": ready["ready_latency_s"], **result})
                print(json.dumps({k: result.get(k) for k in
                                  ("valid", "ttft_s", "decode_tokens_s", "effective_tokens_s", "error")},
                                 ensure_ascii=False), flush=True)
                if result.get("output"):
                    print(result["output"], flush=True)
        finally:
            stop_server(proc, log)
    (campaign_dir / "live-demo.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign_dir", type=Path)
    args = p.parse_args()
    try:
        rows = run(args.campaign_dir)
        if not all(row.get("valid") for row in rows):
            raise RuntimeError("uma ou mais chamadas live foram inválidas; consulte live-demo.json")
    except Exception as exc:
        print(f"p2 live demo failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
