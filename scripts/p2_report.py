#!/usr/bin/env python3
"""Build a private, evidence-only report from one completed P2 campaign."""

from __future__ import annotations
import argparse, csv, json, math, statistics, sys
from pathlib import Path

METRICS = (
    "ttft_s",
    "generation_s",
    "decode_tokens_s",
    "effective_tokens_s",
    "e2e_s",
    "server_prompt_s",
    "server_predicted_s",
    "prompt_tokens",
    "completion_tokens",
    "ready_latency_s",
)

REQUEST_CSV_FIELDS = (
    "request_id", "guidellm_request_id", "phase", "block", "factor", "config_id",
    "condition", "order", "context_bucket", "content_token_count", "prompt_sha256",
    "request_sha256", "valid", "prompt_tokens", "completion_tokens", "total_tokens",
    "prompt_token_delta_template_usage", "ttft_s", "generation_s", "itl_s", "decode_tokens_s",
    "effective_tokens_s", "e2e_s", "request_start_time", "first_token_time", "last_token_time",
    "request_end_time", "content_event_count", "stream_complete", "usage_observed",
    "server_timings", "layers", "threads", "batch", "ubatch", "flash_attention",
)


def read_jsonl(path):
    if not path.is_file():
        return []
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: invalid JSONL: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{number}: expected object")
        rows.append(value)
    return rows


def expected_diagnostic_count(manifest):
    protocol = manifest.get("protocol", {})
    tuning_blocks = protocol.get("tuning_blocks")
    confirmation_blocks = protocol.get("confirmation_blocks")
    grid = manifest.get("factorial_grid")
    if (
        type(tuning_blocks) is not int
        or type(confirmation_blocks) is not int
        or not isinstance(grid, list)
    ):
        return None
    candidate_counts = {}
    for item in grid:
        factor = item.get("factor")
        if factor is not None:
            candidate_counts.setdefault(factor, set()).add(
                json.dumps(
                    {key: value for key, value in item.items() if key != "factor"},
                    sort_keys=True,
                )
            )
    tuning_servers = sum(1 + len(values) for values in candidate_counts.values())
    return 4 * (tuning_blocks * tuning_servers + confirmation_blocks * 2)


def load_campaign(campaign):
    path = campaign / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("complete") is not True:
        raise ValueError(
            "manifest.complete must be true; partial campaigns are not summarized"
        )
    if manifest.get("campaign") != "p2-llama-local":
        raise ValueError("unexpected campaign identifier")
    if manifest.get("protocol", {}).get("one_request_at_a_time") is not True:
        raise ValueError(
            "campaign does not declare sequential single-request execution"
        )
    tuning = read_jsonl(campaign / "tuning.jsonl")
    confirmation = read_jsonl(campaign / "confirmation.jsonl")
    validate_confirmation(manifest, confirmation)
    contexts = manifest["protocol"]["prompt_content_token_counts"]
    for row in tuning:
        context = row.get("context_bucket")
        if context is not None and context not in contexts:
            raise ValueError(f"tuning row has context outside manifest: {context}")
    return manifest, tuning, confirmation


def validate_confirmation(manifest, rows):
    protocol = manifest.get("protocol", {})
    contexts = protocol.get(
        "prompt_content_token_counts", protocol.get("context_tokens")
    )
    blocks = protocol.get("confirmation_blocks")
    if (
        not isinstance(contexts, list)
        or not contexts
        or not all(type(n) is int for n in contexts)
    ):
        raise ValueError("manifest must declare integer prompt_content_token_counts")
    if type(blocks) is not int or blocks < 1:
        raise ValueError("manifest must declare positive confirmation_blocks")
    expected = {
        (f"confirm-{block:02d}-{context}", block, condition, context)
        for block in range(1, blocks + 1)
        for context in contexts
        for condition in ("A", "B")
    }
    if len(rows) != len(expected):
        raise ValueError(
            f"confirmation row count {len(rows)} does not match manifest count {len(expected)}"
        )
    seen = set()
    request_ids = set()
    hashes = manifest.get("confirmation_pair_hashes")
    if not isinstance(hashes, dict):
        raise ValueError("manifest lacks confirmation_pair_hashes")
    for row in rows:
        key = (
            row.get("pair_id"),
            row.get("block"),
            row.get("condition"),
            row.get("context_bucket"),
        )
        if key not in expected:
            raise ValueError(
                f"unexpected confirmation pair/block/condition/context: {key}"
            )
        if key in seen:
            raise ValueError(f"duplicate confirmation request identity: {key}")
        seen.add(key)
        request_id = row.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError(f"confirmation request lacks request_id: {key}")
        if request_id in request_ids:
            raise ValueError(f"duplicate confirmation request_id: {request_id}")
        request_ids.add(request_id)
        expected_hash = hashes.get(key[0])
        actual_hash = row.get("prompt_sha256")
        if not expected_hash or not actual_hash or actual_hash != expected_hash:
            raise ValueError(
                f"prompt hash missing or inconsistent with manifest for {key[0]}"
            )
    if seen != expected:
        raise ValueError(
            f"confirmation identities do not cover manifest; missing {len(expected - seen)}"
        )


def stats(rows, metric):
    values = [
        float(r[metric])
        for r in rows
        if isinstance(r.get(metric), (int, float)) and math.isfinite(r[metric])
    ]
    return {
        "n": len(values),
        "mean": statistics.mean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "stdev_sample": statistics.stdev(values) if len(values) > 1 else None,
    }


def include_server_timings(rows):
    normalized = []
    for original in rows:
        row = dict(original)
        timings = row.get("server_timings")
        if isinstance(timings, dict):
            for source, target in (
                ("prompt_ms", "server_prompt_s"),
                ("predicted_ms", "server_predicted_s"),
            ):
                value = timings.get(source)
                if isinstance(value, (int, float)) and math.isfinite(value):
                    row[target] = value / 1000.0
        normalized.append(row)
    return normalized


def summarize(rows, fields):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row.get(f) for f in fields), []).append(row)
    result = []
    for key, group in sorted(groups.items(), key=lambda x: str(x[0])):
        valid = [r for r in group if r.get("valid") is True]
        item = dict(zip(fields, key))
        item.update(
            attempts=len(group),
            valid=len(valid),
            failed=len(group) - len(valid),
            coverage=len(valid) / len(group) if group else None,
        )
        item["metrics"] = {m: stats(valid, m) for m in METRICS}
        result.append(item)
    return result


def paired_differences(rows):
    lookup = {
        (row.get("pair_id"), row.get("context_bucket"), row.get("condition")): row
        for row in rows
        if row.get("pair_id") is not None
    }
    keys = sorted(
        {
            (row.get("pair_id"), row.get("context_bucket"))
            for row in rows
            if row.get("pair_id")
        }
    )
    out = []
    for pair_id, context in keys:
        a, b = lookup.get((pair_id, context, "A")), lookup.get((pair_id, context, "B"))
        valid = bool(a and b and a.get("valid") is True and b.get("valid") is True)
        item = {
            "pair_id": pair_id,
            "block": (a or b or {}).get("block"),
            "context_bucket": context,
            "valid_pair": valid,
        }
        for metric in METRICS:
            av, bv = (a or {}).get(metric), (b or {}).get(metric)
            item[metric + "_A"], item[metric + "_B"] = av, bv
            item[metric + "_delta_B_minus_A"] = (
                bv - av
                if valid
                and isinstance(av, (int, float))
                and isinstance(bv, (int, float))
                else None
            )
        out.append(item)
    return out


def paired_difference_summary(pairs):
    contexts = sorted({row.get("context_bucket") for row in pairs})
    result = []
    for context in contexts:
        rows = [row for row in pairs if row.get("context_bucket") == context]
        valid = [row for row in rows if row.get("valid_pair")]
        item = {
            "context_bucket": context,
            "attempted_pairs": len(rows),
            "valid_pairs": len(valid),
            "failed_or_incomplete_pairs": len(rows) - len(valid),
        }
        item["metrics"] = {}
        for metric in METRICS:
            values = [
                row[metric + "_delta_B_minus_A"]
                for row in valid
                if isinstance(row.get(metric + "_delta_B_minus_A"), (int, float))
            ]
            item["metrics"][metric] = {
                "n": len(values),
                "mean": statistics.mean(values) if values else None,
                "median": statistics.median(values) if values else None,
                "stdev_sample": statistics.stdev(values) if len(values) > 1 else None,
            }
        result.append(item)
    return result


def telemetry_summary(path):
    if not path.is_file():
        return {"available": False, "rows": 0, "metrics": {}}
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    names = (
        "gpu_util_pct",
        "gpu_memory_util_pct",
        "gpu_memory_used_mib",
        "gpu_memory_total_mib",
        "gpu_power_w",
        "gpu_temperature_c",
        "gpu_clock_graphics_mhz",
        "gpu_clock_memory_mhz",
        "apple_gpu_device_util_pct",
        "apple_gpu_renderer_util_pct",
        "apple_gpu_tiler_util_pct",
        "apple_gpu_alloc_system_memory_bytes",
        "cpu_util_pct",
        "host_mem_available_bytes",
        "swap_free_bytes",
        "pgmajfault",
        "pswpin",
        "pswpout",
        "vm_translation_faults",
        "vm_pageins",
        "vm_pageouts",
        "vm_swapins",
        "vm_swapouts",
    )
    metrics = {}
    for name in names:
        values = []
        for row in rows:
            try:
                value = float(row[name])
                if math.isfinite(value):
                    values.append(value)
            except (KeyError, TypeError, ValueError):
                pass
        if values:
            metrics[name] = {
                "n": len(values),
                "mean": statistics.mean(values),
                "median": statistics.median(values),
                "min": min(values),
                "max": max(values),
            }
    phases = {}
    for row in rows:
        phase = row.get("phase") or "unknown"
        phases[phase] = phases.get(phase, 0) + 1
    return {
        "available": bool(rows),
        "rows": len(rows),
        "phase_sample_counts": phases,
        "metrics": metrics,
    }


def write_csv(path, rows, fields=None):
    fields = fields or sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def render_markdown(report):
    lines = ["# Relatório P2 — tuning sequencial llama.cpp", ""]
    if report.get("campaign_type") == "technical-smoke-validation-only":
        lines += ["**Validação técnica reduzida: não é resultado acadêmico.**", ""]
    lines += [
        "Gerado apenas de campanha completa. Uma requisição por vez. Valores ausentes não são substituídos por zero.",
        "",
        f"- Campanha: {report['campaign_id']}",
        f"- Baseline: {json.dumps(report['baseline_config'], ensure_ascii=False, sort_keys=True)}",
        f"- Selecionada: {json.dumps(report['selected_config'], ensure_ascii=False, sort_keys=True)}",
        f"- Tentativas: tuning={report['attempts']['tuning']}, confirmação={report['attempts']['confirmation']}",
        "",
        "## Inicialização, primeira resposta e warm-up",
        "",
        f"Duração de prontidão do servidor: {'ausente' if report['initialization_readiness_duration_s'] is None else report['initialization_readiness_duration_s']}.",
        f"Diagnósticos após reinícios: {report['restart_diagnostic_coverage']['observed']}/"
        f"{report['restart_diagnostic_coverage']['expected'] if report['restart_diagnostic_coverage']['expected'] is not None else 'esperado ausente'} tentativas esperadas; "
        f"{report['restart_diagnostic_coverage']['valid']} válidas e "
        f"{report['restart_diagnostic_coverage']['failed']} falhas.",
        "Essas fases ficam separadas das chamadas formais de tuning e confirmação.",
        "",
        "| Partida | Tentativas | Prontas | Falhas | Prontidão mediana (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report["startup_readiness_by_phase"]:
        values = row["metrics"]["ready_latency_s"]
        readiness = "ausente (n=0)" if not values["n"] else f"{values['median']:.4g} (n={values['n']})"
        lines.append(f"| {row.get('phase')} | {row['attempts']} | {row['valid']} | {row['failed']} | {readiness} |")
    lines += [
        "",
        "| Fase | Tentativas | Válidas | Falhas | TTFT mediana (média ± DP) | E2E mediana (média ± DP) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["phase_summary"]:
        metric_cells = []
        for metric in ("ttft_s", "e2e_s"):
            summary = row["metrics"][metric]
            if not summary["n"]:
                metric_cells.append("ausente (n=0)")
                continue
            deviation = summary["stdev_sample"]
            deviation_text = "ausente" if deviation is None else f"{deviation:.4g}"
            metric_cells.append(
                f"{summary['median']:.4g} "
                f"({summary['mean']:.4g} ± {deviation_text}; n={summary['n']})"
            )
        lines.append(
            f"| {row.get('phase') or 'desconhecida'} | {row['attempts']} | "
            f"{row['valid']} | {row['failed']} | {metric_cells[0]} | "
            f"{metric_cells[1]} |"
        )
    lines += [
        "",
        "## Resumos",
        "",
        "| Condição | Contexto | Tentativas | Válidas | Falhas | Cobertura | TTFT mediana (média ± DP) | Decode mediana (média ± DP) | Efetiva mediana (média ± DP) | E2E mediana (média ± DP) | Prefill nativo (s) | Decode nativo (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["confirmation_by_condition_context"]:

        def fmt(metric):
            s = row["metrics"][metric]
            n = s["n"]
            if not n:
                return "ausente (n=0)"
            sd = "ausente" if s["stdev_sample"] is None else f"{s['stdev_sample']:.4g}"
            return f"{s['median']:.4g} ({s['mean']:.4g} ± {sd}; n={n})"

        coverage = (
            "ausente" if row["coverage"] is None else f"{100 * row['coverage']:.1f}%"
        )
        lines.append(
            f"| {row['condition']} | {row['context_bucket']} | {row['attempts']} | {row['valid']} | {row['failed']} | {coverage} | {fmt('ttft_s')} | {fmt('decode_tokens_s')} | {fmt('effective_tokens_s')} | {fmt('e2e_s')} | {fmt('server_prompt_s')} | {fmt('server_predicted_s')} |"
        )
    lines += [
        "",
        "## Diferenças pareadas",
        "",
        "Cada diferença B−A usa o mesmo prompt por bloco/contexto; a ordem AB/BA é balanceada. A tabela agrega diferenças válidas. CSV conserva as linhas pareadas individuais; pares inválidos não recebem diferença.",
        "",
        "| Bloco | Contexto | Par válido | Δ TTFT B−A (s) | Δ decode B−A (tokens/s) |",
        "|---:|---:|:---:|---:|---:|",
    ]
    for row in report["paired_confirmation_differences_B_minus_A"]:
        ttft = row["ttft_s_delta_B_minus_A"]
        decode = row["decode_tokens_s_delta_B_minus_A"]
        lines.append(
            f"| {row['block']} | {row['context_bucket']} | {'sim' if row['valid_pair'] else 'não'} | {ttft if ttft is not None else 'ausente'} | {decode if decode is not None else 'ausente'} |"
        )
    lines += [
        "",
        "Agregação dos deltas pareados válidos por contexto (média, mediana e desvio-padrão amostral):",
        "",
        "| Contexto | Pares válidos/tentados | Δ TTFT mediana (média ± DP), s | Δ decode mediana (média ± DP), tokens/s |",
        "|---:|---:|---:|---:|",
    ]
    for row in report["paired_confirmation_summary_by_context"]:

        def delta(metric):
            summary = row["metrics"][metric]
            if not summary["n"]:
                return "ausente (n=0)"
            deviation = (
                "ausente"
                if summary["stdev_sample"] is None
                else f"{summary['stdev_sample']:.4g}"
            )
            return (
                f"{summary['median']:.4g} "
                f"({summary['mean']:.4g} ± {deviation}; n={summary['n']})"
            )

        lines.append(
            f"| {row['context_bucket']} | {row['valid_pairs']}/{row['attempted_pairs']} | "
            f"{delta('ttft_s')} | {delta('decode_tokens_s')} |"
        )
    lines += [
        "",
        "## Telemetria",
        "",
        f"Amostras: {report['telemetry']['rows']}; são amostras do sampler, não perfis por token.",
        "",
        "Prefill/decode internos só aparecem quando os campos existem nos dados de origem; ausências permanecem explícitas.",
        "",
        f"Figuras geradas: {', '.join(report['figure_status']['generated']) or 'nenhuma'}. Itens sem dados: {', '.join(report['figure_status']['skipped']) or 'nenhum'}. A ausência de uma série não identifica um gargalo.",
        "",
    ]
    return "\n".join(lines)


def make_figures(report, output, campaign, confirmation_rows):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return {
            "matplotlib_available": False,
            "generated": [],
            "skipped": ["figuras de métricas", "telemetria; matplotlib ausente"],
        }
    all_rows = confirmation_rows
    contexts = sorted({row["context_bucket"] for row in all_rows})
    generated, skipped = [], []
    plots = (
        ("ttft_s", "TTFT observado no cliente (s)", "ttft-by-context.png"),
        (
            "decode_tokens_s",
            "Decode observado no cliente (tokens/s)",
            "decode-by-context.png",
        ),
        (
            "effective_tokens_s",
            "Taxa efetiva observada (tokens/s)",
            "effective-by-context.png",
        ),
    )
    for metric, ylabel, name in plots:
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        plotted = False
        for condition in ("A", "B"):
            means, deviations, observed_contexts = [], [], []
            for context in contexts:
                selected = [
                    row[metric]
                    for row in all_rows
                    if row.get("condition") == condition
                    and row.get("context_bucket") == context
                    and row.get("valid") is True
                    and isinstance(row.get(metric), (int, float))
                    and math.isfinite(row[metric])
                ]
                if not selected:
                    continue
                observed_contexts.append(context)
                means.append(statistics.mean(selected))
                deviations.append(
                    statistics.stdev(selected) if len(selected) > 1 else None
                )
            if observed_contexts:
                ax.plot(observed_contexts, means, marker="o", label=condition)
                for context, mean, deviation in zip(
                    observed_contexts, means, deviations
                ):
                    if deviation is not None:
                        ax.errorbar(
                            context,
                            mean,
                            yerr=deviation,
                            fmt="none",
                            capsize=3,
                            color="C0" if condition == "A" else "C1",
                        )
                plotted = True
        ax.set(xlabel="Tokens de conteúdo do prompt", ylabel=ylabel)
        ax.grid(True, alpha=0.25)
        if plotted:
            ax.legend(title="Condição")
            fig.tight_layout()
            fig.savefig(output / name, dpi=160)
            generated.append(name)
        else:
            skipped.append(name + ": sem valores medidos")
        plt.close(fig)

    for metric, ylabel, name in (
        ("ttft_s", "TTFT observado no cliente (s)", "ttft-boxplot.png"),
        (
            "decode_tokens_s",
            "Decode observado no cliente (tokens/s)",
            "decode-boxplot.png",
        ),
    ):
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        positions, data, labels, colors = [], [], [], []
        for context_index, context in enumerate(contexts):
            for condition_index, condition in enumerate(("A", "B")):
                values = [
                    row[metric]
                    for row in all_rows
                    if row.get("condition") == condition
                    and row.get("context_bucket") == context
                    and row.get("valid") is True
                    and isinstance(row.get(metric), (int, float))
                    and math.isfinite(row[metric])
                ]
                if values:
                    positions.append(context_index * 3 + condition_index + 1)
                    data.append(values)
                    labels.append(f"{context}\n{condition}")
                    colors.append("C0" if condition == "A" else "C1")
        if data:
            boxes = ax.boxplot(
                data, positions=positions, patch_artist=True, manage_ticks=False
            )
            for box, color in zip(boxes["boxes"], colors):
                box.set_facecolor(color)
                box.set_alpha(0.35)
            ax.set_xticks(positions, labels)
            ax.set_ylabel(ylabel)
            ax.set_xlabel("Tokens do prompt / condição")
            ax.grid(True, axis="y", alpha=0.25)
            fig.tight_layout()
            fig.savefig(output / name, dpi=160)
            generated.append(name)
        else:
            skipped.append(name + ": sem valores medidos")
        plt.close(fig)
    tele = report["telemetry"]
    if tele.get("available"):
        with (campaign / "telemetry.csv").open(newline="", encoding="utf-8") as f:
            raw = list(csv.DictReader(f))
        origin = next((float(r["monotonic_s"]) for r in raw
                       if r.get("monotonic_s") not in (None, "")), None)
        gpu_util_field = next((name for name in ("gpu_util_pct", "apple_gpu_device_util_pct")
                               if any(r.get(name) not in (None, "") for r in raw)), None)
        gpu_mem_field = next((name for name in ("gpu_memory_used_mib", "apple_gpu_alloc_system_memory_bytes")
                              if any(r.get(name) not in (None, "") for r in raw)), None)
        fig, axes = plt.subplots(3, 1, figsize=(9, 7.2), sharex=True)
        panel_specs = [
            ("cpu_util_pct", "CPU utilization (%)", 1.0),
            (gpu_util_field, "GPU utilization (%)", 1.0),
            (gpu_mem_field,
             "Apple GPU allocation\nshared system memory (MiB)" if gpu_mem_field == "apple_gpu_alloc_system_memory_bytes"
             else "GPU memory used (MiB)",
             1 / (1024 * 1024) if gpu_mem_field == "apple_gpu_alloc_system_memory_bytes" else 1.0),
        ]
        available_series = 0
        for ax, (field, ylabel, scale) in zip(axes, panel_specs):
            points = []
            if field and origin is not None:
                for row in raw:
                    try:
                        x = float(row["monotonic_s"]) - origin
                        y = float(row[field]) * scale
                        if math.isfinite(x) and math.isfinite(y):
                            points.append((x, y))
                    except (ValueError, TypeError, KeyError):
                        continue
            if points:
                xs, ys = zip(*points)
                ax.plot(xs, ys, linewidth=1.1)
                available_series += 1
            else:
                ax.text(.5, .5, "amostra ausente", transform=ax.transAxes, ha="center", va="center")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=.25)
        axes[-1].set_xlabel("Tempo relativo desde a primeira amostra (s)")
        fig.tight_layout()
        if available_series:
            fig.savefig(output / "telemetry-timeseries.png", dpi=160)
            generated.append("telemetry-timeseries.png")
        else:
            skipped.append("telemetry-timeseries.png: sem série temporal utilizável")
        plt.close(fig)
    else:
        skipped.append("telemetry-timeseries.png: telemetria ausente")
    return {"matplotlib_available": True, "generated": generated, "skipped": skipped}


def build(campaign, output):
    manifest, tuning, confirm = load_campaign(campaign)
    tuning = include_server_timings(tuning)
    confirm = include_server_timings(confirm)
    diagnostics = include_server_timings(read_jsonl(campaign / "diagnostics.jsonl"))
    first_response = include_server_timings(
        read_jsonl(campaign / "first-response.jsonl")
    )
    initial_warmup = include_server_timings(read_jsonl(campaign / "warmup.jsonl"))
    startup = read_jsonl(campaign / "startup.jsonl")
    startup_summary_rows = [{**row, "valid": row.get("success") is True} for row in startup]
    contexts = manifest["protocol"].get(
        "prompt_content_token_counts", manifest["protocol"].get("context_tokens")
    )
    for row in tuning + diagnostics + first_response + initial_warmup:
        context = row.get("context_bucket", row.get("content_tokens"))
        if context is not None and context not in contexts:
            raise ValueError(f"campaign row has context outside manifest: {context}")
    output.mkdir(parents=True, exist_ok=True)
    pairs = paired_differences(confirm)
    report = {
        "schema_version": 1,
        "source_campaign": str(campaign.resolve()),
        "campaign_id": manifest.get("campaign"),
        "campaign_type": manifest.get("campaign_type", "formal-p2"),
        "academic_result": manifest.get("campaign_type", "formal-p2")
        != "technical-smoke-validation-only",
        "manifest_complete": True,
        "sequential_single_request": True,
        "preflight": manifest.get("preflight", {}),
        "protocol": manifest.get("protocol", {}),
        "baseline_config": manifest.get("baseline_config"),
        "selected_config": manifest.get("selected_config"),
        "attempts": {"tuning": len(tuning), "confirmation": len(confirm)},
        "initialization_readiness_duration_s": next(
            (row.get("ready_latency_s") for row in startup
             if row.get("phase") == "baseline_startup" and row.get("success") is True), None),
        "startup_readiness_by_phase": summarize(startup_summary_rows, ("phase",)),
        "startup_attempts": {"observed": len(startup),
                             "successful": sum(row.get("success") is True for row in startup),
                             "failed": sum(row.get("success") is not True for row in startup)},
        "startup_first_response": summarize(
            first_response, ("phase", "content_tokens")
        ),
        "initial_warmup": summarize(initial_warmup, ("phase", "content_tokens")),
        "restart_diagnostics": summarize(
            diagnostics,
            ("phase", "condition", "block", "factor", "config_id", "content_tokens"),
        ),
        "phase_summary": summarize(
            first_response + initial_warmup + diagnostics, ("phase",)
        ),
        "restart_diagnostic_coverage": {
            "expected": expected_diagnostic_count(manifest),
            "observed": len(diagnostics),
            "valid": sum(row.get("valid") is True for row in diagnostics),
            "failed": sum(row.get("valid") is not True for row in diagnostics),
        },
        "tuning_by_block_factor_condition_context": summarize(
            tuning, ("block", "factor", "config_id", "condition", "context_bucket")
        ),
        "confirmation_by_condition_context": summarize(
            confirm, ("condition", "context_bucket")
        ),
        "paired_confirmation_differences_B_minus_A": pairs,
        "paired_confirmation_summary_by_context": paired_difference_summary(pairs),
        "telemetry": telemetry_summary(campaign / "telemetry.csv"),
    }
    native_fields = [
        m
        for m in ("server_prompt_s", "server_predicted_s")
        if any(
            isinstance(r.get(m), (int, float))
            for r in tuning + confirm + diagnostics + first_response + initial_warmup
        )
    ]
    report["native_server_prefill_decode_fields"] = native_fields
    report["native_server_prefill_decode_available"] = bool(native_fields)
    report["figure_status"] = make_figures(report, output, campaign, confirm)
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (output / "report.md").write_text(render_markdown(report), encoding="utf-8")
    request_rows = []
    for row in tuning + confirm:
        clean = {field: row.get(field) for field in REQUEST_CSV_FIELDS}
        config = row.get("config") if isinstance(row.get("config"), dict) else {}
        clean.update({key: config.get(key) for key in
                      ("layers", "threads", "batch", "ubatch", "flash_attention")})
        request_rows.append(clean)
    write_csv(output / "requests.csv", request_rows, REQUEST_CSV_FIELDS)
    write_csv(
        output / "paired-differences.csv",
        report["paired_confirmation_differences_B_minus_A"],
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        target = args.output or args.campaign / "report"
        report = build(args.campaign, target)
        print(
            f"report generated: {target.resolve()} ({report['attempts']['confirmation']} confirmation attempts)"
        )
        return 0
    except Exception as exc:
        print(f"p2 report failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
