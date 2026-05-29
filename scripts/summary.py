"""Aggregate evaluated results into a saved cross-model / cross-mode summary.

Reads the per-message result files (already augmented with automatic metrics by
:mod:`scripts.evaluation`, and optionally with human-reported ``manual`` scores
from the UI) and produces, per model and per prompting mode, the mean of every
metric over the dataset. The summary is written to ``results/`` as both a
machine-readable ``summary.json`` and a human-readable ``summary.md`` table, so
the experiment's headline numbers are a saved, regenerable artifact.

Run as::

    python -m scripts.summary                 # summarise everything under results/
    python -m scripts.summary results/run_*/  # specific runs
    python -m scripts.summary --out results/summary.json
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

from .metrics.manual import MANUAL_KEYS
from .provenance import now_iso
from .storage import RESULTS_DIR, SUMMARY_FILENAME, find_result_files, load_result_dict

_AUTO_KEYS = ("jaccard", "self_bleu", "distinct_1", "distinct_2", "perplexity")


def _mean(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return st.fmean(present) if present else None


def summarize(paths: object = None) -> dict:
    """Aggregate result files into a nested ``{model: {mode: metrics}}`` summary."""
    files = find_result_files(paths)
    # model -> mode -> {auto_key/manual_key: [values...]}, plus bookkeeping
    acc: dict[str, dict] = {}
    for path in files:
        data = load_result_dict(path)
        model = data.get("model", "unknown")
        per_model = acc.setdefault(
            model,
            {"runs": set(), "messages": set(), "modes": {}},
        )
        per_model["runs"].add(path.parent.name)
        per_model["messages"].add(data.get("input", {}).get("message_id"))
        for mode, arm in data.get("arms", {}).items():
            bucket = per_model["modes"].setdefault(
                mode,
                {**{k: [] for k in _AUTO_KEYS}, **{k: [] for k in MANUAL_KEYS}, "rated": 0, "n_arms": 0},
            )
            bucket["n_arms"] += 1
            arm_metrics = arm.get("metrics", {})
            for k in _AUTO_KEYS:
                bucket[k].append(arm_metrics.get(k))
            for sug in arm.get("suggestions", []):
                manual = sug.get("manual") or {}
                if any(manual.get(k) is not None for k in MANUAL_KEYS):
                    bucket["rated"] += 1
                for k in MANUAL_KEYS:
                    bucket[k].append(manual.get(k))

    models = {}
    for model, per_model in sorted(acc.items()):
        modes = {}
        for mode, bucket in per_model["modes"].items():
            modes[mode] = {
                "messages": bucket["n_arms"],
                "automatic": {k: _mean(bucket[k]) for k in _AUTO_KEYS},
                "manual": {k: _mean(bucket[k]) for k in MANUAL_KEYS},
                "rated_suggestions": bucket["rated"],
            }
        models[model] = {
            "runs": sorted(per_model["runs"]),
            "messages": len([m for m in per_model["messages"] if m is not None]),
            "modes": modes,
        }

    return {
        "generated_at": now_iso(),
        "files": len(files),
        "metrics": {"automatic": list(_AUTO_KEYS), "manual": list(MANUAL_KEYS)},
        "models": models,
    }


def _fmt(value: float | None, places: int) -> str:
    return "—" if value is None else f"{value:.{places}f}"


def to_markdown(summary: dict) -> str:
    """Render the summary as Markdown tables (one block per model)."""
    lines = [
        "# Resumo da avaliação — Verbalized Sampling",
        "",
        f"Gerado em {summary['generated_at']} a partir de {summary['files']} arquivos.",
        "",
        "Jaccard e Self-BLEU menores = mais diversidade; Distinct-1/2 maiores = "
        "mais diversidade; perplexidade menor = mais fluência. Métricas manuais "
        "(1–5) maiores = melhores.",
        "",
    ]
    for model, info in summary["models"].items():
        lines += [f"## {model}", "", f"Mensagens: {info['messages']} · runs: {', '.join(info['runs'])}", ""]
        lines += [
            "| modo | Jaccard | Self-BLEU | Distinct-1 | Distinct-2 | Perplexidade | Util. | Coer. | Fidel. | Adeq. | (avaliadas) |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for mode, m in info["modes"].items():
            a, man = m["automatic"], m["manual"]
            lines.append(
                f"| {mode} | {_fmt(a['jaccard'],3)} | {_fmt(a['self_bleu'],3)} | "
                f"{_fmt(a['distinct_1'],3)} | {_fmt(a['distinct_2'],3)} | {_fmt(a['perplexity'],1)} | "
                f"{_fmt(man['usefulness'],2)} | {_fmt(man['coherence'],2)} | "
                f"{_fmt(man['faithfulness'],2)} | {_fmt(man['appropriateness'],2)} | {m['rated_suggestions']} |"
            )
        lines.append("")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.summary",
        description="Aggregate evaluated results into results/summary.json and summary.md.",
    )
    parser.add_argument("paths", nargs="*", type=Path, help="Result files/dirs (default: results/).")
    parser.add_argument(
        "--out", type=Path, default=RESULTS_DIR / SUMMARY_FILENAME,
        help="Path for the JSON summary (the .md sibling is written alongside).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    summary = summarize(args.paths or None)
    if not summary["models"]:
        print("No evaluated results found.")
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    md = out.with_suffix(".md")
    md.write_text(to_markdown(summary), encoding="utf-8")
    print(f"Wrote {out}")
    print(f"Wrote {md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
