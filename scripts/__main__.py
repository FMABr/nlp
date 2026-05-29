"""Command-line entrypoint.

Run with::

    # Single message, all prompting modes, dependency-free echo backend:
    python -m scripts --message "oi, consegue me buscar hoje depois da aula?"

    # A single saved input, against a real backend, only some modes:
    python -m scripts --input data/example.json --provider openai --mode direct --mode sequence

    # Sweep the whole evaluation dataset (32 messages, 8 categories):
    python -m scripts --dataset data/messages.json --provider openai

    python -m scripts --list-providers --list-modes

By default it uses the ``echo`` provider so the pipeline can be exercised
end-to-end with no API key.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from .adapters.rate_limit import with_rate_limit
from .config import build_client, build_modes, list_modes, list_providers
from .domain import ExperimentConfig, GenerationParams, PipelineInput
from .pipeline import PipelineResult, run_pipeline
from .ports import LLMClient, PromptingMode
from .storage import RESULTS_DIR, _sanitize, load_dataset, load_input, save_result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts",
        description="Evaluate reply-suggestion prompting modes (direct / sequence / "
        "verbalized sampling) against a chosen LLM backend.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--message", "-m", help="A single received message to react to.")
    source.add_argument(
        "--input", "-i", type=Path, help="Path to a single JSON input file in data/."
    )
    source.add_argument(
        "--dataset", "-d", type=Path, help="Path to a JSON dataset to sweep (e.g. data/messages.json)."
    )

    parser.add_argument(
        "--provider", "-p", default="echo",
        help=f"LLM provider: {', '.join(list_providers())} (default: echo).",
    )
    parser.add_argument("--model", help="Override the provider's model name.")
    parser.add_argument("--system", help="Override the shared system prompt.")
    parser.add_argument(
        "--mode", action="append", choices=list(list_modes()), dest="modes",
        help="Prompting mode(s) to run; repeatable. Default: all modes.",
    )

    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=None)

    parser.add_argument(
        "--num-suggestions", "-n", type=int, default=5,
        help="Suggestions to produce per message (default: 5).",
    )
    parser.add_argument(
        "--target-words", type=int, default=15,
        help="Approximate length of each suggestion, in words (default: 15).",
    )
    parser.add_argument(
        "--probability-tuning", type=float, default=None,
        help="Verbalized Sampling probability ceiling (lower => more diverse).",
    )

    parser.add_argument(
        "--min-interval", type=float, default=0.0,
        help="Minimum seconds between LLM calls, to respect provider rate limits "
        "(default: 0, i.e. no spacing -- recommended only for the echo backend).",
    )
    parser.add_argument(
        "--max-retries", type=int, default=5,
        help="Retries per call on rate-limit/5xx errors, with backoff (default: 5).",
    )
    parser.add_argument(
        "--run-label", help="Label for the dataset run directory (e.g. the model name)."
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Reuse the latest matching --run-label directory and skip messages "
        "already saved there (re-run the same command to finish a partial sweep).",
    )

    parser.add_argument("--no-save", action="store_true", help="Do not write results to disk.")
    parser.add_argument("--list-providers", action="store_true", help="List providers and exit.")
    parser.add_argument("--list-modes", action="store_true", help="List prompting modes and exit.")
    return parser


def _sanitize_label(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", label).strip("-")


def _config_from_args(args: argparse.Namespace) -> tuple[GenerationParams, ExperimentConfig]:
    params = GenerationParams(
        temperature=args.temperature, max_tokens=args.max_tokens, seed=args.seed
    )
    config = ExperimentConfig(
        num_suggestions=args.num_suggestions,
        target_words=args.target_words,
        probability_tuning=args.probability_tuning,
    )
    return params, config


def _print_result(result: PipelineResult) -> None:
    print(f"# Run {result.id[:8]}  ({result.provider}/{result.model})")
    msg = result.input
    label = f"  [{msg.category} {msg.message_id}]" if msg.category else ""
    print(f"Received: {msg.message}{label}\n")
    for arm in result.arms:
        print(f"## {arm.method}  ({len(arm.suggestions)} suggestions)")
        for i, s in enumerate(arm.suggestions, 1):
            prob = f" (p={s.probability:.2f})" if s.probability is not None else ""
            print(f"  {i}.{prob} {s.text}")
        print()


def _run_single(
    client: LLMClient,
    pipeline_input: PipelineInput,
    modes: tuple[PromptingMode, ...],
    save: bool,
) -> None:
    result = run_pipeline(client, pipeline_input, modes)
    _print_result(result)
    if save:
        print(f"Saved -> {save_result(result)}")


def _run_dataset(
    client: LLMClient,
    args: argparse.Namespace,
    modes: tuple[PromptingMode, ...],
) -> None:
    items = load_dataset(args.dataset)
    params, config = _config_from_args(args)
    suffix = f"_{_sanitize_label(args.run_label)}" if args.run_label else ""

    # --resume reuses the latest matching run directory (so re-running the same
    # command continues where it stopped); otherwise a fresh timestamped dir.
    existing = sorted(RESULTS_DIR.glob(f"run_*{suffix}")) if suffix else []
    if args.resume and existing:
        run_dir = existing[-1]
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = RESULTS_DIR / f"run_{stamp}{suffix}"
    print(f"Sweeping {len(items)} messages -> {run_dir}\n")

    failures: list[str] = []
    for item in items:
        stem = f"{item.category}_{item.id}"
        target = run_dir / f"{_sanitize(stem)}.json"
        if args.resume and target.exists():
            print(f"  [skip] {item.category} {item.id} (já existe)")
            continue
        pipeline_input = PipelineInput(
            message=item.text,
            category=item.category,
            message_id=item.id,
            system=args.system,
            params=params,
            config=config,
        )
        # Continue past per-message failures (e.g. a persistent rate limit) so a
        # single bad message never discards the rest of the sweep.
        try:
            result = run_pipeline(client, pipeline_input, modes)
        except Exception as exc:  # noqa: BLE001
            failures.append(stem)
            print(f"  [FALHA] {item.category} {item.id}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        path = save_result(result, run_dir, stem=stem)
        print(f"  [{item.category} {item.id}] -> {path.name}")

    if failures:
        print(
            f"\n{len(failures)} mensagem(ns) falharam: {', '.join(failures)}\n"
            f"Reexecute o mesmo comando com --resume para tentar apenas as que faltam.",
            file=sys.stderr,
        )


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.list_providers or args.list_modes:
        if args.list_providers:
            print("Providers:", ", ".join(list_providers()))
        if args.list_modes:
            print("Modes:", ", ".join(list_modes()))
        return 0

    if not (args.message or args.input or args.dataset):
        print("error: one of --message, --input or --dataset is required.", file=sys.stderr)
        return 2

    client = build_client(args.provider, **({"model": args.model} if args.model else {}))
    client = with_rate_limit(
        client, min_interval=args.min_interval, max_retries=args.max_retries
    )
    modes = build_modes(args.modes)

    if args.dataset:
        _run_dataset(client, args, modes)
        return 0

    if args.input:
        base = load_input(args.input)
        pipeline_input = PipelineInput(
            message=base.message,
            category=base.category,
            message_id=base.message_id,
            system=args.system or base.system,
            params=base.params,
            config=base.config,
        )
    else:
        params, config = _config_from_args(args)
        pipeline_input = PipelineInput(
            message=args.message, system=args.system, params=params, config=config
        )

    _run_single(client, pipeline_input, modes, save=not args.no_save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
