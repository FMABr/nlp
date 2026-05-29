"""Automatic evaluation: augment saved result files with the automatic metrics.

This step is deliberately decoupled from generation so results can be
(re)evaluated at any time. It computes, per arm, the set-level metrics (Jaccard,
Distinct-1/2, Self-BLEU, mean perplexity) and the per-suggestion metrics
(Self-BLEU, perplexity), then merges them into the result JSON -- along with the
evaluation provenance -- without disturbing any human-reported scores present.

All four automatic metrics always run with the same pinned libraries; there is
deliberately no way to skip one, so every result is comparable.

Run as::

    python -m scripts.evaluation                       # evaluate everything in results/
    python -m scripts.evaluation results/run_*/        # specific files/dirs
    python -m scripts.evaluation --perplexity-model gpt2
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from .metrics.fluency import DEFAULT_PERPLEXITY_MODEL, perplexity
from .metrics.lexical import distinct_n, jaccard_similarity, self_bleu
from .metrics.manual import empty_manual_scores
from .provenance import evaluation_provenance
from .storage import find_result_files, load_result_dict, save_result_dict


@dataclass(frozen=True)
class ArmMetrics:
    """Set-level automatic metrics for one arm's suggestions."""

    jaccard: float | None
    self_bleu: float | None
    distinct_1: float | None
    distinct_2: float | None
    perplexity: float | None


def evaluate_texts(
    texts: list[str],
    *,
    perplexity_model: str = DEFAULT_PERPLEXITY_MODEL,
) -> tuple[ArmMetrics, list[dict[str, float | None]]]:
    """Compute arm-level and per-suggestion automatic metrics for ``texts``."""
    sb_mean, sb_per = self_bleu(texts)
    ppl_mean, ppl_per = perplexity(texts, perplexity_model)

    arm = ArmMetrics(
        jaccard=jaccard_similarity(texts),
        self_bleu=sb_mean,
        distinct_1=distinct_n(texts, 1),
        distinct_2=distinct_n(texts, 2),
        perplexity=ppl_mean,
    )
    per_suggestion = [
        {"self_bleu": sb_per[i], "perplexity": ppl_per[i]} for i in range(len(texts))
    ]
    return arm, per_suggestion


def augment_result_dict(
    data: dict,
    *,
    perplexity_model: str = DEFAULT_PERPLEXITY_MODEL,
) -> dict:
    """Merge automatic metrics (and evaluation provenance) into a result dict.

    Mutates and returns ``data``. Existing human-reported (``manual``) scores are
    preserved; a fresh, empty manual record is seeded on any suggestion lacking
    one.
    """
    for arm in data.get("arms", {}).values():
        suggestions = arm.get("suggestions", [])
        texts = [s.get("text", "") for s in suggestions]
        arm_metrics, per_suggestion = evaluate_texts(
            texts, perplexity_model=perplexity_model
        )
        arm["metrics"] = asdict(arm_metrics)
        for suggestion, auto in zip(suggestions, per_suggestion):
            suggestion.setdefault("metrics", {}).update(auto)
            suggestion.setdefault("manual", empty_manual_scores())
    data["evaluation"] = evaluation_provenance(perplexity_model)
    return data


def evaluate_file(
    path: Path | str,
    *,
    perplexity_model: str = DEFAULT_PERPLEXITY_MODEL,
) -> Path:
    """Load a result file, augment it with automatic metrics, and save it back."""
    path = Path(path)
    data = load_result_dict(path)
    augment_result_dict(data, perplexity_model=perplexity_model)
    return save_result_dict(data, path.parent, stem=path.stem)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.evaluation",
        description="Compute automatic metrics over generated result files.",
    )
    parser.add_argument(
        "paths", nargs="*", type=Path,
        help="Result files or directories (default: everything under results/).",
    )
    parser.add_argument(
        "--perplexity-model", default=DEFAULT_PERPLEXITY_MODEL,
        help=f"Reference causal LM for perplexity (default: {DEFAULT_PERPLEXITY_MODEL}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    files = find_result_files(args.paths or None)
    if not files:
        print("No result files found.", file=sys.stderr)
        return 1

    for path in files:
        evaluate_file(path, perplexity_model=args.perplexity_model)
        print(f"evaluated {path}")
    print(f"\nDone: {len(files)} file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
