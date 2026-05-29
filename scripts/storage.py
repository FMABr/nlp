"""Persistence -- results to ``results/``, inputs and dataset from ``data/``.

Each run is written as a single self-contained JSON file that embeds the input
that produced it, so results remain reproducible and auditable without having to
cross-reference a separate inputs file.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .domain import ArmResult, ExperimentConfig, GenerationParams, PipelineInput
from .pipeline import PipelineResult
from .prompting import resolve_system
from .provenance import generation_provenance

# Resolve project-relative directories from this file's location so the pipeline
# works regardless of the current working directory.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = _PROJECT_ROOT / "results"
DATA_DIR = _PROJECT_ROOT / "data"

# Name of the aggregate summary artifact written into results/ (see scripts.summary).
SUMMARY_FILENAME = "summary.json"


# --------------------------------------------------------------------------- #
# Serialisation
# --------------------------------------------------------------------------- #


def _arm_to_dict(arm: ArmResult) -> dict:
    return {
        "method": arm.method,
        "suggestions": [
            {"text": s.text, "probability": s.probability} for s in arm.suggestions
        ],
        "generations": [
            {"text": g.text, "model": g.model, "provider": g.provider, "usage": _usage(g.usage)}
            for g in arm.generations
        ],
    }


def _usage(usage: object) -> dict | None:
    return dict(usage) if usage else None  # type: ignore[arg-type]


def result_to_dict(result: PipelineResult) -> dict:
    """Convert a :class:`PipelineResult` into a JSON-serialisable dict."""
    return {
        "id": result.id,
        "created_at": result.created_at,
        "provider": result.provider,
        "model": result.model,
        "provenance": generation_provenance(result.provider),
        "input": {
            "message": result.input.message,
            "category": result.input.category,
            "message_id": result.input.message_id,
            "system": resolve_system(result.input.system),
            "params": asdict(result.input.params),
            "config": asdict(result.input.config),
        },
        "arms": {arm.method: _arm_to_dict(arm) for arm in result.arms},
    }


def _sanitize(stem: str) -> str:
    """Make a string safe to use as a filename component."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-") or "result"


def save_result_dict(
    data: dict,
    results_dir: Path | str = RESULTS_DIR,
    stem: str | None = None,
) -> Path:
    """Write a result dict to ``results_dir`` and return the file path.

    When ``stem`` is given (e.g. a message id) it is used as the filename;
    otherwise the dict's UTC timestamp plus its short id is used, so results
    sort chronologically and never collide.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    if stem is None:
        compact = re.sub(r"[:\-.]", "", data.get("created_at", ""))
        stem = f"{compact}_{data.get('id', '')[:8]}"
    path = results_dir / f"{_sanitize(stem)}.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def save_result(
    result: PipelineResult,
    results_dir: Path | str = RESULTS_DIR,
    stem: str | None = None,
) -> Path:
    """Serialise ``result`` and write it; see :func:`save_result_dict`."""
    return save_result_dict(result_to_dict(result), results_dir, stem)


def load_result_dict(path: Path | str) -> dict:
    """Load a previously-saved result file as a plain dict."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


# Aggregate artifacts written into results/ that are NOT per-message results.
_NON_RESULT_NAMES = {SUMMARY_FILENAME}


def find_result_files(paths: object = None) -> list[Path]:
    """Resolve ``paths`` (files and/or directories) to a sorted list of result files.

    Directories are searched recursively for ``*.json``. ``None`` defaults to
    everything under ``results/``. The aggregate ``summary.json`` artifact is
    excluded so it is never mistaken for a per-message result.
    """
    from collections.abc import Iterable

    candidates = list(paths) if isinstance(paths, Iterable) and not isinstance(paths, (str, Path)) else None
    if not candidates:
        candidates = [RESULTS_DIR]

    found: list[Path] = []
    for entry in candidates:
        entry = Path(entry)
        if entry.is_dir():
            found.extend(entry.rglob("*.json"))
        elif entry.is_file():
            found.append(entry)
    return sorted(p for p in set(found) if p.name not in _NON_RESULT_NAMES)


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #


def _input_from_dict(data: dict) -> PipelineInput:
    return PipelineInput(
        message=data["message"],
        category=data.get("category"),
        message_id=data.get("id") or data.get("message_id"),
        system=data.get("system"),
        params=GenerationParams(**data.get("params", {})),
        config=ExperimentConfig(**data.get("config", {})),
    )


def load_input(path: Path | str) -> PipelineInput:
    """Load a single :class:`PipelineInput` from a JSON file in ``data/``.

    The file may specify any subset of fields (``message`` is required), or be a
    bare string containing just the message.
    """
    raw = Path(path).read_text(encoding="utf-8").strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return PipelineInput(message=raw)
    if isinstance(data, str):
        return PipelineInput(message=data)
    return _input_from_dict(data)


@dataclass(frozen=True)
class DatasetItem:
    """One evaluation message: its id, category and text."""

    id: str
    category: str
    text: str


def load_dataset(path: Path | str) -> tuple[DatasetItem, ...]:
    """Load the evaluation dataset (a JSON array of ``{id, category, text}``)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(
        DatasetItem(id=str(item["id"]), category=str(item["category"]), text=str(item["text"]))
        for item in data
    )
