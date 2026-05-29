"""Verbalized Sampling evaluation pipeline.

A small, functional, ports-&-adapters pipeline for evaluating reply-suggestion
prompting strategies. It is built around **two orthogonal ports**: an
:class:`~scripts.ports.LLMClient` (which model answers) and a
:class:`~scripts.ports.PromptingMode` (how it is prompted -- direct, sequence,
or verbalized sampling). For a received message it produces one arm of
suggestions per mode and persists them with the input that produced them.

    from scripts import build_client, build_modes, run_pipeline, save_result, PipelineInput

    client = build_client("echo")
    result = run_pipeline(client, PipelineInput(message="oi, tudo bem?"))
    save_result(result)
"""

from .domain import (
    ArmResult,
    ExperimentConfig,
    Generation,
    GenerationParams,
    LLMRequest,
    LLMResponse,
    Message,
    PipelineInput,
    Role,
    Suggestion,
    as_generation,
)
from .ports import LLMClient, PromptingMode
from .prompting import (
    DEFAULT_SYSTEM_PROMPT,
    build_direct_messages,
    build_sequence_messages,
    build_vs_messages,
    parse_direct,
    parse_sequence,
    parse_vs,
    resolve_system,
)
from .modes import direct_mode, sequence_mode, verbalized_sampling_mode
from .pipeline import PipelineResult, run_pipeline
from .storage import (
    DatasetItem,
    load_dataset,
    load_input,
    result_to_dict,
    save_result,
)
from .config import build_client, build_modes, list_modes, list_providers

# NOTE: metrics/evaluation are intentionally NOT imported here. They depend on
# optional, heavy packages (nltk, transformers, torch); importing them lazily
# keeps `import scripts` working on the standard library alone. Use them via
# `from scripts.evaluation import ...` / `from scripts.metrics import ...`.

__all__ = [
    # domain
    "Role",
    "Message",
    "GenerationParams",
    "LLMRequest",
    "LLMResponse",
    "ExperimentConfig",
    "PipelineInput",
    "Suggestion",
    "Generation",
    "ArmResult",
    "as_generation",
    # ports
    "LLMClient",
    "PromptingMode",
    # prompting
    "DEFAULT_SYSTEM_PROMPT",
    "resolve_system",
    "build_direct_messages",
    "build_sequence_messages",
    "build_vs_messages",
    "parse_direct",
    "parse_sequence",
    "parse_vs",
    # modes
    "direct_mode",
    "sequence_mode",
    "verbalized_sampling_mode",
    # pipeline
    "PipelineResult",
    "run_pipeline",
    # storage
    "result_to_dict",
    "save_result",
    "load_input",
    "load_dataset",
    "DatasetItem",
    # config
    "build_client",
    "build_modes",
    "list_providers",
    "list_modes",
]
