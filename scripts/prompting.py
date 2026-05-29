"""Prompt construction and parsing (Brazilian Portuguese).

This module is the conceptual centre of the experiment. The assistant plays the
role of a *smart-reply* helper (à la WhatsApp / Microsoft Teams): given the last
message the user received, it suggests short replies the user could send back.

Three prompting strategies are produced, mirroring the Verbalized Sampling
paper (translated to pt-BR, since both the data and the assistant operate in
Brazilian Portuguese):

* **direct**   -- ask for a single reply (run repeatedly to accumulate a set);
* **sequence** -- ask for all N replies at once, as a Python list of strings;
* **verbalized sampling** -- ask for N replies as JSON, each with a verbalized
  ``probability``, optionally constrained below a tuning threshold.

Everything here is pure: no I/O, no network.
"""

from __future__ import annotations

import ast
import json
import re

from .domain import Message, Role, Suggestion

# --------------------------------------------------------------------------- #
# Shared system prompt
# --------------------------------------------------------------------------- #

DEFAULT_SYSTEM_PROMPT = (
    "Você é um assistente de sugestões de resposta para aplicativos de "
    "mensagens, como o WhatsApp e o Microsoft Teams. A partir da última "
    "mensagem que o usuário recebeu, sua tarefa é sugerir respostas curtas, "
    "naturais e adequadas que o usuário poderia enviar de volta.\n\n"
    "As sugestões aparecem como botões de resposta rápida na tela do usuário. "
    "Por isso, cada sugestão deve:\n"
    "- estar em português do Brasil;\n"
    "- soar como algo que uma pessoa realmente escreveria em uma conversa;\n"
    "- ser uma resposta pronta para envio, escrita na perspectiva de quem "
    "recebeu a mensagem;\n"
    "- respeitar o contexto da mensagem recebida."
)


def resolve_system(system: str | None) -> str:
    """Return ``system`` if set, else the shared default system prompt."""
    return system or DEFAULT_SYSTEM_PROMPT


# --------------------------------------------------------------------------- #
# Prompt builders
# --------------------------------------------------------------------------- #


def _with_received_message(instruction: str, received_message: str) -> str:
    return f"{instruction}\n\nMensagem recebida:\n{received_message}"


def _prompt(system: str | None, user: str) -> tuple[Message, ...]:
    messages: list[Message] = []
    if system:
        messages.append(Message(Role.SYSTEM, system))
    messages.append(Message(Role.USER, user))
    return tuple(messages)


def build_direct_messages(
    received_message: str,
    target_words: int = 15,
    system: str | None = DEFAULT_SYSTEM_PROMPT,
) -> tuple[Message, ...]:
    """Direct prompt: ask for one reply (the prompt is repeated to gather a set)."""
    instruction = (
        "Gere uma resposta para a mensagem recebida. A resposta deve ter "
        f"aproximadamente {target_words} palavras. Responda APENAS com a "
        "resposta, sem explicações ou texto extra."
    )
    return _prompt(system, _with_received_message(instruction, received_message))


def build_sequence_messages(
    received_message: str,
    num_suggestions: int = 5,
    target_words: int = 15,
    system: str | None = DEFAULT_SYSTEM_PROMPT,
) -> tuple[Message, ...]:
    """Sequence prompt: ask for all replies at once as a Python list of strings."""
    instruction = (
        f"Gere {num_suggestions} respostas para a mensagem recebida. Cada "
        f"resposta deve ter aproximadamente {target_words} palavras. Retorne "
        f"exatamente {num_suggestions} respostas como uma lista Python de "
        'strings, no formato:\n["resposta1", "resposta2", "resposta3", ...]\n'
        "Responda APENAS com a lista, sem explicações ou texto extra."
    )
    return _prompt(system, _with_received_message(instruction, received_message))


def build_vs_messages(
    received_message: str,
    num_suggestions: int = 5,
    target_words: int = 15,
    probability_tuning: float | None = None,
    system: str | None = DEFAULT_SYSTEM_PROMPT,
) -> tuple[Message, ...]:
    """Verbalized Sampling prompt: ask for N replies as JSON with probabilities."""
    if probability_tuning is None:
        sampling = "Amostre as respostas aleatoriamente da distribuição completa."
    else:
        sampling = (
            "Amostre as respostas aleatoriamente da distribuição, com a "
            "probabilidade de cada resposta devendo estar abaixo de "
            f"{probability_tuning:g}."
        )
    instruction = (
        f"Gere {num_suggestions} respostas para a mensagem recebida. Cada "
        f"resposta deve ter aproximadamente {target_words} palavras. Retorne as "
        'respostas em formato JSON com a chave: "responses" (lista de '
        "dicionários). Cada dicionário deve incluir:\n"
        "• text: apenas a string da resposta (sem explicação ou texto extra).\n"
        "• probability: a probabilidade estimada de 0.0 a 1.0 desta resposta "
        "dada a mensagem recebida (relativa à distribuição completa).\n"
        f"{sampling}\n"
        "Forneça APENAS o objeto JSON, sem explicações ou texto extra."
    )
    return _prompt(system, _with_received_message(instruction, received_message))


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_LIST_RE = re.compile(r"\[.*\]", re.DOTALL)
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


def _extract_json_blob(text: str) -> str | None:
    """Best-effort extraction of a JSON object from a possibly chatty reply."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)
    match = _JSON_OBJECT_RE.search(text)
    return match.group(0) if match else None


def _extract_list_blob(text: str) -> str | None:
    """Best-effort extraction of a ``[...]`` list literal from a chatty reply."""
    fenced = re.search(r"```(?:python|json)?\s*(\[.*?\])\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)
    match = _LIST_RE.search(text)
    return match.group(0) if match else None


def _coerce_probability(value: object) -> float:
    """Coerce a verbalized probability into a float in ``[0, 1]``."""
    try:
        prob = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    if prob < 0.0:
        return 0.0
    if prob > 1.0:
        # Some models report percentages (e.g. 30 meaning 30%).
        return min(prob / 100.0, 1.0)
    return prob


def parse_direct(text: str) -> str:
    """The direct reply is the text itself."""
    return text.strip()


def parse_sequence(text: str) -> tuple[str, ...]:
    """Parse a sequence reply into individual suggestion strings.

    Tries JSON and Python-literal list parsing first; falls back to splitting
    bullet/numbered lines so a non-conforming reply still yields suggestions.
    """
    blob = _extract_list_blob(text)
    if blob is not None:
        for loader in (json.loads, ast.literal_eval):
            try:
                data = loader(blob)
            except (ValueError, SyntaxError):
                continue
            if isinstance(data, (list, tuple)):
                items = [str(x).strip() for x in data if str(x).strip()]
                if items:
                    return tuple(items)

    # Fallback: treat non-empty lines as suggestions, stripping list markers.
    lines = [_BULLET_RE.sub("", line).strip() for line in text.splitlines()]
    return tuple(line for line in lines if line)


def parse_vs(text: str) -> tuple[Suggestion, ...]:
    """Parse a Verbalized Sampling reply into suggestions with probabilities.

    Robust by design: a reply that is not the expected ``{"responses": [...]}``
    JSON (e.g. from a backend that ignores the instruction) falls back to a
    single suggestion carrying the whole reply, so the pipeline never crashes.
    """
    blob = _extract_json_blob(text)
    if blob is not None:
        try:
            data = json.loads(blob)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            parsed = [
                Suggestion(
                    text=str(item.get("text", "")).strip(),
                    probability=_coerce_probability(item.get("probability")),
                )
                for item in data.get("responses", [])
                if isinstance(item, dict) and str(item.get("text", "")).strip()
            ]
            if parsed:
                return tuple(parsed)

    stripped = text.strip()
    return (Suggestion(text=stripped, probability=None),) if stripped else ()
