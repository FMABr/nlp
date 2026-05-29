"""Streamlit UI for the human-reported (manual) metrics.

Launch with::

    streamlit run scripts/ui.py

It lists the generated result files, shows the original message and its category,
then renders each suggestion with a 1-5 slider for every manual metric
(usefulness, coherence, faithfulness, appropriateness). Saving writes the scores
back into the result JSON under each suggestion's ``manual`` key, leaving the
automatically-computed metrics untouched.
"""

from __future__ import annotations

import sys
from pathlib import Path

# `streamlit run scripts/ui.py` executes this file as a top-level script, so it
# puts scripts/ (not the project root) on sys.path and the `scripts` package is
# not importable. Add the project root so the package imports below resolve.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st
import streamlit.components.v1 as components

from scripts.metrics.manual import (
    MANUAL_METRICS,
    MANUAL_SCALE_MAX,
    MANUAL_SCALE_MIN,
    empty_manual_scores,
)
from scripts.storage import (
    RESULTS_DIR,
    find_result_files,
    load_result_dict,
    save_result_dict,
)


def _slider_key(path: Path, method: str, index: int, metric_key: str) -> str:
    return f"{path}|{method}|{index}|{metric_key}"


def _scroll_to_top() -> None:
    """Scroll the parent Streamlit page back to the top (after advancing files)."""
    components.html(
        """
        <script>
            const doc = window.parent.document;
            for (const sel of ['section.main', '[data-testid="stMain"]',
                               '[data-testid="stAppViewContainer"]']) {
                const el = doc.querySelector(sel);
                if (el) { try { el.scrollTo(0, 0); } catch (e) {} }
            }
            window.parent.scrollTo(0, 0);
        </script>
        """,
        height=0,
    )


def _scored_count(data: dict) -> tuple[int, int]:
    """Return (number of fully-scored suggestions, total suggestions)."""
    total = scored = 0
    for arm in data.get("arms", {}).values():
        for suggestion in arm.get("suggestions", []):
            total += 1
            manual = suggestion.get("manual") or {}
            if all(manual.get(m.key) is not None for m in MANUAL_METRICS):
                scored += 1
    return scored, total


def _render_suggestion(path: Path, method: str, index: int, suggestion: dict, blind: bool) -> None:
    st.markdown(f"> {suggestion.get('text', '').strip() or '*(vazio)*'}")

    auto = suggestion.get("metrics") or {}
    chips = []
    if auto.get("perplexity") is not None:
        chips.append(f"perplexidade {auto['perplexity']:.1f}")
    if auto.get("self_bleu") is not None:
        chips.append(f"self-BLEU {auto['self_bleu']:.3f}")
    if suggestion.get("probability") is not None:
        chips.append(f"p={suggestion['probability']:.2f}")
    if chips and not blind:
        st.caption(" · ".join(chips))

    manual = suggestion.get("manual") or empty_manual_scores()
    columns = st.columns(len(MANUAL_METRICS))
    for column, metric in zip(columns, MANUAL_METRICS):
        current = manual.get(metric.key)
        column.slider(
            metric.label,
            min_value=MANUAL_SCALE_MIN,
            max_value=MANUAL_SCALE_MAX,
            value=int(current) if current is not None else metric.default,
            help=metric.help,
            key=_slider_key(path, method, index, metric.key),
        )


def _collect_and_save(path: Path, data: dict) -> None:
    for method, arm in data.get("arms", {}).items():
        for index, suggestion in enumerate(arm.get("suggestions", [])):
            scores = {
                metric.key: int(st.session_state[_slider_key(path, method, index, metric.key)])
                for metric in MANUAL_METRICS
            }
            suggestion["manual"] = scores
    save_result_dict(data, path.parent, stem=path.stem)


def main() -> None:
    st.set_page_config(page_title="Avaliação manual — Verbalized Sampling", layout="wide")
    st.title("Avaliação manual das sugestões")

    # Toast carried over from a save on the previous run.
    toast = st.session_state.pop("_saved_toast", None)
    if toast:
        st.toast(toast, icon="💾")

    with st.sidebar:
        st.header("Arquivos")
        root = Path(st.text_input("Pasta de resultados", value=str(RESULTS_DIR)))
        files = find_result_files([root])
        if not files:
            st.warning("Nenhum resultado encontrado nessa pasta.")
            st.stop()
        labels = {str(p.relative_to(root)) if p.is_relative_to(root) else str(p): p for p in files}
        options = sorted(labels)

        # If a save asked to advance, move the selection to the next file *before*
        # the selectbox widget is created (Streamlit forbids changing a widget's
        # state after it exists in the same run).
        if st.session_state.pop("_advance_file", False):
            current = st.session_state.get("file_select")
            if current in options and options.index(current) + 1 < len(options):
                st.session_state.file_select = options[options.index(current) + 1]
        # Drop a stale selection (e.g. if the results folder changed).
        if st.session_state.get("file_select") not in options:
            st.session_state.pop("file_select", None)

        choice = st.selectbox("Resultado", options, key="file_select")
        path = labels[choice]
        blind = st.checkbox("Modo cego (ocultar método e métricas automáticas)", value=False)

    # Scroll back to the top after a save advanced us to the next file.
    if st.session_state.pop("_scroll_top", False):
        _scroll_to_top()

    data = load_result_dict(path)
    message = data.get("input", {})

    scored, total = _scored_count(data)
    st.progress(scored / total if total else 0.0, text=f"{scored}/{total} sugestões avaliadas")

    category = message.get("category")
    badge = f"`{category}` · `{message.get('message_id')}`" if category else ""
    st.subheader("Mensagem recebida")
    st.info(message.get("message", ""))
    if badge and not blind:
        st.caption(badge)

    st.divider()
    for method, arm in data.get("arms", {}).items():
        header = "Sugestões" if blind else f"Método: {method}"
        st.markdown(f"### {header}")
        for index, suggestion in enumerate(arm.get("suggestions", [])):
            _render_suggestion(path, method, index, suggestion, blind)
            st.markdown("")

    if st.button("💾 Salvar avaliações", type="primary"):
        _collect_and_save(path, data)
        options = sorted(labels)
        has_next = options.index(choice) + 1 < len(options)
        st.session_state._advance_file = has_next
        st.session_state._scroll_top = True
        st.session_state._saved_toast = (
            f"Salvo {path.name} → próximo arquivo" if has_next
            else f"Salvo {path.name} (último arquivo)"
        )
        st.rerun()


if __name__ == "__main__":
    main()
