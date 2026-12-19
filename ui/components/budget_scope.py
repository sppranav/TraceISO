"""Shared display rule for an uncertainty budget's status and scope note.

Used by Uncertainty Budgets (budget detail) and the Sample Inspector, so a
limited or unavailable budget is qualified the same way wherever its numbers
appear.
"""

from __future__ import annotations

from typing import Any

from domain.uncertainty.scope import budget_scope, budget_scope_note, is_invalid_budget_scope

# UI/UX plan 2 UN3: the runtime scope sentences set in
# domain/uncertainty/runtime.py name internal symbols. The screen shows them in
# plain language; the budget keeps its scope_note unchanged, and every export
# (CSV, Excel, JSON, Pb and Sr workbooks) writes the original text.
PLAIN_SCOPE_SENTENCES = {
    # Engines A and C (Sr, Pb-Tl).
    "u_prec and u_blank are cycle-range-aware; u_std_repeatability is session-level.": (
        "Measurement precision and blank use the current cycle window. "
        "Standard repeatability uses the whole session."
    ),
    # Engine B (SSB/delta: Li, B, Mg, Cd, Pb without Tl).
    "u_prec is cycle-range-aware; u_std and u_std_repeatability are session-level.": (
        "Measurement precision uses the current cycle window. The bracketing "
        "standards and standard repeatability use the whole session."
    ),
    # Pb-standard calibration.
    (
        "u_prec is cycle-range-aware; standard means, K and the calibration "
        "support are the processed calibration."
    ): (
        "Measurement precision uses the current cycle window. Standard means, "
        "the calibration factor K and the calibration support come from the "
        "processed calibration."
    ),
}


def plain_scope_note(note: str) -> str:
    """The scope note as the screen shows it: known runtime sentences in plain words.

    Each known sentence is replaced wherever it occurs (the runtime appends it
    to any note the engine set); any other text passes through unchanged.
    """
    text = str(note or "")
    for internal, plain in PLAIN_SCOPE_SENTENCES.items():
        text = text.replace(internal, plain)
    return text


def render_budget_scope_status(budget: Any, *, streamlit_api: Any = None) -> bool:
    """Show the budget's status message; return whether its totals may be shown.

    - Invalid budget (unavailable or insufficient data): show the engine's own
      reason and return False, so no numeric totals follow.
    - Valid budget with a scope note (for example limited coverage): show the
      note before the totals and return True.
    - Otherwise show nothing and return True.
    """
    if streamlit_api is None:
        import streamlit as streamlit_api

    if is_invalid_budget_scope(budget):
        note = budget_scope_note(budget)
        if budget_scope(budget) == "insufficient_data":
            streamlit_api.warning(note)
        else:
            streamlit_api.error(note)
        return False
    note = str(getattr(budget, "scope_note", "") or "").strip()
    if note:
        streamlit_api.info(plain_scope_note(note))
    return True
