"""The sidebar's run filter, shared by the sidebar list and the Inspector arrows.

UI/UX plan 2, IN1: the sidebar's type tick boxes and name search decide which
runs its list shows. The Inspector's "Filtered runs" arrow scope uses the same
rule, read from the same widget keys, so the two cannot disagree.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

from ui.theme import ThemeManager

#: Session-state key of the sidebar's name search.
SEARCH_KEY = "sample_search"


def type_filter_key(code: str) -> str:
    """Session-state key of the sidebar's tick box for one type code."""
    return f"filter_{code.lower()}"


def sample_type_code(sample: Any) -> str:
    """STD, SMP, BLK or QC, as the sidebar and the Inspector badge show it."""
    return ThemeManager.normalize_sample_type(getattr(sample, "sample_type", ""))


def sample_type_counts(samples: Sequence[Any]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for sample in samples:
        code = sample_type_code(sample)
        counts[code] = counts.get(code, 0) + 1
    return counts


def sidebar_type_codes(type_counts: Mapping[str, int]) -> List[str]:
    """Type codes with a tick box: QC only when the session has QC runs.

    Other unrecognised types count as SMP, so every run has a tick box.
    """
    return ["STD", "SMP", "BLK"] + (["QC"] if type_counts.get("QC") else [])


def normalise_search(text: object) -> str:
    return str(text or "").strip().lower()


def filter_samples(
    samples: Sequence[Any],
    type_filter: Mapping[str, bool],
    search: str = "",
) -> List[Tuple[int, Any]]:
    """``(index, sample)`` of the runs the sidebar list shows, in session order.

    A run is shown when its type code is ticked and, with a search, its name
    contains the search text (case ignored).
    """
    needle = normalise_search(search)
    shown: List[Tuple[int, Any]] = []
    for index, sample in enumerate(samples):
        if not type_filter.get(sample_type_code(sample), False):
            continue
        if needle and needle not in str(sample.name).lower():
            continue
        shown.append((index, sample))
    return shown


def sidebar_filter_state(
    samples: Sequence[Any],
    session_state: Mapping[str, Any],
) -> Tuple[Dict[str, bool], str]:
    """The sidebar's current tick boxes and search, from session state.

    A tick box the sidebar has not drawn yet is ticked (its default).
    """
    codes = sidebar_type_codes(sample_type_counts(samples))
    type_filter = {
        code: bool(session_state.get(type_filter_key(code), True)) for code in codes
    }
    return type_filter, normalise_search(session_state.get(SEARCH_KEY, ""))


def sidebar_filtered_samples(
    samples: Sequence[Any],
    session_state: Mapping[str, Any],
) -> List[Tuple[int, Any]]:
    """The runs the sidebar list shows now."""
    type_filter, search = sidebar_filter_state(samples, session_state)
    return filter_samples(samples, type_filter, search)
