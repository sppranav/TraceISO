"""Summary table component for TraceISO."""

from __future__ import annotations

import html
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Set

import numpy as np
import pandas as pd
import streamlit as st
from config.constants import DEFAULT_OUTLIER_THRESHOLD_SD
from file_io.sanitize import (
    format_isotope_label,
    round_uncertainty_up,
    sanitize_spreadsheet_text,
)
from file_io.summary_writer import build_summary_excel as _build_summary_excel
from domain.models import ProcessingResult, Sample
from domain.layers import cycle_data_equal
from domain.ratio_selection import get_ssb_cycle_data, select_best_ratio_layer
from domain.runtime_delta import (
    RuntimeDeltaResult,
    lookup_runtime_delta,
)
from domain.uncertainty.runtime import (
    RuntimeUncertaintyMap,
    lookup_runtime_budget,
)
from domain.uncertainty.scope import (
    budget_scope,
    budget_scope_label,
    budget_scope_note,
    is_invalid_budget_scope,
)
from ui.components.data_table import (
    MISSING,
    ColumnKind,
    DataColumn,
    cell_text,
    spread_formatter,
    symbol_markup,
)


@dataclass
class TableColumn:
    """Definition of a summary table column."""

    key: str
    label: str
    format: str = ".6f"
    description: str = ""


#: Column order is the reading order of the table and of the column selector:
#: the reported result first (absolute ratio or delta, then U and the coverage
#: factor, then the delta precision and the other uncertainty columns), then the
#: measured-cycle statistics, then the correction stages (results plan section
#: 1, 2026-12-14). Each result is shown once: the delta column holds the value U
#: applies to in delta output, so there is no separate "reported value" or
#: "delta U" column. Visible labels carry their unit (U47) and the notation
#: 2 SD, 2 SE, u_c, U, k (U48), and name what each statistic describes ("2 SD
#: of cycles", "2 SE of mean", "U of δ"), so a column shown alone still reads
#: correctly (headings review, 2026-12-14).
AVAILABLE_COLUMNS = [
    # Reported result
    TableColumn(
        "absolute",
        "Reported absolute ratio",
        ".6f",
        "Absolute isotope ratio reported by the uncertainty budget (absolute-ratio "
        "output); U and u_c apply to it",
    ),
    TableColumn(
        "delta",
        "\u03b4 (\u2030)",
        ".2f",
        "Delta value versus its reference (the bracketing standards or a certified "
        "value), in permil. In delta output this is the value U and u_c apply to",
    ),
    # Uncertainty of the reported result
    TableColumn(
        "u_expanded",
        "U",
        ".6f",
        "Expanded uncertainty U of the reported result, in its unit (permil for delta "
        "output, ratio units for absolute-ratio output), at the coverage factor k",
    ),
    TableColumn("k_coverage", "Coverage factor, k", ".2f", "Coverage factor k of U (fixed or Welch-Satterthwaite)"),
    # Precision of delta
    TableColumn("delta_2sd", "2 SD of \u03b4 (\u2030)", ".2f", "Two standard deviations of the \u03b4 cycles, in permil"),
    TableColumn(
        "delta_2se", "2 SE of mean \u03b4 (\u2030)", ".2f", "Two standard errors of the mean of the \u03b4 cycles, in permil",
    ),
    TableColumn(
        "u_exp_permil",
        "U relative to ratio (\u2030)",
        ".4f",
        "Expanded uncertainty U relative to the ratio, in permil; not a delta-unit value",
    ),
    TableColumn(
        "u_combined",
        "u_c",
        ".6f",
        "Combined standard uncertainty u_c of the reported result, in its unit",
    ),
    TableColumn(
        "u_c_permil",
        "u_c relative to ratio (\u2030)",
        ".4f",
        "Combined standard uncertainty u_c relative to the ratio, in permil; not a delta-unit value",
    ),
    # Review context
    TableColumn(
        "budget_status",
        "Uncertainty status",
        "",
        "Availability of the uncertainty budget",
    ),
    TableColumn("dominant", "Dominant contributor", "", "Largest contributor to the uncertainty budget"),
    # Measured ratio
    TableColumn(
        "mean",
        "Mean measured ratio",
        ".6f",
        "Mean of the accepted cycles on the measured ratio layer (blank-corrected "
        "where available), before SSB normalization",
    ),
    TableColumn("2sd", "2 SD of cycles", ".6f", "Two standard deviations of the accepted measured-ratio cycles (ddof = 1)"),
    TableColumn("2se", "2 SE of mean", ".6f", "Two standard errors of the mean of the accepted measured-ratio cycles"),
    TableColumn("rsd", "RSD (%)", ".4f", "Relative standard deviation of the measured ratio, in percent"),
    TableColumn("rse", "RSE (%)", ".4f", "Relative standard error of the measured ratio, in percent"),
    TableColumn("n_valid", "Accepted cycles", "d", "Cycles accepted by the active window, mask and filter"),
    TableColumn(
        "n_total",
        "Recorded cycles",
        "d",
        "All recorded cycles of the ratio series, including those outside the active window",
    ),
    # Intermediate correction stages
    TableColumn("iif_corrected", "IIF-corrected mean ratio", ".6f", "IIF-corrected mean ratio"),
    TableColumn("ssb_corrected", "SSB-corrected mean ratio", ".6f", "SSB-corrected mean ratio"),
    TableColumn("drift_corrected", "Drift-corrected mean ratio", ".6f", "Drift-corrected mean ratio"),
    TableColumn(
        "ssb_k",
        "SSB correction factor, K",
        ".6f",
        "SSB correction factor K = certified ratio / bracketing mean (not the coverage factor k)",
    ),
]

CORE_STATS_COLUMNS = {"mean", "2sd", "2se", "rsd", "rse", "n_valid", "n_total"}

#: Selectable but not shown until chosen (U51).
DETAIL_COLUMNS = frozenset({
    "rsd", "rse", "u_exp_permil", "u_combined", "u_c_permil", "dominant",
    "iif_corrected", "ssb_corrected", "drift_corrected", "ssb_k",
})
_UNCERTAINTY_KEYS = frozenset({
    "u_expanded", "k_coverage", "u_exp_permil", "u_combined", "u_c_permil",
})

#: Delta columns. In absolute-ratio output U belongs to the absolute ratio, so
#: these move after the reported-result group and U stays beside its result.
_DELTA_KEYS = ("delta", "delta_2sd", "delta_2se")

#: The reported result, its uncertainty and its status.
_RESULT_GROUP_KEYS = frozenset({"absolute", *_UNCERTAINTY_KEYS, "budget_status", "dominant"})
_CORRECTION_KEYS = frozenset({"iif_corrected", "ssb_corrected", "drift_corrected", "ssb_k"})

#: On-screen heading groups under each isotope pair. They are display-only:
#: the data frame and the downloads keep flat ratio-qualified names.
GROUP_STATISTICS = "Measured-cycle statistics"
GROUP_RESULT = "Reported result"
GROUP_DELTA_VALUES = "δ values"
GROUP_CORRECTIONS = "Correction stages"
GROUP_DESCRIPTIONS = {
    GROUP_STATISTICS: "Statistics of the accepted measured cycles, before SSB normalization",
    GROUP_RESULT: "The reported result with its uncertainty",
    GROUP_DELTA_VALUES: (
        "δ values for reference; in absolute-ratio output the reported result "
        "is the absolute ratio"
    ),
    GROUP_CORRECTIONS: "Mean ratio after each correction stage, and the SSB correction factor",
}

#: Shorter on-screen labels where the group heading already says the rest.
_SCREEN_LABELS = {"mean": "Mean"}

#: Output modes of a ratio's uncertainty budgets (``UncertaintyBudget.output_mode``).
OUTPUT_DELTA = "delta"
OUTPUT_ABSOLUTE = "absolute_ratio"

METRIC_SUFFIX = {col.key: col.label for col in AVAILABLE_COLUMNS}

#: U and u_c name the result they belong to, and its unit, by output mode. The
#: labels depend on the output mode only, never on the selected columns, so the
#: download column names stay predictable. Without a valid budget the plain
#: "U" and "u_c" apply.
_OUTPUT_MODE_LABELS = {
    OUTPUT_DELTA: {"u_expanded": "U of \u03b4 (\u2030)", "u_combined": "u_c of \u03b4 (\u2030)"},
    OUTPUT_ABSOLUTE: {"u_expanded": "U of absolute ratio", "u_combined": "u_c of absolute ratio"},
}

#: Markdown (shown with ``st.caption``): quantity symbols in italic, u_c as
#: LaTeX so its subscript is upright (ISO 80000-1, tables plan 2026-12-17).
SUMMARY_NOTATION_NOTE = (
    "Mean, under measured-cycle statistics, is the mean of the accepted cycles before "
    "SSB normalization (\"Mean measured ratio\" in the downloads). "
    "*U* is the expanded uncertainty of the reported result (*\u03b4* in \u2030, or the "
    "absolute ratio) at the coverage factor *k*; $u_\\mathrm{c}$ is the combined standard "
    "uncertainty. Values relative to ratio are \u2030 of the isotope ratio, not "
    "*\u03b4* units."
)

METRIC_KIND: Dict[str, ColumnKind] = {
    "absolute": "ratio",
    "mean": "ratio",
    "2sd": "working",
    "2se": "working",
    "rsd": "percent",
    "rse": "percent",
    "n_valid": "count",
    "n_total": "count",
    "iif_corrected": "ratio",
    "ssb_corrected": "ratio",
    "drift_corrected": "ratio",
    "delta": "delta",
    "delta_2se": "working",
    "delta_2sd": "working",
    "ssb_k": "k",
    "u_combined": "reported_u",
    "u_expanded": "reported_u",
    "u_c_permil": "reported_u",
    "u_exp_permil": "reported_u",
    "k_coverage": "k",
    "dominant": "text",
    "budget_status": "status",
}

# Cycle spreads use the shared Results digits (``spread_formatter``), which
# every other table follows; SSB K keeps its 6 decimals.
_METRIC_DISPLAY_OVERRIDE = {
    "2sd": spread_formatter("ratio"),
    "2se": spread_formatter("ratio"),
    "delta_2se": spread_formatter("delta"),
    "delta_2sd": spread_formatter("delta"),
    "ssb_k": "{:.6f}".format,
}
UNCERTAINTY_METRICS = {
    "u_combined",
    "u_expanded",
    "u_c_permil",
    "u_exp_permil",
}


def get_column_options() -> Dict[str, str]:
    """Get column key -> label mapping for UI selection."""
    return {col.key: col.label for col in AVAILABLE_COLUMNS}


def _ordered_columns(columns: Set[str], output_mode: Optional[str] = None) -> List[str]:
    """Return the selected keys in table order.

    In absolute-ratio output the delta columns follow the reported-result group
    (the absolute ratio, its uncertainty and status), so U sits beside the
    absolute ratio it applies to and the deltas form a group of their own.
    """
    keys = [col.key for col in AVAILABLE_COLUMNS if col.key in columns]
    if output_mode != OUTPUT_ABSOLUTE or not _RESULT_GROUP_KEYS & set(keys):
        return keys
    deltas = [key for key in keys if key in _DELTA_KEYS]
    keys = [key for key in keys if key not in _DELTA_KEYS]
    anchor = max(keys.index(key) for key in _RESULT_GROUP_KEYS if key in keys)
    return keys[: anchor + 1] + deltas + keys[anchor + 1:]


def metric_group(key: str, output_mode: Optional[str] = None) -> str:
    """The on-screen heading group a metric belongs to.

    δ is the reported result in delta output; in absolute-ratio output it is
    not, and its columns get a group of their own.
    """
    if key in CORE_STATS_COLUMNS:
        return GROUP_STATISTICS
    if key in _CORRECTION_KEYS:
        return GROUP_CORRECTIONS
    if key in _DELTA_KEYS and output_mode == OUTPUT_ABSOLUTE:
        return GROUP_DELTA_VALUES
    return GROUP_RESULT


def default_summary_columns(available: Set[str]) -> List[str]:
    """Default columns (U51): the reported result with U, coverage factor, its
    precision and status, then the measured ratio with 2 SD, 2 SE and cycle counts.

    Relative uncertainties, u_c, the dominant contributor, RSD/RSE and the
    intermediate correction stages stay selectable.
    """
    return [key for key in _ordered_columns(set(available)) if key not in DETAIL_COLUMNS]


def _metric_label(metric_key: str, output_mode: Optional[str] = None) -> str:
    """Return the visible label of a metric; U and u_c name their result by output mode."""
    return _OUTPUT_MODE_LABELS.get(output_mode, {}).get(metric_key, METRIC_SUFFIX[metric_key])


def _ratio_metric_column_name(
    ratio_name: str, metric_key: str, output_mode: Optional[str] = None
) -> str:
    # Data-frame and download headers keep the plain ratio name: spreadsheet
    # fonts do not render Unicode superscript digits consistently. Only the
    # on-screen table heading uses superscript mass numbers.
    suffix = _metric_label(metric_key, output_mode)
    return ratio_name if not suffix else f"{ratio_name} {suffix}"


def ratio_output_mode(
    samples: List[Sample],
    ratio_name: str,
    uncertainty_overrides: Optional[RuntimeUncertaintyMap] = None,
) -> Optional[str]:
    """Return the output mode of the ratio's valid budgets, or None without any.

    The mode is a session setting, so the first valid budget decides it. It
    sets which result column U belongs to and the unit in the U heading.
    """
    for sample in samples:
        budget = _resolve_uncertainty_budget(sample, ratio_name, uncertainty_overrides)
        if budget is None or is_invalid_budget_scope(budget):
            continue
        return OUTPUT_DELTA if budget.output_mode == OUTPUT_DELTA else OUTPUT_ABSOLUTE
    return None


def _sanitize_summary_export_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a spreadsheet-safe copy of the visible summary data."""
    out = df.copy()
    # Inspect values rather than selecting the legacy ``object`` dtype.  This
    # also covers pandas' dedicated string dtype and avoids the pandas 3/4
    # transition warning about implicit string selection.
    for col_name in out.columns:
        out[col_name] = out[col_name].map(
            lambda value: sanitize_spreadsheet_text(value)
            if isinstance(value, str)
            else value
        )
    return out


def _round_summary_uncertainties_for_export(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with uncertainty columns rounded upward per GUM 7.2.6."""
    out = df.copy()
    uncertainty_suffixes = tuple(
        f" {_metric_label(key, mode)}"
        for key in UNCERTAINTY_METRICS
        for mode in (None, OUTPUT_DELTA, OUTPUT_ABSOLUTE)
    )
    for col_name in out.columns:
        if not str(col_name).endswith(uncertainty_suffixes):
            continue
        out[col_name] = out[col_name].map(
            lambda value: value
            if pd.isna(value)
            else round_uncertainty_up(float(value))
        )
    return out


#: The delta calculation names a certified reference side "<material> (certified)".
_CERTIFIED_SIDE_SUFFIX = "(certified)"
DELTA_REFERENCE_BRACKETING = "\u03b4 relative to the mean of the bracketing standards"
DELTA_REFERENCE_CERTIFIED_UNNAMED = "\u03b4 relative to the certified reference value"
DELTA_REFERENCE_MIXED = "\u03b4 reference differs by run (certified value or bracketing standards)"


def delta_reference_text(samples: List[Sample], ratio_name: str) -> Optional[str]:
    """Name what the ratio's δ values are measured against, or None without any.

    Reads the stored delta record of each run (``prev_std``/``next_std``). The
    runtime δ map carries no reference, but a cycle window does not change
    which reference a run's δ uses, so the stored record describes it. A run
    without a stored record contributes nothing. The heading never names a
    reference; only this text does, and only when every run agrees.
    """
    references = set()
    for sample in samples:
        record = (sample.delta_results or {}).get(ratio_name) or {}
        sides = [str(side) for side in (record.get("prev_std"), record.get("next_std")) if side]
        if not sides:
            continue
        certified = [side.endswith(_CERTIFIED_SIDE_SUFFIX) for side in sides]
        if all(certified) and len(set(sides)) == 1:
            references.add(("certified", sides[0][: -len(_CERTIFIED_SIDE_SUFFIX)].strip()))
        elif any(certified):
            references.add(("mixed", ""))
        else:
            references.add(("bracketing", ""))
    if not references:
        return None
    if len(references) > 1:
        return DELTA_REFERENCE_MIXED
    ((kind, material),) = references
    if kind == "bracketing":
        return DELTA_REFERENCE_BRACKETING
    if kind == "certified":
        return (
            f"\u03b4 relative to {material} (certified value)"
            if material else DELTA_REFERENCE_CERTIFIED_UNNAMED
        )
    return DELTA_REFERENCE_MIXED


#: Shown when the correction basis of a reported ratio cannot be recovered.
BASIS_UNAVAILABLE = "Basis unavailable"
#: Appended when an SSB-delta budget rescaled its absolute ratio by
#: certified value / bracketing mean (``absolute_scale_factor``).
_BASIS_SCALED_SUFFIX = ", scaled by certified value / bracketing mean"


def reported_ratio_basis(sample: Sample, ratio_name: str, budget) -> Optional[str]:
    """Correction basis of a budget's reported absolute ratio, or None without one.

    Every engine takes the ratio its budget reports from
    ``get_best_ratio_data`` (``select_best_ratio_layer``), so the layer that
    selection names now is the layer the budget used. It is accepted only when
    the budget's recorded ``basis_ratio_value`` lies within that layer's
    finite cycle values, which a mean of any subset of them must; otherwise,
    or when no basis value was recorded, the basis is unavailable. Delta
    output, an invalid budget and a missing value have no ratio basis.
    """
    if budget is None or is_invalid_budget_scope(budget):
        return None
    if (budget.output_mode or "").strip().lower() == OUTPUT_DELTA:
        return None
    if budget.reported_measurand_value() is None:
        return None
    try:
        basis_value = float(budget.basis_ratio_value)
    except (TypeError, ValueError):
        return BASIS_UNAVAILABLE
    selected = select_best_ratio_layer(sample, ratio_name)
    if selected is None or not np.isfinite(basis_value):
        return BASIS_UNAVAILABLE
    values = np.asarray(selected.data.values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return BASIS_UNAVAILABLE
    low, high = float(values.min()), float(values.max())
    slack = 1e-12 * max(abs(low), abs(high))
    if not (low - slack <= basis_value <= high + slack):
        return BASIS_UNAVAILABLE
    label = selected.label
    if selected.key == "corrected" and cycle_data_equal(
        selected.data, (sample.blank_corrected_ratios or {}).get(ratio_name)
    ):
        # The generic corrected layer holds exactly the blank-corrected cycles.
        label = "Blank-corrected"
    scale = budget.absolute_scale_factor
    if scale is not None and np.isfinite(scale) and scale != 1.0:
        label += _BASIS_SCALED_SUFFIX
    return label


def common_basis(bases: List[Optional[str]]) -> Optional[str]:
    """The one basis shared by every populated row, or None when they differ."""
    populated = {basis for basis in bases if basis is not None}
    return populated.pop() if len(populated) == 1 else None


#: On-screen heading of the merged accepted/recorded cycle counts.
CYCLES_LABEL = "Cycles, accepted / recorded"
CYCLES_DESCRIPTION = (
    "Accepted cycles (active window, mask and filter) / all recorded cycles of the "
    "ratio series. The downloads keep the two counts in separate columns."
)


def cycles_text(accepted: object, recorded: object) -> str:
    """``"29 / 30"``; a missing count reads "-", so 0 is never confused with unavailable."""
    count = DataColumn("cycles", CYCLES_LABEL, kind="count")
    accepted_text = cell_text(count, {"cycles": accepted})
    recorded_text = cell_text(count, {"cycles": recorded})
    if accepted_text == recorded_text == MISSING:
        return MISSING
    return f"{accepted_text} / {recorded_text}"


@dataclass(frozen=True)
class _MetricHeading:
    """On-screen heading of one metric column: its ratio, group and label.

    ``note`` qualifies the group heading, e.g. the correction basis shared by
    every reported ratio of the group.
    """

    ratio: str
    group: str
    label: str
    tooltip: str
    note: str = ""


def _spans(values: list) -> List[tuple]:
    """Runs of equal adjacent values as ``(value, start, length)``."""
    spans: List[tuple] = []
    for index, value in enumerate(values):
        if spans and spans[-1][0] == value:
            spans[-1] = (value, spans[-1][1], spans[-1][2] + 1)
        else:
            spans.append((value, index, 1))
    return spans


def _attr(text: str) -> str:
    return html.escape(text, quote=True)


def _cell_text(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    return str(value)


def _grouped_table_html(
    display_df: pd.DataFrame,
    headings: Dict[str, _MetricHeading],
    id_prefix: str,
) -> str:
    """The summary table with grouped headings (U49).

    Three heading rows: the isotope pair over each ratio's columns, the
    group (reported result, measured-cycle statistics, ...) under it, and the
    metric. Spans come from the visible columns, so a group with no selected
    column does not appear. Each cell names its headings in ``headers``, and
    the spanning headings carry ``scope="colgroup"``, so the association holds
    for screen readers. ``display_df`` values are already escaped.
    """
    prefix = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in id_prefix) or "summary"
    columns = list(display_df.columns)
    identity = [col for col in columns if col not in headings]
    metrics = [col for col in columns if col in headings]

    ratio_spans = _spans([headings[col].ratio for col in metrics])
    group_spans = _spans([(headings[col].ratio, headings[col].group) for col in metrics])
    ratio_starts = {start for _value, start, _length in ratio_spans}
    group_starts = {start for _value, start, _length in group_spans} - ratio_starts
    ratio_of = {}
    for number, (_value, start, length) in enumerate(ratio_spans):
        ratio_of.update({index: number for index in range(start, start + length)})
    group_of = {}
    for number, (_value, start, length) in enumerate(group_spans):
        group_of.update({index: number for index in range(start, start + length)})

    def divider(index: int) -> str:
        if index in ratio_starts:
            return " summary-ratio-start"
        if index in group_starts:
            return " summary-group-start"
        return ""

    head_rows = 3 if metrics else 1
    row1 = [
        f'<th id="{prefix}-i{number}" class="summary-id summary-id-{number + 1}" '
        f'scope="col" rowspan="{head_rows}">{_attr(col)}</th>'
        for number, col in enumerate(identity)
    ]
    for number, (ratio, start, length) in enumerate(ratio_spans):
        row1.append(
            f'<th id="{prefix}-r{number}" class="summary-head-ratio{divider(start)}" '
            f'scope="colgroup" colspan="{length}">'
            f'<span class="summary-ratio">{_attr(format_isotope_label(ratio))}</span></th>'
        )
    row2 = []
    for number, ((_ratio, group), start, length) in enumerate(group_spans):
        note = headings[metrics[start]].note
        title = GROUP_DESCRIPTIONS.get(group, group)
        text = group
        if note:
            title = f"{title}. Correction basis of the reported ratio: {note}"
            text = f"{group} \u00b7 {note}"
        row2.append(
            f'<th id="{prefix}-g{number}" class="summary-head-group{divider(start)}" '
            f'scope="colgroup" colspan="{length}" title="{_attr(title)}">{symbol_markup(text)}</th>'
        )
    row3 = [
        f'<th id="{prefix}-c{index}" class="summary-head-metric{divider(index)}" scope="col" '
        f'headers="{prefix}-r{ratio_of[index]} {prefix}-g{group_of[index]}" '
        f'title="{_attr(headings[col].tooltip)}">{symbol_markup(headings[col].label)}</th>'
        for index, col in enumerate(metrics)
    ]
    head = "".join(f"<tr>{''.join(row)}</tr>" for row in (row1, row2, row3) if row)

    cell_specs = []
    for col in columns:
        if col in headings:
            index = metrics.index(col)
            cell_specs.append((
                f"summary-metric{divider(index)}",
                f"{prefix}-r{ratio_of[index]} {prefix}-g{group_of[index]} {prefix}-c{index}",
            ))
        else:
            number = identity.index(col)
            cell_specs.append((f"summary-id summary-id-{number + 1}", f"{prefix}-i{number}"))
    body_rows = []
    for values in display_df.itertuples(index=False, name=None):
        cells = "".join(
            f'<td class="{css_class}" headers="{headers}">{_cell_text(value)}</td>'
            for (css_class, headers), value in zip(cell_specs, values)
        )
        body_rows.append(f"<tr>{cells}</tr>")
    return (
        f'<table class="data-table summary-table"><thead>{head}</thead>'
        f"<tbody>{''.join(body_rows)}</tbody></table>"
    )


def build_summary_csv(df: pd.DataFrame) -> bytes:
    """Build an Excel-friendly UTF-8 CSV containing the visible summary table."""
    export_df = _sanitize_summary_export_dataframe(
        _round_summary_uncertainties_for_export(df)
    )
    return export_df.to_csv(index=False).encode("utf-8-sig")


def build_summary_excel(df: pd.DataFrame) -> bytes:
    """Build a compact Excel workbook containing the visible summary table."""
    export_df = _sanitize_summary_export_dataframe(
        _round_summary_uncertainties_for_export(df)
    )
    return _build_summary_excel(export_df)


def _get_summary_ratio_data(sample: Sample, ratio_name: str):
    """Return the ratio layer used for the plain summary-stat columns.

    The unqualified ratio column should describe measured ratio statistics after
    ordinary processing and filtering. SSB-corrected cycles are intentionally
    excluded here because they have their own explicit summary-table column.
    """
    if sample.blank_corrected_ratios and ratio_name in sample.blank_corrected_ratios:
        return sample.blank_corrected_ratios[ratio_name]
    if sample.corrected_ratios and ratio_name in sample.corrected_ratios:
        return sample.corrected_ratios[ratio_name]
    if sample.ratios and ratio_name in sample.ratios:
        return sample.ratios[ratio_name]
    return None


def _resolve_delta_metrics(
    sample: Sample,
    ratio_name: str,
    delta_overrides: Optional[Dict[tuple, RuntimeDeltaResult]] = None,
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Return effective delta mean, 2SE, and 2SD for one sample/ratio pair."""
    if delta_overrides is not None:
        override = lookup_runtime_delta(delta_overrides, sample, ratio_name)
        if override is not None:
            return override.delta, override.delta_2se, 2.0 * override.delta_sd
        return None, None, None

    if not sample.delta_results:
        return None, None, None

    delta_data = sample.delta_results.get(ratio_name, {})
    delta_sd = delta_data.get("delta_sd")
    delta_2sd = 2.0 * delta_sd if delta_sd is not None else None
    delta_2se = delta_data.get("delta_2se")
    if delta_2se is None and delta_data.get("delta_se") is not None:
        delta_2se = 2.0 * delta_data["delta_se"]
    return delta_data.get("delta"), delta_2se, delta_2sd


def _resolve_uncertainty_budget(
    sample: Sample,
    ratio_name: str,
    uncertainty_overrides: Optional[RuntimeUncertaintyMap] = None,
):
    """Return the budget of one run and ratio.

    A supplied runtime map is the only source: its entry describes the current
    cycle window, as the row's mean and accepted-cycle count do. A run missing
    from it gets no budget, never the stored one, whose U describes the
    processing window. The stored budget is used only when no map is supplied.
    """
    if uncertainty_overrides is not None:
        return lookup_runtime_budget(uncertainty_overrides, sample, ratio_name)
    if sample.uncertainty and ratio_name in sample.uncertainty:
        return sample.uncertainty[ratio_name]
    return None


def summary_status_label(budget) -> str:
    """Return the Summary Table's uncertainty status for one budget.

    An invalid budget keeps its state label (``budget_scope_label``, which the
    exporters also use); a valid budget reads "LIMITED COVERAGE" when its scope
    is ``"limited"`` and "AVAILABLE" otherwise.
    """
    if is_invalid_budget_scope(budget):
        return budget_scope_label(budget)
    return "LIMITED COVERAGE" if budget_scope(budget) == "limited" else "AVAILABLE"


def limited_coverage_captions(
    samples: List[Sample],
    ratio_names: List[str],
    uncertainty_overrides: Optional[RuntimeUncertaintyMap] = None,
) -> List[str]:
    """Return one caption per distinct limited-coverage note in the table.

    The caption keeps the coverage limitation visible wherever the numeric U
    is shown, including when the status column is hidden. With several ratios
    in the table each ratio lists its own runs, so the caption names exactly
    the limited cells: ``A (run 1), B (run 2)``, never ``A, B; runs 1, 2``.
    """
    # note -> ratio -> runs, runs in table order
    cells_by_note: Dict[str, Dict[str, List[str]]] = {}
    for sample in samples:
        for ratio_name in ratio_names:
            if _get_summary_ratio_data(sample, ratio_name) is None:
                continue
            budget = _resolve_uncertainty_budget(
                sample, ratio_name, uncertainty_overrides
            )
            if budget is None or is_invalid_budget_scope(budget):
                continue
            if budget_scope(budget) != "limited":
                continue
            note = budget_scope_note(budget) or "Coverage is limited to implemented components."
            run = str(sample.run_number)
            runs = cells_by_note.setdefault(note, {}).setdefault(ratio_name, [])
            if run not in runs:
                runs.append(run)

    def _runs_text(runs: List[str]) -> str:
        return f"run {runs[0]}" if len(runs) == 1 else f"runs {', '.join(runs)}"

    captions = []
    for note, runs_by_ratio in cells_by_note.items():
        if len(ratio_names) > 1:
            where = ", ".join(
                f"{ratio} ({_runs_text(runs_by_ratio[ratio])})"
                for ratio in ratio_names
                if ratio in runs_by_ratio
            )
        else:
            (runs,) = runs_by_ratio.values()
            where = _runs_text(runs)
        captions.append(f"Limited coverage ({where}): {note}")
    return captions


def infer_available_columns(
    samples: List[Sample],
    ratio_names: List[str],
    uncertainty_overrides: Optional[RuntimeUncertaintyMap] = None,
    delta_overrides: Optional[Dict[tuple, RuntimeDeltaResult]] = None,
) -> Set[str]:
    """Infer which optional metrics are actually available in current data."""
    available = set(CORE_STATS_COLUMNS)

    for sample in samples:
        for ratio_name in ratio_names:
            if sample.iif_corrected_ratios and ratio_name in sample.iif_corrected_ratios:
                available.add("iif_corrected")

            if sample.ssb_results and ratio_name in sample.ssb_results:
                ssb_data = sample.ssb_results.get(ratio_name, {})
                cycles = ssb_data.get("ssb_corrected_cycles")
                if cycles is not None and len(cycles) > 0:
                    available.add("ssb_corrected")
                if "k_factor" in ssb_data:
                    available.add("ssb_k")

            if sample.drift_corrected_ratios and ratio_name in sample.drift_corrected_ratios:
                available.add("drift_corrected")

            has_runtime_delta = (
                delta_overrides is not None
                and lookup_runtime_delta(delta_overrides, sample, ratio_name) is not None
            )
            delta_value, delta_2se, delta_2sd = _resolve_delta_metrics(
                sample, ratio_name, delta_overrides
            )
            if has_runtime_delta or delta_value is not None:
                available.add("delta")
            if has_runtime_delta or delta_2se is not None:
                available.add("delta_2se")
            if has_runtime_delta or delta_2sd is not None:
                available.add("delta_2sd")

            budget = _resolve_uncertainty_budget(
                sample, ratio_name, uncertainty_overrides
            )
            if budget is None:
                continue
            if is_invalid_budget_scope(budget) or budget_scope(budget) == "limited":
                available.add("budget_status")
            if is_invalid_budget_scope(budget):
                continue
            available.add("delta" if budget.output_mode == OUTPUT_DELTA else "absolute")
            available.update({
                "u_combined", "u_expanded",
                "u_c_permil", "u_exp_permil", "k_coverage", "dominant",
            })

    return available


def render_column_selector(
    default_columns: Optional[List[str]] = None,
    key: str = "summary_columns",
    available_columns: Optional[Set[str]] = None,
) -> Set[str]:
    """Render checkboxes for column selection and return selected keys."""
    candidates = AVAILABLE_COLUMNS
    if available_columns is not None:
        candidates = [c for c in AVAILABLE_COLUMNS if c.key in available_columns]

    if default_columns is None:
        default_columns = default_summary_columns({c.key for c in candidates})
    else:
        default_columns = [k for k in default_columns if any(c.key == k for c in candidates)]

    st.caption("Select metrics to display:")
    cols = st.columns(4)
    selected = set()

    for i, col_def in enumerate(candidates):
        with cols[i % 4]:
            is_selected = st.checkbox(
                col_def.label,
                value=col_def.key in default_columns,
                key=f"{key}_{col_def.key}",
                help=col_def.description,
            )
            if is_selected:
                selected.add(col_def.key)

    return selected


def _format_dominant_contributor(budget) -> str:
    """Format dominant contributor name, with warning if budget is incomplete."""
    from config.contributor_names import canonical_contributor_display_label

    name = budget.dominant_contributor
    if not name:
        text = "-"
    else:
        text = canonical_contributor_display_label(name) or (
            name.replace("_", " ").replace("u ", "").strip().title()
        )
    # Check for incomplete budget (any inactive contributor)
    if hasattr(budget, "contributors") and budget.contributors:
        inactive = [c for c in budget.contributors if not c.is_active]
        if inactive:
            text += " \u26a0\ufe0f"
    return text


def _prepare_display_dataframe(display_df: pd.DataFrame) -> pd.DataFrame:
    """Escape user-controlled text before rendering HTML."""
    out = display_df.copy()
    for col_name in out.columns:
        if col_name == "Type":
            continue
        out[col_name] = out[col_name].apply(
            lambda val: html.escape(val, quote=True) if isinstance(val, str) else val
        )

    type_badges = {
        "STD": '<span class="summary-badge summary-std">STD</span>',
        "SMP": '<span class="summary-badge summary-smp">SMP</span>',
        "BLK": '<span class="summary-badge summary-blk">BLK</span>',
    }
    if "Type" in out.columns:
        out["Type"] = out["Type"].map(
            lambda val: type_badges.get(str(val).upper(), html.escape(str(val), quote=True))
        )

    if "Sample" in out.columns:
        # Sample column is truncated with ellipsis (fixed sticky width); title
        # keeps the full name reachable on hover.
        out["Sample"] = out["Sample"].apply(lambda val: f'<span title="{val}">{val}</span>')

    return out


def build_summary_dataframe(
    samples: List[Sample],
    ratio_names: List[str],
    columns: Set[str],
    cycle_ranges: Optional[Dict] = None,
    filter_method: str = "None",
    filter_threshold: float = DEFAULT_OUTLIER_THRESHOLD_SD,
    uncertainty_overrides: Optional[RuntimeUncertaintyMap] = None,
    delta_overrides: Optional[Dict[tuple, RuntimeDeltaResult]] = None,
) -> pd.DataFrame:
    """Build a summary DataFrame for multiple ratios.

    Each result appears once. In delta output the delta column holds the value
    U applies to (``reported_measurand_value``), falling back to the delta
    calculation when the run has no valid budget, so a delta is never hidden
    for lack of U. In absolute-ratio output the absolute column holds the
    budget's ratio and the delta columns, if any, have no U of their own.
    """
    from domain.filters.outlier import get_filtered_values, sample_cycle_key

    modes = {
        ratio_name: ratio_output_mode(samples, ratio_name, uncertainty_overrides)
        for ratio_name in ratio_names
    }

    def _col(ratio_name: str, metric_key: str) -> str:
        return _ratio_metric_column_name(ratio_name, metric_key, modes[ratio_name])

    ratio_metric_columns: List[str] = []
    for ratio_name in ratio_names:
        for metric_key in _ordered_columns(columns, modes[ratio_name]):
            ratio_metric_columns.append(_col(ratio_name, metric_key))

    rows = []
    for sample in samples:
        row = {
            "Sample": sample.name,
            "Type": sample.sample_type.upper(),
            "Run Number": sample.run_number,
        }
        for col_name in ratio_metric_columns:
            row[col_name] = np.nan

        for ratio_name in ratio_names:
            ratio_data = _get_summary_ratio_data(sample, ratio_name)
            if ratio_data is None:
                continue

            valid_values = get_filtered_values(
                ratio_data.values,
                ratio_data.mask,
                sample.name,
                sample_key=sample_cycle_key(sample),
                cycle_ranges=cycle_ranges,
                filter_method=filter_method,
                filter_threshold=filter_threshold,
            )
            n_valid = len(valid_values)
            n_total = len(ratio_data.values)
            for metric_key, count in (("n_valid", n_valid), ("n_total", n_total)):
                if metric_key in columns:
                    row[_col(ratio_name, metric_key)] = count

            if n_valid > 0:
                mean_val = float(np.nanmean(valid_values))
                std_val = float(np.nanstd(valid_values, ddof=1)) if n_valid > 1 else float("nan")
                se_val = std_val / np.sqrt(n_valid) if n_valid > 1 else float("nan")
                rsd_pct = (std_val / mean_val * 100.0) if mean_val != 0 else np.nan
                rse_pct = (se_val / mean_val * 100.0) if mean_val != 0 else np.nan

                metric_values = {
                    "mean": mean_val,
                    "2sd": 2 * std_val,
                    "2se": 2 * se_val,
                    "rsd": rsd_pct,
                    "rse": rse_pct,
                    "n_valid": n_valid,
                    "n_total": n_total,
                }
                for metric_key, metric_val in metric_values.items():
                    if metric_key in columns:
                        row[_col(ratio_name, metric_key)] = metric_val

            if sample.iif_corrected_ratios and "iif_corrected" in columns:
                if ratio_name in sample.iif_corrected_ratios:
                    iif_data = sample.iif_corrected_ratios[ratio_name]
                    iif_values = get_filtered_values(
                        iif_data.values,
                        iif_data.mask,
                        sample.name,
                        sample_key=sample_cycle_key(sample),
                        cycle_ranges=cycle_ranges,
                        filter_method=filter_method,
                        filter_threshold=filter_threshold,
                    )
                    if len(iif_values) > 0:
                        row[_col(ratio_name, "iif_corrected")] = float(
                            np.nanmean(iif_values)
                        )

            if sample.ssb_results and "ssb_corrected" in columns:
                ssb_cd = get_ssb_cycle_data(sample, ratio_name)
                if ssb_cd is not None:
                    ssb_values = get_filtered_values(
                        ssb_cd.values,
                        ssb_cd.mask,
                        sample.name,
                        sample_key=sample_cycle_key(sample),
                        cycle_ranges=cycle_ranges,
                        filter_method=filter_method,
                        filter_threshold=filter_threshold,
                    )
                    if len(ssb_values) > 0:
                        row[_col(ratio_name, "ssb_corrected")] = float(np.nanmean(ssb_values))

            if sample.drift_corrected_ratios and "drift_corrected" in columns:
                if ratio_name in sample.drift_corrected_ratios:
                    drift_data = sample.drift_corrected_ratios[ratio_name]
                    drift_vals = get_filtered_values(
                        drift_data.values,
                        drift_data.mask,
                        sample.name,
                        sample_key=sample_cycle_key(sample),
                        cycle_ranges=cycle_ranges,
                        filter_method=filter_method,
                        filter_threshold=filter_threshold,
                    )
                    if len(drift_vals) > 0:
                        row[_col(ratio_name, "drift_corrected")] = float(np.nanmean(drift_vals))

            budget = _resolve_uncertainty_budget(
                sample, ratio_name, uncertainty_overrides
            )
            valid_budget = budget is not None and not is_invalid_budget_scope(budget)

            delta_value, delta_2se, delta_2sd = _resolve_delta_metrics(
                sample, ratio_name, delta_overrides
            )
            if valid_budget and budget.output_mode == OUTPUT_DELTA:
                reported = budget.reported_measurand_value()
                if reported is not None:
                    delta_value = reported
            if "delta" in columns and delta_value is not None:
                row[_col(ratio_name, "delta")] = delta_value
            if "delta_2se" in columns and delta_2se is not None:
                row[_col(ratio_name, "delta_2se")] = delta_2se
            if "delta_2sd" in columns and delta_2sd is not None:
                row[_col(ratio_name, "delta_2sd")] = delta_2sd
            if "absolute" in columns and valid_budget and budget.output_mode != OUTPUT_DELTA:
                absolute = budget.reported_measurand_value()
                if absolute is not None:
                    row[_col(ratio_name, "absolute")] = absolute

            if sample.ssb_results and "ssb_k" in columns:
                ssb_data = sample.ssb_results.get(ratio_name, {})
                if ssb_data and "k_factor" in ssb_data:
                    row[_col(ratio_name, "ssb_k")] = ssb_data["k_factor"]

            if budget is not None:
                invalid_scope = is_invalid_budget_scope(budget)
                if "budget_status" in columns:
                    row[_col(ratio_name, "budget_status")] = (
                        summary_status_label(budget)
                    )
                if not invalid_scope:
                    if "u_combined" in columns:
                        row[_col(ratio_name, "u_combined")] = budget.u_combined_abs
                    if "u_expanded" in columns:
                        row[_col(ratio_name, "u_expanded")] = budget.expanded_abs
                    if "u_c_permil" in columns:
                        row[_col(ratio_name, "u_c_permil")] = budget.u_combined_rel_permil
                    if "u_exp_permil" in columns:
                        row[_col(ratio_name, "u_exp_permil")] = budget.expanded_rel_permil
                    if "k_coverage" in columns:
                        row[_col(ratio_name, "k_coverage")] = budget.coverage_factor_k
                    if "dominant" in columns:
                        dominant_text = _format_dominant_contributor(budget)
                        row[_col(ratio_name, "dominant")] = dominant_text

        rows.append(row)

    fixed_cols = ["Sample", "Type", "Run Number"]
    ordered_cols = fixed_cols + ratio_metric_columns
    df = pd.DataFrame(rows)
    return df.reindex(columns=ordered_cols)


#: Run-type choices of the Summary Table filter, in display order; other types
#: present in the session follow under their own code.
RUN_TYPE_LABELS = {"SMP": "Samples", "STD": "Standards", "BLK": "Blanks"}
ALL_RUNS = "all"


def run_type_options(samples: List[Sample]) -> List[tuple[str, str]]:
    """Return ``(value, label)`` choices with run counts, "All runs" first.

    Counts come from the runs given to the table, so they follow the session
    and the Results type filter. Types absent from the session are not offered.
    """
    counts: Dict[str, int] = {}
    for sample in samples:
        kind = sample.sample_type.upper()
        counts[kind] = counts.get(kind, 0) + 1
    ordered = [kind for kind in RUN_TYPE_LABELS if kind in counts]
    ordered += sorted(kind for kind in counts if kind not in RUN_TYPE_LABELS)
    options = [(ALL_RUNS, f"All runs ({len(samples)})")]
    options += [
        (kind, f"{RUN_TYPE_LABELS.get(kind, f'{kind} runs')} ({counts[kind]})")
        for kind in ordered
    ]
    return options


def run_label(sample: Sample) -> str:
    """Name and run number: repeated names stay distinguishable in the picker."""
    return f"{sample.name} (run {sample.run_number})"


def filter_runs(
    samples: List[Sample],
    run_type: str = ALL_RUNS,
    query: str = "",
    picked_ids: Optional[List[str]] = None,
) -> List[Sample]:
    """Runs of the selected type whose name contains ``query``, in acquisition order.

    ``picked_ids`` (observation IDs) further restricts the rows when any are
    picked; an empty pick means no restriction.
    """
    query = query.strip().lower()
    picked = set(picked_ids or [])
    return [
        sample for sample in samples
        if (run_type == ALL_RUNS or sample.sample_type.upper() == run_type)
        and (not query or query in sample.name.lower())
        and (not picked or sample.observation_id in picked)
    ]


def _render_run_filter(samples: List[Sample], key: str) -> List[Sample]:
    """Run type, name search and an optional run picker; returns the rows shown.

    The picker lists every run by observation ID and shows chips only for runs
    picked explicitly. The table and its downloads use the returned rows.
    """
    type_key, search_key, pick_key = f"{key}_run_type", f"{key}_sample_search", f"{key}_run_pick"
    options = run_type_options(samples)
    labels = dict(options)
    if st.session_state.get(type_key) not in labels:
        st.session_state.pop(type_key, None)
    by_id = {sample.observation_id: sample for sample in samples}
    # Runs picked in another session or before a Results type filter changed
    # are no longer options: drop them before the widget is drawn.
    stale_pick = st.session_state.get(pick_key)
    if stale_pick and any(observation_id not in by_id for observation_id in stale_pick):
        st.session_state[pick_key] = [oid for oid in stale_pick if oid in by_id]

    col_type, col_search, col_pick = st.columns([3, 2, 3])
    with col_type:
        run_type = st.radio(
            "Runs",
            options=[value for value, _label in options],
            format_func=labels.get,
            horizontal=True,
            key=type_key,
        )
    with col_search:
        query = st.text_input(
            "Search run names",
            value="",
            placeholder="Part of a name...",
            key=search_key,
        )
    with col_pick:
        picked = st.multiselect(
            "Pick individual runs (optional)",
            options=list(by_id),
            default=[],
            format_func=lambda observation_id: run_label(by_id[observation_id]),
            placeholder="All runs of the selection",
            key=pick_key,
        )

    shown = filter_runs(samples, run_type or ALL_RUNS, query or "", picked)
    if not shown:
        st.info("No runs match the current filters.")
        st.button("Reset filters", key=f"{key}_reset_filters", on_click=_reset_run_filter,
                  args=(type_key, search_key, pick_key))
    return shown


def _reset_run_filter(type_key: str, search_key: str, pick_key: str) -> None:
    st.session_state[type_key] = ALL_RUNS
    st.session_state[search_key] = ""
    st.session_state[pick_key] = []



def render_summary_table(
    result: ProcessingResult,
    ratio_name: Optional[str] = None,
    ratio_names: Optional[List[str]] = None,
    columns: Optional[Set[str]] = None,
    filter_types: Optional[List[str]] = None,
    cycle_ranges: Optional[Dict] = None,
    filter_method: str = "None",
    filter_threshold: float = DEFAULT_OUTLIER_THRESHOLD_SD,
    key: str = "summary_table",
    uncertainty_overrides: Optional[RuntimeUncertaintyMap] = None,
    delta_overrides: Optional[Dict[tuple, RuntimeDeltaResult]] = None,
) -> pd.DataFrame:
    """Render the summary table with formatting."""
    samples = [s for s in result.samples if not s.metadata.get("excluded", False)]

    if filter_types:
        samples = [s for s in samples if s.sample_type.upper() in filter_types]

    if not samples:
        st.info("No samples to display.")
        return pd.DataFrame()

    if ratio_names is None:
        if ratio_name is not None:
            ratio_names = [ratio_name]
        else:
            first_ratio = None
            for sample in samples:
                if sample.ratios:
                    first_ratio = list(sample.ratios.keys())[0]
                    break
            ratio_names = [first_ratio] if first_ratio else []

    ratio_names = [r for r in ratio_names if r]
    if not ratio_names:
        st.warning("No ratio data available.")
        return pd.DataFrame()

    samples = _render_run_filter(samples, key)
    if not samples:
        return pd.DataFrame()

    available_columns = infer_available_columns(
        samples,
        ratio_names,
        uncertainty_overrides=uncertainty_overrides,
        delta_overrides=delta_overrides,
    )
    if columns is None:
        columns = set(default_summary_columns(available_columns))
    else:
        columns = columns & available_columns
        if not columns:
            columns = set(default_summary_columns(available_columns))

    df = build_summary_dataframe(
        samples,
        ratio_names,
        columns,
        cycle_ranges,
        filter_method,
        filter_threshold,
        uncertainty_overrides=uncertainty_overrides,
        delta_overrides=delta_overrides,
    )

    metric_by_column: Dict[str, str] = {}
    headings: Dict[str, _MetricHeading] = {}
    descriptions = {col.key: col.description for col in AVAILABLE_COLUMNS}
    delta_references: Dict[str, str] = {}
    # Reported-result column -> the U column that qualifies it.
    result_u_columns: Dict[str, str] = {}
    # Absolute-ratio column -> per-row correction basis, when the rows differ.
    basis_cells: Dict[str, List[Optional[str]]] = {}
    for ratio_name in ratio_names:
        mode = ratio_output_mode(samples, ratio_name, uncertainty_overrides)
        reference = delta_reference_text(samples, ratio_name)
        for metric_key in _ordered_columns(columns, mode):
            col_name = _ratio_metric_column_name(ratio_name, metric_key, mode)
            if col_name in df.columns:
                metric_by_column[col_name] = metric_key
                tooltip = descriptions[metric_key]
                if metric_key == "delta" and reference:
                    tooltip = f"{reference}. {tooltip}"
                    delta_references[ratio_name] = reference
                headings[col_name] = _MetricHeading(
                    ratio=ratio_name,
                    group=metric_group(metric_key, mode),
                    label=_SCREEN_LABELS.get(metric_key, _metric_label(metric_key, mode)),
                    tooltip=tooltip,
                )
        # Correction basis of the reported absolute ratios (results plan
        # section 1): in the group heading when every populated row shares
        # it, otherwise beside each value.
        absolute_col = _ratio_metric_column_name(ratio_name, "absolute", mode)
        if absolute_col in df.columns:
            bases = [
                reported_ratio_basis(
                    sample, ratio_name,
                    _resolve_uncertainty_budget(sample, ratio_name, uncertainty_overrides),
                ) if pd.notna(value) else None
                for sample, value in zip(samples, df[absolute_col])
            ]
            shared = common_basis(bases)
            if shared is not None:
                for col_name, heading in list(headings.items()):
                    if heading.ratio == ratio_name and heading.group == GROUP_RESULT:
                        headings[col_name] = replace(heading, note=shared)
            elif any(bases):
                basis_cells[absolute_col] = bases
        result_key = {OUTPUT_DELTA: "delta", OUTPUT_ABSOLUTE: "absolute"}.get(mode)
        if result_key is not None:
            result_col = _ratio_metric_column_name(ratio_name, result_key, mode)
            u_col = _ratio_metric_column_name(ratio_name, "u_expanded", mode)
            if result_col in df.columns and u_col in df.columns:
                result_u_columns[result_col] = u_col

    display_df = df.copy()
    if "Run Number" in display_df.columns:
        run = DataColumn("run", "Run", kind="count")
        display_df["Run Number"] = display_df["Run Number"].apply(
            lambda value: cell_text(run, {"run": value})
        )
        display_df = display_df.rename(columns={"Run Number": "Run"})
    records = df.to_dict("records")
    for col_name, metric_key in metric_by_column.items():
        column = DataColumn(
            col_name, headings[col_name].label, kind=METRIC_KIND[metric_key],
            fmt=_METRIC_DISPLAY_OVERRIDE.get(metric_key),
            uncertainty_key=result_u_columns.get(col_name),
        )
        display_df[col_name] = [cell_text(column, row) for row in records]

    # Accepted and recorded cycles share one on-screen column ("29 / 30") when
    # both are selected; the data frame and the downloads keep both fields.
    merge_cycles = {"n_valid", "n_total"} <= set(columns)
    if merge_cycles:
        for ratio_name in ratio_names:
            accepted_col = _ratio_metric_column_name(ratio_name, "n_valid")
            recorded_col = _ratio_metric_column_name(ratio_name, "n_total")
            if accepted_col not in df.columns or recorded_col not in df.columns:
                continue
            display_df[accepted_col] = [
                cycles_text(accepted, recorded)
                for accepted, recorded in zip(df[accepted_col], df[recorded_col])
            ]
            display_df = display_df.drop(columns=[recorded_col])
            headings.pop(recorded_col, None)
            headings[accepted_col] = _MetricHeading(
                ratio=ratio_name,
                group=GROUP_STATISTICS,
                label=CYCLES_LABEL,
                tooltip=CYCLES_DESCRIPTION,
            )

    display_df = _prepare_display_dataframe(display_df)
    for col_name, bases in basis_cells.items():
        display_df[col_name] = [
            f'{text} <span class="summary-basis">{_attr(basis)}</span>' if basis else text
            for text, basis in zip(display_df[col_name], bases)
        ]
    st.markdown(_summary_table_css(), unsafe_allow_html=True)
    # The definitions come first: the table scrolls inside a box of limited
    # height, and the notes stay beside it rather than after every row
    # (UI/UX review 2026-12-14).
    for caption in limited_coverage_captions(samples, ratio_names, uncertainty_overrides):
        st.caption(caption)
    if metric_by_column and set(columns) & _UNCERTAINTY_KEYS:
        st.caption(SUMMARY_NOTATION_NOTE)
    for ratio_name, reference in delta_references.items():
        st.caption(f"*\u03b4* reference, {format_isotope_label(ratio_name)}: {reference}.")
    table_html = _grouped_table_html(display_df, headings, id_prefix=key)
    st.markdown(
        f'<div class="data-table-wrap summary-table-wrap">{table_html}</div>',
        unsafe_allow_html=True,
    )

    file_ratio_part = "multi_ratio" if len(ratio_names) > 1 else ratio_names[0]
    export_df = _sanitize_summary_export_dataframe(df)
    safe_ratio_part = file_ratio_part.replace("/", "_")
    csv = build_summary_csv(export_df)
    excel = build_summary_excel(export_df)
    csv_col, excel_col, spacer_col = st.columns([1, 1, 4])
    with csv_col:
        st.download_button(
            "Download CSV",
            csv,
            file_name=f"summary_{safe_ratio_part}.csv",
            mime="text/csv",
            key=f"{key}_download_csv",
            width="stretch",
        )
    with excel_col:
        st.download_button(
            "Download Excel",
            excel,
            file_name=f"summary_{safe_ratio_part}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"{key}_download_excel",
            width="stretch",
        )
    return df


def _summary_table_css() -> str:
    """Results-only rules on top of the shared ``data-table`` style (U49).

    The base look (scroll box, sticky heading rows, wrapping headings, values
    on one line, zebra rows, Type badges) is ``ui/theme.py:DATA_TABLE_CSS``.
    Here: the grouped headings, a strong rule at each ratio's columns and a
    light one at each group, and identity columns that stay in view while the
    table scrolls sideways.
    """
    return """
        <style>
        .summary-table td.summary-metric {
            text-align: right;
        }
        .summary-table th.summary-head-metric {
            min-width: 5.5rem;
            max-width: 10rem;
        }
        .summary-table th.summary-head-ratio {
            padding-bottom: 0.1rem;
            border-bottom: none;
        }
        .summary-table th.summary-head-group {
            font-size: var(--t-size-supporting, 13px);
            font-weight: 600;
            opacity: 0.8;
        }
        .summary-basis {
            margin-left: 0.4rem;
            font-size: var(--t-size-supporting, 13px);
            opacity: 0.75;
        }
        .summary-ratio {
            font-weight: 600;
            font-size: var(--t-size-supporting, 13px);
        }
        .summary-table .summary-ratio-start {
            border-left: 2px solid var(--t-line-2);
        }
        .summary-table .summary-group-start {
            border-left: 1px solid var(--t-line);
        }
        .summary-table .summary-id {
            position: sticky;
            z-index: 3;
            overflow: hidden;
            text-overflow: ellipsis;
            box-shadow: 1px 0 0 var(--t-line);
        }
        .summary-table th.summary-id {
            z-index: 5;
            background: var(--t-bg-2, inherit);
        }
        .summary-table .summary-id-1 {
            left: 0;
            width: 180px;
            max-width: 180px;
        }
        .summary-table .summary-id-2 {
            left: 180px;
            width: 90px;
            max-width: 90px;
        }
        .summary-table .summary-id-3 {
            left: 270px;
            width: 80px;
            max-width: 80px;
        }
        </style>
        """
