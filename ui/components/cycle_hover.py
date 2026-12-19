"""Exact-cycle hover for the Inspector's cycle plots.

Under unified x hover Plotly reports, for each trace, the point nearest the
cursor. A layer with no point at the hovered cycle (an excluded cycle) then
showed its neighbouring cycle's value, and the excluded-cycle markers showed
the next excluded cycle (UI/UX review 2026-12-14, UX-03). These plots instead
carry one hover entry per cycle, built by cycle number from every drawn
layer, and their data traces carry no hover of their own.

Presentation only: values, masks and exclusion records are supplied by the
caller from the run.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import plotly.graph_objects as go

CYCLE_HOVER_TRACE = "Cycle values"


def cycle_exclusion_source(
    cycle: int,
    *,
    manual: set,
    hg_reasons: dict,
    value_finite: bool,
    filter_active: bool,
) -> str:
    """Why the processing mask excludes *cycle*, from what the run records.

    Manual exclusions and Hg-invalid cycles are recorded per cycle. The
    pipeline does not record which of its own checks removed a cycle, so the
    rest is named as the processing mask set at Execute, with the checks
    that can set it.
    """
    if cycle in manual:
        return "manual exclusion"
    if cycle in hg_reasons:
        return f"Hg correction: {hg_reasons[cycle]}"
    if not value_finite:
        return "no finite value"
    if filter_active:
        return "processing mask set at Execute (outlier filter or invalid input)"
    return "processing mask set at Execute (invalid input)"


def recorded_exclusions(sample, ratio_name: Optional[str]) -> tuple[set, dict]:
    """Manual exclusions and Hg-invalid cycles (with reasons) recorded for a run."""
    manual = {int(c) for c in (sample.metadata.get("manual_exclusions") or [])}
    hg_reasons: dict = {}
    if ratio_name:
        from domain.pb_hg_correction import hg_invalid_cycle_exclusions

        hg_reasons = {
            int(c): str(r) for c, r in hg_invalid_cycle_exclusions(sample, ratio_name)
        }
    return manual, hg_reasons


def _by_cycle(cycles, values, mask) -> dict:
    return {
        int(c): (float(v), bool(m))
        for c, v, m in zip(cycles, np.asarray(values, dtype=float), mask)
    }


def add_cycle_hover_trace(
    fig: go.Figure,
    *,
    layers: list,
    processing_view: tuple | None,
    format_value: Callable[[float], str],
    manual: set,
    hg_reasons: dict,
    filter_active: bool,
    deviation_layer: Optional[str] = None,
) -> None:
    """Add the per-cycle hover entry and remove every other trace's hover.

    ``layers`` holds ``(label, cycles, values, mask)`` per drawn layer;
    ``processing_view`` the same arrays of the layer whose mask decides
    whether the cycle is accepted. A value excluded in its layer is marked,
    a missing one is said so. ``deviation_layer`` names a layer whose
    accepted values also show their deviation from the window mean in SD.
    """
    for trace in fig.data:
        trace.hoverinfo = "skip"
        trace.hovertemplate = None
    if not layers:
        return

    lookups = [(label, _by_cycle(c, v, m)) for label, c, v, m in layers]
    accepted_values = [
        v for _, table in lookups for v, m in table.values() if m and np.isfinite(v)
    ]
    processing = _by_cycle(*processing_view) if processing_view is not None else None

    deviation: dict = {}
    dev_table = next((t for label, t in lookups if label == deviation_layer), None)
    if dev_table is not None:
        accepted = [(c, v) for c, (v, m) in dev_table.items() if m and np.isfinite(v)]
        if len(accepted) > 1:
            vals = np.array([v for _, v in accepted])
            sd = float(np.std(vals, ddof=1))
            if sd > 0:
                mean = float(np.mean(vals))
                deviation = {c: (v - mean) / sd for c, v in accepted}

    all_cycles = sorted({c for _, table in lookups for c in table})
    texts = []
    for cycle in all_cycles:
        lines = []
        excluded_layers = []
        for label, table in lookups:
            entry = table.get(cycle)
            if entry is None or not np.isfinite(entry[0]):
                lines.append(f"{label}: no value")
                if entry is not None and not entry[1]:
                    excluded_layers.append(label)
                continue
            value, accepted = entry
            text = f"{label}: {format_value(value)}"
            if not accepted:
                text += " (excluded)"
                excluded_layers.append(label)
            elif label == deviation_layer and cycle in deviation:
                text += f" ({deviation[cycle]:+.2f}σ from window mean)"
            lines.append(text)
        p_entry = processing.get(cycle) if processing is not None else None
        if p_entry is not None and not p_entry[1]:
            source = cycle_exclusion_source(
                cycle, manual=manual, hg_reasons=hg_reasons,
                value_finite=bool(np.isfinite(p_entry[0])), filter_active=filter_active,
            )
            status = f"<b>Cycle {cycle} · excluded</b>: {source}"
        elif excluded_layers:
            reason = hg_reasons.get(cycle, "invalid corrected value")
            status = (
                f"<b>Cycle {cycle} · accepted</b>; excluded in "
                f"{', '.join(excluded_layers)}: {reason}"
            )
        else:
            status = f"<b>Cycle {cycle} · accepted</b>"
        texts.append("<br>".join([status] + lines))

    # Invisible markers inside the data range: x unified hover matches on x
    # only, so a constant height does not change which cycle is reported.
    anchor = float(np.median(accepted_values)) if accepted_values else 0.0
    fig.add_trace(
        go.Scatter(
            x=all_cycles,
            y=[anchor] * len(all_cycles),
            mode="markers",
            name=CYCLE_HOVER_TRACE,
            showlegend=False,
            marker=dict(size=1, opacity=0),
            text=texts,
            hovertemplate="%{text}<extra></extra>",
        )
    )
