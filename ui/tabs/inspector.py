"""
Sample Inspector tab for TraceISO.

Provides detailed view of individual samples with intensity/ratio plots,
cycle controls, and correction summaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import streamlit as st

import html

from config.constants import DEFAULT_OUTLIER_THRESHOLD_SD
from domain.filters.outlier import get_filtered_values, get_runtime_mask
from domain.corrections.blank import BLANK_CHANNEL_WEIGHTS_KEY, KR_ISOTOPES
from domain.layers import cycle_data_equal
from domain.models import Sample
from domain.ratio_selection import (
    INTERFERENCE_LAYER_LABEL,
    get_processing_ratio_data,
    governed_interference_ratio_data,
)
from domain.runtime_delta import RuntimeDeltaResult, compute_runtime_delta
from config.settings import DisplayConfig, is_russell_law_normalization_engine
from ui.edit_actions import commit_manual_exclusions
from ui.state import get_review_ratio, get_state, preferred_ratio_index, remember_review_ratio
from ui.navigation import clear_inspector_edit_handoff, consume_inspector_edit_handoff
from ui.components.workspace_ui import (
    render_compact_metadata,
    render_panel_heading,
    render_statistics_table,
)
from ui.components import figure_download
from ui.components.budget_scope import render_budget_scope_status
from ui.components.data_table import DataColumn, MISSING, cell_text, spread_formatter
from ui.components.intensity_plot import create_single_isotope_plot
from ui.components.ratio_plot import create_single_ratio_plot, create_delta_cycle_plot
from ui.config_plotly import export_name_part, get_plotly_config
from ui.runtime_budget_cache import get_cached_runtime_budget
from ui.sample_filter import sample_type_code, sidebar_filtered_samples
from ui.utils import (
    blank_correction_active,
    blank_subtracted_from_channel,
    clamp_cycle_range,
    _CYCLE_RANGES_STATE_KEY,
    format_isotope_label as format_ratio_label,
    get_active_internal_normalization_ratio,
    get_cycle_ranges as get_shared_cycle_ranges,
    render_runtime_budget_error,
    get_sample_state_key,
    sample_cycle_count,
    current_pb_calibration_freshness,
)
from ui.formatting import (
    format_uncertainty,
    get_k_footnote,
)


_INSPECTOR_PLOT_TICK_FONT_SIZE = 28
_INSPECTOR_PLOT_AXIS_TITLE_FONT_SIZE = 32
_INSPECTOR_PLOT_TITLE_FONT_SIZE = 23
_INSPECTOR_PLOT_LEGEND_FONT_SIZE = 26
_INSPECTOR_PLOT_ANNOTATION_FONT_SIZE = 24
_INSPECTOR_PLOT_EXPORT_WIDTH = 1200
_INSPECTOR_PLOT_EXPORT_HEIGHT = 800
#: Container key of the Inspector header row; ``ui/theme.py`` pins
#: ``.st-key-inspector_sticky_header`` to the top of the page while it scrolls.
INSPECTOR_STICKY_HEADER_KEY = "inspector_sticky_header"

# Marks "not resolved by the caller" for the recorded processing settings.
_UNRESOLVED = object()


def _get_cycle_ranges() -> dict:
    """Compatibility wrapper for shared cycle-range state."""
    return get_shared_cycle_ranges(get_state())


def _resolve_active_cycle_ranges(
    sample: Sample,
    cycle_range: Optional[tuple] = None,
    cycle_ranges: Optional[dict] = None,
) -> Optional[dict]:
    """Return the active range map for this sample and any linked standards."""
    if cycle_ranges:
        return cycle_ranges
    if cycle_range:
        sample_key = get_sample_state_key(sample)
        return {sample_key: cycle_range}
    return None


def _extract_runtime_valid_values(
    values: np.ndarray,
    mask: np.ndarray,
    sample_name: str,
    *,
    sample_key: Optional[str] = None,
    cycle_range: Optional[tuple] = None,
    cycle_ranges: Optional[dict] = None,
    filter_method: str = "None",
    filter_threshold: float = DEFAULT_OUTLIER_THRESHOLD_SD,
) -> np.ndarray:
    """Return valid values using the same range/filter path as runtime budgets."""
    active_cycle_ranges = cycle_ranges
    if active_cycle_ranges is None and cycle_range is not None:
        active_cycle_ranges = {sample_key or sample_name: cycle_range}

    return get_filtered_values(
        np.asarray(values, dtype=np.float64),
        np.asarray(mask, dtype=bool),
        sample_name,
        cycle_ranges=active_cycle_ranges,
        sample_key=sample_key,
        filter_method=filter_method,
        filter_threshold=filter_threshold,
    )


def _blank_correction_active(sample: Sample) -> bool:
    """Return True when this run's blank-corrected layers hold a subtraction.

    The run's own record decides (``sample.used_blanks``), not the configured
    mode: a run with no eligible blank has a "blank-corrected" layer that is an
    unchanged copy of its raw values.
    """
    return blank_correction_active(sample)


def _select_visible_ratio_layer(
    sample: Sample,
    ratio_name: str,
    display_config: DisplayConfig,
    *,
    element_cfg=None,
):
    """Return the ratio layer currently represented by the Inspector plot/stats."""
    from domain.ratio_selection import (
        get_ssb_cycle_data,
        governed_pb_standard_ratio_data,
        pb_standard_layer_label,
    )

    pb_standard_cd = governed_pb_standard_ratio_data(sample, ratio_name)
    if display_config.show_pb_standard_corrected and pb_standard_cd is not None:
        return pb_standard_cd, pb_standard_layer_label(sample, ratio_name)

    if (
        display_config.show_drift_corrected
        and sample.drift_corrected_ratios
        and ratio_name in sample.drift_corrected_ratios
    ):
        return sample.drift_corrected_ratios[ratio_name], "Drift-corrected"

    from domain.ratio_selection import SR_STANDARD_LAYER_LABEL
    sr_standard_cd = sample.sr_standard_corrected_ratios.get(ratio_name)
    if display_config.show_sr_standard_corrected and sr_standard_cd is not None:
        return sr_standard_cd, SR_STANDARD_LAYER_LABEL

    if display_config.show_iif_corrected:
        if sample.iif_corrected_ratios and ratio_name in sample.iif_corrected_ratios:
            return sample.iif_corrected_ratios[ratio_name], _get_iif_like_plot_label(sample, ratio_name)
        if sample.ssb_results and ratio_name in sample.ssb_results:
            ssb_cd = get_ssb_cycle_data(sample, ratio_name)
            if ssb_cd is not None:
                return ssb_cd, "SSB-corrected"

    if (
        display_config.show_interference_corrected
        and sample.interference_corrected_ratios
        and ratio_name in sample.interference_corrected_ratios
    ):
        # Labelled inspection of the saved Hg interference-only ratio (both Pb
        # routes). Whether it is final is decided in the domain, not here.
        return sample.interference_corrected_ratios[ratio_name], INTERFERENCE_LAYER_LABEL

    if (
        display_config.show_interference_corrected
        and element_cfg is not None
        and element_cfg.has_interference
        and sample.corrected_ratios
        and ratio_name in sample.corrected_ratios
    ):
        return sample.corrected_ratios[ratio_name], "Interference-corrected"

    if display_config.show_corrected:
        if _blank_correction_active(sample) and sample.blank_corrected_ratios and ratio_name in sample.blank_corrected_ratios:
            blank_cd = sample.blank_corrected_ratios[ratio_name]
            raw_cd = sample.ratios.get(ratio_name) if sample.ratios else None
            if not (display_config.show_raw and cycle_data_equal(blank_cd, raw_cd)):
                return blank_cd, "Blank-corrected"
        if _blank_correction_active(sample) and sample.corrected_ratios and ratio_name in sample.corrected_ratios:
            label = "Interference-corrected" if (element_cfg and element_cfg.has_interference) else "Blank-corrected"
            corrected_cd = sample.corrected_ratios[ratio_name]
            raw_cd = sample.ratios.get(ratio_name) if sample.ratios else None
            if not (display_config.show_raw and cycle_data_equal(corrected_cd, raw_cd)):
                return corrected_cd, label

    if display_config.show_raw and sample.ratios and ratio_name in sample.ratios:
        return sample.ratios[ratio_name], "Raw"

    # Fallback: preserve final-layer priority if no visible layer is enabled.
    if sample.drift_corrected_ratios and ratio_name in sample.drift_corrected_ratios:
        return sample.drift_corrected_ratios[ratio_name], "Drift-corrected"
    if sr_standard_cd is not None:
        return sr_standard_cd, SR_STANDARD_LAYER_LABEL
    if sample.iif_corrected_ratios and ratio_name in sample.iif_corrected_ratios:
        return sample.iif_corrected_ratios[ratio_name], "IIF-corrected"
    if sample.ssb_results and ratio_name in sample.ssb_results:
        ssb_cd = get_ssb_cycle_data(sample, ratio_name)
        if ssb_cd is not None:
            return ssb_cd, "SSB-corrected"
    governed_hg_cd = governed_interference_ratio_data(sample, ratio_name)
    if governed_hg_cd is not None:
        return governed_hg_cd, INTERFERENCE_LAYER_LABEL
    if _blank_correction_active(sample) and sample.blank_corrected_ratios and ratio_name in sample.blank_corrected_ratios:
        blank_cd = sample.blank_corrected_ratios[ratio_name]
        raw_cd = sample.ratios.get(ratio_name) if sample.ratios else None
        if not (display_config.show_raw and cycle_data_equal(blank_cd, raw_cd)):
            return blank_cd, "Blank-corrected"
    if _blank_correction_active(sample) and sample.corrected_ratios and ratio_name in sample.corrected_ratios:
        label = "Interference-corrected" if (element_cfg and element_cfg.has_interference) else "Blank-corrected"
        corrected_cd = sample.corrected_ratios[ratio_name]
        raw_cd = sample.ratios.get(ratio_name) if sample.ratios else None
        if not (display_config.show_raw and cycle_data_equal(corrected_cd, raw_cd)):
            return corrected_cd, label
    if sample.ratios and ratio_name in sample.ratios:
        return sample.ratios[ratio_name], "Raw"
    return None, "Raw"


def _hg_correction_caption(sample: Sample, ratio_name: str) -> str:
    """Plain-language status of the Hg record for the selected ratio, or ''.

    Presentation only: every fact comes from the domain record.
    """
    from domain.pb_correction_records import hg_records

    record = hg_records(sample).get(ratio_name)
    if record is None:
        return ""
    if not record.governs_final:
        if record.status == "unavailable":
            return (
                f"Hg interference-only intermediate not saved ({record.reason_code}). "
                "The Tl-normalized result keeps its historical behaviour."
            )
        return (
            "Hg interference-corrected intermediate saved before Tl normalization "
            "(diagnostic only; it does not change the Tl-normalized result)."
        )
    if record.status != "applied":
        return (
            f"Hg interference correction unavailable for {ratio_name} "
            f"({record.reason_code}): {record.reason} No corrected value is reported."
        )
    text = f"Hg interference correction applied (source: {record.source.replace('_', ' ')})."
    if record.excluded_cycles:
        reasons = ", ".join(f"cycle {cycle}: {reason}" for cycle, reason in record.excluded_cycles)
        fraction = record.excluded_fraction or 0.0
        text += (
            f" {record.n_excluded} of {record.support_n_valid} cycle(s) excluded as invalid "
            f"({fraction:.1%}; {reasons}). Flagged for review: the exclusion does not make "
            "the remaining result reliable."
        )
    return text


def _pb_calibration_caption(
    sample: Sample, ratio_name: str, freshness: Optional[Dict[str, Any]] = None,
) -> str:
    """Plain-language status of the Pb-standard calibration for the selected ratio, or ''.

    Presentation only: every fact comes from the domain records.
    """
    from domain.pb_calibration_records import calibrated_delta_record, calibration_records

    record = calibration_records(sample).get(ratio_name)
    if record is None:
        return ""
    if freshness is not None:
        from domain.calibration_dependencies import effective_calibration_availability
        availability = effective_calibration_availability(sample, ratio_name, freshness)
        if availability.status == "stale":
            return (
                "Historical Pb-standard calibration (stale): the displayed calibrated trace is "
                "retained only for inspection and is not a current final result. Reprocess before reporting."
            )
    if not record.governs_final:
        return (
            f"Not calibrated ({record.reason_code}): the Tl-normalized value is shown as a "
            "diagnostic and is not validated by its own calibration."
        )
    if record.status != "applied":
        return (
            f"Pb-standard calibration unavailable for {ratio_name} ({record.reason_code}): "
            f"{record.reason} No final value is reported."
        )
    text = (
        f"{record.final_layer_label}: K = {record.k_applied:.10g} from "
        f"{len(record.members)} standard observation(s) of {record.reference.get('material', '')}."
    )
    if record.skipped:
        text += " Skipped: " + ", ".join(f"{s.label} ({s.reason_code})" for s in record.skipped) + "."
    if record.excluded_cycles:
        text += (
            f" {record.n_excluded} of {record.support_n_valid} cycle(s) excluded as invalid; "
            "flagged for review."
        )
    delta = calibrated_delta_record(sample, ratio_name)
    if delta is not None and delta.status == "applied":
        text += (
            f" Calibrated δ = {delta.delta_mean:.4f} ‰ (stored support); combined uncertainty: Not calculated."
        )
    text += " Absolute-ratio uncertainty is not modelled yet (unavailable)."
    return text


def _is_pb_ratio(ratio_name: str) -> bool:
    """True when both isotopes of the ratio are lead isotopes."""
    from domain.ratio_utils import element_symbol_from_isotope

    parts = str(ratio_name or "").split("/")
    return len(parts) == 2 and all(element_symbol_from_isotope(p) == "Pb" for p in parts)


def _get_iif_like_plot_label(sample: Sample, ratio_name: str) -> str:
    """Label the downstream correction trace from the layer actually plotted."""
    from domain.pb_calibration_records import calibration_records

    from domain.sr_standard_calibration import sr_calibration_record
    if sr_calibration_record(sample, ratio_name):
        return "Internally normalized"
    if ratio_name in calibration_records(sample) and ratio_name in (sample.iif_corrected_ratios or {}):
        # On the calibrated route this trace is the Tl-only intermediate.
        return "Tl-normalized"
    if ratio_name in (sample.iif_corrected_ratios or {}) and _is_pb_ratio(ratio_name):
        # Pb–Tl external normalization without calibration: same layer, same
        # name as the "Tl-normalized" visibility toggle.
        return "Tl-normalized"
    if sample.iif_corrected_ratios and ratio_name in sample.iif_corrected_ratios:
        return "IIF-corrected"
    if sample.ssb_results and ratio_name in sample.ssb_results:
        return "SSB-corrected"
    return "IIF-corrected"


def _select_visible_intensity_layer(
    sample: Sample,
    isotope: str,
    display_config: DisplayConfig,
):
    """Return the intensity layer currently represented by the Inspector."""
    blank_active = _blank_correction_active(sample)
    blank_cd = None
    interference_cd = None

    hg_intensity_cd = (sample.interference_corrected_intensities or {}).get(isotope)
    if display_config.show_interference_corrected and hg_intensity_cd is not None:
        return hg_intensity_cd, INTERFERENCE_LAYER_LABEL

    if blank_active and sample.blank_corrected_intensities:
        blank_cd = sample.blank_corrected_intensities.get(isotope)
        raw_cd = sample.intensities.get(isotope) if sample.intensities else None
        if isotope in KR_ISOTOPES and cycle_data_equal(blank_cd, raw_cd):
            blank_cd = None

    # Layers are compared with the plot's helper (``cycle_data_equal``), which
    # treats matching NaN cycles as equal: two identical copies of a channel
    # with a missing cycle are not an interference correction.
    if sample.corrected_intensities:
        corrected_cd = sample.corrected_intensities.get(isotope)
        if corrected_cd is not None:
            if blank_cd is not None:
                if not cycle_data_equal(corrected_cd, blank_cd):
                    interference_cd = corrected_cd
            elif isotope in {"84Sr", "86Sr", "87Sr"}:
                raw_cd = sample.intensities.get(isotope) if sample.intensities else None
                if raw_cd is None or not cycle_data_equal(corrected_cd, raw_cd):
                    interference_cd = corrected_cd
            elif blank_active and blank_cd is None:
                blank_cd = corrected_cd

    if display_config.show_interference_corrected and interference_cd is not None:
        return interference_cd, "Interference-corrected"

    # The snapshot above still serves to detect an interference correction,
    # but a channel the blank step left raw (no usable blank mean, listed in
    # ``blank_uncorrected_channels``) is not blank-corrected: the same
    # per-channel record the intensity plot uses decides.
    if not blank_subtracted_from_channel(sample, isotope):
        blank_cd = None

    if display_config.show_corrected and blank_cd is not None:
        return blank_cd, "Blank-corrected"

    if display_config.show_raw and sample.intensities and isotope in sample.intensities:
        return sample.intensities[isotope], "Raw"

    if interference_cd is not None:
        return interference_cd, "Interference-corrected"

    if blank_cd is not None:
        return blank_cd, "Blank-corrected"

    if sample.intensities and isotope in sample.intensities:
        return sample.intensities[isotope], "Raw"

    return None, "Raw"


def _count_exclusions_in_range(excluded_cycles: list[int], cycle_range: Optional[tuple], n_cycles: int) -> tuple[int, int]:
    """Return total visible cycles and excluded cycles within that visible window."""
    if cycle_range:
        start, end = cycle_range
        visible_cycles = max(0, end - start + 1)
        excluded_in_range = sum(start <= cycle <= end for cycle in excluded_cycles)
        return visible_cycles, excluded_in_range
    return n_cycles, len(excluded_cycles)


def _contributor_dof_tag(dof: float) -> str:
    """A contributor's own degrees of freedom, "νᵢ = 28" (not ν_eff; D5, tracker 1.7)."""
    if dof is None or not np.isfinite(dof):
        return "\u03bd\u1d62 = \u221e"
    return f"\u03bd\u1d62 = {int(dof)}"


def _budget_total_rows(budget) -> list[tuple[str, str]]:
    """Combined and expanded uncertainty rows of the Inspector budget (D5).

    Each shows the budget's ``*_abs`` value and its relative value in ‰ of
    the ratio. With the SSB engine in delta output mode the ``*_abs`` values
    are u(δ) and U(δ) in ‰ (``shared_engine``), so they are labelled δ (‰),
    not absolute. k appears once, on the expanded row. Values are read from
    the budget; nothing is recomputed.
    """
    from ui.formatting import budget_reports_delta, format_uncertainty_unit_pair

    is_delta = budget_reports_delta(budget)

    def _pair(value_abs: float, value_rel: float) -> str:
        return format_uncertainty_unit_pair(value_abs, value_rel, is_delta=is_delta)

    rows = []
    if budget.u_combined_abs > 0:
        eff_dof = getattr(budget, "effective_dof", float("inf"))
        dof_str = (
            f" (\u03bd_eff = {eff_dof:.0f})"
            if eff_dof is not None and np.isfinite(eff_dof) and eff_dof < 1000
            else ""
        )
        rows.append((
            f"**Combined u_c**{dof_str}",
            _pair(budget.u_combined_abs, budget.u_combined_rel_permil),
        ))
    if budget.expanded_abs > 0:
        rows.append((
            f"**Expanded U** (k = {float(budget.coverage_factor_k):.2f})",
            _pair(budget.expanded_abs, budget.expanded_rel_permil),
        ))
    return rows


def _get_uncertainty_budget_ratios(
    sample: Sample,
    selected_ratio: Optional[str] = None,
) -> List[str]:
    """Return the ratio list the Inspector uncertainty budget should show.

    Only the ratio selected for the screen: the budget never falls back to the
    element's primary ratio, which could differ from the plotted ratio.
    """
    if selected_ratio and sample.ratios and selected_ratio in sample.ratios:
        return [selected_ratio]
    return []


def _review_ratio_unavailable_note(
    review_ratio: Optional[str],
    shown_ratio: str,
    run_ratios: List[str],
    active_ratios,
) -> Optional[str]:
    """Say so when the review ratio cannot be shown for this run (UI/UX small defects A2).

    Only for a review ratio that is active in the session but missing from this
    run; a ratio switched off in Session Configuration is shown by no tab.
    """
    if (
        not review_ratio
        or review_ratio in run_ratios
        or review_ratio not in set(active_ratios or ())
    ):
        return None
    return (
        f"{format_ratio_label(review_ratio)} is not available for this run; "
        f"showing {format_ratio_label(shown_ratio)}."
    )


def render_inspector_tab() -> None:
    """Render the Sample Inspector tab."""
    state = get_state()

    if not state.has_data:
        st.info("Upload an HDF5 file to inspect samples.")
        return

    # Open the run changed by the last committed classification edit. The
    # hand-off is consumed once, resolved by observation ID (names can repeat),
    # and cleared by explicit navigation, so it cannot override a later choice.
    handoff = consume_inspector_edit_handoff()
    if handoff is not None:
        previous_idx = state.selected_sample_idx
        if (
            state.select_sample_by_observation_id(handoff["observation_id"])
            and state.selected_sample_idx != previous_idx
        ):
            # The sidebar picker rendered earlier in this run; rerun so it
            # shows the run the Inspector is about to display.
            st.rerun()

    # Get selected sample
    sample = state.selected_sample
    if sample is None:
        st.info("Select a sample from the sidebar.")
        return

    # When the user navigates to a different sample, discard any staged-but-not-committed
    # exclusions for the incoming sample and reset the chart version so stale Plotly
    # point-selection state is cleared.  Committed exclusions (in sample.metadata) are
    # unaffected — only the un-applied multiselect staging is discarded.
    _nav_key = "_insp_last_sample"
    _cur_key = get_sample_state_key(sample)
    if st.session_state.get(_nav_key) not in (None, _cur_key):
        st.session_state.pop(f"excluded_{_cur_key}", None)
        _cv = f"chart_ver_{_cur_key}"
        st.session_state[_cv] = st.session_state.get(_cv, 0) + 1
    st.session_state[_nav_key] = _cur_key

    # Compact review strip: navigation header, then the isotope/ratio selectors
    # beside the active cycle-window and exclusion summary, then the staged
    # cycle and exclusion forms. The header and summary slots are filled once
    # those forms have resolved the current window and staged exclusions.
    # The header (run name, counts, arrows) stays in view while the page
    # scrolls (theme CSS on INSPECTOR_STICKY_HEADER_KEY); the arrows' scope
    # row sits below it and scrolls, so the pinned bar stays one row high.
    header_slot = st.container(key=INSPECTOR_STICKY_HEADER_KEY)
    scope_slot = st.container()
    with st.container(key="inspector_selectors"):
        selector_col, summary_col = st.columns([1.2, 1], gap="medium")
    with summary_col:
        summary_slot = st.container()
    with selector_col:
        col_sel1, col_sel2 = st.columns(2)

    with col_sel1:
        isotopes = [
            isotope
            for isotope in (list(sample.intensities.keys()) if sample.intensities else [])
            if isotope.strip().lower() != "cycle"
        ]

        sample_key = get_sample_state_key(sample)
        isotope_pref_key = f"inspector_last_isotope::{sample_key}"
        # Persist isotope selection per sample identity
        last_selected_isotope = st.session_state.get(
            isotope_pref_key,
            st.session_state.get("inspector_last_isotope"),
        )
        default_iso_idx = 0
        if last_selected_isotope and last_selected_isotope in isotopes:
            default_iso_idx = isotopes.index(last_selected_isotope)

        selected_isotope = st.selectbox(
            "Isotope",
            options=isotopes,
            index=default_iso_idx if isotopes else None,
            format_func=format_ratio_label,
            key="inspector_isotope_select",
        ) if isotopes else None

        # Store selected isotope for this sample
        if selected_isotope:
            st.session_state[isotope_pref_key] = selected_isotope
            st.session_state["inspector_last_isotope"] = selected_isotope

    with col_sel2:
        from ui.components.custom_ratio import get_selected_ratios

        # the inspector uses (post-processing if available)
        effective_samples = state.result.samples if state.has_result else state.samples
        selected_ratios = get_selected_ratios(effective_samples)

        # Filter sample's ratios to only show selected ones
        sample_ratios = set(sample.ratios.keys()) if sample.ratios else set()
        ratios = sorted(selected_ratios & sample_ratios)

        ratio_pref_key = f"inspector_last_ratio::{sample_key}"
        # Persist ratio selection per sample identity
        last_selected_ratio = st.session_state.get(ratio_pref_key)
        # Default order (UI/UX small defects A1, A2; owner decision OD1): the
        # review ratio picked in Results, here or in Uncertainty, then this
        # run's remembered ratio, then the element's primary ratio. There is
        # no session-wide "last Inspector ratio" step: it outlived a new file
        # and could reopen the reciprocal ratio (review P2-02).
        review_ratio = get_review_ratio()
        primary_ratio = (
            state.element_config.primary_ratio if state.element_config else None
        )
        default_idx = (
            preferred_ratio_index(
                "inspector_ratio_select",
                ratios,
                [review_ratio, last_selected_ratio, primary_ratio],
            )
            if ratios else 0
        )

        selected_ratio = st.selectbox(
            "Ratio",
            options=ratios,
            index=default_idx if ratios else None,
            format_func=format_ratio_label,
            key="inspector_ratio_select",
            on_change=remember_review_ratio,
            args=("inspector_ratio_select",),
        ) if ratios else None

        # Store selected ratio for this sample
        if selected_ratio:
            st.session_state[ratio_pref_key] = selected_ratio
            unavailable_note = _review_ratio_unavailable_note(
                review_ratio, selected_ratio, ratios, selected_ratios
            )
            if unavailable_note:
                st.info(unavailable_note)
        elif sample_ratios:
            # Nothing is substituted for a missing selection, so say why the
            # screen shows no ratio.
            st.info(
                "No active ratio is recorded for this run; choose active ratios "
                "in Session Configuration."
            )

    # ``selected_ratio`` is the single ratio for the whole screen: the plot,
    # statistics, delta and uncertainty budget all use it, and none of them
    # substitutes another ratio when it is None.

    # Cycle Settings and Manual Exclusions keep their staged widgets; they sit
    # side by side and stack when the workspace is narrow.
    with st.container(key="inspector_controls"):
        cycle_col, exclusion_col = st.columns(2, gap="medium")
    with cycle_col:
        cycle_range = _render_cycle_settings(sample)
    cycle_ranges = _get_cycle_ranges()
    with exclusion_col:
        manual_exclusion_mode = _render_manual_exclusions(sample, cycle_range)
    with header_slot:
        _render_sample_header(
            sample,
            display_config=state.display_config,
            selected_ratio=selected_ratio,
            cycle_range=cycle_range,
            cycle_ranges=cycle_ranges,
            scope_container=scope_slot,
        )
    # The settings the result was processed with, resolved once per render
    # for the summary and the correction chain.
    result_config = _processed_processing_config(state)
    with summary_slot:
        _render_review_context_summary(
            sample,
            cycle_range,
            selected_ratio=selected_ratio,
            # The filter active at Execute, not a setting changed since.
            result_config=result_config,
        )

    st.divider()

    with st.expander("Plot display", expanded=False):
        # These controls affect only the Inspector plots below. Their values
        # remain owned by DisplayConfig while this expander or tab is hidden.
        from ui.sidebar import render_plot_display_options

        render_plot_display_options()

    # The two diagnostics sit side by side on wide workspaces and stack when
    # width is limited. Prepare both before rendering so equal columns share
    # the same frame height and legend space, including optional ratio guides.
    intensity_fig = (
        _build_inspector_intensity_figure(
            sample, state.display_config, selected_isotope, selected_ratio, cycle_range,
        )
        if sample.intensities and selected_isotope else None
    )
    ratio_fig = (
        _build_inspector_ratio_figure(sample, state.display_config, selected_ratio, cycle_range)
        if sample.ratios and selected_ratio else None
    )
    _align_inspector_plot_pair(intensity_fig, ratio_fig)
    with st.container(key="inspector_plots"):
        col1, col2 = st.columns([0.5, 0.5])
    with col1:
        _render_intensity_section(
            sample,
            state.display_config,
            selected_isotope,
            selected_ratio,
            cycle_range,
            prepared_figure=intensity_fig,
        )
    with col2:
        _render_ratio_section(
            sample,
            state.display_config,
            selected_ratio,
            cycle_range,
            manual_exclusion_mode=manual_exclusion_mode,
            prepared_figure=ratio_fig,
        )

    runtime_delta = None
    from domain.pb_standard_calibration import calibration_requested, calibrated_delta_requested
    delta_requested = bool(
        state.element_config and state.processing_config and state.element_config.supports_delta
        and (
            calibrated_delta_requested(getattr(state.element_config, "symbol", ""), state.processing_config)
            if calibration_requested(getattr(state.element_config, "symbol", ""), state.processing_config)
            else state.processing_config.enable_delta
        )
    )
    if selected_ratio and delta_requested:
        state_samples = state.result.samples if state.has_result else (state.samples or [])
        runtime_delta = compute_runtime_delta(
            sample,
            selected_ratio,
            state_samples,
            cycle_ranges=cycle_ranges,
            filter_method=state.processing_config.filter_method,
            filter_threshold=state.processing_config.get_active_filter_threshold(),
            processing_config=state.processing_config,
            element_config=state.element_config,
            calibration_freshness=current_pb_calibration_freshness(state),
        )

    st.subheader("Summary Statistics")

    intensity_stats = _render_intensity_stats(
        sample,
        state.display_config,
        selected_isotope,
        selected_ratio,
        cycle_range,
    )
    quick_stats_kwargs = (
        {"runtime_delta": runtime_delta}
        if runtime_delta is not None
        else {}
    )
    ratio_stats = _render_quick_stats(
        sample,
        state.display_config,
        selected_ratio,
        cycle_range,
        cycle_ranges,
        **quick_stats_kwargs,
    )
    _render_statistics_table(intensity_stats, ratio_stats)

    if runtime_delta is not None and selected_ratio:
        st.divider()
        _render_delta_section(
            sample,
            selected_ratio,
            runtime_delta,
            state.display_config,
            frame_reference=ratio_fig if ratio_fig is not None else intensity_fig,
        )

    # Corrections and uncertainty (if processed)
    if state.has_result:
        st.divider()
        _render_correction_summary(
            sample, selected_ratio, cycle_range, cycle_ranges, config=result_config,
        )


def _render_cycle_settings(sample: Sample) -> tuple:
    """Render cycle range settings with global/per-sample option.

    Returns
    -------
    Tuple of (start_cycle, end_cycle) for the current sample.
    """
    state = get_state()
    n_cycles = sample_cycle_count(sample)

    with st.expander("Cycle Settings", expanded=False):
        # Global vs per-sample toggle
        apply_global = st.checkbox(
            "Apply same cycle range to all samples",
            value=state.global_cycle_range_enabled,
            key="global_cycle_range_toggle",
        )
        if state.global_cycle_range_enabled != apply_global:
            state.processing_config.global_cycle_range = apply_global
            state.global_cycle_range_enabled = apply_global

        if apply_global:
            # Use the minimum cycle count so the range is valid for every
            # sample; using the largest count would exceed shorter runs.
            # Runs with no cycle data at all are left out: counting them as 0
            # would collapse the shared window for the whole session to 1–1.
            all_counts = [
                count for count in (sample_cycle_count(s) for s in (state.samples or []))
                if count > 0
            ]
            common_max_cycles = min(all_counts) if all_counts else n_cycles
            # Safety: must be at least 1
            common_max_cycles = max(common_max_cycles, 1)

            raw_global_range = state.global_cycle_range or (1, common_max_cycles)
            global_range = clamp_cycle_range(raw_global_range, max_cycles=common_max_cycles)

            cycle_range = (1, 1) if common_max_cycles == 1 else st.slider(
                "Cycle Range (All Samples)",
                min_value=1,
                max_value=common_max_cycles,
                value=global_range,
                key="global_cycle_range_slider",
            )
            state.global_cycle_range = cycle_range

            st.caption(f"Applied to all {len(state.samples)} samples")
        else:
            # Per-sample cycle range - stored in session state by stable sample key.
            sample_key = get_sample_state_key(sample)
            range_key = f"cycle_range_{sample_key}"

            n_cycles_safe = max(1, n_cycles)
            # A run without a window of its own opens at its full range; no
            # window is ever taken from another run sharing its name.
            raw_existing_range = st.session_state.get(range_key)
            if raw_existing_range is None:
                raw_existing_range = (1, n_cycles_safe)
            existing_range = clamp_cycle_range(raw_existing_range, max_cycles=n_cycles_safe)

            cycle_range = (1, 1) if n_cycles_safe == 1 else st.slider(
                f"Cycle Range ({sample.name} | Run {sample.run_number})",
                min_value=1,
                max_value=n_cycles_safe,
                value=existing_range,
                key=f"cycle_range_slider_{sample_key}",
            )
            # Windows are stored per run only. A name-keyed copy would be
            # adopted by any other run sharing the name (and narrow its
            # statistics) the first time that run is opened.
            st.session_state[range_key] = cycle_range
            # Structural path avoids legacy key-prefix collisions for sample
            # names that look like widget keys, e.g. "slider_*".
            structural_ranges = st.session_state.setdefault(_CYCLE_RANGES_STATE_KEY, {})
            structural_ranges[sample_key] = cycle_range

    return cycle_range


def _hide_plot_grids(fig):
    """Force Inspector diagnostic plots to stay gridless."""
    if fig is None:
        return None
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig


def _apply_inspector_plot_sizing(fig, *, external_title: bool = False) -> None:
    """Apply consistent screen and export sizing to Inspector figures."""
    if external_title:
        fig.update_layout(title_text="")
        legend_rows = sum(
            1 for trace in fig.data
            if trace.name and trace.showlegend is not False and trace.visible is not False
        ) if fig.layout.showlegend is not False else 0
        top_margin = 24 + 38 * legend_rows
        height = max(float(fig.layout.height or 550), top_margin + 90 + 360)
        fig.update_layout(
            height=height,
            margin=dict(l=180, r=30, t=top_margin, b=90, autoexpand=False),
            legend=dict(
                # One column in the paired view; two at the 1200 px download
                # width, without needing a separate export-only figure.
                orientation="h", entrywidth=420, entrywidthmode="pixels",
                x=0, xanchor="left",
                yref="paper", y=1 + 12 / (height - top_margin - 90),
                yanchor="bottom",
            ),
        )
        fig.layout.legend.maxheight = None
    elif fig.layout.legend.orientation == "h":
        # Ratio layers and their statistical guides can require four or more
        # legend rows. Reserve a fixed header rather than constraining the
        # legend's height, which clips later rows behind the plot frame.
        # The legend bottom still remains 12 px above the frame.
        plot_area_height = max(
            float(fig.layout.height or 550) - 210 - 85,
            1,
        )
        fig.update_layout(
            legend=dict(
                entrywidth=0, entrywidthmode="pixels",
                yref="paper", y=1 + 12 / plot_area_height, yanchor="bottom",
            ),
            title=dict(y=0.99, yanchor="top", yref="container"),
            margin=dict(t=210, b=85, autoexpand=False),
        )
        fig.layout.legend.maxheight = None
    fig.update_layout(
        autosize=True,
        font=dict(size=_INSPECTOR_PLOT_TICK_FONT_SIZE),
        title=dict(font=dict(size=_INSPECTOR_PLOT_TITLE_FONT_SIZE)),
        legend=dict(font=dict(size=_INSPECTOR_PLOT_LEGEND_FONT_SIZE)),
    )
    fig.update_xaxes(
        tickfont=dict(size=_INSPECTOR_PLOT_TICK_FONT_SIZE),
        title_font=dict(size=_INSPECTOR_PLOT_AXIS_TITLE_FONT_SIZE),
        title_standoff=20,
        automargin=True,
    )
    fig.update_yaxes(
        tickfont=dict(size=_INSPECTOR_PLOT_TICK_FONT_SIZE),
        title_font=dict(size=_INSPECTOR_PLOT_AXIS_TITLE_FONT_SIZE),
        title_standoff=20,
        automargin=True,
    )
    fig.update_annotations(font=dict(size=_INSPECTOR_PLOT_ANNOTATION_FONT_SIZE))


def _align_inspector_plot_pair(*figures) -> None:
    """Keep paired plot frames aligned despite different legend row counts."""
    available = [fig for fig in figures if fig is not None]
    if len(available) < 2:
        return
    top = max(fig.layout.margin.t for fig in available)
    bottom = max(fig.layout.margin.b for fig in available)
    height = max(max(fig.layout.height for fig in available), top + bottom + 360)
    for fig in available:
        fig.update_layout(
            height=height, margin=dict(t=top, b=bottom),
            legend=dict(y=1 + 12 / (height - top - bottom)),
        )


def _match_inspector_plot_frame(fig, reference) -> None:
    """Give *fig* the plot frame of *reference*, a figure already drawn above.

    Used for the delta plot below the intensity/ratio pair: the same top and
    bottom margins and the same frame height, so the three frames match. A
    figure needing more room (more legend rows, a taller frame) keeps it.
    *reference* is not changed.
    """
    if reference is None:
        return
    ref_margin, own_margin = reference.layout.margin, fig.layout.margin
    top = max(own_margin.t, ref_margin.t)
    bottom = max(own_margin.b, ref_margin.b)
    frame = max(
        reference.layout.height - ref_margin.t - ref_margin.b,
        fig.layout.height - own_margin.t - own_margin.b,
    )
    fig.update_layout(
        height=top + bottom + frame, margin=dict(t=top, b=bottom),
        legend=dict(y=1 + 12 / frame),
    )


def _build_inspector_download_figure(fig):
    """Fit the export header to its two-column legend, independently of the pair."""
    import plotly.graph_objects as go

    download_fig = go.Figure(fig)
    entries = sum(
        1 for trace in download_fig.data
        if trace.name and trace.showlegend is not False and trace.visible is not False
    ) if download_fig.layout.showlegend is not False else 0
    rows = (entries + 1) // 2
    top = 24 + 38 * rows
    height = max(_INSPECTOR_PLOT_EXPORT_HEIGHT, top + 90 + 360)
    download_fig.update_layout(
        width=_INSPECTOR_PLOT_EXPORT_WIDTH, height=height,
        margin=dict(t=top, b=90),
        legend=dict(y=1 + 12 / (height - top - 90)),
    )
    return download_fig


def _render_inspector_plot_download(fig, config, *, key: str, observation_id: str = "") -> None:
    """Offer the Inspector figure at its independent download size."""
    options = config["toImageButtonOptions"]
    image_format = options["format"]
    figure_download.render_figure_download(
        _build_inspector_download_figure(fig),
        image_format=image_format,
        filename=options["filename"],
        key=key,
        scale=3 if image_format == "png" else 1,
        scope=str(observation_id or ""),
        source="ui/tabs/inspector.py",
        help_text=(
            "Downloads the whole plot with the current display settings and cycle "
            "window; the file name includes the sample and channel. Zoom and "
            "legend clicks made in the browser are not included; use the camera "
            "icon in the plot toolbar to save the current view."
        ),
    )


def _navigate_to_sample(state, target_idx: int) -> None:
    """Synchronize Inspector and sidebar selection before the interaction rerun."""
    samples = (state.result.samples if state.has_result else state.samples) or []
    if not 0 <= target_idx < len(samples):
        return
    clear_inspector_edit_handoff()
    state.select_sample(target_idx)
    st.session_state["sample_selectbox_picker"] = samples[target_idx].observation_id


def _effective_ratio_values(
    sample: Sample,
    display_config: DisplayConfig,
    selected_ratio: Optional[str],
    cycle_range: Optional[tuple],
    cycle_ranges: Optional[dict],
) -> tuple[np.ndarray, str]:
    """Return the values used by the selected-ratio Inspector statistics."""
    if selected_ratio is None:
        return np.asarray([], dtype=float), ""
    state = get_state()
    data, label = _select_visible_ratio_layer(
        sample,
        selected_ratio,
        display_config,
        element_cfg=state.element_config,
    )
    if data is None:
        return np.asarray([], dtype=float), label
    active_cycle_ranges = _resolve_active_cycle_ranges(
        sample,
        cycle_range=cycle_range,
        cycle_ranges=cycle_ranges,
    )
    processing_config = state.processing_config
    return (
        _extract_runtime_valid_values(
            data.values,
            data.mask,
            sample.name,
            sample_key=get_sample_state_key(sample),
            cycle_range=cycle_range,
            cycle_ranges=active_cycle_ranges,
            filter_method=(processing_config.filter_method if processing_config else "None"),
            filter_threshold=(processing_config.get_active_filter_threshold() if processing_config else 2.0),
        ),
        label,
    )


# IN1 (UI/UX plan 2): the ◀ / ▶ arrows move through a chosen scope of runs.
# "All runs" stays the default (OD9), so the arrows behave as before unless
# the analyst picks another scope.
INSPECTOR_NAV_ALL = "All runs"
INSPECTOR_NAV_FILTERED = "Filtered runs"
INSPECTOR_NAV_SAME_TYPE = "Same sample type"
INSPECTOR_NAV_SCOPES = (INSPECTOR_NAV_ALL, INSPECTOR_NAV_FILTERED, INSPECTOR_NAV_SAME_TYPE)
_INSPECTOR_NAV_SCOPE_KEY = "_insp_nav_scope"


@dataclass(frozen=True)
class InspectorNavTargets:
    """Where the arrows go within one scope.

    ``scope`` lists the session indices in the scope, in session order.
    ``position`` is 1-based, or ``None`` when the open run is not in the
    scope; the arrows then go to the nearest scope runs before and after it.
    """

    scope: Tuple[int, ...]
    previous: Optional[int]
    next: Optional[int]
    position: Optional[int]


def inspector_nav_scope_indices(
    samples: Sequence[Sample],
    current_idx: int,
    scope: str,
    *,
    filtered_indices: Sequence[int] = (),
) -> Tuple[int, ...]:
    """Session indices in *scope*: all runs, the sidebar's filtered runs, or
    the runs of the open run's type (STD, SMP, BLK or QC)."""
    if scope == INSPECTOR_NAV_FILTERED:
        return tuple(sorted(int(i) for i in filtered_indices))
    if scope == INSPECTOR_NAV_SAME_TYPE and 0 <= current_idx < len(samples):
        code = sample_type_code(samples[current_idx])
        return tuple(i for i, s in enumerate(samples) if sample_type_code(s) == code)
    return tuple(range(len(samples)))


def inspector_nav_targets(scope: Sequence[int], current_idx: int) -> InspectorNavTargets:
    ordered = tuple(sorted(scope))
    previous = max((i for i in ordered if i < current_idx), default=None)
    following = min((i for i in ordered if i > current_idx), default=None)
    position = ordered.index(current_idx) + 1 if current_idx in ordered else None
    return InspectorNavTargets(
        scope=ordered, previous=previous, next=following, position=position
    )


def _nav_run_label(sample: Sample) -> str:
    return f"{sample.name} · run {sample.run_number}"


def inspector_nav_text(
    samples: Sequence[Sample],
    targets: InspectorNavTargets,
    scope: str,
) -> str:
    """One line with the position in the scope and both destinations.

    For example "◀ 021_IRMM-016 · run 21 · 22 of 43 in Filtered runs ·
    024_LSVEC · run 24 ▶"; "start" or "end" at the ends of the scope.
    """
    scope_name = scope.lower() if scope != INSPECTOR_NAV_ALL else "all runs"
    if not targets.scope:
        if scope == INSPECTOR_NAV_FILTERED:
            return "No runs match the sidebar filter; the arrows are off."
        return "No runs in this scope; the arrows are off."
    total = len(targets.scope)
    if targets.position is not None:
        where = f"{targets.position} of {total} in {scope_name}"
    elif scope == INSPECTOR_NAV_FILTERED:
        where = f"this run is hidden by the sidebar filter ({total} filtered runs)"
    else:
        where = f"this run is not in {scope_name} ({total} runs)"
    before = (
        f"◀ {_nav_run_label(samples[targets.previous])}"
        if targets.previous is not None
        else f"◀ start of {scope_name}"
    )
    after = (
        f"{_nav_run_label(samples[targets.next])} ▶"
        if targets.next is not None
        else f"end of {scope_name} ▶"
    )
    return f"{before} · {where} · {after}"


def _nav_button_help(
    samples: Sequence[Sample], target: Optional[int], scope: str, *, forward: bool
) -> str:
    scope_name = scope.lower() if scope != INSPECTOR_NAV_ALL else "all runs"
    if target is None:
        return f"{'End' if forward else 'Start'} of {scope_name}"
    return f"{'Next' if forward else 'Previous'} in {scope_name}: {_nav_run_label(samples[target])}"


def _render_sample_header(
    sample: Sample,
    *,
    display_config: Optional[DisplayConfig] = None,
    selected_ratio: Optional[str] = None,
    cycle_range: Optional[tuple] = None,
    cycle_ranges: Optional[dict] = None,
    scope_container: Any = None,
) -> None:
    """Render the sample header with type badge, excluded state, valid/total,
    and Prev/Next navigation buttons.

    The arrows' scope row ("Arrows move through" and the where-to caption) is
    drawn in *scope_container* when given, so the tab can keep it outside the
    pinned header; otherwise it goes in a container below the header row.
    """
    state = get_state()
    all_samples = (state.result.samples if state.has_result else state.samples) or []
    current_idx = state.selected_sample_idx

    stype = sample.sample_type.upper()
    badge_class = f"badge-{stype.lower()[:3]}"
    is_excluded = bool(sample.metadata.get("excluded", False))
    excluded_html = (
        ' <span class="badge-exc">EXCLUDED</span>'
        if is_excluded else ""
    )

    valid_count = None
    accepted_label = "Accepted"
    if display_config is not None and selected_ratio is not None:
        valid_values, _ = _effective_ratio_values(
            sample, display_config, selected_ratio, cycle_range, cycle_ranges
        )
        valid_count = len(valid_values)
        accepted_label = f"Accepted · {format_ratio_label(selected_ratio)}"

    col_name, col_run, col_cyc, col_valid, col_prev, col_next = st.columns(
        [3, 0.8, 0.8, 0.9, 0.65, 0.65]
    )

    with col_name:
        st.markdown(
            f'<h3 style="margin-bottom: 0.2rem;">{html.escape(sample.name)} '
            f'<span class="{badge_class}">{stype}</span>'
            f'{excluded_html}</h3>',
            unsafe_allow_html=True,
        )

    with col_run:
        st.metric("Run", sample.run_number)

    with col_cyc:
        st.metric("Cycles", sample_cycle_count(sample))

    with col_valid:
        if valid_count is not None:
            n_in_range = (
                cycle_range[1] - cycle_range[0] + 1
                if cycle_range is not None
                else sample.n_cycles
            )
            st.metric(accepted_label, f"{valid_count}/{n_in_range}")
        else:
            st.metric(accepted_label, "—")

    # IN1: the scope selector comes first so the arrows know their targets;
    # it is drawn in its own row below the header.
    scope_row = scope_container if scope_container is not None else st.container()
    with scope_row:
        col_scope, col_where = st.columns([1.3, 4.5])
        with col_scope:
            if st.session_state.get(_INSPECTOR_NAV_SCOPE_KEY) not in INSPECTOR_NAV_SCOPES:
                st.session_state[_INSPECTOR_NAV_SCOPE_KEY] = INSPECTOR_NAV_ALL
            scope = st.selectbox(
                "Arrows move through",
                INSPECTOR_NAV_SCOPES,
                key=_INSPECTOR_NAV_SCOPE_KEY,
                help=(
                    "All runs: every run in the session. Filtered runs: the runs "
                    "the sidebar list shows (type tick boxes and search). Same "
                    "sample type: runs of this run's type."
                ),
            )
        filtered_indices = (
            [i for i, _sample in sidebar_filtered_samples(all_samples, st.session_state)]
            if scope == INSPECTOR_NAV_FILTERED
            else ()
        )
        targets = inspector_nav_targets(
            inspector_nav_scope_indices(
                all_samples, current_idx, scope, filtered_indices=filtered_indices
            ),
            current_idx,
        )
        with col_where:
            st.caption(inspector_nav_text(all_samples, targets, scope))

    with col_prev:
        # Mirrors the established selection pattern (sidebar.py:819) — commit the
        # index through the bounds-checked setter, then rerun so the tab body
        # re-reads state.selected_sample from the top.
        if st.button(
            "◀",
            key="_insp_nav_prev_btn",
            disabled=targets.previous is None,
            help=_nav_button_help(all_samples, targets.previous, scope, forward=False),
            width="stretch",
            on_click=_navigate_to_sample,
            args=(state, -1 if targets.previous is None else targets.previous),
        ):
            pass

    with col_next:
        if st.button(
            "▶",
            key="_insp_nav_next_btn",
            disabled=targets.next is None,
            help=_nav_button_help(all_samples, targets.next, scope, forward=True),
            width="stretch",
            on_click=_navigate_to_sample,
            args=(state, -1 if targets.next is None else targets.next),
        ):
            pass


def _build_inspector_intensity_figure(sample, display_config, selected_isotope, selected_ratio, cycle_range):
    """Prepare the intensity figure before paired layout is resolved."""
    plot_height = min(int(get_state().plot_config.get("height", 650)), 550)

    # Single isotope plot (larger, focused) with cycle range
    # Note: show_threshold=False for intensity (threshold lines only for ratios)
    fig = create_single_isotope_plot(
        sample,
        selected_isotope,
        show_raw=display_config.show_raw,
        show_corrected=display_config.show_corrected,
        show_interference=display_config.show_interference_corrected,
        show_outliers=display_config.show_outliers,
        show_threshold=False,
        height=plot_height,
        cycle_range=cycle_range,
        selected_ratio=selected_ratio,
    )
    _hide_plot_grids(fig)
    _apply_inspector_plot_sizing(fig, external_title=True)
    return fig


def _render_intensity_section(
    sample: Sample,
    display_config: DisplayConfig,
    selected_isotope: Optional[str] = None,
    selected_ratio: Optional[str] = None,
    cycle_range: tuple = None,
    *,
    prepared_figure=None,
) -> None:
    """Render intensity plots section."""

    if not sample.intensities:
        st.caption("No intensity data available.")
        return

    if selected_isotope is None:
        selected_isotope = list(sample.intensities.keys())[0]
    st.subheader(f"Intensity — {format_ratio_label(selected_isotope)}")

    fig = prepared_figure
    if fig is None:
        fig = _build_inspector_intensity_figure(
            sample, display_config, selected_isotope, selected_ratio, cycle_range,
        )
    plot_height = int(fig.layout.height)
    isotope_slug = export_name_part(selected_isotope)
    sample_slug = export_name_part(sample.name)
    intensity_plot_config = get_plotly_config(
        f"traceiso_{sample_slug}_{isotope_slug}_intensity",
        width=_INSPECTOR_PLOT_EXPORT_WIDTH,
        height=_INSPECTOR_PLOT_EXPORT_HEIGHT,
    )
    intensity_plot_config["responsive"] = True
    st.plotly_chart(
        fig,
        width="stretch",
        height=plot_height,
        key=f"inspector_intensity_main_{selected_isotope}",
        config=intensity_plot_config,
    )
    _render_inspector_plot_download(
        fig,
        intensity_plot_config,
        key=f"inspector_intensity_download_{get_sample_state_key(sample)}_{selected_isotope}",
        observation_id=sample.observation_id,
    )


def _build_inspector_ratio_figure(sample, display_config, selected_ratio, cycle_range):
    """Prepare ratio traces and staged markers before paired layout is resolved."""
    state = get_state()
    iif_label = _get_iif_like_plot_label(sample, selected_ratio)

    # Overlay only the pending change (I2): cycles the draft adds to the
    # applied exclusions. Applied exclusions are already drawn by the plot's
    # own excluded-cycle styling and are not "staged".
    sample_key = get_sample_state_key(sample)
    widget_key = f"excluded_{sample_key}"
    n_cycles = sample_cycle_count(sample)
    applied = {
        int(c) for c in (sample.metadata.get("manual_exclusions") or [])
        if 1 <= int(c) <= n_cycles
    }
    draft = {int(c) for c in st.session_state.get(widget_key, sorted(applied))}
    staged_cycles = sorted(draft - applied) or None

    plot_height = min(int(state.plot_config.get("height", 650)), 550)

    # Single ratio plot (no CRM line — that belongs in Results Overview)
    fig = create_single_ratio_plot(
        sample,
        selected_ratio,
        show_raw=display_config.show_raw,
        show_corrected=display_config.show_corrected,
        show_drift=display_config.show_drift_corrected,
        show_interference=(
            bool(
                (state.element_config and state.element_config.has_interference)
                or sample.interference_corrected_ratios
            )
            and display_config.show_interference_corrected
        ),
        show_iif=display_config.show_iif_corrected,
        show_pb_standard=display_config.show_pb_standard_corrected,
        show_sr_standard=display_config.show_sr_standard_corrected,
        show_filtered_raw=display_config.show_filtered_raw,
        show_filtered_corrected=display_config.show_filtered_corrected,
        show_threshold=display_config.show_threshold_lines,
        show_outliers=display_config.show_outliers,
        threshold_basis=display_config.threshold_line_basis,
        show_stats_box=display_config.show_ratio_stats_box,
        stats_statistic=display_config.ratio_stats_statistic,
        iif_label=iif_label,
        height=plot_height,
        cycle_range=cycle_range,
        staged_cycles=staged_cycles,
    )
    _hide_plot_grids(fig)
    _apply_inspector_plot_sizing(fig, external_title=True)
    return fig


def _render_ratio_section(
    sample: Sample,
    display_config: DisplayConfig,
    selected_ratio: Optional[str] = None,
    cycle_range: tuple = None,
    *,
    manual_exclusion_mode: bool = False,
    prepared_figure=None,
) -> None:
    """Render ratio plots section."""

    if not sample.ratios:
        st.caption("No ratio data available.")
        return

    if selected_ratio is None:
        # The reason is shown beside the ratio picker; plotting another ratio
        # here would show data the operator did not select.
        return
    st.subheader(f"Ratio — {format_ratio_label(selected_ratio)}")

    state = get_state()
    sample_key = get_sample_state_key(sample)
    widget_key = f"excluded_{sample_key}"
    fig = prepared_figure
    if fig is None:
        fig = _build_inspector_ratio_figure(sample, display_config, selected_ratio, cycle_range)
    plot_height = int(fig.layout.height)
    sync_key = f"{widget_key}__sync"
    reset_key = f"ratio_view_reset_{sample_key}_{selected_ratio}"
    # chart_ver is incremented by Apply/Revert so the chart gets a fresh key
    # (and therefore no stale Plotly selection state) after each commit.
    chart_ver = st.session_state.get(f"chart_ver_{sample_key}", 0)
    selection_ver_key = f"selection_ver_{sample_key}"
    selection_ver = st.session_state.get(selection_ver_key, 0)
    reset_ver = st.session_state.get(reset_key, 0)
    chart_key = (
        f"inspector_ratio_main_{sample_key}_{selected_ratio}_cv{chart_ver}"
        f"_manual{int(manual_exclusion_mode)}_sv{selection_ver}_rv{reset_ver}"
    )

    ratio_slug = export_name_part(selected_ratio)
    sample_slug = export_name_part(sample.name)
    ratio_plot_config = get_plotly_config(
        f"traceiso_{sample_slug}_{ratio_slug}",
        width=_INSPECTOR_PLOT_EXPORT_WIDTH,
        height=_INSPECTOR_PLOT_EXPORT_HEIGHT,
    )
    ratio_plot_config["responsive"] = True
    if manual_exclusion_mode:
        for trace in fig.data:
            if "markers" in str(getattr(trace, "mode", "")):
                trace.selected.marker.opacity = 1.0
                trace.unselected.marker.opacity = 1.0
        def _on_ratio_point_select() -> None:
            # No name-keyed mirror: with repeated sample names it would carry
            # one run's staged cycles into another.
            _stage_cycles_from_selection(
                st.session_state,
                chart_key=chart_key,
                widget_key=widget_key,
                selection_ver_key=selection_ver_key,
                sync_key=sync_key,
            )

        st.plotly_chart(
            fig,
            width="stretch",
            height=plot_height,
            key=chart_key,
            config=ratio_plot_config,
            on_select=_on_ratio_point_select,
            selection_mode="points",
        )
    else:
        st.plotly_chart(
            fig,
            width="stretch",
            height=plot_height,
            key=chart_key,
            config=ratio_plot_config,
        )
    _render_inspector_plot_download(
        fig,
        ratio_plot_config,
        key=f"inspector_ratio_download_{sample_key}_{selected_ratio}",
        observation_id=sample.observation_id,
    )
    if st.button(
        "Reset ratio view",
        key=f"{reset_key}_button",
        help="Restore the full cycle and ratio ranges without changing exclusions or data.",
    ):
        st.session_state[reset_key] = st.session_state.get(reset_key, 0) + 1
        st.rerun()
    from domain.sr_standard_calibration import sr_calibration_message
    sr_caption = sr_calibration_message(sample, selected_ratio)
    if sr_caption:
        st.warning(sr_caption)
    hg_caption = _hg_correction_caption(sample, selected_ratio)
    if hg_caption:
        st.caption(hg_caption)
    calibration_caption = _pb_calibration_caption(
        sample, selected_ratio, current_pb_calibration_freshness(state),
    )
    if calibration_caption:
        st.caption(calibration_caption)
    if manual_exclusion_mode:
        st.caption(
            "Manual exclusion mode is active. Click a point to stage/un-stage it, "
            "then use Apply Exclusions above the plots to commit."
        )


def _apply_selected_ratio_mask(
    sample: Sample,
    base_mask: np.ndarray,
    selected_ratio: Optional[str] = None,
    *,
    cycle_range: Optional[tuple] = None,
    cycle_ranges: Optional[dict] = None,
) -> np.ndarray:
    """Return *base_mask* constrained by the selected ratio's accepted cycles."""
    mask = np.asarray(base_mask, dtype=bool).copy()
    if not selected_ratio:
        return mask

    ratio_cd = get_processing_ratio_data(sample, selected_ratio)
    if ratio_cd is None:
        return mask

    state = get_state()
    processing_config = getattr(state, "processing_config", None)
    filter_method = processing_config.filter_method if processing_config else "None"
    filter_threshold = (
        processing_config.get_active_filter_threshold()
        if processing_config
        else DEFAULT_OUTLIER_THRESHOLD_SD
    )
    active_cycle_ranges = _resolve_active_cycle_ranges(
        sample,
        cycle_range=cycle_range,
        cycle_ranges=cycle_ranges,
    )
    ratio_mask = get_runtime_mask(
        ratio_cd.values,
        ratio_cd.mask,
        sample.name,
        cycle_ranges=active_cycle_ranges,
        sample_key=get_sample_state_key(sample),
        filter_method=filter_method,
        filter_threshold=filter_threshold,
    )
    n = min(len(mask), len(ratio_mask))
    if n > 0:
        mask[:n] = mask[:n] & ratio_mask[:n]
    return mask


@dataclass(frozen=True)
class InspectorStatsColumn:
    """One series (intensity or ratio) of already-formatted Inspector statistics."""

    heading: str
    cells: Dict[str, str] = field(default_factory=dict)
    note: Optional[str] = None


# Row order of the shared statistics table. A series omits rows it does not
# report; those cells read "not reported" rather than a value-like placeholder,
# so they cannot be mistaken for an undefined or unavailable statistic.
_STATISTIC_ROWS = (
    "Mean ± 2SD",
    "SD",
    "SE",
    "RSD",
    "RSE",
    "n accepted",
    "SSB-corrected mean",
    "SSB K factor",
    "δ ± 2SD",
    # Pb-standard calibrated delta (only the chosen precision row is present).
    "δ",
    "Cycle scatter (SD)",
    "Precision of the mean (SE)",
    "Combined uncertainty / MC",
)
_NOT_REPORTED = "not reported"
_UNAVAILABLE = MISSING
_CYCLES_HEADING = "Cycles, accepted / available"
_CYCLE_COUNTS_COLUMN = DataColumn("cycles", _CYCLES_HEADING, kind="count")
_PERCENT_STATS_COLUMN = DataColumn("percent", "Spread (%)", kind="percent")
# Means and cycle spreads by series: ratios and δ in the Results Summary Table
# digits (owner decision 2026-12-18); intensities in V, which no Results column
# shows, at four significant figures.
_MEAN_COLUMNS = {
    "ratio": DataColumn("value", "Mean", kind="ratio"),
    "delta": DataColumn("value", "δ (‰)", kind="delta"),
    "intensity": DataColumn("value", "Mean (V)", kind="working"),
}
_SPREAD_COLUMNS = {
    "ratio": DataColumn("value", "Spread", kind="working", fmt=spread_formatter("ratio")),
    "delta": DataColumn("value", "Spread (‰)", kind="working", fmt=spread_formatter("delta")),
    "intensity": DataColumn("value", "Spread (V)", kind="working"),
}
_SPREAD_NEEDS_TWO_CYCLES = (
    "SD, SE, RSD and RSE need at least two accepted cycles."
)
# Rows whose missing marker also needs the two-cycle note.
_SPREAD_ROWS = ("SD", "Cycle scatter (SD)", "Precision of the mean (SE)")


def _mean_2sd_cell(
    mean: float, sd: Optional[float], *, of: str = "ratio", unit: str = ""
) -> str:
    """"Mean ± 2 SD" of cycles; the mean alone when the SD cannot be estimated.

    A bare "± -" could be read as a minus sign; the SD row then shows the
    missing marker and the table note explains it.
    """
    mean_text = cell_text(_MEAN_COLUMNS[of], {"value": mean})
    if mean_text == MISSING:
        return MISSING
    spread = _spread_cell(2 * sd if sd is not None else None, of=of)
    body = mean_text if spread == MISSING else f"{mean_text} ± {spread}"
    return f"{body} {unit}".strip()


def _spread_cell(value: Optional[float], *, of: str = "ratio", unit: str = "") -> str:
    """SD or SE of the cycles, or the missing marker when it cannot be estimated."""
    text = cell_text(_SPREAD_COLUMNS[of], {"value": value})
    return f"{text} {unit}" if unit and text != MISSING else text


def _percent_spread_cell(value: float) -> str:
    text = cell_text(_PERCENT_STATS_COLUMN, {"percent": value})
    return f"{text}%" if text != MISSING else text


def _render_statistics_table(*columns: Optional[InspectorStatsColumn]) -> None:
    """Render the intensity and ratio statistics as one aligned table."""
    series = [column for column in columns if isinstance(column, InspectorStatsColumn)]
    if not series:
        return
    # Known rows in a fixed order, then any other reported statistic, so a
    # value a builder supplies can never be dropped by an incomplete list.
    names = [name for name in _STATISTIC_ROWS if any(name in c.cells for c in series)]
    for column in series:
        names.extend(name for name in column.cells if name not in names)
    headings = {
        "Mean ± 2SD": "Mean ± 2 SD of cycles",
        "n accepted": _CYCLES_HEADING,
        "δ ± 2SD": "δ ± 2 SD of cycles",
    }
    rows = [
        (headings.get(name, name), [column.cells.get(name, _NOT_REPORTED) for column in series])
        for name in names
    ]
    notes = [column.note for column in series if column.note]
    if any(
        column.cells.get(row) == _UNAVAILABLE
        for column in series
        for row in _SPREAD_ROWS
    ):
        notes.append(_SPREAD_NEEDS_TWO_CYCLES)
    render_statistics_table(
        ["Statistic", *[column.heading for column in series]],
        rows,
        caption=" ".join(notes) or None,
    )


def _render_review_context_summary(
    sample: Sample,
    cycle_range: Optional[tuple],
    *,
    selected_ratio: Optional[str] = None,
    result_config=None,
) -> None:
    """Show the active cycle window and exclusion counts beside the selectors."""
    state = get_state()
    filter_method = getattr(result_config or state.processing_config, "filter_method", "None")
    render_compact_metadata(
        _review_context_items(
            sample,
            cycle_range,
            apply_global=bool(getattr(state, "global_cycle_range_enabled", False)),
            staged_exclusions=st.session_state.get(f"excluded_{get_sample_state_key(sample)}"),
            selected_ratio=selected_ratio,
            filter_active=filter_method not in (None, "None"),
        ),
        tooltips=_REVIEW_CONTEXT_TOOLTIPS,
    )


MANUAL_EXCLUSIONS_LABEL = "Manual exclusions"
REJECTED_BY_FILTER_LABEL = "Rejected by filter"
OTHER_EXECUTE_EXCLUSIONS_LABEL = "Other exclusions at Execute"
_REVIEW_CONTEXT_TOOLTIPS = {
    MANUAL_EXCLUSIONS_LABEL: (
        "Cycles excluded by hand inside the cycle window; the number in "
        "brackets counts the whole run."
    ),
    # The pipeline records no reason per masked cycle, so both texts say the
    # attribution is inferred, by the rule the cycle hover uses (review P2-05).
    REJECTED_BY_FILTER_LABEL: (
        "Cycles inside the window that the processing mask set at Execute "
        "excludes for the selected ratio, other than manual exclusions. The "
        "mask does not record a reason: a cycle with a finite value is "
        "attributed to the outlier filter that was active at Execute, as in "
        "the cycle hover. A cycle that is both is counted once, as a manual "
        "exclusion. Read only: no mask is changed."
    ),
    OTHER_EXECUTE_EXCLUSIONS_LABEL: (
        "Cycles inside the window that the processing mask set at Execute "
        "excludes and that are not attributed to the outlier filter: no "
        "finite value, a recorded Hg-correction exclusion, or no filter "
        "active at Execute (reason not recorded)."
    ),
}


def _processing_exclusion_counts(
    sample: Sample,
    ratio_name: Optional[str],
    cycle_range: Optional[tuple],
    manual: set,
    *,
    filter_active: bool,
) -> Optional[tuple[int, int]]:
    """``(rejected by filter, other)`` in-window counts from the processing mask.

    Reads the canonical processing ratio layer (``get_processing_ratio_data``)
    and changes nothing. A cycle excluded by hand is left out of both counts,
    so an overlap is counted once, as manual. The pipeline does not record
    which of its checks removed a cycle; as in the cycle hover
    (``cycle_exclusion_source``), a finite value is attributed to the outlier
    filter when one was active at Execute, and a non-finite value, an
    Hg-invalid cycle or any cycle without an active filter to "other".
    """
    if not ratio_name:
        return None
    data = get_processing_ratio_data(sample, ratio_name)
    if data is None:
        return None
    from ui.components.cycle_hover import recorded_exclusions

    values = np.asarray(data.values, dtype=float)
    mask = np.asarray(data.mask, dtype=bool)
    n = len(values)
    start, end = cycle_range if cycle_range else (1, n)
    _, hg_reasons = recorded_exclusions(sample, ratio_name)
    by_filter = other = 0
    for index in range(max(int(start), 1) - 1, min(int(end), n)):
        cycle = index + 1
        if mask[index] or cycle in manual:
            continue
        if filter_active and np.isfinite(values[index]) and cycle not in hg_reasons:
            by_filter += 1
        else:
            other += 1
    return by_filter, other


def _review_context_items(
    sample: Sample,
    cycle_range: Optional[tuple],
    *,
    apply_global: bool,
    staged_exclusions: Optional[list] = None,
    selected_ratio: Optional[str] = None,
    filter_active: bool = True,
) -> list[tuple[str, str]]:
    """Describe the active cycle window and the exclusions inside it.

    Manual counts come from the committed exclusion list and the resolved
    window, the same inputs the Manual Exclusions form reports; staged edits
    are flagged, never counted as applied. With a ratio, cycles the processing
    mask excludes are counted too (UI/UX small defects E1), each cycle once.
    """
    n_cycles = sample_cycle_count(sample)
    persisted = list(sample.metadata.get("manual_exclusions", []) or [])
    in_window, excluded_in_window = _count_exclusions_in_range(persisted, cycle_range, n_cycles)
    start, end = cycle_range if cycle_range else (1, n_cycles)
    scope = "all samples" if apply_global else "this sample"
    excluded = str(excluded_in_window)
    if len(persisted) != excluded_in_window:
        excluded += f" ({len(persisted)} in sample)"
    items = [
        ("Cycle window", f"{start}–{end} ({in_window} of {n_cycles}) · {scope}"),
        (MANUAL_EXCLUSIONS_LABEL, excluded),
    ]
    counts = _processing_exclusion_counts(
        sample,
        selected_ratio,
        cycle_range,
        {int(c) for c in persisted},
        filter_active=filter_active,
    )
    if counts is not None:
        by_filter, other = counts
        items.append((REJECTED_BY_FILTER_LABEL, str(by_filter)))
        if other:
            items.append((OTHER_EXECUTE_EXCLUSIONS_LABEL, str(other)))
    if staged_exclusions is not None and sorted(staged_exclusions) != sorted(persisted):
        items.append(("Pending", "staged exclusions not applied"))
    return items


def _render_intensity_stats(
    sample: Sample,
    display_config: DisplayConfig,
    selected_isotope: Optional[str] = None,
    selected_ratio: Optional[str] = None,
    cycle_range: tuple = None,
) -> Optional[InspectorStatsColumn]:
    """Collect the selected isotope's intensity statistics for the shared table."""
    if selected_isotope is None or not (
        sample.intensities or sample.corrected_intensities or sample.blank_corrected_intensities
    ):
        return

    src_cd, label = _select_visible_intensity_layer(sample, selected_isotope, display_config)
    if src_cd is None:
        return

    sample_key = get_sample_state_key(sample)
    active_cycle_ranges = _resolve_active_cycle_ranges(sample, cycle_range=cycle_range)
    governed_mask = _apply_selected_ratio_mask(
        sample,
        src_cd.mask,
        selected_ratio,
        cycle_range=cycle_range,
        cycle_ranges=active_cycle_ranges,
    )
    valid = _extract_runtime_valid_values(
        src_cd.values,
        governed_mask,
        sample.name,
        sample_key=sample_key,
        cycle_range=cycle_range,
        cycle_ranges=active_cycle_ranges,
        filter_method="None",
        filter_threshold=DEFAULT_OUTLIER_THRESHOLD_SD,
    )
    n_valid = len(valid)
    n_in_range = cycle_range[1] - cycle_range[0] + 1 if cycle_range else sample.n_cycles
    if n_valid == 0:
        return

    mean_val = float(np.mean(valid))
    sd_val = float(np.std(valid, ddof=1)) if n_valid > 1 else np.nan
    se_val = sd_val / np.sqrt(n_valid) if n_valid > 1 else np.nan
    rsd_pct = (sd_val / mean_val * 100) if (n_valid > 1 and mean_val != 0) else np.nan
    rse_pct = (se_val / mean_val * 100) if (n_valid > 1 and mean_val != 0) else np.nan

    mean_2s_str = _mean_2sd_cell(mean_val, sd_val, of="intensity", unit="V")
    sd_str = _spread_cell(sd_val, of="intensity", unit="V")
    se_str = _spread_cell(se_val, of="intensity", unit="V")
    rsd_intensity_str = _percent_spread_cell(rsd_pct)
    rse_intensity_str = _percent_spread_cell(rse_pct)
    return InspectorStatsColumn(
        heading=f"{format_ratio_label(selected_isotope)} ({label})",
        cells={
            "Mean \u00b1 2SD": mean_2s_str,
            "SD": sd_str,
            "SE": se_str,
            "RSD": rsd_intensity_str,
            "RSE": rse_intensity_str,
            "n accepted": cell_text(_CYCLE_COUNTS_COLUMN, {"cycles": (n_valid, n_in_range)}),
        },
        note=(
            "Counts are accepted / available cycles in the selected window. "
            "Intensity n counts the cycles accepted by the selected ratio."
            if selected_ratio
            else "Counts are accepted / available cycles in the selected window."
        ),
    )


def _render_delta_section(
    sample: Sample,
    selected_ratio: str,
    runtime_delta: Optional[RuntimeDeltaResult],
    display_config: DisplayConfig,
    *,
    frame_reference=None,
) -> None:
    """Render per-cycle delta scatter plot below ratio plot when SSB/delta is enabled.

    The plot takes the paired plots' sizing and half-width column, and the
    frame of *frame_reference* (the ratio or intensity figure drawn above).
    """
    if runtime_delta is None:
        return

    from domain.pb_calibration_records import calibrated_delta_record
    calibrated = calibrated_delta_record(sample, selected_ratio)
    if calibrated is not None:
        st.caption(
            f"Calibration reference: {calibrated.reference_material} | "
            f"Runtime calibration denominator: {runtime_delta.std_mean:.6f} | "
            "Combined uncertainty and Monte Carlo: Not calculated"
        )
    else:
        st.caption(
            f"Bracketing STDs: {runtime_delta.prev_std} -> {runtime_delta.next_std} | "
            f"Runtime STD mean: {runtime_delta.std_mean:.6f}"
        )

    # CRM-anchored delta: strip "(certified)" suffix for the chart title.
    # Classic bracketing: caption already lists both standards, so use a generic label.
    if calibrated is not None:
        ref_for_chart = calibrated.reference_material
    elif runtime_delta.prev_std.endswith("(certified)"):
        ref_for_chart = runtime_delta.prev_std.replace(" (certified)", "").strip()
    else:
        ref_for_chart = "Bracketing STDs"

    plot_height = min(int(get_state().plot_config.get("height", 650)), 500)
    delta_fig = create_delta_cycle_plot(
        sample,
        selected_ratio,
        show_threshold=False,
        show_stats_box=display_config.show_ratio_stats_box,
        stats_statistic=display_config.ratio_stats_statistic,
        height=plot_height,
        delta_cycle_data=runtime_delta.cycle_data,
        delta_summary={
            "delta": runtime_delta.delta,
            "delta_sd": runtime_delta.delta_sd,
        },
        reference_name=ref_for_chart,
    )
    if delta_fig:
        _hide_plot_grids(delta_fig)
        # The delta figure has no in-plot title; external_title gives it the
        # pair's fixed margins and legend layout (the y-axis title no longer
        # runs into the tick labels).
        _apply_inspector_plot_sizing(delta_fig, external_title=True)
        _match_inspector_plot_frame(delta_fig, frame_reference)
        plot_height = int(delta_fig.layout.height)
        ratio_slug = export_name_part(selected_ratio)
        sample_slug = export_name_part(sample.name)
        delta_plot_config = get_plotly_config(
            f"traceiso_{sample_slug}_{ratio_slug}_delta",
            width=_INSPECTOR_PLOT_EXPORT_WIDTH,
            height=_INSPECTOR_PLOT_EXPORT_HEIGHT,
        )
        delta_plot_config["responsive"] = True
        # The same column split as the paired plots, in the left column; it
        # goes full width where the pair stacks (theme container query).
        with st.container(key="inspector_delta_plot"):
            delta_col, _ = st.columns([0.5, 0.5])
        delta_col.plotly_chart(
            delta_fig,
            width="stretch",
            height=plot_height,
            key=f"inspector_delta_chart_{selected_ratio}",
            config=delta_plot_config,
        )


def _render_quick_stats(
    sample: Sample,
    display_config: DisplayConfig,
    selected_ratio: Optional[str] = None,
    cycle_range: tuple = None,
    cycle_ranges: Optional[dict] = None,
    runtime_delta: Optional[RuntimeDeltaResult] = None,
) -> Optional[InspectorStatsColumn]:
    """Collect the selected ratio's statistics for the shared table.

    Renders only the unavailable-state notices; the values are returned so the
    caller can align them with the intensity series in one table.
    """
    from domain.ratio_selection import get_ssb_cycle_data

    if not sample.ratios:
        st.caption("Process data to see statistics.")
        return

    if selected_ratio is None:
        # No ratio selected for this screen (explained beside the ratio picker).
        return

    state = get_state()
    valid_values, label = _effective_ratio_values(
        sample, display_config, selected_ratio, cycle_range, cycle_ranges
    )
    if not label:
        st.warning("No ratio data available for the selected layer.")
        return
    active_cycle_ranges = _resolve_active_cycle_ranges(sample, cycle_range=cycle_range, cycle_ranges=cycle_ranges)
    filter_method = state.processing_config.filter_method if state.processing_config else "None"
    filter_threshold = state.processing_config.get_active_filter_threshold() if state.processing_config else 2.0
    n_valid = len(valid_values)
    n_in_range = cycle_range[1] - cycle_range[0] + 1 if cycle_range else sample.n_cycles

    if n_valid == 0:
        st.warning("No valid cycles in selected range.")
        return

    mean_val = np.nanmean(valid_values)
    std_val = np.nanstd(valid_values, ddof=1) if n_valid > 1 else np.nan
    se_val = std_val / np.sqrt(n_valid) if n_valid > 1 else np.nan
    rsd_pct = (std_val / mean_val * 100) if (n_valid > 1 and mean_val != 0) else np.nan
    rse_pct = (se_val / mean_val * 100) if (n_valid > 1 and mean_val != 0) else np.nan

    mean_2s_str = _mean_2sd_cell(mean_val, std_val)
    se_str = _spread_cell(se_val)
    sd_str = _spread_cell(std_val)
    rsd_str = _percent_spread_cell(rsd_pct)
    rse_str = _percent_spread_cell(rse_pct)

    cells = {
        "Mean \u00b1 2SD": mean_2s_str,
        "SD": sd_str,
        "SE": se_str,
        "RSD": rsd_str,
        "RSE": rse_str,
        "n accepted": cell_text(_CYCLE_COUNTS_COLUMN, {"cycles": (n_valid, n_in_range)}),
    }

    # Standard-sample bracketing (SSB)-corrected ratio and delta values if available
    if sample.ssb_results and selected_ratio and label != "SSB-corrected":
        ssb_data = sample.ssb_results.get(selected_ratio, {})
        ssb_cd = get_ssb_cycle_data(sample, selected_ratio)
        if ssb_data and ssb_cd is not None:
            ssb_values = _extract_runtime_valid_values(
                ssb_cd.values,
                ssb_cd.mask,
                sample.name,
                sample_key=get_sample_state_key(sample),
                cycle_range=cycle_range,
                cycle_ranges=active_cycle_ranges,
                filter_method=filter_method,
                filter_threshold=filter_threshold,
            )
            if len(ssb_values) > 0:
                ssb_mean = float(np.nanmean(ssb_values))
                k_factor = ssb_data.get("k_factor", None)
                cells["SSB-corrected mean"] = f"{ssb_mean:.6f}"
                if k_factor is not None:
                    cells["SSB K factor"] = f"{k_factor:.6f}"

    if selected_ratio and runtime_delta is not None:
        from domain.pb_calibration_records import calibrated_delta_record
        calibrated = calibrated_delta_record(sample, selected_ratio)
        if calibrated is not None:
            statistic = state.processing_config.pb_standard_calibration.delta_precision_statistic
            delta = cell_text(_MEAN_COLUMNS["delta"], {"value": runtime_delta.delta})
            cells["δ"] = f"{delta} ‰" if delta != MISSING else MISSING
            # The chosen precision row is always listed; with fewer than two
            # accepted cycles it shows the missing marker and the table note
            # instead of disappearing.
            precision_rows = {
                "sd": ("Cycle scatter (SD)", runtime_delta.delta_sd),
                "se": ("Precision of the mean (SE)", runtime_delta.delta_se),
            }
            if statistic in precision_rows:
                row, value = precision_rows[statistic]
                cells[row] = (
                    _spread_cell(value, of="delta", unit="‰")
                    if runtime_delta.n >= 2 and value is not None and np.isfinite(value)
                    else _UNAVAILABLE
                )
            cells["Combined uncertainty / MC"] = "Not calculated"
        else:
            cells["δ ± 2SD"] = _mean_2sd_cell(
                runtime_delta.delta, runtime_delta.delta_sd, of="delta", unit="‰"
            )

    return InspectorStatsColumn(
        heading=f"{format_ratio_label(selected_ratio)} ({label})",
        cells=cells,
    )


def _commit_manual_exclusions(sample: Sample, excluded_cycles: list[int]) -> None:
    """Invoke the exclusion state transition for the current session.

    A100: the edit itself lives in :mod:`ui.edit_actions`. This render module
    supplies the values the user chose and calls the action; it does not touch
    the committed samples. Retained as the Inspector's own entry point so the
    button branches read as actions rather than reaching across modules.
    """
    commit_manual_exclusions(get_state(), sample, excluded_cycles)


def _toggle_cycle_from_click(
    cycle_number: int,
    widget_key: str,
    session_state: dict,
) -> list[int]:
    """Toggle cycle_number in the staged exclusion list at session_state[widget_key].

    Adds the cycle if absent; removes it if already staged. The multiselect
    widget reads the same key, so it will reflect the change on the next render
    without requiring an extra rerun.

    Returns the updated sorted list.
    """
    current = list(session_state.get(widget_key, []))
    if cycle_number in current:
        current.remove(cycle_number)
    else:
        current.append(cycle_number)
    result = sorted(current)
    session_state[widget_key] = result
    return result


def _stage_cycles_from_selection(
    session_state: MutableMapping[str, Any],
    *,
    chart_key: str,
    widget_key: str,
    selection_ver_key: str,
    sync_key: Optional[str] = None,
) -> Optional[List[int]]:
    """Stage Plotly-selected cycles during its pre-render callback."""
    if sync_key is not None and sync_key in session_state:
        return None

    chart_state = session_state.get(chart_key) or {}
    if not hasattr(chart_state, "get"):
        return None
    selection = chart_state.get("selection") or {}
    if not hasattr(selection, "get"):
        return None
    points = selection.get("points") or []
    if not points:
        return None

    cycles: set[int] = set()
    for point in points:
        if not hasattr(point, "get") or point.get("x") is None:
            continue
        try:
            numeric_x = float(point.get("x"))
        except (TypeError, ValueError, OverflowError):
            continue
        if not np.isfinite(numeric_x) or not numeric_x.is_integer():
            continue
        cycles.add(int(numeric_x))

    if not cycles:
        return None

    for cycle_number in sorted(cycles):
        _toggle_cycle_from_click(cycle_number, widget_key, session_state)

    staged = list(session_state.get(widget_key, []))

    session_state[selection_ver_key] = (
        int(session_state.get(selection_ver_key, 0)) + 1
    )
    return staged


def _render_manual_exclusions(sample: Sample, cycle_range: tuple = None) -> bool:
    """Render manual exclusion controls and return whether edit mode is active."""
    if not sample.ratios:
        return False

    n_cycles = sample_cycle_count(sample)
    sample_key = get_sample_state_key(sample)

    # Load persisted exclusions (if any) as the default for the widget
    persisted = sample.metadata.get("manual_exclusions", [])
    widget_key = f"excluded_{sample_key}"
    sync_key = f"{widget_key}__sync"
    mode_key = f"manual_exclusion_mode_{sample_key}"
    mode_reset_key = f"{mode_key}__reset"
    if sync_key in st.session_state:
        st.session_state[widget_key] = st.session_state.pop(sync_key)
    elif widget_key not in st.session_state:
        st.session_state[widget_key] = persisted
    if st.session_state.pop(mode_reset_key, False):
        st.session_state[mode_key] = False

    pending_changes = sorted(st.session_state[widget_key]) != sorted(persisted)
    with st.expander(
        "Manual Exclusions",
        expanded=bool(st.session_state.get(mode_key, False) or pending_changes),
    ):
        manual_mode = st.checkbox(
            "Enable manual exclusion mode",
            value=False,
            key=mode_key,
            help=(
                "When enabled, clicking a point in the Ratio plot stages or "
                "unstages that cycle for exclusion."
            ),
        )

        # Manual exclusions multiselect
        excluded_cycles = st.multiselect(
            "Exclude specific cycles",
            options=list(range(1, n_cycles + 1)),
            key=widget_key,
            disabled=not manual_mode,
        )

        # Summary
        in_range, excluded_in_range = _count_exclusions_in_range(
            excluded_cycles,
            cycle_range,
            n_cycles,
        )

        st.caption(
            f"**Visible:** {in_range} cycles | "
            f"**Excluded in view:** {excluded_in_range}"
        )
        if len(excluded_cycles) != excluded_in_range:
            st.caption(f"Total excluded across the sample: {len(excluded_cycles)}")

        # Apply / discard-staged / clear-committed are intentionally distinct.
        col_a, col_b, col_c = st.columns(3)

        has_changes = sorted(excluded_cycles) != sorted(persisted)
        has_exclusions = len(persisted) > 0

        with col_a:
            if st.button(
                "Apply Exclusions",
                type="primary" if has_changes else "secondary",
                width="stretch",
                disabled=not manual_mode or not has_changes,
                key=f"apply_excl_{sample_key}",
            ):
                _commit_manual_exclusions(sample, excluded_cycles)
                st.session_state[sync_key] = sorted(excluded_cycles)
                st.session_state[mode_reset_key] = True
                # Bump chart version so the ratio plot gets a fresh key on rerun,
                # clearing any stale Plotly point-selection state.
                chart_ver_key = f"chart_ver_{sample_key}"
                st.session_state[chart_ver_key] = st.session_state.get(chart_ver_key, 0) + 1
                st.rerun()

        with col_b:
            if st.button(
                "Discard pending changes",
                type="secondary",
                width="stretch",
                disabled=not has_changes,
                key=f"discard_excl_{sample_key}",
            ):
                restored = sorted(persisted)
                st.session_state[sync_key] = restored
                chart_ver_key = f"chart_ver_{sample_key}"
                st.session_state[chart_ver_key] = st.session_state.get(chart_ver_key, 0) + 1
                st.rerun()

        with col_c:
            if st.button(
                "Clear applied exclusions",
                type="secondary",
                width="stretch",
                disabled=not manual_mode or not has_exclusions,
                key=f"clear_excl_{sample_key}",
            ):
                _commit_manual_exclusions(sample, [])
                st.session_state[sync_key] = []
                st.session_state[mode_reset_key] = True
                chart_ver_key = f"chart_ver_{sample_key}"
                st.session_state[chart_ver_key] = st.session_state.get(chart_ver_key, 0) + 1
                st.rerun()

    return bool(manual_mode)


def _processed_processing_config(state):
    """The ``ProcessingConfig`` the displayed result was processed with.

    Each processing run records its settings in
    ``quality_metrics["processing_scientific_identity"]``; describing the result
    with the current settings would mislabel it once they change after
    processing. Falls back to the current settings when no usable record exists
    (results not produced by ``process_samples``).
    """
    from domain.reconstruction import ReconstructionError, restore_processing_config

    result = getattr(state, "result", None)
    quality = getattr(result, "quality_metrics", None) or {}
    identity = quality.get("processing_scientific_identity")
    if isinstance(identity, dict) and "processing" in identity:
        try:
            return restore_processing_config(identity["processing"])
        except (ReconstructionError, TypeError, ValueError):
            pass
    return state.processing_config


def _filter_description(config) -> str:
    """Display text for a configuration's outlier rejection."""
    from config.filtering import get_filter_method_display_name

    if config is None or config.filter_method == "None":
        return "none"
    return (
        f"{get_filter_method_display_name(config.filter_method)} "
        f"({config.format_filter_parameter()})"
    )


def _current_filter_note(recorded_config, current_config) -> str:
    """Note when the outlier rejection setting has changed since processing.

    The statistics and budget use the rejection applied at the last Execute
    Data Reduction, also inside a narrowed cycle window. A changed setting
    takes effect only at the next Execute, so say so.
    """
    if recorded_config is None or current_config is None:
        return ""
    recorded = _filter_description(recorded_config)
    current = _filter_description(current_config)
    if recorded == current:
        return ""
    return (
        f"Outlier rejection has changed since processing (now: {current}). "
        "The statistics and uncertainty budget on this page still use the rejection "
        "listed above; run Execute Data Reduction to apply the new setting."
    )


def _ratio_channels(ratio_name: Optional[str]) -> Optional[tuple]:
    """``(numerator, denominator)`` channel names of *ratio_name*, or ``None``."""
    parts = [part.strip() for part in str(ratio_name or "").split("/")]
    if len(parts) != 2 or not all(parts):
        return None
    return parts[0], parts[1]


def _blank_history_step(sample: Sample, ratio_name: Optional[str], mode_label: str) -> str:
    """The blank-correction history line, claiming only what the run records.

    The blank step (``domain/corrections/blank.py``) never corrects blank runs,
    sets ``used_blank_ids`` only when a blank was assigned, records a weight
    for every corrected channel and lists channels without a usable blank mean
    in ``blank_uncorrected_channels`` (their raw values are kept). A ratio is
    blank-corrected only when both of its channels carry a record; a channel
    the run has no intensity for (an imported ratio) was never checked.
    """
    if sample.is_blank:
        return "Blank correction: not applied to blank runs"
    if not (sample.used_blank_ids or sample.used_blanks):
        if sample.blank_corrected_intensities:
            return f"Blank correction: requested ({mode_label}), not applied — no eligible blank"
        return f"Requested: Blank correction: {mode_label}"
    metadata = sample.metadata or {}
    weights = metadata.get(BLANK_CHANNEL_WEIGHTS_KEY) or {}
    uncorrected = [str(iso) for iso in (metadata.get("blank_uncorrected_channels") or [])]
    if ratio_name:
        channels = _ratio_channels(ratio_name)
        if channels is None or any(
            iso not in uncorrected and not weights.get(iso) for iso in channels
        ):
            return (
                f"Blank correction: {mode_label}, not established for this ratio — "
                "its channels have no blank record"
            )
        partial = [iso for iso in channels if iso in uncorrected]
    else:
        partial = uncorrected
    if partial:
        return (
            f"Blank correction: {mode_label}, partial — no usable blank for "
            f"{', '.join(partial)}; raw values kept"
        )
    return f"Blank correction: {mode_label}"


# Shown for a non-governing Pb–Tl Hg record (route "pb_tl"): the subtraction
# ran, but final availability is set by Tl normalization, not by this record.
_HG_DIAGNOSTIC_QUALIFIER = (
    "applied before Tl normalization; diagnostic record, "
    "final availability set by Tl normalization"
)


def _correction_history(
    sample: Sample,
    ratio_name: Optional[str],
    config,
    element_config,
) -> List[str]:
    """Correction steps recorded for one ratio of one run, in processing order.

    *config* is the setting the result was processed with. A step is described
    as applied only from evidence the run carries: the blank assignment and
    per-channel record, a ratio's corrected layer, or an applied correction
    record. Rb/Kr interference has no per-monitor applied record, so it is
    listed as requested.
    """
    from domain.pb_calibration_records import calibration_records
    from domain.pb_correction_records import hg_records
    from domain.sr_standard_calibration import sr_calibration_record
    from ui.formatting import format_blank_mode

    steps: List[str] = []
    if config.blank_mode != "none":
        steps.append(_blank_history_step(sample, ratio_name, format_blank_mode(config.blank_mode)))
    if config.filter_method != "None":
        steps.append(f"Outlier rejection: {_filter_description(config)}")
    if element_config is None or not ratio_name:
        return steps

    def has(layer_name: str) -> bool:
        return ratio_name in (getattr(sample, layer_name, None) or {})

    normalization_ratio = get_active_internal_normalization_ratio(config, element_config)
    russell = f"Russell's law, {normalization_ratio}" if normalization_ratio else "Russell's law"

    if element_config.has_interference:
        if config.apply_interference_correction:
            # A mass-bias factor does not show that Rb and Kr were subtracted:
            # a missing monitor is skipped with a warning only.
            steps.append(
                "Interference correction (Rb/Kr): requested; per-monitor application not recorded"
            )
        if has("iif_corrected_ratios"):
            steps.append(
                f"Mass bias correction via instrumental isotope fractionation (IIF; {russell})"
            )
        if sr_calibration_record(sample, ratio_name).get("status") == "applied":
            steps.append("Sr-standard calibration")
    else:
        hg = hg_records(sample).get(ratio_name)
        if hg is not None and hg.status == "applied":
            hg_step = "Hg interference correction (²⁰⁴Hg subtracted from ²⁰⁴Pb)"
            if not hg.governs_final:
                hg_step += f": {_HG_DIAGNOSTIC_QUALIFIER}"
            steps.append(hg_step)
        if has("iif_corrected_ratios"):
            label = (
                "External normalization (Pb–Tl)"
                if element_config.symbol == "Pb"
                else "Internal normalization"
            )
            steps.append(f"{label} ({russell})")
        calibration = calibration_records(sample).get(ratio_name)
        if calibration is not None and calibration.governs_final and calibration.status == "applied":
            steps.append(f"Pb-standard calibration (K = {calibration.k_applied:.10g})")
        if (sample.ssb_results or {}).get(ratio_name):
            steps.append("Standard-sample bracketing (SSB)")
    if has("drift_corrected_ratios"):
        steps.append("Drift correction")
    if (sample.delta_results or {}).get(ratio_name):
        steps.append("Delta calculation")
    return steps


def _render_correction_summary(
    sample: Sample,
    selected_ratio: Optional[str] = None,
    cycle_range: tuple = None,
    cycle_ranges: Optional[Dict] = None,
    *,
    config=_UNRESOLVED,
) -> None:
    """Render summary of corrections applied and the uncertainty budget.

    ``config`` is the recorded processing configuration ``render_inspector_tab``
    resolved for this render; a direct call without it resolves its own.
    """
    render_panel_heading("Provenance & Budget")
    with st.expander("Correction Chain Provenance", expanded=False):
        state = get_state()
        # The settings the result was processed with, not the current ones.
        if config is _UNRESOLVED:
            config = _processed_processing_config(state)
        corrections = _correction_history(sample, selected_ratio, config, state.element_config)
        if corrections:
            for c in corrections:
                st.markdown(f"- {c}")
        else:
            st.caption("No corrections applied.")
        filter_note = _current_filter_note(config, state.processing_config)
        if filter_note:
            st.caption(filter_note)

    # Uncertainty budget (runtime, based on current cycle window/masks), for
    # the screen's selected ratio only.
    if sample.ratios and selected_ratio:
        with st.expander("Uncertainty Budget", expanded=False):

            state = get_state()
            ratio_names = _get_uncertainty_budget_ratios(sample, selected_ratio)
            cycle_ranges = _resolve_active_cycle_ranges(
                sample, cycle_range=cycle_range, cycle_ranges=cycle_ranges,
            )

            shown_any = False
            calculation_failed = False
            for ratio_name in ratio_names:
                all_session = (
                    state.result.samples if state.has_result
                    else (state.samples or [])
                )
                try:
                    budget = get_cached_runtime_budget(
                        sample,
                        ratio_name,
                        element_config=state.element_config,
                        processing_config=state.processing_config,
                        uncertainty_config=state.uncertainty_config,
                        all_samples=all_session,
                        cycle_ranges=cycle_ranges,
                        filter_method=(
                            state.processing_config.filter_method
                            if state.processing_config
                            else "None"
                        ),
                        filter_threshold=(
                            state.processing_config.get_active_filter_threshold()
                            if state.processing_config
                            else 2.0
                        ),
                        drift_fit_info=(
                            state.result.quality_metrics.get("drift_fit_info")
                            if state.has_result and getattr(state.result, "quality_metrics", None)
                            else None
                        ),
                        custom_contributor_library=state.custom_contributor_library,
                        profile_defaults=getattr(state, "uncertainty_profile_defaults", None),
                    )
                except Exception as exc:
                    render_runtime_budget_error(
                        f"Uncertainty Budget ({ratio_name})",
                        exc,
                    )
                    # The error above is the explanation; the cycle-selection
                    # message below would point at the wrong cause.
                    calculation_failed = True
                    continue
                if budget is None:
                    continue
                shown_any = True
                st.markdown(f"**{ratio_name}**")
                # Same rule as Uncertainty Budgets: an unavailable budget shows
                # the engine's reason instead of totals, and a limited budget
                # shows its scope note before them.
                if not render_budget_scope_status(budget, streamlit_api=st):
                    continue

                components = []
                # Engine A (Sr / internal normalisation) always displays in
                # absolute units; Engine B always displays in permil.
                # Do NOT follow state.uncertainty_config.output_mode here:
                # that field is auto-synced by the Uncertainty tab and would
                # silently change units after the user visits that tab.
                _element_symbol = (
                    getattr(state.element_config, "symbol", "")
                    if state.element_config else ""
                )
                _engine = budget.engine or (
                    state.uncertainty_config.resolve_engine(
                        _element_symbol,
                        processing_config=getattr(state, "processing_config", None),
                    )
                    if state.uncertainty_config and _element_symbol
                    else "ssb_delta"
                )
                is_abs_mode = is_russell_law_normalization_engine(_engine)

                # Show individual contributors from the new engine
                if budget.contributors:
                    for contrib in budget.contributors:
                        if contrib.is_active and contrib.value_abs > 0:
                            pct = (
                                f" ({contrib.percentage_contribution:.1f}% share)"
                                if contrib.percentage_contribution > 0
                                else ""
                            )
                            if is_abs_mode:
                                val_str = format_uncertainty(contrib.value_abs)
                            else:
                                val_str = format_uncertainty(contrib.value_rel_permil, unit="\u2030")
                            dof_tag = f" \u00b7 {_contributor_dof_tag(contrib.degrees_of_freedom)}"
                            components.append((
                                f"{contrib.display_name}{pct}{dof_tag}",
                                val_str,
                            ))
                else:
                    # Fallback: old-style display
                    u_precision = budget.contributor_value_abs("u_prec")
                    u_blank = budget.contributor_value_abs("u_blank")
                    if u_precision > 0:
                        components.append(("Precision (SE)", format_uncertainty(u_precision)))
                    if u_blank > 0:
                        components.append(("Blank", format_uncertainty(u_blank)))

                # Combined and expanded in both forms, k once (UI/UX small
                # defects D5): the same run reads the same here and in
                # Budget Detail, whatever the contributor rows' unit.
                components.extend(_budget_total_rows(budget))

                if components:
                    detail = [(n, v) for n, v in components if not n.startswith("**")]
                    totals = [(n, v) for n, v in components if n.startswith("**")]

                    if detail:
                        rows = "".join(
                            f"<div style='padding:3px 0;border-bottom:1px solid rgba(128,128,128,0.12)'>"
                            f"{n}: {v}</div>"
                            for n, v in detail
                        )
                        st.markdown(
                            f"<div style='font-size:var(--t-size-supporting, 13px);line-height:1.75;"
                            f"margin:4px 0 8px 0'>{rows}</div>",
                            unsafe_allow_html=True,
                        )

                    for n, v in totals:
                        st.markdown(f"{n}: {v}")

                    # k is on the Expanded U line; the footnote does not repeat it.
                    st.caption(
                        get_k_footnote(
                            coverage_method=get_state().uncertainty_config.coverage_method,
                            sample_specific=(
                                get_state().uncertainty_config.coverage_method
                                == "welch_satterthwaite"
                            ),
                        )
                    )
                else:
                    st.caption("  No uncertainty data available.")

            if not shown_any and not calculation_failed:
                st.caption("  No uncertainty data available for the current cycle selection.")
