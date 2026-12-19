"""Uncertainty tab for TraceISO."""

from __future__ import annotations

import streamlit as st

from ui.components.custom_ratio import get_selected_ratios
from ui.state import get_review_ratio, get_state, preferred_ratio_index, remember_review_ratio
from ui.tabs.uncertainty_sections import shared_ui
from ui.tabs.uncertainty_sections import view_configure
from ui.tabs.uncertainty_sections import view_diagnostics
from ui.tabs.uncertainty_sections import view_results
from ui.tabs.uncertainty_sections.ui_context import (
    UncertaintyUiContext,
    built_in_contributors_for_context,
    resolve_ui_context,
)
from ui.uncertainty_sync import (
    sync_uncertainty_config_with_processing as _shared_uncertainty_sync,
)
from ui.utils import (
    format_isotope_label,
    get_sample_state_key,
    settings_changed_since_processing,
    sticky_type_multiselect,
)


_SUBVIEW_KEY = "uncertainty_subview"
_SUBVIEW_RESET_TOKEN_KEY = "_uncertainty_subview_reset_token"
_SUBVIEWS = ("Configure", "Budget review", "Diagnostics")


def _built_in_contributors_for_engine(
    engine: str,
    u_config,
    state,
) -> list[tuple[str, str]]:
    """Backward-compatible wrapper for tests and older callers."""
    element_symbol = state.element_config.symbol if state.element_config else ""
    ui_kind = (
        "pb_tl"
        if engine == "pb_tl_external_normalization"
        else "sr_internal"
        if engine == "internal_normalization"
        else "ssb_delta"
    )
    context = UncertaintyUiContext(
        element_symbol=element_symbol,
        engine_key=engine,
        ui_kind=ui_kind,
        engine_label=ui_kind,
        ratio_list=(),
        default_ratio="",
        selected_ratio="",
        enabled_contributors=(),
        diagnostic_sections=(),
        reset_token=(),
    )
    return built_in_contributors_for_context(context, u_config, state)


def _sync_uncertainty_config_with_processing(state) -> bool:
    """The shared sync (``ui/uncertainty_sync.py``); app_shell.run already ran it.

    Kept as a defence for direct renders of this tab: in the app it finds
    nothing to change. It never clears contributor selections (X1).
    """
    return _shared_uncertainty_sync(state)


def _resolve_ratio_list(state) -> list[str]:
    selected_ratios = get_selected_ratios(state.samples)
    return sorted(selected_ratios)


def _default_ratio_index(state, ratio_list: list[str]) -> int:
    """The review ratio (UI/UX small defects A2), else the primary ratio, else 0.

    Drops a stored ``uncertainty_ratio_select`` that is invalid or differs from
    the review ratio, so the selectbox opens on the returned index.
    """
    primary = state.element_config.primary_ratio if state.element_config else None
    return preferred_ratio_index(
        "uncertainty_ratio_select", ratio_list, [get_review_ratio(), primary]
    )


def _reset_stale_subview(context: UncertaintyUiContext) -> None:
    selected = st.session_state.get(_SUBVIEW_KEY, "Configure")
    if selected == "Results":
        selected = "Budget review"
        st.session_state[_SUBVIEW_KEY] = selected

    previous = st.session_state.get(_SUBVIEW_RESET_TOKEN_KEY)
    if previous != context.reset_token:
        st.session_state[_SUBVIEW_RESET_TOKEN_KEY] = context.reset_token
        can_display = selected in _SUBVIEWS and not (
            selected == "Diagnostics" and not context.diagnostic_sections
        )
        if not can_display:
            st.session_state[_SUBVIEW_KEY] = "Configure"


def _format_output_mode(mode: str) -> str:
    return "Delta" if mode == "delta" else "Absolute ratio"


def _format_coverage(u_config) -> str:
    if u_config.coverage_method == "welch_satterthwaite":
        return "Welch-Satterthwaite"
    return f"Fixed k = {u_config.coverage_k:g}"


def _sample_type_options_for_context(
    available_types: list[str],
    context: UncertaintyUiContext,
) -> list[str]:
    """Return sample-type filter options appropriate for the active budget view."""
    if context.ui_kind == "sr_internal":
        return [sample_type for sample_type in available_types if sample_type != "BLK"]
    return list(available_types)


def _default_sample_types_for_context(
    options: list[str],
    context: UncertaintyUiContext,
) -> list[str]:
    """Return the default selected sample types for the active budget view."""
    if context.ui_kind == "sr_internal":
        preferred = [sample_type for sample_type in options if sample_type in {"STD", "SMP"}]
        return preferred or list(options)
    return list(options)


def _sync_uncertainty_type_filter(
    options: list[str],
    context: UncertaintyUiContext,
) -> None:
    """Reset the sticky type filter when the budget context or option set changes."""
    key = "sticky_uncertainty_type_filter"
    scope_key = f"{key}__scope"
    scope = (context.ui_kind, tuple(options))

    if st.session_state.get(scope_key) == scope:
        return

    st.session_state[key] = _default_sample_types_for_context(options, context)
    st.session_state[scope_key] = scope


def _render_header(
    *,
    samples: list,
    ratio_list: list[str],
    context: UncertaintyUiContext,
    u_config,
    state,
):
    """Render the ratio and type controls; return ratio, types and context slot.

    The context column (engine, output mode, coverage) is only reserved here.
    The caller fills it with ``_render_header_context`` after the view below
    has run, because Configure changes ``state.uncertainty_config`` later in
    the same run; reading it here showed the previous Output mode or coverage
    for one render (UI/UX check V1.9).
    """
    available_types = sorted(set(sample.sample_type.upper() for sample in samples))
    sample_type_options = _sample_type_options_for_context(available_types, context)
    _sync_uncertainty_type_filter(sample_type_options, context)

    default_index = _default_ratio_index(state, ratio_list)

    col_ratio, col_types, col_context = st.columns([2, 2, 3])
    with col_ratio:
        selected_ratio = st.selectbox(
            "Ratio",
            options=ratio_list,
            index=default_index,
            format_func=format_isotope_label,
            key="uncertainty_ratio_select",
            on_change=remember_review_ratio,
            args=("uncertainty_ratio_select",),
        )

    with col_types:
        selected_types = sticky_type_multiselect(
            "Budget review sample types",
            options=sample_type_options,
            key="sticky_uncertainty_type_filter",
        )

    with col_context:
        context_slot = st.empty()

    return selected_ratio, selected_types, context_slot


def _render_header_context(slot, *, engine_label: str, u_config) -> None:
    """Fill the header's context column from the configuration the views used."""
    with slot.container():
        st.markdown(f"**Engine:** {engine_label}")
        st.caption(
            f"Output: {_format_output_mode(u_config.output_mode)} | "
            f"Coverage: {_format_coverage(u_config)}"
        )


def render_uncertainty_tab() -> None:
    """Render the Uncertainty tab."""
    state = get_state()

    if not state.has_result:
        st.info("Process the data first to see uncertainty budgets.")
        return

    result = state.result
    samples = result.samples
    from ui.components.sr_calibration_panel import render_sr_calibration_notice
    render_sr_calibration_notice(samples)

    if not samples:
        st.warning("No samples in processing result.")
        return

    load_errors = [
        ("custom uncertainty contributors", state.custom_contributor_library_error),
        ("uncertainty profiles", state.uncertainty_profiles_error),
    ]
    for label, error in load_errors:
        if error:
            st.warning(
                f"Could not load {label}; using safe built-in defaults. "
                f"Parser error: {error}"
            )

    if settings_changed_since_processing(state):
        st.warning(
            "Cycle selections, sample exclusions, types, or processing settings "
            "have changed since last processing. "
            "Go to **Session Configuration** and click **Execute Data Reduction** to update results."
        )

    _sync_uncertainty_config_with_processing(state)

    # The per-run views open on the sidebar's run until a run is chosen in
    # these views (UI/UX review 2026-12-14, UX-01/02).
    sidebar_sample = getattr(state, "selected_sample", None)
    shared_ui.sync_focus_run_with_sidebar(
        get_sample_state_key(sidebar_sample) if sidebar_sample is not None else None
    )

    ratio_list = _resolve_ratio_list(state)
    if not ratio_list:
        st.warning("No ratio data available.")
        return

    default_ratio = ratio_list[_default_ratio_index(state, ratio_list)]
    selected_ratio_for_context = st.session_state.get(
        "uncertainty_ratio_select",
        default_ratio,
    )
    if selected_ratio_for_context not in ratio_list:
        selected_ratio_for_context = default_ratio
    context = resolve_ui_context(
        state,
        state.uncertainty_config,
        ratio_list=ratio_list,
        selected_ratio=selected_ratio_for_context,
        samples=samples,
    )
    selected_ratio, selected_types, header_context_slot = _render_header(
        samples=samples,
        ratio_list=ratio_list,
        context=context,
        u_config=state.uncertainty_config,
        state=state,
    )

    # Re-resolve after the user-selected ratio is known; this matters for Pb-Tl
    # because a Pb session can have IIF data for some ratios but not others.
    context = resolve_ui_context(
        state,
        state.uncertainty_config,
        ratio_list=ratio_list,
        selected_ratio=selected_ratio,
        samples=samples,
    )
    _reset_stale_subview(context)
    # Apply any queued "Jump to diagnostic" navigation before the nav widget
    # is instantiated (post-widget writes raise StreamlitAPIException).
    shared_ui.consume_pending_subview(_SUBVIEW_KEY, _SUBVIEWS)

    selected_view = shared_ui.render_subview_nav(
        _SUBVIEWS,
        key=_SUBVIEW_KEY,
        default="Configure",
    )

    view_config = state.uncertainty_config
    _render_selected_view(
        selected_view,
        samples=samples,
        selected_ratio=selected_ratio,
        selected_types=selected_types,
        ratio_list=ratio_list,
        context=context,
        state=state,
    )

    # Filled from the configuration the views ended with, so the header names
    # the units of the views below in the same run (V1.9).
    final_config = state.uncertainty_config
    if final_config != view_config:
        context = resolve_ui_context(
            state,
            final_config,
            ratio_list=ratio_list,
            selected_ratio=selected_ratio,
            samples=samples,
        )
    _render_header_context(
        header_context_slot,
        engine_label=context.engine_label,
        u_config=final_config,
    )


def _render_selected_view(
    selected_view: str,
    *,
    samples,
    selected_ratio: str,
    selected_types: list[str],
    ratio_list: list[str],
    context: UncertaintyUiContext,
    state,
) -> None:
    """Draw the chosen subview; Configure and Diagnostics may update the config."""
    if selected_view == "Configure":
        updated = view_configure.render_configure_view(
            samples=samples,
            selected_ratio=selected_ratio,
            ratio_list=ratio_list,
            context=context,
            u_config=state.uncertainty_config,
            state=state,
        )
        if updated != state.uncertainty_config:
            state.uncertainty_config = updated
    elif selected_view == "Budget review":
        view_results.render_results_view(
            samples=samples,
            selected_ratio=selected_ratio,
            selected_types=selected_types,
            context=context,
            u_config=state.uncertainty_config,
            state=state,
        )
    elif selected_view == "Diagnostics":
        updated = view_diagnostics.render_diagnostics_view(
            samples=samples,
            selected_ratio=selected_ratio,
            context=context,
            u_config=state.uncertainty_config,
            state=state,
        )
        if updated != state.uncertainty_config:
            state.uncertainty_config = updated
