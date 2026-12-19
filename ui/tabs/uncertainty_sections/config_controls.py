"""Configuration and contributor controls for the uncertainty tab."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from typing import Callable, Dict, Optional

import numpy as np
import streamlit as st

from config.contributor_names import (
    LABEL_U_K4,
    LABEL_U_PREC,
    LABEL_U_STD,
    canonical_contributor_display_label,
    canonical_contributor_mapping,
    canonical_contributor_name,
)
from config.settings import (
    DEFAULT_K1_SAMPLE_DECOMPOSITION_PERMIL,
    DEFAULT_K2_MATRIX_SEPARATION_PERMIL,
    DEFAULT_K3_PROCEDURAL_BLANK_PERMIL,
    DEFAULT_K4_BRACKETING_STANDARD_HETEROGENEITY_PERMIL,
    DEFAULT_K6_MATRIX_EFFECTS_PERMIL,
    DEFAULT_K7_RESIDUAL_INTERFERENCES_PERMIL,
    DEFAULT_REPROD_DIG_SD,
    SSB_DELTA_BUILTIN_CONTRIBUTORS,
    SSB_DELTA_DEFAULT_ENABLED_CONTRIBUTORS,
    UncertaintyConfig,
)
from ui.formatting import get_k_footnote
from ui.state import get_state
from ui.tabs.uncertainty_sections.common import _chunked

_CONTRIBUTOR_TOGGLE_GROUPS = {
    "ssb_delta": (
        ("Type A evaluation", (
            ("u_prec", "Sample within-run precision"),
            ("u_std", LABEL_U_STD),
            ("u_std_repeatability", "Bracketing-standard repeatability"),
            ("u_blank", "Measurement-blank correction"),
        )),
        # Every member is Type B in engine_ssb.py, κ₅ included (calculated
        # from the standards, adopted with ν = ∞); owner decision 2026-12-17.
        ("Type B evaluation", (
            ("u_crm", "Certified/assigned reference ratio"),
            ("u_k1_sample_decomposition", "Sample digestion (κ₁)"),
            ("u_k2_matrix_separation", "Matrix separation (κ₂)"),
            ("u_k3_procedural_blank", "Procedural blank (κ₃)"),
            ("u_k4_bracketing_standard_heterogeneity", f"{LABEL_U_K4} (κ₄)"),
            ("u_k5_instrumental_drift", "Instrumental mass-bias drift (κ₅)"),
            ("u_k6_matrix_effects", "Matrix effects (κ₆)"),
            ("u_k7_residual_interferences", "Residual interferences (κ₇)"),
        )),
    ),
    "internal_normalization": (
        ("Type A evaluation", (
            ("u_prec", "Within-run precision"),
            ("enable_srm_repeatability", "Reference-material repeatability"),
            ("u_blank", "Blank correction"),
        )),
        ("Type B evaluation", (
            ("u_interf", "Isobaric interference"),
            ("u_crm", "Certified/assigned reference value"),
            ("u_ref_value", "Reference value (literature)"),
            ("u_bias_qc", "Bias of processed QC material"),
            ("u_reprod_dig", "Between-digestion reproducibility"),
            ("u_norm_ratio", "Normalisation-ratio uncertainty"),
        )),
    ),
    "pb_tl": (
        ("Type A evaluation", (
            ("u_prec", LABEL_U_PREC),
            ("u_std_repeatability", "Reference-material repeatability"),
            ("u_blank", "Blank correction"),
        )),
        ("Type B evaluation", (
            ("u_norm_ref", "Tl normalization ratio uncertainty"),
            ("u_interf", "204Hg interference correction"),
            ("u_crm", "CRM certified value"),
            ("u_kappa_drift", "Instrumental drift"),
            ("u_bias_qc", "Bias of processed QC material"),
            ("u_reprod_dig", "Between-digestion reproducibility"),
        )),
    ),
}
_CONTRIBUTOR_DISPLAY_LABELS = {
    name: label
    for _engine_groups in _CONTRIBUTOR_TOGGLE_GROUPS.values()
    for _group_title, _items in _engine_groups
    for name, label in _items
}
_CONTRIBUTOR_DISPLAY_LABELS["u_interf"] = "Isobaric interference"
_ALWAYS_BY_DESIGN = {"u_crm"}
_CONTROL_TOGGLE_NAMES = {
    "enable_srm_repeatability",
}
_PENDING_KAPPA_DEFAULT_ACTION_KEY = "_uc_pending_kappa_default_action"
_KAPPA_WIDGET_EPOCH_KEY = "_uc_kappa_widget_epoch"
_BUDGET_CHECKBOX_BACKUP_KEY = "_uc_budget_checkbox_backup"

_KAPPA_INPUT_SPECS = {
    "k1": {
        "attr": "k1_sample_decomposition_permil",
        "distribution_attr": "k1_sample_decomposition_distribution",
        "contributor_name": "u_k1_sample_decomposition",
        "widget_key": "uc_k1_sample_decomposition",
        "label": "Sample digestion (κ₁, ‰)",
        "step": 0.01,
        "format": "%.3f",
        "fallback": DEFAULT_K1_SAMPLE_DECOMPOSITION_PERMIL,
        "help": "Fixed Type B standard uncertainty for sample decomposition or digestion.",
    },
    "k2": {
        "attr": "k2_matrix_separation_permil",
        "distribution_attr": "k2_matrix_separation_distribution",
        "contributor_name": "u_k2_matrix_separation",
        "widget_key": "uc_k2_matrix_separation",
        "label": "Matrix separation (κ₂, ‰)",
        "step": 0.01,
        "format": "%.3f",
        "fallback": DEFAULT_K2_MATRIX_SEPARATION_PERMIL,
        "help": "Fixed Type B standard uncertainty for matrix separation.",
    },
    "k3": {
        "attr": "k3_procedural_blank_permil",
        "distribution_attr": "k3_procedural_blank_distribution",
        "contributor_name": "u_k3_procedural_blank",
        "widget_key": "uc_k3_procedural_blank",
        "label": "Procedural blank (κ₃, ‰)",
        "step": 0.005,
        "format": "%.3f",
        "fallback": DEFAULT_K3_PROCEDURAL_BLANK_PERMIL,
        "help": "Fixed Type B standard uncertainty for procedural blank effects.",
    },
    "k4": {
        "attr": "k4_bracketing_standard_heterogeneity_permil",
        "distribution_attr": "k4_bracketing_standard_heterogeneity_distribution",
        "contributor_name": "u_k4_bracketing_standard_heterogeneity",
        "widget_key": "uc_k4_bracketing_standard_heterogeneity",
        "label": f"{LABEL_U_K4} (κ₄, ‰)",
        "step": 0.01,
        "format": "%.3f",
        "fallback": DEFAULT_K4_BRACKETING_STANDARD_HETEROGENEITY_PERMIL,
        "help": f"Fixed Type B standard uncertainty for {LABEL_U_K4.lower()}.",
    },
    "k6": {
        "attr": "k6_matrix_effects_permil",
        "distribution_attr": "k6_matrix_effects_distribution",
        "contributor_name": "u_k6_matrix_effects",
        "widget_key": "uc_k6_matrix_effects",
        "label": "Matrix effects (κ₆, ‰)",
        "step": 0.01,
        "format": "%.3f",
        "fallback": DEFAULT_K6_MATRIX_EFFECTS_PERMIL,
        "help": "Fixed Type B standard uncertainty for matrix effects on mass discrimination.",
    },
    "k7": {
        "attr": "k7_residual_interferences_permil",
        "distribution_attr": "k7_residual_interferences_distribution",
        "contributor_name": "u_k7_residual_interferences",
        "widget_key": "uc_k7_residual_interferences",
        "label": "Residual interferences (κ₇, ‰)",
        "step": 0.01,
        "format": "%.3f",
        "fallback": DEFAULT_K7_RESIDUAL_INTERFERENCES_PERMIL,
        "help": "Fixed Type B standard uncertainty for residual interferences.",
    },
}
_SSB_KAPPA_CONTRIBUTOR_NAMES = {
    str(spec["contributor_name"]) for spec in _KAPPA_INPUT_SPECS.values()
} | {"u_k5_instrumental_drift"}

# Value is 2.8 (not the mock-up's 2.2) so a 10-decimal number field with its
# steppers shows its whole value at about 940 px with the sidebar open
# (browser check R3a); Basis text wraps instead.
_GRID_WIDTHS = (3.4, 2.8, 2.8)
_GRID_CONTAINER_KEY = "uc_contributor_grid"
_CRM_BASIS = "From the CRM library (certificate U / k)"
_STANDARD_SEQUENCE_BASIS = "Calculated from the included standard sequence"
#: Basis of the grid rows without a value control: calculated, or from a library.
_CALCULATED_BASIS = {
    "ssb_delta": {
        "u_std": "Calculated from the bracketing standards",
        "u_std_repeatability": "Calculated from the included standards",
        "u_crm": _CRM_BASIS,
        "u_k5_instrumental_drift": _STANDARD_SEQUENCE_BASIS,
    },
    "sr_internal": {
        "u_interf": "Calculated: natural interferent ratios perturbed through the Sr chain",
        "u_crm": _CRM_BASIS,
        "u_ref_value": "Literature reference ratio, static Type B",
    },
    "pb_tl": {
        "u_interf": "Calculated: 204Hg/202Hg ratio uncertainty through the Pb-Tl chain",
        "u_crm": _CRM_BASIS,
        "u_kappa_drift": _STANDARD_SEQUENCE_BASIS,
    },
}


def contributor_display_label(name: str, *, ui_kind: Optional[str] = None) -> str:
    """Return the user-facing label for a contributor/control name."""
    canonical_name = canonical_contributor_name(name)
    if ui_kind == "sr_internal" and canonical_name in {
        "u_std_repeatability",
        "u_std_repeatability_se",
    }:
        return "Reference-material repeatability"
    group_key = "internal_normalization" if ui_kind == "sr_internal" else ui_kind
    if group_key in _CONTRIBUTOR_TOGGLE_GROUPS:
        for _group_title, items in _CONTRIBUTOR_TOGGLE_GROUPS[group_key]:
            for item_name, label in items:
                if canonical_contributor_name(item_name) == canonical_name:
                    return label
    canonical_label = canonical_contributor_display_label(name)
    if canonical_label is not None:
        return canonical_label
    if ui_kind == "pb_tl" and name == "u_interf":
        return "204Hg interference correction"
    if ui_kind == "pb_tl":
        calibrated_labels = {
            "u_pb_cal_std_precision": "Calibration-standard mean precision",
            "u_pb_cal_reference": "Accepted Pb reference through calibration",
            "u_pb_cal_residual": "Residual calibration repeatability (diagnostic)",
            "u_pb_cal_layout_mismatch": "Calibration layout mismatch (not quantified)",
            "u_pb_cal_sample_transfer": "Sample-specific transfer (not qualified)",
        }
        if name in calibrated_labels:
            return calibrated_labels[name]
    return _CONTRIBUTOR_DISPLAY_LABELS.get(name, name)


def _kappa_widget_epoch() -> int:
    """Return the active kappa widget generation."""
    try:
        return int(st.session_state.get(_KAPPA_WIDGET_EPOCH_KEY, 0))
    except (TypeError, ValueError):
        return 0


def _bump_kappa_widget_epoch() -> None:
    st.session_state[_KAPPA_WIDGET_EPOCH_KEY] = _kappa_widget_epoch() + 1


def _versioned_widget_key(base_key: str) -> str:
    epoch = _kappa_widget_epoch()
    return base_key if epoch <= 0 else f"{base_key}__{epoch}"


def _matching_versioned_keys(base_key: str) -> list[str]:
    prefix = f"{base_key}__"
    return [
        str(key)
        for key in list(st.session_state.keys())
        if str(key) == base_key or str(key).startswith(prefix)
    ]


def _render_config_panel(
    current: UncertaintyConfig,
    ui_context=None,
    *,
    expanded: bool = False,
    framed: bool = True,
) -> UncertaintyConfig:
    """Render the uncertainty configuration panel. Returns updated config.

    ``framed=True`` (default) keeps the historical collapsible expander.
    ``framed=False`` renders the same controls inline (no expander) so the
    Configure sub-pane can present them already open.
    """
    from ui.tabs.uncertainty_sections import shared_ui

    state = get_state()
    element_symbol = state.element_symbol or ""
    if not element_symbol and state.element_config is not None:
        element_symbol = getattr(state.element_config, "symbol", "")
    current = _apply_pending_kappa_default_action(current)
    resolved_engine = _resolve_uncertainty_engine(state, current)
    ui_kind = getattr(ui_context, "ui_kind", None) or (
        "pb_tl"
        if resolved_engine == "pb_tl_external_normalization"
        else "sr_internal"
        if resolved_engine == "internal_normalization"
        else "ssb_delta"
    )

    sr_iif_mode = getattr(current, "sr_iif_mode", "A")
    sr_norm_ratio_u_abs = float(
        getattr(current, "sr_norm_ratio_u_abs", 0.0)
    )
    pb_tl_norm_ratio_u_abs = float(
        getattr(current, "pb_tl_norm_ratio_u_abs", 0.0)
    )
    pb_tl_norm_ratio_u_justification = getattr(current, "pb_tl_norm_ratio_u_justification", "")
    pb_tl_norm_ratio_u_source = getattr(current, "pb_tl_norm_ratio_u_source", "")
    pb_tl_norm_ratio_u_ratio_name = getattr(current, "pb_tl_norm_ratio_u_ratio_name", "")
    sr_blank_3var = bool(getattr(current, "sr_blank_3var", True))
    blank_uncertainty_input = str(
        getattr(current, "blank_uncertainty_input", "sd") or "sd"
    ).lower()
    if blank_uncertainty_input not in {"sd", "se"}:
        blank_uncertainty_input = "sd"
    sr_qc_bias_abs = float(getattr(current, "sr_qc_bias_abs", 0.0))
    sr_qc_cert_value = float(getattr(current, "sr_qc_cert_value", 0.0))
    u_prec_mode = str(getattr(current, "u_prec_mode", "se") or "se").lower()
    std_repeatability_mode = str(getattr(current, "std_repeatability_mode", "sd"))
    control_enabled = dict(getattr(current, "control_enabled", {}))
    u_reprod_dig_sd = float(getattr(current, "u_reprod_dig_sd", DEFAULT_REPROD_DIG_SD))
    u_reprod_dig_ref_value = float(getattr(current, "u_reprod_dig_ref_value", 0.0))
    blank_correlation_method = current.blank_correlation_method
    blank_fixed_r = current.blank_fixed_r

    panel_cm = (
        st.expander("Uncertainty Configuration", expanded=expanded)
        if framed
        else nullcontext()
    )
    with panel_cm:
        col1, col2 = st.columns(2)

        with col1:
            output_options = (
                ["delta", "absolute_ratio"]
                if bool(getattr(current, "enable_delta", False))
                else ["absolute_ratio"]
            )
            if (
                not bool(getattr(current, "enable_delta", False))
                and st.session_state.get("uc_output_mode") == "delta"
            ):
                st.session_state["uc_output_mode"] = "absolute_ratio"
            output_mode = shared_ui.segmented_choice(
                "Output mode",
                output_options,
                format_func=lambda x: {"delta": "Delta", "absolute_ratio": "Absolute ratio"}[x],
                index=(
                    output_options.index(current.output_mode)
                    if current.output_mode in output_options else 0
                ),
                key="uc_output_mode",
            )
            if not bool(getattr(current, "enable_delta", False)):
                st.caption("Delta output is available only when Report delta values is enabled.")

            coverage_method = shared_ui.segmented_choice(
                "Coverage method",
                ["fixed_k", "welch_satterthwaite"],
                format_func=lambda x: {
                    "welch_satterthwaite": "Welch-Satterthwaite",
                    "fixed_k": "Fixed k",
                }[x],
                index=0 if current.coverage_method == "fixed_k" else 1,
                key="uc_coverage_method",
            )

            coverage_k = current.coverage_k
            if coverage_method == "fixed_k":
                coverage_k = st.number_input(
                    "Fixed coverage factor k",
                    min_value=1.0,
                    max_value=4.0,
                    value=current.coverage_k,
                    step=0.1,
                    key="uc_coverage_k",
                )

        st.divider()
        # Every value control sits in its contributor's row (design E, owner
        # decision 2026-12-17). The cells fill ``values``; the configuration
        # is built from it below, so the return is the same as before.
        values: Dict[str, object] = {
            "blank_uncertainty_input": blank_uncertainty_input,
            "blank_correlation_method": blank_correlation_method,
            "blank_fixed_r": blank_fixed_r,
            "u_prec_mode": u_prec_mode,
            "std_repeatability_mode": std_repeatability_mode,
            "sr_blank_3var": sr_blank_3var,
            "sr_qc_bias_abs": sr_qc_bias_abs,
            "sr_qc_cert_value": sr_qc_cert_value,
            "u_reprod_dig_sd": u_reprod_dig_sd,
            "u_reprod_dig_ref_value": u_reprod_dig_ref_value,
            "sr_norm_ratio_u_abs": sr_norm_ratio_u_abs,
            "pb_tl_norm_ratio_u_abs": pb_tl_norm_ratio_u_abs,
            "pb_tl_norm_ratio_u_justification": pb_tl_norm_ratio_u_justification,
            "pb_tl_norm_ratio_u_source": pb_tl_norm_ratio_u_source,
            "pb_tl_norm_ratio_u_ratio_name": pb_tl_norm_ratio_u_ratio_name,
        }
        if ui_kind in {"sr_internal", "pb_tl"}:
            # The Engine A value inputs: the widget's value while it exists,
            # else the stored value, as before the grid.
            values["sr_qc_bias_abs"] = _resolve_sr_engine_a_input_default(
                current, spec_key="u_bias_qc", attr="sr_qc_bias_abs",
                widget_key="uc_sr_qc_bias_abs", hardcoded_default=0.0,
            )
            values["u_reprod_dig_sd"] = _resolve_sr_engine_a_input_default(
                current, spec_key="u_reprod_dig", attr="u_reprod_dig_sd",
                widget_key="uc_u_reprod_dig_sd", hardcoded_default=DEFAULT_REPROD_DIG_SD,
            )
            values["sr_norm_ratio_u_abs"] = _resolve_sr_engine_a_input_default(
                current, spec_key="enable_sr_norm_ratio_uncertainty", attr="sr_norm_ratio_u_abs",
                widget_key="uc_sr_norm_ratio_u_abs", hardcoded_default=0.0,
            )
        if ui_kind == "ssb_delta":
            for kappa, spec in _KAPPA_INPUT_SPECS.items():
                values[str(spec["attr"])] = _resolve_kappa_input_default(current, kappa)
        else:
            for spec in _KAPPA_INPUT_SPECS.values():
                values[str(spec["attr"])] = float(getattr(current, spec["attr"], spec["fallback"]))

        contributor_enabled, control_enabled = _render_budget_contributor_toggles(
            current,
            ui_context=ui_context,
            cells=_contributor_value_cells(current, ui_kind, values, shared_ui=shared_ui, state=state),
            under_grid=_under_grid_renderer(ui_kind, state),
        )
        blank_uncertainty_input = str(values["blank_uncertainty_input"])
        blank_correlation_method = str(values["blank_correlation_method"])
        blank_fixed_r = values["blank_fixed_r"]
        u_prec_mode = str(values["u_prec_mode"])
        std_repeatability_mode = str(values["std_repeatability_mode"])
        sr_blank_3var = bool(values["sr_blank_3var"])
        sr_qc_bias_abs = float(values["sr_qc_bias_abs"])
        sr_qc_cert_value = float(values["sr_qc_cert_value"])
        u_reprod_dig_sd = float(values["u_reprod_dig_sd"])
        u_reprod_dig_ref_value = float(values["u_reprod_dig_ref_value"])
        sr_norm_ratio_u_abs = float(values["sr_norm_ratio_u_abs"])
        pb_tl_norm_ratio_u_abs = float(values["pb_tl_norm_ratio_u_abs"])
        pb_tl_norm_ratio_u_justification = str(values["pb_tl_norm_ratio_u_justification"])
        pb_tl_norm_ratio_u_source = str(values["pb_tl_norm_ratio_u_source"])
        pb_tl_norm_ratio_u_ratio_name = str(values["pb_tl_norm_ratio_u_ratio_name"])
        (k1_value, k2_value, k3_value, k4_value, k6_value, k7_value) = (
            float(values[str(_KAPPA_INPUT_SPECS[name]["attr"])])
            for name in ("k1", "k2", "k3", "k4", "k6", "k7")
        )
        if ui_kind == "ssb_delta":
            (
                k1_distribution,
                k2_distribution,
                k3_distribution,
                k4_distribution,
                k6_distribution,
                k7_distribution,
            ) = (
                _resolve_kappa_distribution_default(current, name)
                for name in ("k1", "k2", "k3", "k4", "k6", "k7")
            )
        else:
            k1_distribution = getattr(current, "k1_sample_decomposition_distribution", "rectangular")
            k2_distribution = getattr(current, "k2_matrix_separation_distribution", "normal")
            k3_distribution = getattr(current, "k3_procedural_blank_distribution", "rectangular")
            k4_distribution = getattr(
                current,
                "k4_bracketing_standard_heterogeneity_distribution",
                "rectangular",
            )
            k6_distribution = getattr(current, "k6_matrix_effects_distribution", "normal")
            k7_distribution = getattr(current, "k7_residual_interferences_distribution", "rectangular")
        if ui_kind == "sr_internal":
            # Engine A uses the IIF/K-factor chain for drift; u_kappa_drift is
            # a separate post-correction term that is not defined for internal
            # normalization. It has no checkbox here, is off by default
            # (is_contributor_enabled) and include_kappa_drift stays False below,
            # so nothing is written into the configuration (X1).
            st.session_state.pop("uc_contributor_u_kappa_drift", None)
            norm_ratio_enabled = contributor_enabled.get(
                "u_norm_ratio",
                current.is_contributor_enabled("u_norm_ratio", element_symbol=element_symbol),
            )
            sr_iif_mode = "B" if norm_ratio_enabled else "A"
            # One UI toggle (control "enable_srm_repeatability", saved by its
            # checkbox callback) and one mode selector drive the two internal
            # contributors u_std_repeatability / u_std_repeatability_se;
            # is_contributor_enabled derives them from the control and the
            # mode, so no mirrored entries are written (X1).

    if ui_kind == "sr_internal":
        include_kappa_drift = False
    else:
        drift_contributor_name = (
            "u_k5_instrumental_drift" if ui_kind == "ssb_delta" else "u_kappa_drift"
        )
        include_kappa_drift = contributor_enabled.get(
            drift_contributor_name,
            current.include_kappa_drift,
        )

    # contributor_enabled / control_enabled are the stored mappings, unchanged:
    # checkbox choices are saved by their on_change callbacks (X1).
    return replace(
        current,
        blank_correlation_method=blank_correlation_method,
        blank_fixed_r=blank_fixed_r,
        blank_uncertainty_input=blank_uncertainty_input,
        output_mode=output_mode,
        coverage_method=coverage_method,
        coverage_k=coverage_k,
        include_kappa_drift=include_kappa_drift,
        contributor_enabled=contributor_enabled,
        control_enabled=control_enabled,
        k1_sample_decomposition_permil=k1_value,
        k2_matrix_separation_permil=k2_value,
        k3_procedural_blank_permil=k3_value,
        k4_bracketing_standard_heterogeneity_permil=k4_value,
        k6_matrix_effects_permil=k6_value,
        k7_residual_interferences_permil=k7_value,
        k1_sample_decomposition_distribution=k1_distribution,
        k2_matrix_separation_distribution=k2_distribution,
        k3_procedural_blank_distribution=k3_distribution,
        k4_bracketing_standard_heterogeneity_distribution=k4_distribution,
        k6_matrix_effects_distribution=k6_distribution,
        k7_residual_interferences_distribution=k7_distribution,
        sr_iif_mode=sr_iif_mode,
        sr_norm_ratio_u_abs=sr_norm_ratio_u_abs,
        pb_tl_norm_ratio_u_abs=pb_tl_norm_ratio_u_abs,
        pb_tl_norm_ratio_u_justification=pb_tl_norm_ratio_u_justification,
        pb_tl_norm_ratio_u_source=pb_tl_norm_ratio_u_source,
        pb_tl_norm_ratio_u_ratio_name=pb_tl_norm_ratio_u_ratio_name,
        sr_blank_3var=sr_blank_3var,
        sr_qc_bias_abs=sr_qc_bias_abs,
        sr_qc_cert_value=sr_qc_cert_value,
        std_repeatability_mode=std_repeatability_mode,
        u_prec_mode=u_prec_mode,
        u_reprod_dig_sd=u_reprod_dig_sd,
        u_reprod_dig_ref_value=u_reprod_dig_ref_value,
    )


def toggle_names_for_ui_kind(ui_kind: str) -> tuple[str, ...]:
    """Checkbox names (contributors and controls) Configure shows for an engine."""
    group_key = "internal_normalization" if ui_kind == "sr_internal" else ui_kind
    groups = _CONTRIBUTOR_TOGGLE_GROUPS.get(group_key, _CONTRIBUTOR_TOGGLE_GROUPS["ssb_delta"])
    return tuple(name for _title, items in groups for name, _label in items)


def _ui_kind_for_engine(engine: str, ui_context=None) -> str:
    return getattr(ui_context, "ui_kind", None) or (
        "pb_tl"
        if engine == "pb_tl_external_normalization"
        else "sr_internal"
        if engine == "internal_normalization"
        else "ssb_delta"
    )


def _drift_contributor_for_ui_kind(ui_kind: str) -> Optional[str]:
    if ui_kind == "ssb_delta":
        return "u_k5_instrumental_drift"
    if ui_kind == "pb_tl":
        return "u_kappa_drift"
    return None


def displayed_toggle_value(
    current: UncertaintyConfig,
    name: str,
    *,
    ui_kind: str,
    element_symbol: str,
    global_enabled_defaults: Optional[Dict[str, bool]] = None,
) -> bool:
    """The value a contributor checkbox shows: the stored choice, else the default.

    The default is the lab preset for Sr/Pb-Tl when it has the name (the
    central sync makes the preset effective, ``ui/uncertainty_sync.py``),
    else the engine default from ``is_contributor_enabled``. Engine B never
    reads the preset.
    """
    preset = global_enabled_defaults or {}
    if name in _CONTROL_TOGGLE_NAMES:
        controls = getattr(current, "control_enabled", {}) or {}
        if name in controls:
            return bool(current.is_control_enabled(name))
        if name in preset:
            return bool(preset[name])
        return bool(current.is_control_enabled(name))
    explicit = canonical_contributor_mapping(getattr(current, "contributor_enabled", {}) or {})
    if ui_kind == "pb_tl" and name == "u_kappa_drift":
        if name in explicit:
            return bool(explicit[name])
        return bool(getattr(current, "include_kappa_drift", False))
    if ui_kind != "ssb_delta" and name not in explicit and name in preset:
        return bool(preset[name])
    return bool(current.is_contributor_enabled(name, element_symbol=element_symbol))


def _record_toggle_choice(name: str, widget_key: str, ui_kind: str) -> None:
    """Checkbox callback: save the analyst's choice as an explicit entry (X1).

    Only this callback, the linked value inputs and Restore default
    contributors write ``contributor_enabled`` / ``control_enabled``; drawing
    Configure writes nothing.
    """
    state = get_state()
    current = state.uncertainty_config
    value = bool(st.session_state.get(widget_key, False))
    if name in _CONTROL_TOGGLE_NAMES:
        controls = dict(getattr(current, "control_enabled", {}) or {})
        controls[name] = value
        state.uncertainty_config = replace(current, control_enabled=controls)
        return
    contributors = dict(getattr(current, "contributor_enabled", {}) or {})
    contributors[name] = value
    updates = {"contributor_enabled": contributors}
    if name == _drift_contributor_for_ui_kind(ui_kind):
        updates["include_kappa_drift"] = value
    state.uncertainty_config = replace(current, **updates)


def restored_default_config(
    current: UncertaintyConfig,
    ui_kind: str,
) -> UncertaintyConfig:
    """``current`` with this engine group's contributor choices removed (D5).

    Removes the group's entries from ``contributor_enabled`` and
    ``control_enabled`` (plus the internal names they drive), resets
    ``include_kappa_drift`` to its default (off) and, for Sr/Pb-Tl, applies the
    lab preset again. Other engines' entries are kept.
    """
    state = get_state()
    names = set(toggle_names_for_ui_kind(ui_kind))
    if ui_kind == "sr_internal":
        names |= {"u_std_repeatability", "u_std_repeatability_se", "u_kappa_drift"}
    if ui_kind == "ssb_delta":
        names |= set(SSB_DELTA_BUILTIN_CONTRIBUTORS) | {"u_kappa_drift"}
    contributors = {
        key: value
        for key, value in (getattr(current, "contributor_enabled", {}) or {}).items()
        if canonical_contributor_name(key) not in names
    }
    controls = {
        key: value
        for key, value in (getattr(current, "control_enabled", {}) or {}).items()
        if key not in names
    }
    restored = replace(
        current,
        contributor_enabled=contributors,
        control_enabled=controls,
        include_kappa_drift=False,
    )
    from ui.uncertainty_sync import apply_contributor_preset

    preset_applied = apply_contributor_preset(state, restored)
    return current if preset_applied == current else preset_applied


def _restore_default_contributors(ui_kind: str) -> None:
    """Restore default contributors callback (D5)."""
    state = get_state()
    state.uncertainty_config = restored_default_config(state.uncertainty_config, ui_kind)
    for name in toggle_names_for_ui_kind(ui_kind):
        base_key = f"uc_control_{name}" if name in _CONTROL_TOGGLE_NAMES else f"uc_contributor_{name}"
        for key in _matching_versioned_keys(base_key):
            st.session_state.pop(key, None)


def _render_budget_contributor_toggles(
    current: UncertaintyConfig,
    ui_context=None,
    *,
    cells: Optional[Dict[str, Callable[..., None]]] = None,
    under_grid: Optional[Callable[[], None]] = None,
) -> tuple[Dict[str, bool], Dict[str, bool]]:
    """Render the Budget contributors grid: Contributor | Value | Basis.

    One row per contributor, in the engine's order and groups. ``cells`` maps
    a contributor to the function that draws its Value and Basis cells; it is
    called with the box's value, the two cells and the row container, so a
    warning goes under the row. A row without one shows "—" and where its
    value comes from (``_CALCULATED_BASIS``).

    Returns the stored mappings unchanged. Each checkbox shows the stored
    choice, else the default (``displayed_toggle_value``), and saves a change
    through its ``on_change`` callback, so drawing Configure never turns a
    default into an explicit selection (X1, R2/R3).
    """
    state = get_state()
    element_symbol = state.element_symbol or ""
    if not element_symbol and state.element_config is not None:
        element_symbol = getattr(state.element_config, "symbol", "")
    engine = _resolve_uncertainty_engine(state, current)
    ui_kind = _ui_kind_for_engine(engine, ui_context)
    group_key = "internal_normalization" if ui_kind == "sr_internal" else ui_kind
    groups = _CONTRIBUTOR_TOGGLE_GROUPS.get(group_key, _CONTRIBUTOR_TOGGLE_GROUPS["ssb_delta"])
    global_enabled_defaults = state.global_contributor_enabled_defaults(element_symbol)
    if ui_kind == "sr_internal":
        st.session_state.pop("uc_contributor_u_kappa_drift", None)
    cells = cells or {}
    calculated = _CALCULATED_BASIS.get(ui_kind, {})

    st.markdown("**Budget contributors**")
    st.caption(
        "Select the uncertainty contributions evaluated by Type A and Type B methods "
        "for inclusion in the uncertainty budget."
    )

    with st.container(key=_GRID_CONTAINER_KEY):
        for column, heading in zip(st.columns(_GRID_WIDTHS), ("Contributor", "Value", "Basis")):
            column.markdown(f"**{heading}**")
        for title, items in groups:
            # Keyed so the theme draws the heading in body ink (owner request
            # 2026-12-17), like the Basis column.
            with st.container(key=f"uc_cgrid_group_{title.lower().replace(' ', '_')}"):
                st.caption(title)
            for name, label in items:
                base_widget_key = (
                    f"uc_control_{name}"
                    if name in _CONTROL_TOGGLE_NAMES
                    else f"uc_contributor_{name}"
                )
                widget_key = (
                    _versioned_widget_key(base_widget_key)
                    if ui_kind == "ssb_delta"
                    and name in _SSB_KAPPA_CONTRIBUTOR_NAMES
                    else base_widget_key
                )
                # Set before the widget exists, every run, so the box always
                # shows what the configuration resolves to.
                st.session_state[widget_key] = displayed_toggle_value(
                    current,
                    name,
                    ui_kind=ui_kind,
                    element_symbol=element_symbol,
                    global_enabled_defaults=global_enabled_defaults,
                )
                row = st.container(key=f"uc_cgrid_row_{name}")
                with row:
                    tick_cell, value_cell, basis_column = st.columns(
                        _GRID_WIDTHS, vertical_alignment="center"
                    )
                    # Keyed so the theme draws the Basis text in body ink, not
                    # the lighter caption ink (owner request 2026-12-17).
                    basis_cell = basis_column.container(key=f"uc_cgrid_basis_{name}")
                    with tick_cell, st.container(key=f"uc_cgrid_tick_{name}"):
                        ticked = st.checkbox(
                            label,
                            key=widget_key,
                            help=(
                                _sr_contributor_toggle_help(name)
                                if ui_kind == "sr_internal" else None
                            ),
                            on_change=_record_toggle_choice,
                            args=(name, widget_key, ui_kind),
                        )
                    cell = cells.get(name)
                    if cell is not None:
                        cell(bool(ticked), value_cell, basis_cell, row)
                    else:
                        value_cell.caption("—")
                        basis_cell.caption(calculated.get(name, ""))

    # One line for all contributors; the checkboxes show which are active.
    st.caption("Disabled contributors keep their settings.")
    restored = restored_default_config(current, ui_kind)
    st.button(
        "Restore default contributors",
        key="uc_restore_default_contributors",
        on_click=_restore_default_contributors,
        args=(ui_kind,),
        disabled=restored is current,
        help=(
            "Remove your contributor choices for this engine so every contributor "
            "follows the default for the current correction mode."
        ),
    )
    if under_grid is not None:
        under_grid()

    return (
        dict(getattr(current, "contributor_enabled", {}) or {}),
        dict(getattr(current, "control_enabled", {}) or {}),
    )


def reset_ssb_delta_contributor_widget_state() -> None:
    """Clear cached Engine B contributor checkboxes after correction-mode changes."""
    names = set(SSB_DELTA_BUILTIN_CONTRIBUTORS) | {"u_kappa_drift"}
    for name in names:
        base_key = f"uc_contributor_{name}"
        for key in list(st.session_state.keys()):
            text_key = str(key)
            if text_key == base_key or text_key.startswith(f"{base_key}__"):
                st.session_state.pop(key, None)

    backups = st.session_state.get(_BUDGET_CHECKBOX_BACKUP_KEY)
    if isinstance(backups, dict):
        for scope in list(backups.keys()):
            if ":ssb_delta" in str(scope):
                backups.pop(scope, None)


def _default_or_current_contributor_enabled(
    current: UncertaintyConfig,
    name: str,
) -> bool:
    """Return contributor state using engine-aware defaults for the current element."""
    state = get_state()
    element_symbol = state.element_symbol or ""
    if not element_symbol and state.element_config is not None:
        element_symbol = getattr(state.element_config, "symbol", "")
    return current.is_contributor_enabled(name, element_symbol=element_symbol)


def _coverage_footnote_for_config(u_config: UncertaintyConfig) -> str:
    """Return a coverage footnote for the active uncertainty configuration."""
    if u_config.coverage_method == "welch_satterthwaite":
        return get_k_footnote(
            coverage_method="welch_satterthwaite",
            sample_specific=True,
        )
    return get_k_footnote(k=u_config.coverage_k, coverage_method="fixed_k")


def _current_element_symbol() -> str:
    state = get_state()
    element_symbol = state.element_symbol or ""
    if not element_symbol and state.element_config is not None:
        element_symbol = getattr(state.element_config, "symbol", "")
    return element_symbol


def _resolve_kappa_input_default(current: UncertaintyConfig, kappa: str) -> float:
    """The κ input's value: the widget's while it exists, else the stored value.

    Element defaults are applied to the stored configuration once per loaded
    file by ``ui/uncertainty_sync.py``, so drawing the input never changes the
    configuration (X1). A widget value left from another element is dropped.
    """
    spec = _KAPPA_INPUT_SPECS[kappa]
    element_symbol = _current_element_symbol()
    widget_key = _versioned_widget_key(str(spec["widget_key"]))
    element_key = f"_{widget_key}_default_element"
    stored_value = float(getattr(current, spec["attr"], spec["fallback"]))
    if widget_key in st.session_state:
        if st.session_state.get(element_key, element_symbol) == element_symbol:
            st.session_state[element_key] = element_symbol
            return float(st.session_state[widget_key])
        st.session_state.pop(widget_key, None)
    st.session_state[element_key] = element_symbol
    return stored_value


def _resolve_kappa_distribution_default(current: UncertaintyConfig, kappa: str) -> str:
    """The stored κ distribution; element defaults come from the central sync (X1)."""
    spec = _KAPPA_INPUT_SPECS[kappa]
    return str(getattr(current, spec["distribution_attr"], "") or getattr(
        UncertaintyConfig(), spec["distribution_attr"]
    ))


def _resolve_sr_engine_a_input_default(
    current: UncertaintyConfig,
    *,
    spec_key: str,
    attr: str,
    widget_key: str,
    hardcoded_default: float,
) -> float:
    """A Sr Engine A value input: the widget's while it exists, else the stored value.

    The ``global_uncertainty_values.json`` default is applied to the stored
    configuration once per loaded file by ``ui/uncertainty_sync.py`` (X1).
    """
    if widget_key in st.session_state:
        return float(st.session_state[widget_key])
    return float(getattr(current, attr, hardcoded_default))


def _clear_kappa_widget_state() -> None:
    """Clear kappa widget/default sentinels so Streamlit re-pulls disk defaults."""
    for spec in _KAPPA_INPUT_SPECS.values():
        key = str(spec["widget_key"])
        for versioned_key in _matching_versioned_keys(key):
            st.session_state.pop(versioned_key, None)
            st.session_state.pop(f"_{versioned_key}_default_element", None)
            st.session_state.pop(f"_{versioned_key}_distribution_default_element", None)
        contributor_key = f"uc_contributor_{spec['contributor_name']}"
        for versioned_key in _matching_versioned_keys(contributor_key):
            st.session_state.pop(versioned_key, None)
    for contributor_key in (
        "uc_contributor_u_k5_instrumental_drift",
        "uc_contributor_u_kappa_drift",
    ):
        for versioned_key in _matching_versioned_keys(contributor_key):
            st.session_state.pop(versioned_key, None)


def _config_with_element_kappa_defaults(
    current: UncertaintyConfig,
) -> UncertaintyConfig:
    """Return *current* with the active element's disk/cached kappa defaults applied."""
    state = get_state()
    element_symbol = _current_element_symbol()
    contributor_enabled = canonical_contributor_mapping(
        getattr(current, "contributor_enabled", {})
    )
    updates = {}

    for short_name, spec in _KAPPA_INPUT_SPECS.items():
        updates[spec["attr"]] = state.resolve_kappa_default(short_name, element_symbol)
        updates[spec["distribution_attr"]] = state.resolve_kappa_distribution(
            short_name,
            element_symbol,
        )
        # The reset removes the κ choices, so each κ follows its default
        # again (off; SSB_DELTA_DEFAULT_ENABLED_CONTRIBUTORS) instead of
        # being stored as an explicit selection (X1).
        contributor_enabled.pop(str(spec["contributor_name"]), None)

    updates["kappa_drift_distribution"] = state.resolve_kappa_drift_distribution(
        element_symbol
    )

    contributor_enabled.pop("u_k5_instrumental_drift", None)
    contributor_enabled.pop("u_kappa_drift", None)

    return replace(
        current,
        contributor_enabled=contributor_enabled,
        include_kappa_drift="u_k5_instrumental_drift" in SSB_DELTA_DEFAULT_ENABLED_CONTRIBUTORS,
        **updates,
    )


def _apply_pending_kappa_default_action(current: UncertaintyConfig) -> UncertaintyConfig:
    """Apply a queued kappa reset/reload before Streamlit creates the widgets."""
    action = st.session_state.pop(_PENDING_KAPPA_DEFAULT_ACTION_KEY, None)
    if action not in {"reset", "reload"}:
        return current

    state = get_state()
    if action == "reload":
        state.refresh_global_uncertainty_values()
        st.session_state.pop("_global_uncertainty_values_warning_shown", None)

    _clear_kappa_widget_state()
    _bump_kappa_widget_epoch()
    updated = _config_with_element_kappa_defaults(current)
    state.uncertainty_config = updated
    return updated


def _drop_stale_widget_value(key: str, stored: object) -> None:
    """Before a disabled value control is drawn, drop a widget value that differs from the stored one.

    A disabled control cannot be edited, so a differing widget value is left
    over (from before a session load, a sync or a reset). Without it the
    control shows and returns the stored value, so drawing never writes the
    configuration (X1). Dropping widget state is not a configuration write.
    """
    if key in st.session_state and st.session_state[key] != stored:
        st.session_state.pop(key, None)


def _shown_choice(key: str, options, stored):
    """The option a control will show this run: its widget value, else the stored one."""
    value = st.session_state.get(key, stored)
    return value if value in options else stored


_U_PREC_HELP = (
    "SE reports uncertainty of the mean ratio. SD uses full within-run "
    "cycle scatter as a conservative repeatability term."
)
_U_PREC_BASIS = {
    "se": "SE of the mean: cycle SD / √n, the GUM mean uncertainty",
    "sd": "SD of cycles: does not shrink with cycle count",
}


def _u_prec_cell(values: dict, enabled: bool, value_cell, basis_cell, row) -> None:
    """Within-run precision: the SE/SD statistic, disabled while unticked."""
    options = ["se", "sd"]
    stored = str(values["u_prec_mode"])
    selected = stored if stored in options else "se"
    if not enabled:
        _drop_stale_widget_value("uc_u_prec_mode", selected)
    with value_cell:
        mode = st.radio(
            "u_prec statistic",
            options=options,
            index=options.index(selected),
            format_func=lambda value: {"se": "SE", "sd": "SD"}[value],
            horizontal=True,
            key="uc_u_prec_mode",
            help=_U_PREC_HELP,
            label_visibility="collapsed",
            disabled=not enabled,
        )
    with basis_cell:
        st.caption(_U_PREC_BASIS[str(mode)], help=_U_PREC_HELP)
    if enabled:
        values["u_prec_mode"] = str(mode)


_REPEATABILITY_HELP = (
    "Choose how the reference-material session scatter enters the budget. "
    "SD uses the full scatter of reference-material session means. "
    "SE uses the standard error of those means when multiple reference-material "
    "runs are available."
)
_REPEATABILITY_BASIS = {
    "sd": "SD: full scatter of reference-material session means",
    "se": "SE: standard error of those session means",
}
_PB_CALIBRATION_REPEATABILITY_HELP = (
    "Pb-standard calibration propagates each calibration standard's mean SE through K. "
    "The SD/SE session-repeatability selector applies only to Tl-only Pb. "
    "Residual calibration repeatability remains a diagnostic outside the combined uncertainty."
)


def _on_repeatability_mode_change(pb_tl: bool) -> None:
    """Mode-change callback, kept from before the grid.

    It sets the checkbox's widget value only. The box is drawn from the
    configuration on the next run, so no selection is saved (X1).
    """
    key = "uc_contributor_u_std_repeatability" if pb_tl else "uc_control_enable_srm_repeatability"
    st.session_state[key] = True


def _repeatability_cell(
    values: dict,
    pb_tl: bool,
    calibration: bool,
    enabled: bool,
    value_cell,
    basis_cell,
    row,
) -> None:
    """Reference-material repeatability: the SD/SE mode, disabled while unticked."""
    if calibration:
        value_cell.caption("—")
        basis_cell.caption(
            "Pb-standard calibration: each standard's mean SE through K",
            help=_PB_CALIBRATION_REPEATABILITY_HELP,
        )
        return
    options = ["sd", "se"]
    selected = "sd" if str(values["std_repeatability_mode"]) == "sd" else "se"
    if not enabled:
        _drop_stale_widget_value("uc_std_repeatability_mode", selected)
    with value_cell:
        mode = st.radio(
            "Repeatability mode",
            options=options,
            format_func=lambda value: {"sd": "SD", "se": "SE"}[value],
            index=options.index(selected),
            key="uc_std_repeatability_mode",
            horizontal=True,
            on_change=_on_repeatability_mode_change,
            args=(pb_tl,),
            help=_REPEATABILITY_HELP,
            label_visibility="collapsed",
            disabled=not enabled,
        )
    with basis_cell:
        st.caption(_REPEATABILITY_BASIS[str(mode)], help=_REPEATABILITY_HELP)
    if enabled:
        values["std_repeatability_mode"] = str(mode)


_BLANK_INPUT_LABELS = {"sd": "SD of blank cycles", "se": "SE of blank mean"}
_BLANK_CORRELATION_LABELS = {
    "pearson_from_data": "Pearson from data",
    "fixed_value": "Fixed r",
    "uncorrelated": "Uncorrelated",
}
_BLANK_INPUT_HELP = (
    "SD uses cycle-to-cycle blank scatter as the input standard uncertainty. "
    "SE divides that cycle SD by sqrt(n) and propagates uncertainty of the "
    "selected blank mean. The selected blank correlation method is applied "
    "in both modes."
)
_SR_BLANK_3VAR_HELP = (
    "Engine A only. Keeps the current 87/86 blank covariance model when off; "
    "when on, adds the indirect blank effect from 88Sr on the IIF correction."
)
_SR_BLANK_MODEL_HELP = (
    "Default Engine A blank propagation uses m/z 87 and 86 only. "
    "Enable the 3-variable Sr mode to include m/z 88 via Kragten "
    "perturbation through the correction chain."
)


def _blank_correlation_text(correlation: str, fixed_r, *, short: bool) -> str:
    if correlation == "fixed_value":
        return f"Fixed r = {float(fixed_r):.2f}"
    if short and correlation == "pearson_from_data":
        return "Pearson"
    return _BLANK_CORRELATION_LABELS.get(correlation, str(correlation))


def _blank_cell(
    shared_ui,
    values: dict,
    sr_engine: bool,
    enabled: bool,
    value_cell,
    basis_cell,
    row,
) -> None:
    """Blank correction: input, correlation (and the Sr m/z 88 model) in a Settings pop-over."""
    input_options = list(_BLANK_INPUT_LABELS)
    correlation_options = list(_BLANK_CORRELATION_LABELS)
    stored_input = str(values["blank_uncertainty_input"])
    stored_correlation = values["blank_correlation_method"]
    stored_r = values["blank_fixed_r"]
    stored_3var = bool(values["sr_blank_3var"])
    if not enabled:
        for key, stored in (
            ("uc_blank_uncertainty_input", stored_input),
            ("uc_blank_corr", stored_correlation),
            ("uc_blank_fixed_r", stored_r),
            ("uc_sr_blank_3var", stored_3var),
        ):
            _drop_stale_widget_value(key, stored)
    # While the pop-over is disabled the browser drops the state of the
    # choices inside it, and segmented_choice passes no default once the key
    # exists, so after re-ticking no option looked selected although the
    # value was kept. Reasserting the kept value sends it to the browser
    # again. This writes widget state only, never the configuration (X1).
    for key in ("uc_blank_uncertainty_input", "uc_blank_corr"):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]
    # The pop-over button names the choice the controls inside will show.
    shown_input = _shown_choice("uc_blank_uncertainty_input", input_options, stored_input)
    shown_correlation = _shown_choice("uc_blank_corr", correlation_options, stored_correlation)
    shown_r = st.session_state.get("uc_blank_fixed_r", stored_r)
    button = f"{shown_input.upper()} · {_blank_correlation_text(shown_correlation, shown_r, short=True)}"
    with value_cell, st.popover(
        button, key="uc_blank_settings", width="stretch", disabled=not enabled,
    ):
        blank_input = shared_ui.segmented_choice(
            "Blank uncertainty input",
            input_options,
            format_func=lambda x: _BLANK_INPUT_LABELS[x],
            index=input_options.index(stored_input),
            key="uc_blank_uncertainty_input",
            help=_BLANK_INPUT_HELP,
            disabled=not enabled,
        )
        correlation = shared_ui.segmented_choice(
            "Blank correlation",
            correlation_options,
            format_func=lambda x: _BLANK_CORRELATION_LABELS[x],
            index=correlation_options.index(stored_correlation),
            key="uc_blank_corr",
            disabled=not enabled,
        )
        fixed_r = stored_r
        if correlation == "fixed_value":
            fixed_r = st.number_input(
                "Fixed blank correlation r",
                min_value=-1.0,
                max_value=1.0,
                value=stored_r,
                step=0.01,
                key="uc_blank_fixed_r",
                disabled=not enabled,
            )
        three_var = stored_3var
        if sr_engine:
            three_var = st.checkbox(
                "Include m/z 88 in Sr blank covariance",
                value=stored_3var,
                key="uc_sr_blank_3var",
                help=_SR_BLANK_3VAR_HELP,
                disabled=not enabled,
            )
    parts = [
        _BLANK_INPUT_LABELS[str(blank_input)],
        _blank_correlation_text(str(correlation), fixed_r, short=False),
    ]
    if sr_engine:
        parts.append("m/z 88 included" if three_var else "m/z 87 and 86 only")
    with basis_cell:
        st.caption(
            " · ".join(parts),
            help=f"{_BLANK_INPUT_HELP} {_SR_BLANK_MODEL_HELP}" if sr_engine else _BLANK_INPUT_HELP,
        )
    if enabled:
        values["blank_uncertainty_input"] = str(blank_input)
        values["blank_correlation_method"] = str(correlation)
        values["blank_fixed_r"] = fixed_r
        values["sr_blank_3var"] = bool(three_var)


def _kappa_cell(
    current: UncertaintyConfig,
    kappa: str,
    values: dict,
    enabled: bool,
    value_cell,
    basis_cell,
    row,
) -> None:
    """A fixed Type B κ field: disabled while unticked, its stored value kept."""
    spec = _KAPPA_INPUT_SPECS[kappa]
    key = _versioned_widget_key(str(spec["widget_key"]))
    stored = float(getattr(current, spec["attr"], spec["fallback"]))
    if not enabled:
        _drop_stale_widget_value(key, stored)
    with value_cell:
        value = st.number_input(
            spec["label"],
            min_value=0.0,
            value=_resolve_kappa_input_default(current, kappa),
            step=spec["step"],
            format=spec["format"],
            key=key,
            help=spec["help"],
            label_visibility="collapsed",
            disabled=not enabled,
        )
    with basis_cell:
        st.caption("‰, fixed Type B", help=spec["help"])
    values[str(spec["attr"])] = float(value) if enabled else stored


#: Value cell of a linked row: the main number and its Settings pop-over.
_NUMBER_WITH_SETTINGS_WIDTHS = (1.7, 1.0)


def _ratio_button(prefix: str, value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    return f"{prefix} {number:.6g}" if number > 0 else f"{prefix} not set"


_QC_BIAS_HELP = (
    "User-supplied absolute uncertainty numerator for the processed "
    "control material. Apply any distribution conversion yourself "
    "(for example divide by sqrt(3), by 2, or another justified "
    "factor) before entering this value."
)
_QC_CERT_HELP = (
    "Required denominator for the control material. The QC "
    "uncertainty is first converted to a relative standard "
    "uncertainty as u_QC_input / R_QC_cert. TraceISO converts "
    "that relative term to absolute ratio units only when "
    "assembling the final ratio budget."
)
_REPROD_DIG_HELP = (
    "Absolute SD of independently processed digestion means. "
    "If the SD was measured on a reference/control material, "
    "enter that material's ratio below so the SD is propagated "
    "fractionally to each sample."
)
_REPROD_DIG_REF_HELP = (
    "Required denominator for the processed material used to "
    "estimate between-digestion SD. The term is u = "
    "SD_dig / R_dig_ref, transferred to the active sample basis."
)


def _qc_bias_cell(values: dict, enabled: bool, value_cell, basis_cell, row) -> None:
    """QC bias: the numerator (linked, editable while unticked) and the certified ratio."""
    stored_cert = float(values["sr_qc_cert_value"])
    if not enabled:
        _drop_stale_widget_value("uc_sr_qc_cert_value", stored_cert)
    shown_cert = st.session_state.get("uc_sr_qc_cert_value", stored_cert)
    with value_cell, st.container(key="uc_cgrid_linked_u_bias_qc"):
        number_cell, settings_cell = st.columns(
            _NUMBER_WITH_SETTINGS_WIDTHS, gap="small", vertical_alignment="center"
        )
        with number_cell:
            qc_bias = st.number_input(
                "Default QC uncertainty numerator (absolute ratio)",
                value=float(values["sr_qc_bias_abs"]),
                min_value=0.0,
                step=0.000001,
                format="%.10f",
                key="uc_sr_qc_bias_abs",
                on_change=_enable_contributor_when_positive,
                args=("uc_sr_qc_bias_abs", "u_bias_qc"),
                help=_QC_BIAS_HELP,
                label_visibility="collapsed",
            )
        with settings_cell, st.popover(
            _ratio_button("Cert.", shown_cert),
            key="uc_sr_qc_cert_settings",
            width="stretch",
            disabled=not enabled,
        ):
            cert = st.number_input(
                "Default certified ratio of QC material",
                value=stored_cert,
                min_value=0.0,
                step=0.000001,
                format="%.10f",
                key="uc_sr_qc_cert_value",
                help=_QC_CERT_HELP,
                disabled=not enabled,
            )
    with basis_cell:
        st.caption("Absolute ratio, divided by the QC certified ratio", help=_QC_BIAS_HELP)
    values["sr_qc_bias_abs"] = float(qc_bias)
    if enabled:
        values["sr_qc_cert_value"] = float(cert)
        for warning in _engine_a_required_value_warnings(
            qc_bias_enabled=True,
            qc_bias_abs=float(qc_bias),
            qc_cert_value=float(cert),
            reprod_dig_enabled=False,
            reprod_dig_sd=0.0,
            reprod_dig_ref_value=0.0,
        ):
            st.warning(warning)


def _reprod_dig_cell(values: dict, enabled: bool, value_cell, basis_cell, row) -> None:
    """Between-digestion SD (linked, editable while unticked) and the digested material's ratio."""
    stored_ref = float(values["u_reprod_dig_ref_value"])
    if not enabled:
        _drop_stale_widget_value("uc_u_reprod_dig_ref_value", stored_ref)
    shown_ref = st.session_state.get("uc_u_reprod_dig_ref_value", stored_ref)
    with value_cell, st.container(key="uc_cgrid_linked_u_reprod_dig"):
        number_cell, settings_cell = st.columns(
            _NUMBER_WITH_SETTINGS_WIDTHS, gap="small", vertical_alignment="center"
        )
        with number_cell:
            reprod_sd = st.number_input(
                "Default between-digestion SD (absolute ratio)",
                value=float(values["u_reprod_dig_sd"]),
                min_value=0.0,
                step=1e-7,
                format="%.10f",
                key="uc_u_reprod_dig_sd",
                on_change=_enable_contributor_when_positive,
                args=("uc_u_reprod_dig_sd", "u_reprod_dig"),
                help=_REPROD_DIG_HELP,
                label_visibility="collapsed",
            )
        with settings_cell, st.popover(
            _ratio_button("Ref.", shown_ref),
            key="uc_u_reprod_dig_ref_settings",
            width="stretch",
            disabled=not enabled,
        ):
            reference = st.number_input(
                "Default reference ratio of digested material",
                value=stored_ref,
                min_value=0.0,
                step=0.000001,
                format="%.10f",
                key="uc_u_reprod_dig_ref_value",
                help=_REPROD_DIG_REF_HELP,
                disabled=not enabled,
            )
    with basis_cell:
        st.caption("Absolute ratio SD, divided by the digested material's ratio", help=_REPROD_DIG_HELP)
    values["u_reprod_dig_sd"] = float(reprod_sd)
    if enabled:
        values["u_reprod_dig_ref_value"] = float(reference)
        for warning in _engine_a_required_value_warnings(
            qc_bias_enabled=False,
            qc_bias_abs=0.0,
            qc_cert_value=0.0,
            reprod_dig_enabled=True,
            reprod_dig_sd=float(reprod_sd),
            reprod_dig_ref_value=float(reference),
        ):
            st.warning(warning)


_SR_NORM_RATIO_HELP = (
    "Absolute standard uncertainty of the selected normalization "
    "ratio. If a certificate gives expanded uncertainty U, enter U/k. "
    "This term is propagated through the Sr correction chain."
)


def _sr_norm_ratio_cell(values: dict, state, enabled: bool, value_cell, basis_cell, row) -> None:
    """Sr normalisation-ratio u (linked, editable while unticked)."""
    active_norm_ratio = None
    try:
        from ui.utils import get_active_internal_normalization_ratio

        active_norm_ratio = get_active_internal_normalization_ratio(
            getattr(state, "processing_config", None),
            getattr(state, "element_config", None),
        )
    except Exception:
        active_norm_ratio = None
    label = (
        f"Normalisation-ratio standard uncertainty ({active_norm_ratio}, absolute ratio)"
        if active_norm_ratio else "Normalisation-ratio standard uncertainty (absolute ratio)"
    )
    with value_cell, st.container(key="uc_cgrid_linked_u_norm_ratio"):
        norm_ratio = st.number_input(
            label,
            min_value=0.0,
            value=float(values["sr_norm_ratio_u_abs"]),
            step=1e-8,
            format="%.10f",
            key="uc_sr_norm_ratio_u_abs",
            on_change=_enable_contributor_when_positive,
            args=("uc_sr_norm_ratio_u_abs", "u_norm_ratio"),
            help=_SR_NORM_RATIO_HELP,
            label_visibility="collapsed",
        )
    with basis_cell:
        st.caption(
            f"Absolute u of {active_norm_ratio}, through the Sr chain"
            if active_norm_ratio else "Absolute ratio, through the Sr chain",
            help=_SR_NORM_RATIO_HELP,
        )
    values["sr_norm_ratio_u_abs"] = float(norm_ratio)


_PB_TL_U_HELP = (
    "Absolute standard uncertainty of the accepted Tl normalization ratio. "
    "If a certificate gives expanded uncertainty U, enter U/k. "
    "Use an evaluation applicable to the selected material and ratio; "
    "do not transfer uncertainty from another reference material."
)
_PB_TL_SRM997_NOTE = (
    "For SRM 997: Standard uncertainty unavailable from source metadata. "
    "User-provided value required."
)


def _source_button(source: str) -> str:
    text = str(source or "").strip()
    if not text:
        return "No source"
    return f"Source: {text[:14]}…" if len(text) > 14 else f"Source: {text}"


def _pb_tl_norm_ref_cell(values: dict, enabled: bool, value_cell, basis_cell, row) -> None:
    """Tl ratio u (linked, editable while unticked); justification and source in a pop-over.

    Both warnings, the pair check with its confirm button and the missing
    justification or source, go under the row.
    """
    stored_justification = str(values["pb_tl_norm_ratio_u_justification"])
    stored_source = str(values["pb_tl_norm_ratio_u_source"])
    if not enabled:
        _drop_stale_widget_value("uc_pb_tl_norm_ratio_u_justification", stored_justification)
        _drop_stale_widget_value("uc_pb_tl_norm_ratio_u_source", stored_source)
    shown_source = st.session_state.get("uc_pb_tl_norm_ratio_u_source", stored_source)
    with value_cell, st.container(key="uc_cgrid_linked_u_norm_ref"):
        number_cell, settings_cell = st.columns(
            _NUMBER_WITH_SETTINGS_WIDTHS, gap="small", vertical_alignment="center"
        )
        with number_cell:
            u_abs, entered_for = _render_pb_tl_norm_ref_input(
                float(values["pb_tl_norm_ratio_u_abs"]),
                str(values["pb_tl_norm_ratio_u_ratio_name"]),
                collapsed=True,
                check_pair=enabled,
                below=row,
            )
        with settings_cell, st.popover(
            _source_button(shown_source),
            key="uc_pb_tl_norm_ratio_u_settings",
            width="stretch",
            disabled=not enabled,
        ):
            justification = st.text_area(
                "Tl uncertainty justification",
                value=stored_justification,
                key="uc_pb_tl_norm_ratio_u_justification",
                help="Explain the uncertainty evaluation and why it applies to this Tl ratio and material.",
                disabled=not enabled,
            )
            source = st.text_input(
                "Tl uncertainty source",
                value=stored_source,
                key="uc_pb_tl_norm_ratio_u_source",
                help="Publication, certificate, or laboratory evaluation record identifier.",
                disabled=not enabled,
            )
    with basis_cell:
        st.caption(
            f"Absolute u of {_active_pb_tl_norm_ratio()}, user-provided",
            help=f"{_PB_TL_U_HELP} {_PB_TL_SRM997_NOTE}",
        )
    values["pb_tl_norm_ratio_u_abs"] = float(u_abs)
    values["pb_tl_norm_ratio_u_ratio_name"] = entered_for
    if enabled:
        values["pb_tl_norm_ratio_u_justification"] = justification
        values["pb_tl_norm_ratio_u_source"] = source
        if u_abs > 0 and not (justification.strip() and source.strip()):
            st.warning("Provide both a justification and source for the Tl standard uncertainty.")


def _contributor_value_cells(
    current: UncertaintyConfig,
    ui_kind: str,
    values: dict,
    *,
    shared_ui,
    state,
) -> Dict[str, Callable[..., None]]:
    """The Value and Basis cell renderers of the engine's grid rows, by contributor."""
    cells: Dict[str, Callable[..., None]] = {
        "u_prec": partial(_u_prec_cell, values),
        "u_blank": partial(_blank_cell, shared_ui, values, ui_kind == "sr_internal"),
    }
    if ui_kind == "ssb_delta":
        for kappa, spec in _KAPPA_INPUT_SPECS.items():
            cells[str(spec["contributor_name"])] = partial(_kappa_cell, current, kappa, values)
        return cells
    cells["u_bias_qc"] = partial(_qc_bias_cell, values)
    cells["u_reprod_dig"] = partial(_reprod_dig_cell, values)
    if ui_kind == "sr_internal":
        cells["enable_srm_repeatability"] = partial(_repeatability_cell, values, False, False)
        cells["u_norm_ratio"] = partial(_sr_norm_ratio_cell, values, state)
    else:
        calibration = bool(getattr(
            getattr(getattr(state, "processing_config", None), "pb_standard_calibration", None),
            "enabled", False,
        ))
        cells["u_std_repeatability"] = partial(_repeatability_cell, values, True, calibration)
        cells["u_norm_ref"] = partial(_pb_tl_norm_ref_cell, values)
    return cells


def _under_grid_renderer(ui_kind: str, state) -> Callable[[], None]:
    """Lines under the grid: the κ defaults buttons (SSB) or the session-default note."""

    def render() -> None:
        if ui_kind != "ssb_delta":
            st.caption("These values are used when a sample has no sample-specific value.")
            return
        error = state.global_uncertainty_values_error
        if error and not st.session_state.get("_global_uncertainty_values_warning_shown"):
            st.warning(
                "Could not load global_uncertainty_values.json; using hardcoded "
                f"fallback defaults. Parser error: {error}"
            )
            st.session_state["_global_uncertainty_values_warning_shown"] = True
        st.caption("κ values: element defaults can be overridden for this session.")
        reset_cell, reload_cell, _ = st.columns([1, 1, 2])
        with reset_cell:
            if st.button("Reset to element defaults", key="uc_reset_kappa_defaults"):
                st.session_state[_PENDING_KAPPA_DEFAULT_ACTION_KEY] = "reset"
                st.rerun()
        with reload_cell:
            if st.button("Reload defaults from disk", key="uc_reload_global_uc_defaults"):
                st.session_state[_PENDING_KAPPA_DEFAULT_ACTION_KEY] = "reload"
                st.rerun()

    return render


def _resolve_uncertainty_engine(state, u_config: UncertaintyConfig) -> str:
    """Resolve the active uncertainty engine for the current element/state."""
    element_symbol = state.element_symbol or ""
    if not element_symbol and state.element_config is not None:
        element_symbol = getattr(state.element_config, "symbol", "")
    return u_config.resolve_engine(
        element_symbol,
        processing_config=getattr(state, "processing_config", None),
    )


def _enable_contributor_when_positive(widget_key: str, contributor_name: str) -> None:
    """Enable a contributor checkbox when a linked positive value is entered."""
    try:
        value = float(st.session_state.get(widget_key, 0.0) or 0.0)
    except (TypeError, ValueError):
        return
    if value > 0.0:
        # Entering a positive value is the analyst's choice to include the
        # term; save it as an explicit entry (the checkbox shows it, X1).
        state = get_state()
        current = state.uncertainty_config
        contributors = dict(getattr(current, "contributor_enabled", {}) or {})
        if contributors.get(contributor_name) is not True:
            contributors[contributor_name] = True
            state.uncertainty_config = replace(current, contributor_enabled=contributors)


def _sr_contributor_toggle_help(name: str) -> Optional[str]:
    """Return Sr-specific help text for contributor toggles."""
    if name == "u_bias_qc":
        return (
            "Bias of a processed control material: "
            "enter the already-converted absolute uncertainty numerator and "
            "the QC material certified ratio."
        )
    if name == "u_norm_ratio":
        return (
            "Propagate the uncertainty of the accepted normalisation ratio "
            "through the Sr correction chain. If the selected normalisation "
            "value is conventional/exact, keep this off."
        )
    return None


def _engine_a_required_value_warnings(
    *,
    qc_bias_enabled: bool,
    qc_bias_abs: float,
    qc_cert_value: float,
    reprod_dig_enabled: bool,
    reprod_dig_sd: float,
    reprod_dig_ref_value: float,
) -> list[str]:
    """Return warnings for enabled Sr Engine A terms with incomplete inputs."""
    warnings: list[str] = []
    if qc_bias_enabled:
        if float(qc_bias_abs) <= 0.0:
            warnings.append(
                "Enter the QC uncertainty numerator for the processed control sample."
            )
        if float(qc_cert_value) <= 0.0:
            warnings.append(
                "Enter the certified ratio of the QC material; this denominator is required."
            )
    if reprod_dig_enabled:
        if float(reprod_dig_sd) <= 0.0:
            warnings.append(
                "Enter the between-digestion SD from independent processed digestions."
            )
        if float(reprod_dig_ref_value) <= 0.0:
            warnings.append(
                "Enter the reference ratio of the digested material; this denominator is required."
            )
    return warnings


def _active_pb_tl_norm_ratio() -> str:
    """The active Tl normalization pair, or the default pair when it cannot be resolved."""
    from domain.pb_tl_normalization_reference import (
        DEFAULT_PB_TL_NORMALIZATION_RATIO,
        active_pb_tl_normalization_ratio,
    )

    state = get_state()
    try:
        processing_config = getattr(state, "processing_config", None)
        return active_pb_tl_normalization_ratio(
            getattr(state, "element_config", None),
            getattr(processing_config, "normalization_ratio_override", None),
        )
    except ValueError:
        return DEFAULT_PB_TL_NORMALIZATION_RATIO


def _render_pb_tl_norm_ref_input(
    pb_tl_norm_ratio_u_abs: float,
    entered_for: str = "",
    *,
    collapsed: bool = False,
    check_pair: bool = True,
    below=None,
) -> tuple[float, str]:
    """Render the Pb-Tl normalization-ratio uncertainty input.

    Returns ``(u_abs, pair it was entered for)``. A new value is recorded for
    the active pair. An unchanged value keeps its pair: when that differs
    from the active pair, Engine C reports u_norm_ref unavailable until the
    operator confirms the value for the active pair, because an absolute
    uncertainty does not carry over to the reciprocal or another ratio.
    A value without a pair predates the pair record; its input was labelled
    with the active pair, so it is recorded for the active pair.

    In the contributor grid: ``collapsed`` hides the label (the Basis cell
    names the pair); ``check_pair=False`` (u_norm_ref unticked) keeps an
    unchanged value's pair as stored, with no warning, as before the grid
    when the input was not drawn; ``below`` is the container the pair
    warning and its confirm button go to (under the row).
    """
    from domain.ratio_utils import normalize_ratio_name

    active_norm_ratio = _active_pb_tl_norm_ratio()
    value = float(
        st.number_input(
            f"Tl normalisation-ratio standard uncertainty ({active_norm_ratio}, absolute ratio)",
            min_value=0.0,
            value=float(pb_tl_norm_ratio_u_abs),
            step=1e-8,
            format="%.10f",
            key="uc_pb_tl_norm_ratio_u_abs",
            on_change=_enable_contributor_when_positive,
            args=("uc_pb_tl_norm_ratio_u_abs", "u_norm_ref"),
            help=_PB_TL_U_HELP,
            label_visibility="collapsed" if collapsed else "visible",
        )
    )
    if not check_pair and value == float(pb_tl_norm_ratio_u_abs):
        return value, entered_for
    if value <= 0:
        return value, ""
    if value != float(pb_tl_norm_ratio_u_abs):
        return value, active_norm_ratio
    if not entered_for:
        return value, active_norm_ratio
    recorded = normalize_ratio_name(entered_for)
    if recorded == active_norm_ratio:
        return value, entered_for
    # Set by the confirm button's callback, which runs before this rerun, so
    # the warning is gone in the same run that applies the confirmation.
    if st.session_state.pop(_PB_TL_U_CONFIRMED_KEY, None) == active_norm_ratio:
        return value, active_norm_ratio
    with below if below is not None else nullcontext():
        st.warning(
            f"This standard uncertainty was entered for {recorded}, but the active "
            f"normalization ratio is {active_norm_ratio}. An absolute uncertainty does not "
            f"carry over to another ratio, so u_norm_ref is unavailable until you enter a "
            f"value for {active_norm_ratio} or confirm this one applies to it."
        )
        st.button(
            f"Use this value for {active_norm_ratio}",
            key="uc_pb_tl_norm_ratio_u_confirm_pair",
            on_click=_confirm_pb_tl_u_pair,
            args=(active_norm_ratio,),
        )
    return value, entered_for


_PB_TL_U_CONFIRMED_KEY = "_uc_pb_tl_norm_ratio_u_confirmed_for"


def _confirm_pb_tl_u_pair(ratio_name: str) -> None:
    st.session_state[_PB_TL_U_CONFIRMED_KEY] = ratio_name
