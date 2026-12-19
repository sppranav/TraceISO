"""One place that keeps the uncertainty settings in step with the session (X1).

``sync_uncertainty_config_with_processing`` runs before anything uses
``state.uncertainty_config``: at the start of every rerun (``app_shell.run``),
before Execute Data Reduction, before the drift commit, and in the Uncertainty
tab. It is idempotent: when nothing differs it writes nothing.

What it does, in order:

1. **Element defaults, once per loaded file and element.** The κ values and
   distributions (Engine B) and the Sr Engine A value defaults from
   ``global_uncertainty_values.json`` replace values that still equal the
   factory default. Configure used to make this substitution while it drew
   its inputs, so the values in use depended on whether Configure had been
   opened. Applied once, later analyst entries are never overwritten.
2. **Processing flags.** ``config.settings.sync_uncertainty_with_processing``
   copies ``enable_ssb``, ``enable_delta`` and ``ssb_mode`` and corrects an
   invalid ``output_mode``. Contributor selections are never cleared.
3. **Delta output on a real switch (R5).** When ``enable_delta`` goes from
   False to True between two synchronizations for the same loaded file, the
   output starts as delta. The first synchronization after a load records the
   value without treating it as a change. Nothing in ``config/`` or
   ``domain/`` sets delta output.
4. **Contributor preset (Sr, Pb-Tl).** The lab's checkbox preset from
   ``global_uncertainty_values.json`` fills a contributor that has no entry
   when it differs from the engine default, so the preset Configure shows is
   the set every view uses (owner decision, 2026-12-15). Engine B ignores the
   preset, as Configure always has.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Optional

import numpy as np
import streamlit as st

from config.contributor_names import canonical_contributor_mapping
from config.settings import (
    DEFAULT_REPROD_DIG_SD,
    UncertaintyConfig,
    sync_uncertainty_with_processing,
)

#: ``(load token, enable_delta)`` from the last synchronization (R5).
LAST_SYNCED_DELTA_KEY = "_uc_last_synced_enable_delta"
#: Load token for which the element value defaults were applied.
ELEMENT_DEFAULTS_APPLIED_KEY = "_uc_element_defaults_applied"
OUTPUT_MODE_WIDGET_KEY = "uc_output_mode"

#: Sr Engine A value fields resolved from ``global_uncertainty_values.json``:
#: (spec key, config attribute, factory value).
_SR_VALUE_DEFAULTS = (
    ("u_bias_qc", "sr_qc_bias_abs", 0.0),
    ("u_reprod_dig", "u_reprod_dig_sd", DEFAULT_REPROD_DIG_SD),
    ("enable_sr_norm_ratio_uncertainty", "sr_norm_ratio_u_abs", 0.0),
)


def element_symbol_of(state) -> str:
    symbol = getattr(state, "element_symbol", None) or ""
    element_config = getattr(state, "element_config", None)
    if not symbol and element_config is not None:
        symbol = getattr(element_config, "symbol", "") or ""
    return str(symbol)


def load_token(state) -> tuple:
    """Identifies one loaded file and element; a reread of the same file keeps it."""
    return (
        getattr(state, "loaded_file", None),
        getattr(state, "file_hash", None),
        getattr(state, "file_size", None),
        element_symbol_of(state),
    )


def ui_kind_for(state, u_config: UncertaintyConfig) -> str:
    """``ssb_delta``, ``sr_internal`` or ``pb_tl``, as Configure resolves it."""
    engine = u_config.resolve_engine(
        element_symbol_of(state),
        processing_config=getattr(state, "processing_config", None),
    )
    if engine == "pb_tl_external_normalization":
        return "pb_tl"
    if engine == "internal_normalization":
        return "sr_internal"
    return "ssb_delta"


def sync_uncertainty_config_with_processing(state) -> bool:
    """Bring ``state.uncertainty_config`` into step; return True if it changed."""
    previous = state.uncertainty_config
    config = synchronized_uncertainty_config(state, record=True)
    if config is None or config is previous:
        return False
    state.uncertainty_config = config
    return True


def synchronized_uncertainty_config(state, *, record: bool = False) -> Optional[UncertaintyConfig]:
    """The synchronized configuration, without writing it to the session.

    With ``record=False`` nothing at all is written (not the bookkeeping keys
    either), so a caller that may fail, such as the drift commit, can use the
    result and commit it only on success. Returns ``None`` without processing
    settings, else the configuration (``state.uncertainty_config`` itself when
    nothing differs).
    """
    processing = getattr(state, "processing_config", None)
    if processing is None:
        return None
    previous = state.uncertainty_config
    token = load_token(state)

    config = _apply_element_value_defaults_once(state, previous, token, record=record)
    config = sync_uncertainty_with_processing(config, processing)

    enable_delta = bool(getattr(processing, "enable_delta", False))
    last = st.session_state.get(LAST_SYNCED_DELTA_KEY)
    switched_on = (
        isinstance(last, tuple)
        and len(last) == 2
        and last[0] == token
        and last[1] is False
        and enable_delta
    )
    if switched_on and config.output_mode != "delta":
        config = replace(config, output_mode="delta")
    if record:
        record_value = (token, enable_delta)
        if last != record_value:
            st.session_state[LAST_SYNCED_DELTA_KEY] = record_value
        if switched_on:
            # The Output mode control then opens on the config's value.
            st.session_state.pop(OUTPUT_MODE_WIDGET_KEY, None)

    return apply_contributor_preset(state, config)


def apply_contributor_preset(state, u_config: UncertaintyConfig) -> UncertaintyConfig:
    """Fill the Sr/Pb-Tl checkbox preset for contributors without an entry.

    A preset value is written only where it differs from the engine default,
    so ``contributor_enabled`` gains an entry only when the preset changes the
    budget. An existing entry (the analyst's choice) is never changed. Returns
    *u_config* itself when nothing is filled.
    """
    from ui.tabs.uncertainty_sections.config_controls import (
        _CONTROL_TOGGLE_NAMES,
        toggle_names_for_ui_kind,
    )

    kind = ui_kind_for(state, u_config)
    if kind == "ssb_delta":
        return u_config
    symbol = element_symbol_of(state)
    defaults_for = getattr(state, "global_contributor_enabled_defaults", None)
    if not callable(defaults_for):
        return u_config
    preset = defaults_for(symbol) or {}
    if not preset:
        return u_config

    processing = getattr(state, "processing_config", None)
    contributors = dict(getattr(u_config, "contributor_enabled", {}) or {})
    canonical = canonical_contributor_mapping(contributors)
    controls = dict(getattr(u_config, "control_enabled", {}) or {})
    changed = False
    for name in toggle_names_for_ui_kind(kind):
        if name not in preset:
            continue
        wanted = bool(preset[name])
        if name in _CONTROL_TOGGLE_NAMES:
            if name in controls:
                continue
            if bool(u_config.is_control_enabled(name)) != wanted:
                controls[name] = wanted
                changed = True
            continue
        if kind == "pb_tl" and name == "u_kappa_drift":
            # Engine C needs include_kappa_drift as well; Configure owns that pair.
            continue
        if name in canonical:
            continue
        engine_default = u_config.is_contributor_enabled(
            name, element_symbol=symbol, processing_config=processing
        )
        if bool(engine_default) != wanted:
            contributors[name] = wanted
            changed = True
    if not changed:
        return u_config
    return replace(u_config, contributor_enabled=contributors, control_enabled=controls)


def _apply_element_value_defaults_once(
    state, u_config: UncertaintyConfig, token: tuple, *, record: bool = True
) -> UncertaintyConfig:
    """Apply κ and Sr value defaults for this file and element, once."""
    if st.session_state.get(ELEMENT_DEFAULTS_APPLIED_KEY) == token:
        return u_config
    if record:
        st.session_state[ELEMENT_DEFAULTS_APPLIED_KEY] = token
    updates = element_value_default_updates(state, u_config)
    if not updates:
        return u_config
    return replace(u_config, **updates)


def element_value_default_updates(state, u_config: UncertaintyConfig) -> dict:
    """Element defaults for values that still equal the factory default."""
    from ui.tabs.uncertainty_sections.config_controls import _KAPPA_INPUT_SPECS

    symbol = element_symbol_of(state)
    if not symbol:
        return {}
    factory = UncertaintyConfig()
    updates: dict = {}
    resolve_value = getattr(state, "resolve_kappa_default", None)
    resolve_distribution = getattr(state, "resolve_kappa_distribution", None)
    for short_name, spec in _KAPPA_INPUT_SPECS.items():
        attr = str(spec["attr"])
        if callable(resolve_value) and _close(
            getattr(u_config, attr, None), getattr(factory, attr)
        ):
            value = float(resolve_value(short_name, symbol))
            if not _close(value, getattr(u_config, attr)):
                updates[attr] = value
        distribution_attr = str(spec["distribution_attr"])
        if callable(resolve_distribution) and str(
            getattr(u_config, distribution_attr, "")
        ) == str(getattr(factory, distribution_attr)):
            distribution = str(resolve_distribution(short_name, symbol))
            if distribution and distribution != getattr(u_config, distribution_attr):
                updates[distribution_attr] = distribution
    resolve_sr = getattr(state, "resolve_sr_engine_a_default", None)
    if symbol == "Sr" and callable(resolve_sr):
        for spec_key, attr, factory_value in _SR_VALUE_DEFAULTS:
            if _close(getattr(u_config, attr, None), factory_value):
                value = float(resolve_sr(spec_key, symbol))
                if not _close(value, getattr(u_config, attr)):
                    updates[attr] = value
    return updates


def _close(a: Any, b: Any) -> bool:
    try:
        return bool(np.isclose(float(a), float(b)))
    except (TypeError, ValueError):
        return False


def last_synced_enable_delta() -> Optional[bool]:
    """The ``enable_delta`` value of the last synchronization, if any (tests)."""
    last = st.session_state.get(LAST_SYNCED_DELTA_KEY)
    return last[1] if isinstance(last, tuple) and len(last) == 2 else None
