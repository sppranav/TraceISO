"""Basic run information, written once per export (necessity review N5-1).

The Export tab's downloads carry these facts instead of the full provenance
record: the source file, the software, the export time, the element and
workflow, the reference material with the certified value and u (k = 1) of
each reported ratio, the uncertainty contributors that were on, the coverage
method, and the main processing choices. The Excel covers, one ``run_information``
block in the JSON and three short CSV columns all come from here, so the
downloads state the same facts.

Certified values come from the processing run's own lookup
(``domain.certified_reference``), so a cover never shows a value other than
the one the calculation used. Contributors are read from the budgets that were
written, not from the settings. Pure: no Streamlit, no session state.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from config.constants import APP_VERSION
from domain.models import ProcessingResult

RUN_INFORMATION_SCHEMA = "traceiso.run_information"
RUN_INFORMATION_SCHEMA_VERSION = "1.0"

#: The three run columns of the CSV, in order.
CSV_RUN_COLUMNS = ("Source file", "Software", "Export UTC")

_ENGINE_WORKFLOWS = {
    "ssb_delta": "Standard-sample bracketing",
    "internal_normalization": "Sr internal normalization",
    "pb_tl_external_normalization": "Pb–Tl external normalization",
}
_COVERAGE_METHOD_NAMES = {
    "fixed_k": "Fixed coverage factor",
    "welch_satterthwaite": "Welch–Satterthwaite",
}


def software_label() -> str:
    return f"TraceISO {APP_VERSION}"


def export_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _element(element_config, element_symbol: str):
    if element_config is not None:
        return element_config
    if not element_symbol:
        return None
    try:
        from domain.elements.registry import get_element

        return get_element(element_symbol)
    except (KeyError, ValueError, LookupError):
        return None


def reported_ratio_names(result: ProcessingResult) -> List[str]:
    """Ratio names the result reports, in first-seen order."""
    names: Dict[str, None] = {}
    for sample in result.samples:
        for layer in (sample.ratios, sample.blank_corrected_ratios, sample.corrected_ratios,
                      sample.iif_corrected_ratios, sample.drift_corrected_ratios):
            for name in layer or {}:
                names.setdefault(name, None)
    return list(names)


def reference_rows(
    element_config,
    reference_material: Optional[str],
    ratio_names: Sequence[str],
    *,
    element_symbol: str = "",
) -> Dict[str, Any]:
    """The reference material in force and its certified value for each ratio.

    ``reference_material`` is the selected material, or None for the element
    default, exactly as the processing lookup takes it. Each ratio row has
    ``value`` and ``u_k1`` (the standard uncertainty), or a ``status`` that
    says why there is none, such as "not certified by NIST SRM 987".
    """
    from config.reference_materials import standard_uncertainty_from_values
    from domain.certified_reference import lookup_certified_value, resolve_certified_values

    element = _element(element_config, element_symbol)
    if element is None:
        return {"name": reference_material or None, "ratios": []}
    name = reference_material or getattr(element, "reference_material", "") or None
    try:
        values = resolve_certified_values(element, reference_material or None)
        failure = None
    except ValueError as exc:
        values, failure = {}, str(exc)
    rows = []
    for ratio in ratio_names:
        found = lookup_certified_value(values, ratio)
        if found is None:
            if failure:
                status = failure
            elif name:
                status = f"not certified by {name}"
            else:
                status = "no certified value"
            rows.append({"ratio": ratio, "value": None, "u_k1": None, "status": status})
            continue
        u = standard_uncertainty_from_values(found.uncertainty, found.k)
        rows.append({
            "ratio": ratio,
            "value": float(found.value),
            "u_k1": None if u is None else float(u),
            "status": "certified" if u is not None else "certified; uncertainty not usable",
        })
    return {"name": name, "ratios": rows}


def contributor_summary(result: ProcessingResult) -> Dict[str, Any]:
    """Contributors as the written budgets record them.

    ``included``: active in at least one budget. ``off_for_some``: of those,
    the ones switched off for at least one budget by the sample or global
    settings. ``switched_off``: off by the settings in every budget that lists
    them. Missing-data, no-approved-model and not-applicable states are not
    settings and are left to the covers that already report them.
    """
    active: Dict[str, None] = {}
    designed_off: Dict[str, None] = {}
    calculated = False
    for sample in result.samples:
        for budget in (sample.uncertainty or {}).values():
            if budget is None:
                continue
            calculated = True
            for contributor in budget.contributors:
                label = contributor.display_name or contributor.name
                if contributor.state == "ACTIVE":
                    active.setdefault(label, None)
                elif contributor.state in {"BY_GLOBAL_DESIGN", "BY_SAMPLE_DESIGN"}:
                    designed_off.setdefault(label, None)
    return {
        "calculated": calculated,
        "included": list(active),
        "off_for_some": [name for name in active if name in designed_off],
        "switched_off": [name for name in designed_off if name not in active],
    }


def contributor_cover_rows(summary: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Cover rows for ``contributor_summary``; one row when nothing was calculated."""
    if not summary["calculated"]:
        return [("Uncertainty", "Not calculated")]
    rows = [("Contributors included", ", ".join(summary["included"]) or "None")]
    if summary["off_for_some"]:
        rows.append(("Off for some observations", ", ".join(summary["off_for_some"])))
    if summary["switched_off"]:
        rows.append(("Contributors switched off", ", ".join(summary["switched_off"])))
    return rows


def reference_cover_rows(
    reference: Dict[str, Any], *, label: str = "Reference material",
) -> List[Tuple[str, Any]]:
    """Cover rows for ``reference_rows``: the material, then value and u per ratio."""
    from file_io.sanitize import format_isotope_label

    rows: List[Tuple[str, Any]] = [(label, reference["name"] or "None")]
    for row in reference["ratios"]:
        ratio = format_isotope_label(row["ratio"])
        if row["value"] is None:
            rows.append((f"Certified {ratio}", row["status"]))
            continue
        rows.append((f"Certified {ratio}", row["value"]))
        rows.append((f"Certified u ({ratio}, k=1)",
                     row["u_k1"] if row["u_k1"] is not None else row["status"]))
    return rows


def workflow_name(result: ProcessingResult) -> str:
    engines = [
        budget.engine for sample in result.samples
        for budget in (sample.uncertainty or {}).values() if budget is not None
    ]
    for engine in engines:
        if engine in _ENGINE_WORKFLOWS:
            return _ENGINE_WORKFLOWS[engine]
    if any(sample.ssb_results for sample in result.samples):
        return _ENGINE_WORKFLOWS["ssb_delta"]
    if result.element_symbol == "Sr":
        return _ENGINE_WORKFLOWS["internal_normalization"]
    if result.element_symbol == "Pb" and any(s.iif_corrected_ratios for s in result.samples):
        return _ENGINE_WORKFLOWS["pb_tl_external_normalization"]
    return "Raw and blank-corrected ratios"


def _coverage(uncertainty_config) -> Dict[str, Any]:
    method = getattr(uncertainty_config, "coverage_method", None)
    k = getattr(uncertainty_config, "coverage_k", None) if method == "fixed_k" else None
    return {
        "method": _COVERAGE_METHOD_NAMES.get(method, method),
        "k": k if k is not None else ("per result" if method else None),
    }


def _processing(processing_config) -> Dict[str, Any]:
    if processing_config is None:
        return {}
    drift = getattr(processing_config, "drift", None)
    drift_enabled = bool(getattr(drift, "enabled", False))
    method = getattr(processing_config, "filter_method", None)
    # As the report covers print them: the method, and its threshold unless
    # filtering is off.
    threshold = (
        processing_config.get_active_filter_threshold()
        if method and method != "None" else None
    )
    return {
        "blank_method": getattr(processing_config, "blank_mode", None),
        "outlier_method": method,
        "outlier_threshold": threshold,
        "drift": (
            {"enabled": True, "method": drift.method, "degree": drift.degree}
            if drift_enabled else {"enabled": False}
        ),
    }


def run_information(
    result: ProcessingResult,
    *,
    loaded_filename: Optional[str],
    processing_config=None,
    uncertainty_config=None,
    element_config=None,
    reference_material: Optional[str] = None,
    ratio_names: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """The run information block of the JSON export; the CSV columns read it too.

    ``reference_material`` is the selected material (None: element default).
    For Sr the material behind ``u_ref_value`` (the GeoReM consensus value) is
    named too, because it is independent of the selected material.
    """
    symbol = result.element_symbol or getattr(element_config, "symbol", "") or ""
    ratios = list(ratio_names) if ratio_names is not None else reported_ratio_names(result)
    info: Dict[str, Any] = {
        "schema": RUN_INFORMATION_SCHEMA,
        "schema_version": RUN_INFORMATION_SCHEMA_VERSION,
        "source_file": loaded_filename or "",
        "software": software_label(),
        "export_utc": export_utc(),
        "element": symbol,
        "workflow": workflow_name(result),
        "reference_material": reference_rows(
            element_config, reference_material, ratios, element_symbol=symbol),
    }
    if symbol == "Sr":
        from config.constants import SR_GEOREM_REFERENCE_MATERIAL

        info["sr_reference_value_material"] = reference_rows(
            element_config, SR_GEOREM_REFERENCE_MATERIAL, ratios, element_symbol=symbol)
    summary = contributor_summary(result)
    info["uncertainty"] = {
        "calculated": summary["calculated"],
        "contributors_included": summary["included"],
        "contributors_off_for_some_observations": summary["off_for_some"],
        "contributors_switched_off": summary["switched_off"],
        "coverage": _coverage(uncertainty_config) if summary["calculated"] else None,
    }
    info["processing"] = _processing(processing_config)
    return info


def csv_run_columns(info: Dict[str, Any]) -> Dict[str, str]:
    """The three short CSV columns: source file, software, export time."""
    return {
        "Source file": str(info.get("source_file") or ""),
        "Software": str(info.get("software") or software_label()),
        "Export UTC": str(info.get("export_utc") or ""),
    }
