"""Accepted value of the Tl pair that externally normalizes Pb (Russell's law).

The processing pipeline, the Pb-standard calibration context, Engine C and the
Session Configuration panel all resolve the value here, so they cannot
disagree about which number normalizes which pair.

A value is accepted only for the exact pair and orientation it was recorded
for. ``203Tl/205Tl`` never borrows the ``205Tl/203Tl`` element default, and no
reciprocal is derived: a pair without an explicit session value or a managed
record of its own is refused rather than processed with another pair's value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from config.reference_materials import get_internal_normalization, get_natural_ratio
from domain.ratio_utils import element_symbol_from_isotope, normalize_ratio_name, parse_isotope_ratio

#: Pair assumed when neither the session nor the element names one.
DEFAULT_PB_TL_NORMALIZATION_RATIO = "205Tl/203Tl"

SOURCE_OVERRIDE = "override"
SOURCE_ELEMENT_DEFAULT = "element_default"
SOURCE_MANAGED_INTERNAL = "managed_internal"
SOURCE_NATURAL = "natural"

#: Smallest accepted Tl reference value. The settings panel's text and number
#: inputs and this resolver share it, so a value accepted in one widget state
#: can always be shown and edited in the other.
MIN_PB_TL_REFERENCE_VALUE = 1e-12


class PbTlNormalizationError(ValueError):
    """The Tl normalization pair or its accepted value cannot be resolved."""


@dataclass(frozen=True)
class PbTlNormalizationReference:
    ratio_name: str
    numerator: str
    denominator: str
    value: float
    source: str


def _positive_finite(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= MIN_PB_TL_REFERENCE_VALUE else None


def canonical_pb_tl_ratio_name(ratio_name: Optional[str]) -> Optional[str]:
    """One spelling per pair: ``tl205/tl203`` and ``205tl/203tl`` become ``205Tl/203Tl``.

    The pipeline's mass and channel lookups, Engine C and this resolver all
    use it, so any spelling the validator accepts resolves to the same
    isotopes everywhere. Text that is not an isotope ratio is only normalized,
    and the validator then refuses it.
    """
    return parse_isotope_ratio(ratio_name) or normalize_ratio_name(ratio_name)


def active_pb_tl_normalization_ratio(element_config: Any, ratio_override: Optional[str]) -> str:
    """The canonical pair in force: the session choice, else the element default."""
    ratio_name = ratio_override or getattr(element_config, "normalization_ratio", None)
    normalized = canonical_pb_tl_ratio_name(ratio_name or DEFAULT_PB_TL_NORMALIZATION_RATIO)
    if not normalized or normalized.count("/") != 1:
        raise PbTlNormalizationError(f"'{ratio_name}' is not a valid Tl normalization ratio.")
    return normalized


def validate_pb_tl_pair(ratio_name: str) -> Tuple[str, str]:
    """Return canonical ``(numerator, denominator)`` when both are distinct Tl isotopes.

    Canonicalized first (``205tl``, ``tl205`` and ``205Tl`` are one isotope),
    so a pair naming the same isotope twice in different spellings is refused.
    """
    canonical = parse_isotope_ratio(ratio_name)
    if canonical is None:
        raise PbTlNormalizationError(
            f"'{ratio_name}' is not a valid Tl normalization ratio; it must name two "
            "different isotopes."
        )
    numerator, denominator = canonical.split("/", 1)
    symbols = (element_symbol_from_isotope(numerator), element_symbol_from_isotope(denominator))
    if symbols != ("Tl", "Tl"):
        raise PbTlNormalizationError(
            f"Pb–Tl external normalization needs two different Tl isotopes; "
            f"'{canonical}' is not a Tl ratio."
        )
    return numerator, denominator


def managed_pb_tl_normalization_value(element_config: Any, ratio_name: str) -> Optional[Tuple[float, str]]:
    """``(value, source)`` recorded for exactly this pair, or ``None``.

    Ignores any session override. Used by the settings panel to show the
    managed value, and by :func:`resolve_pb_tl_normalization_reference`.
    """
    normalized = normalize_ratio_name(ratio_name)
    element_default = normalize_ratio_name(getattr(element_config, "normalization_ratio", None))
    element_value = _positive_finite(getattr(element_config, "normalization_value", None))
    if normalized == element_default and element_value is not None:
        return element_value, SOURCE_ELEMENT_DEFAULT
    managed = get_internal_normalization("Tl")
    if managed is not None and normalize_ratio_name(managed[0]) == normalized:
        value = _positive_finite(managed[1])
        if value is not None:
            return value, SOURCE_MANAGED_INTERNAL
    natural = get_natural_ratio("Tl", normalized)
    if natural is not None:
        value = _positive_finite(natural[0])
        if value is not None:
            return value, SOURCE_NATURAL
    return None


def resolve_pb_tl_normalization_reference(
    element_config: Any,
    ratio_override: Optional[str],
    value_override: Optional[float],
) -> PbTlNormalizationReference:
    """Resolve the Tl pair and the accepted value that normalizes Pb.

    An explicit session value wins; otherwise the managed value recorded for
    exactly this pair. Raises :class:`PbTlNormalizationError` when the pair is
    not two different Tl isotopes or no value is recorded for it.
    """
    numerator, denominator = validate_pb_tl_pair(
        active_pb_tl_normalization_ratio(element_config, ratio_override)
    )
    ratio_name = f"{numerator}/{denominator}"
    if value_override is not None:
        value = _positive_finite(value_override)
        if value is None:
            raise PbTlNormalizationError(
                f"The entered value for {ratio_name} must be finite and at least "
                f"{MIN_PB_TL_REFERENCE_VALUE:g}."
            )
        return PbTlNormalizationReference(ratio_name, numerator, denominator, value, SOURCE_OVERRIDE)
    managed = managed_pb_tl_normalization_value(element_config, ratio_name)
    if managed is None:
        raise PbTlNormalizationError(
            f"No accepted value is recorded for the Tl normalization ratio {ratio_name}. "
            "Enter its value under Configure processing in Session Configuration; "
            "a value recorded for the other orientation is not used."
        )
    return PbTlNormalizationReference(ratio_name, numerator, denominator, managed[0], managed[1])
