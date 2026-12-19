"""The one lookup of certified reference values for a processing run.

Stored processing (SSB and certified delta) and the runtime delta shown in
Results, the Inspector and every export must divide by the same certified
value. Both resolve it here, so they cannot diverge.

With a reference material selected, only that material's values are used,
direct or derived (inverse and multi-hop ratios from
``config.reference_materials.get_crm_ratios``). A ratio the material does not
certify is unavailable: the element default is never used in its place, so a
value is never reported under another material's name. With no material
selected, the element's built-in values apply, overlaid by its default
material's library values. ``CertifiedValue.source`` names the material that
supplied each value.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional

from config.reference_materials import get_crm_ratios
from domain.elements.base import CertifiedValue, ElementConfig
from domain.ratio_utils import normalize_ratio_name


def resolve_certified_values(
    element: ElementConfig,
    reference_material: Optional[str],
) -> Dict[str, CertifiedValue]:
    """Certified values keyed by normalized ratio name.

    Raises ``ValueError`` when a selected material has no usable certified
    ratio for the element at all, since every certified result would then be
    unavailable for a reason the operator should see.
    """
    crm_name = reference_material or element.reference_material
    merged: Dict[str, CertifiedValue] = {} if reference_material else {
        normalize_ratio_name(ratio_name): value
        for ratio_name, value in element.certified_values.items()
    }
    if crm_name:
        crm_ratios = get_crm_ratios(element.symbol, crm_name)
        if reference_material and not crm_ratios:
            raise ValueError(
                f"Selected CRM {crm_name!r} cannot be resolved for {element.symbol}."
            )
        for ratio_name, (value, uncertainty, k) in crm_ratios.items():
            merged[normalize_ratio_name(ratio_name)] = CertifiedValue(
                value=value, uncertainty=uncertainty, k=k, source=crm_name,
            )
    return merged


def lookup_certified_value(
    certified_values: Mapping[str, CertifiedValue],
    ratio_name: str,
) -> Optional[CertifiedValue]:
    """Value for *ratio_name* in the orientation asked for, or ``None``."""
    return certified_values.get(normalize_ratio_name(ratio_name))
