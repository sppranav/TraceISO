"""Contributor and budget tables of the Uncertainty tab in the shared style.

The contributor tables (diagnostics, CRM certified value, reference value,
Budget Detail) share one shape: text columns, a Status column, values the
caller supplies as raw numbers, and the variance share. They are drawn with
``ui/components/data_table`` (tables plan 2026-12-17).
"""

from __future__ import annotations

from typing import Any, Collection, Mapping, Sequence

from ui.components.data_table import DataColumn, render_table

#: Share columns shown with one decimal (UI/UX small defects D2).
VARIANCE_SHARE_COLUMN = "Variance share (%)"
CONTRIBUTION_COLUMN = "uᵢ(y)"
RELATIVE_CONTRIBUTION_COLUMN = "uᵢ(y) (‰)"
CONTRIBUTOR_DOF_COLUMN = "νᵢ"
CONTRIBUTION_TOOLTIP = "Standard uncertainty contribution"
DOF_TOOLTIP = "Degrees of freedom"
_SHARE = DataColumn(VARIANCE_SHARE_COLUMN, VARIANCE_SHARE_COLUMN, kind="share")

#: Columns of text, aligned left; every other column holds a value.
TEXT_COLUMNS = frozenset({"Contributor", "Status", "Source", "Classification"})


def status_table_columns(
    rows: Sequence[Mapping[str, Any]],
    *,
    text_columns: Collection[str] = TEXT_COLUMNS,
    status_column: str = "Status",
) -> list[DataColumn]:
    """Columns in the key order of the first row; values right, text left."""
    if not rows:
        return []
    columns = []
    for name in rows[0]:
        if name == status_column:
            columns.append(DataColumn(name, name, kind="status"))
        elif name == VARIANCE_SHARE_COLUMN:
            columns.append(_SHARE)
        elif name in {CONTRIBUTION_COLUMN, RELATIVE_CONTRIBUTION_COLUMN}:
            columns.append(DataColumn(name, name, kind="reported_u", tooltip=CONTRIBUTION_TOOLTIP))
        elif name == CONTRIBUTOR_DOF_COLUMN:
            columns.append(DataColumn(name, name, kind="dof", tooltip=DOF_TOOLTIP))
        else:
            columns.append(DataColumn(name, name, numeric=name not in text_columns))
    return columns


def render_status_table(
    rows: Sequence[Mapping[str, Any]],
    *,
    key: str,
    text_columns: Collection[str] = TEXT_COLUMNS,
) -> None:
    """Draw a contributor table in the shared style (no sorting, no CSV:
    the contributor values are in the Excel and JSON exports)."""
    render_table(status_table_columns(rows, text_columns=text_columns), rows, key=key)


def contributor_row(
    contributor,
    *,
    status: str,
) -> dict:
    """One diagnostic contributor with raw values and an explicit activity status."""
    active = bool(contributor.is_active)
    return {
        "Contributor": contributor.display_name,
        "Status": "ACTIVE" if active else status,
        CONTRIBUTION_COLUMN: contributor.value_abs if active else 0,
        RELATIVE_CONTRIBUTION_COLUMN: contributor.value_rel_permil if active else 0,
        VARIANCE_SHARE_COLUMN: contributor.percentage_contribution,
        CONTRIBUTOR_DOF_COLUMN: contributor.degrees_of_freedom,
    }
