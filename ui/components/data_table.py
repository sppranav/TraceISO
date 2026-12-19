"""One read-only table style for TraceISO (tables plan, 17 December 2026).

Presentation only, like ``workspace_ui``: it formats the values it is given,
reads no application state, imports no domain code and calculates nothing.
Callers build their rows with a pure function and hand them over; this module
draws them as an HTML table with the shared ``data-table`` style from
``ui/theme.py``.

Quantity symbols in headers and row labels are italic (ISO 80000-1, as in the
GUM and IUPAC delta notation); descriptive subscripts, abbreviations, units and
element symbols stay upright. Data cells and tooltips stay plain text.
"""

from __future__ import annotations

import csv
import html
import io
import math
import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, localcontext
from numbers import Real
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import numpy as np
import streamlit as st

from file_io.sanitize import sanitize_spreadsheet_text
from ui.formatting import format_uncertainty, format_value_matched

MISSING = "-"
DEFAULT_MAX_HEIGHT = "34rem"

#: Sample types as the Results Summary Table badges them (theme classes).
TYPE_BADGES = {
    "SMP": "summary-badge summary-smp",
    "STD": "summary-badge summary-std",
    "QC": "summary-badge summary-qc",
    "BLK": "summary-badge summary-blk",
}

STATUS_BADGES = {
    "ACTIVE": "pl-flag-ok",
    "OK": "pl-flag-ok",
    "ELEVATED": "pl-flag-elev",
    "INTERF": "pl-flag-interf",
    "HIGH": "pl-flag-high",
    "MISSING": "pl-flag-high",
    "BY DESIGN": "pl-flag-unav",
    "INSUFFICIENT": "pl-flag-unav",
    "UNAVAILABLE": "pl-flag-unav",
}

_SUPERSCRIPT_DIGITS = "⁰¹²³⁴⁵⁶⁷⁸⁹"
_SUBSCRIPT_DIGITS = "₀₁₂₃₄₅₆₇₈₉"
#: Unicode subscript letters a, e, h, i, j, k, l, m, n, o, p, s, t, x.
_SUBSCRIPT_LETTERS = "ₐₑₕᵢⱼₖₗₘₙₒₚₛₜₓ"
_SUBSCRIPTS = _SUBSCRIPT_DIGITS + _SUBSCRIPT_LETTERS
_TOUCH = rf"[\w{_SUPERSCRIPT_DIGITS}{_SUBSCRIPTS}]"
#: k, u, U, delta, nu, kappa, the SSB K and the GUM input and output
#: quantities x and y; a subscript after "_" (u_c, nu_eff, u_blank) or in
#: Unicode subscript characters (κ₅, uᵢ). A token touching a letter, digit or
#: "_" is not a symbol: "RSD", "k5", "u_c_permil", "δ⁷Li".
_SYMBOL = re.compile(
    rf"(?<!{_TOUCH})(?P<sym>[uUkKxyνκδ])"
    rf"(?:_(?P<sub>[A-Za-z0-9]+(?:,[A-Za-z0-9]+)*)|(?P<num>[{_SUBSCRIPTS}]+))?"
    rf"(?!{_TOUCH})"
)
_POWER = re.compile(r"\^(\d+)")
_SUBSCRIPT_TO_ASCII = str.maketrans(_SUBSCRIPTS, "0123456789aehijklmnopstx")


def symbol_markup(text: str) -> str:
    """Escaped ``text`` with whole quantity-symbol tokens in italic HTML.

    ``u_c`` becomes ``<i>u</i><sub>c</sub>``, ``κ₅`` ``<i>κ</i><sub>5</sub>``,
    ``uᵢ(y)`` ``<i>u</i><sub>i</sub>(<i>y</i>)`` and ``^2`` a superscript.
    For header cells and row labels only.
    """

    def _wrap(match: re.Match) -> str:
        out = f"<i>{match.group('sym')}</i>"
        if match.group("sub"):
            out += f"<sub>{match.group('sub')}</sub>"
        elif match.group("num"):
            out += f"<sub>{match.group('num').translate(_SUBSCRIPT_TO_ASCII)}</sub>"
        return out

    marked = _SYMBOL.sub(_wrap, html.escape(str(text), quote=True))
    return _POWER.sub(r"<sup>\1</sup>", marked)


_SPEC = re.compile(r"%(?P<plus>\+)?\.(?P<precision>\d+)(?P<kind>[fg])\Z")


def _as_finite_or_none(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def format_number(value: Any, spec: str) -> str:
    """``value`` as Streamlit's grid showed it for the printf ``spec``.

    Supports ``%.Nf``, ``%.Ng`` and their ``+`` forms, the formats the
    converted tables used. Rounding is half up on the exact binary value, as
    JavaScript's ``toFixed``/``toPrecision`` do, and ``%g`` drops trailing
    zeros. Unlike the grid, ``%g`` never switches to an exponent (the grid
    showed ``5.93e-7``; this shows ``0.000000593``). Missing values give
    :data:`MISSING`; infinity, which the grid left blank, gives ``∞``.
    """
    match = _SPEC.match(spec)
    if match is None:
        raise ValueError(f"Unsupported number format {spec!r}")
    number = _as_finite_or_none(value)
    if number is None:
        return MISSING
    negative = number < 0
    if math.isinf(number):
        return "-∞" if negative else "∞"
    precision = int(match.group("precision"))
    magnitude = abs(Decimal(number))
    with localcontext() as context:
        context.prec = 1000
        if match.group("kind") == "f":
            rounded = magnitude.quantize(Decimal(1).scaleb(-precision), rounding=ROUND_HALF_UP)
            text = format(rounded, "f")
        elif magnitude == 0:
            text = "0"
        else:
            digits = max(precision, 1)
            step = Decimal(1).scaleb(magnitude.adjusted() - digits + 1)
            rounded = magnitude.quantize(step, rounding=ROUND_HALF_UP)
            text = format(rounded.normalize(), "f")
    if negative:
        return "-" + text
    return "+" + text if match.group("plus") else text


Formatter = Union[str, Callable[[Any], str], None]
ColumnKind = Literal[
    "ratio", "delta", "reported_u", "working", "difference", "share", "dof",
    "k", "count", "percent", "sample", "run", "type", "status", "yes_no", "text",
]
DifferenceKind = Literal["ratio", "delta", "working", "reported_u"]
_NUMERIC_KINDS = frozenset({
    "ratio", "delta", "reported_u", "working", "difference", "share", "dof",
    "k", "count", "percent",
})
_FIXED_PLACES = {"ratio": 6, "delta": 2, "share": 1, "k": 2, "percent": 4}
#: Cycle spreads (SD, SE, 2 SD of cycles, 2 SE of mean) keep the Results
#: Summary Table digits in every table: 6 decimals for a ratio, 2 for δ in ‰
#: (owner decision 2026-12-18).
_SPREAD_PLACES = {"ratio": 6, "delta": 2}


def spread_formatter(of: Literal["ratio", "delta"]) -> Callable[[Any], str]:
    """``fmt`` for a cycle spread of a ratio or a δ value, in the Results digits."""
    places = _SPREAD_PLACES[of]
    return lambda value: f"{float(value):.{places}f}"


@dataclass(frozen=True)
class DataColumn:
    """One column: row key, header text with symbol tokens, and how to show cells.

    ``fmt`` is a printf spec for :func:`format_number` or a callable returning
    plain text. ``badges`` maps an upper-cased cell value to the CSS class of
    a badge around its text; other values show as plain text, so the meaning
    never depends on colour alone. ``row_header`` cells are row labels
    (``<th scope="row">``); ``symbols`` puts their text through
    :func:`symbol_markup`. ``truncate`` cuts long text (sample names) with an
    ellipsis and keeps the full text in a hover title; ``wrap`` lets long
    prose (descriptions, notes) wrap instead of widening the table.
    A ``kind`` provides formatting and layout for raw inputs. For ratios,
    deltas and their differences, ``uncertainty_key`` names a same-unit U
    in the row. ``difference_of`` identifies the precision of a signed
    difference. An explicit ``fmt`` or ``row_fmt`` can override the display
    precision. ``row_fmt`` receives the entire row when the formatter needs
    context beyond the cell value.
    ``csv_header`` and ``raw_csv`` preserve existing download conventions
    when the corresponding screen header or cell uses a new display kind.
    """

    key: str
    header: str
    numeric: bool = False
    fmt: Formatter = None
    tooltip: str = ""
    badges: Optional[Mapping[str, str]] = None
    row_header: bool = False
    symbols: bool = False
    truncate: bool = False
    wrap: bool = False
    kind: Optional[ColumnKind] = None
    uncertainty_key: Optional[str] = None
    difference_of: DifferenceKind = "working"
    csv_header: Optional[str] = None
    raw_csv: bool = False
    row_fmt: Optional[Callable[[Mapping[str, Any]], str]] = None

    @property
    def is_numeric(self) -> bool:
        return self.numeric or self.kind in _NUMERIC_KINDS


@dataclass(frozen=True)
class SortOption:
    """A "Sort by" choice; ``key`` None keeps run order."""

    label: str
    key: Optional[str]
    descending: bool = True


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, Real) and math.isnan(value))


def _valid_number(kind: ColumnKind, value: Any) -> Optional[float]:
    number = _as_finite_or_none(value)
    if number is None:
        return None
    if math.isinf(number) and not (kind == "dof" and number > 0):
        return None
    if kind == "reported_u" and number < 0:
        return None
    return number


def _count_text(value: Any) -> str:
    if isinstance(value, tuple):
        accepted, recorded = map(_count_text, value)
        if recorded == MISSING:
            return accepted
        return f"{accepted} / {recorded}"
    if _valid_number("count", value) is None:
        return MISSING
    return str(int(value))


def _numeric_text(kind: ColumnKind, number: float, uncertainty: Optional[float]) -> str:
    if kind in {"ratio", "delta"} and uncertainty is not None and uncertainty > 0:
        return format_value_matched(number, uncertainty)
    if kind in _FIXED_PLACES:
        return f"{number:.{_FIXED_PLACES[kind]}f}"
    if kind == "reported_u":
        return format_uncertainty(number)
    if kind == "dof":
        return "∞" if math.isinf(number) else f"{number:.1f}".removesuffix(".0")
    return format_number(number, "%.4g")


def cell_text(column: DataColumn, row: Mapping[str, Any]) -> str:
    """Display one cell, including the row's expanded uncertainty when declared."""
    value = row.get(column.key)
    kind = column.kind
    if kind == "count":
        return _count_text(value)
    if kind in _NUMERIC_KINDS:
        number = _valid_number(kind, value)
        if number is None:
            return MISSING
        if column.row_fmt is not None:
            return column.row_fmt(row)
        if column.fmt is None:
            uncertainty = _valid_number("reported_u", row.get(column.uncertainty_key))
            if kind == "difference":
                sign = "-" if number < 0 else "+"
                return sign + _numeric_text(column.difference_of, abs(number), uncertainty)
            return _numeric_text(kind, number, uncertainty)
    if kind == "yes_no":
        # numpy booleans (np.bool_) are not ``bool`` but are equally valid.
        if isinstance(value, (bool, np.bool_)):
            return "Yes" if value else "No"
        return MISSING
    if callable(column.fmt):
        return str(column.fmt(value))
    if isinstance(column.fmt, str):
        return format_number(value, column.fmt)
    if _missing(value):
        return MISSING
    return str(value)


def _cell_html(column: DataColumn, row: Mapping[str, Any]) -> str:
    text = cell_text(column, row)
    body = symbol_markup(text) if column.symbols else html.escape(text, quote=True)
    badges = column.badges
    if badges is None:
        badges = {"type": TYPE_BADGES, "status": STATUS_BADGES}.get(column.kind, {})
    badge = badges.get(text.upper())
    if badge:
        body = f'<span class="{html.escape(badge, quote=True)}">{body}</span>'
    if column.row_header:
        return f'<th scope="row">{body}</th>'
    truncate = column.truncate or column.kind == "sample"
    classes = " ".join(filter(None, [
        "num" if column.is_numeric else "",
        "trunc" if truncate else "",
        "wrap" if column.wrap or column.kind == "text" else "",
    ]))
    css = f' class="{classes}"' if classes else ""
    title = f' title="{html.escape(text, quote=True)}"' if truncate else ""
    return f"<td{css}{title}>{body}</td>"


def table_html(
    columns: Sequence[DataColumn],
    rows: Sequence[Mapping[str, Any]],
    *,
    max_height: Optional[str] = DEFAULT_MAX_HEIGHT,
    table_class: str = "",
    wrap_class: str = "",
    caption: Optional[str] = None,
) -> str:
    """The table markup. All cell and caption text is escaped."""
    head = []
    for column in columns:
        css = ' class="num"' if column.is_numeric else ""
        title = f' title="{html.escape(column.tooltip, quote=True)}"' if column.tooltip else ""
        head.append(f'<th scope="col"{css}{title}>{symbol_markup(column.header)}</th>')
    body = [
        "<tr>" + "".join(_cell_html(column, row) for column in columns) + "</tr>"
        for row in rows
    ]
    wrap_classes = " ".join(filter(None, ["data-table-wrap", wrap_class]))
    table_classes = " ".join(filter(None, ["data-table", table_class]))
    style = f' style="max-height: {html.escape(max_height, quote=True)}"' if max_height else ""
    caption_html = f"<caption>{html.escape(caption, quote=True)}</caption>" if caption else ""
    return (
        f'<div class="{wrap_classes}"{style}><table class="{table_classes}">{caption_html}'
        f"<thead><tr>{''.join(head)}</tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def sort_rows(
    rows: Sequence[Mapping[str, Any]], key: Optional[str], *, descending: bool = True
) -> list:
    """A sorted copy of ``rows``; missing values last in either direction.

    Ties keep run order. ``key`` None returns run order unchanged.
    """
    if key is None:
        return list(rows)
    present = [row for row in rows if _as_finite_or_none(row.get(key)) is not None]
    missing = [row for row in rows if _as_finite_or_none(row.get(key)) is None]
    present.sort(key=lambda row: float(row[key]), reverse=descending)
    return present + missing


def rows_to_csv(columns: Sequence[DataColumn], rows: Sequence[Mapping[str, Any]]) -> bytes:
    """UTF-8 (BOM) CSV of the raw row values at full precision, plain headers.

    Missing values are empty; text that a spreadsheet would read as a formula
    is prefixed, as in the Results Summary Table download.
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([column.csv_header or column.header for column in columns])
    for row in rows:
        cells = []
        for column in columns:
            value = row.get(column.key)
            if not column.raw_csv and column.kind in {"count", "yes_no"}:
                display = cell_text(column, row)
                cells.append("" if display == MISSING else display)
            elif _missing(value):
                cells.append("")
            elif isinstance(value, str):
                cells.append(sanitize_spreadsheet_text(value))
            else:
                cells.append(repr(value) if isinstance(value, float) else str(value))
        writer.writerow(cells)
    return buffer.getvalue().encode("utf-8-sig")


def render_table(
    columns: Sequence[DataColumn],
    rows: Sequence[Mapping[str, Any]],
    *,
    key: str,
    sort_options: Optional[Sequence[SortOption]] = None,
    csv_name: Optional[str] = None,
    csv_data: Optional[bytes] = None,
    max_height: Optional[str] = DEFAULT_MAX_HEIGHT,
    caption: Optional[str] = None,
    table_class: str = "",
    streamlit_api: Any | None = None,
) -> None:
    """Draw ``rows`` with the shared style, an optional Sort by and Download CSV.

    Sorting changes the display only; ``rows`` and the CSV keep their order.
    A caller can supply ``csv_data`` to keep an existing download schema.
    """
    api = st if streamlit_api is None else streamlit_api
    shown = list(rows)
    if sort_options:
        by_label = {option.label: option for option in sort_options}
        choice = api.selectbox("Sort by", list(by_label), key=f"{key}_sort")
        option = by_label.get(choice, sort_options[0])
        shown = sort_rows(rows, option.key, descending=option.descending)
    api.markdown(
        table_html(
            columns, shown, max_height=max_height, table_class=table_class, caption=caption
        ),
        unsafe_allow_html=True,
    )
    if csv_name:
        api.download_button(
            "Download CSV",
            rows_to_csv(columns, rows) if csv_data is None else csv_data,
            file_name=csv_name,
            mime="text/csv",
            key=f"{key}_csv",
        )
