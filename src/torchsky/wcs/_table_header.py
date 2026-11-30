"""Normalize FITS table WCS cards to the image-header form."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import prod
from numbers import Real
from typing import Any

from .spectral import _translate_aips_spectral_ctype, canonical_spectral_type


_AXIS_CARDS = {
    "CTYPE": ("CTYP", "CTY"),
    "CUNIT": ("CUNI", "CUN"),
    "CNAME": ("CNA", "CNA"),
    "CRVAL": ("CRVL", "CRV"),
    "CRPIX": ("CRPX", "CRP"),
    "CDELT": ("CDLT", "CDE"),
    "CROTA": ("CROT", "CROT"),
    "CRDER": ("CRD", "CRD"),
    "CSYER": ("CSY", "CSY"),
}

_SPECTRAL_CARDS = {
    "RESTFRQ": "RFRQ",
    "RESTWAV": "RWAV",
    "SPECSYS": "SPEC",
    "SSYSOBS": "SOBS",
    "SSYSSRC": "SSRC",
    "VELOSYS": "VSYS",
    "ZSOURCE": "ZSOU",
    "VELANGL": "VANG",
}

_OBSERVATION_CARDS = {
    "MJD-AVG": "MJDA",
    "DATE-AVG": "DAVG",
    "OBSGEO-X": "OBSGX",
    "OBSGEO-Y": "OBSGY",
    "OBSGEO-Z": "OBSGZ",
}

_COLUMN = r"(?P<column>[1-9]\d{0,2})"
_VERSION = r"(?P<key>[A-Z]?)"
_COLUMN_CARD = re.compile(r"TTYPE([1-9]\d{0,2})")
_AXIS_NAMES = {
    alias: name for name, aliases in _AXIS_CARDS.items() for alias in aliases
}
_AXIS_KEYWORD = re.compile(
    rf"(?P<axis>[1-9])(?P<name>{'|'.join(_AXIS_NAMES)}){_COLUMN}{_VERSION}"
)
_MATRIX_KEYWORD = re.compile(rf"[1-9][1-9](?:CD|PC){_COLUMN}{_VERSION}")
_PARAMETER_KEYWORD = re.compile(
    rf"(?P<axis>[1-9])(?P<family>[VS]){_COLUMN}_(?P<number>0|[1-9]\d?|X){_VERSION}"
)
_GLOBAL_KEYWORD = re.compile(
    rf"(?P<name>WCAX|WCSN|WCST|WCSX|{'|'.join(_SPECTRAL_CARDS.values())}|"
    rf"{'|'.join(_OBSERVATION_CARDS.values())}){_COLUMN}{_VERSION}"
)
_FIXED_FORMAT = re.compile(r"(\d*)([LABXIJKEDCM])")


@dataclass(frozen=True)
class _VectorCard:
    column: int
    key: str
    kind: str
    alias: str


def _vector_card(name: str) -> _VectorCard | None:
    if len(name) > 8:
        return None
    axis = _AXIS_KEYWORD.fullmatch(name)
    if axis is not None:
        base = _AXIS_NAMES.get(axis["name"], axis["name"])
        if base == "CROTA" and axis["key"]:
            return None
        kind = "text" if base in {"CTYPE", "CUNIT", "CNAME"} else "number"
        alias = f"{axis['axis']}{base}{axis['column']}{axis['key']}"
        return _VectorCard(int(axis["column"]), axis["key"], kind, alias)
    matrix = _MATRIX_KEYWORD.fullmatch(name)
    if matrix is not None:
        return _VectorCard(int(matrix["column"]), matrix["key"], "number", name)
    parameter = _PARAMETER_KEYWORD.fullmatch(name)
    if parameter is not None:
        family, number = parameter["family"], parameter["number"]
        if family == "S" and number == "X":
            return None
        kind = "array" if number == "X" else "text" if family == "S" else "number"
        return _VectorCard(int(parameter["column"]), parameter["key"], kind, name)
    global_card = _GLOBAL_KEYWORD.fullmatch(name)
    if global_card is None:
        return None
    keyword = global_card["name"]
    if keyword in _OBSERVATION_CARDS.values() and global_card["key"]:
        return None
    kind = (
        "text"
        if keyword in {"WCSN", "WCST", "WCSX", "SPEC", "SOBS", "SSRC", "DAVG"}
        else "number"
    )
    return _VectorCard(int(global_card["column"]), global_card["key"], kind, name)


def _row_scalar(value: Any) -> Any:
    return value.item() if getattr(value, "ndim", None) == 0 else value


def _row_text(value: Any, name: str) -> str:
    value = _row_scalar(value)
    if isinstance(value, bytes):
        try:
            value = value.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{name} must contain ASCII FITS text") from exc
    if not isinstance(value, str) or not value.isascii():
        raise ValueError(f"{name} must contain a scalar ASCII FITS string")
    return value.rstrip(" ")


def _row_number(value: Any, name: str) -> float | int:
    value = _row_scalar(value)
    if (
        not isinstance(value, Real)
        or isinstance(value, bool)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must contain a finite numeric scalar")
    return value if isinstance(value, int) else float(value)


class _GreenbankRow:
    """Resolve only WCS columns declared by the FITS table's TTYPE cards."""

    def __init__(self, header: Mapping[str, Any], row: Mapping[str, Any] | None):
        self.header = header
        self.cards: dict[str, _VectorCard] = {}
        self.columns: dict[str, list[int]] = {}
        self.values: dict[str, list[Any]] = {}
        column_limit = int(header.get("TFIELDS", 999))
        for name, value in header.items():
            card = _vector_card(name)
            if card is not None and card.column <= column_limit:
                self.cards[name] = card
            column = _COLUMN_CARD.fullmatch(name)
            if column is None or int(column[1]) > column_limit:
                continue
            keyword = str(value).strip().upper()
            card = _vector_card(keyword)
            if card is not None and card.column <= column_limit:
                self.cards[keyword] = card
                self.columns.setdefault(keyword, []).append(int(column[1]))
        if row is not None:
            for name, value in row.items():
                if isinstance(name, str):
                    keyword = name.strip().upper()
                    if keyword in self.columns:
                        self.values.setdefault(keyword, []).append(value)

    def read(self, name: str) -> Any:
        if name not in self.columns:
            return self.header[name]
        columns = self.columns[name]
        if len(columns) != 1:
            raise ValueError(f"ambiguous Greenbank declaration for {name}")
        if name in self.header:
            raise ValueError(f"Greenbank keyword {name} occurs in both header and row")
        values = self.values.get(name, [])
        if len(values) != 1:
            reason = "missing" if not values else "ambiguous"
            raise ValueError(f"{reason} Greenbank row cell for {name}")
        fmt = str(self.header.get(f"TFORM{columns[0]}", "")).strip().upper()
        fixed = _FIXED_FORMAT.fullmatch(fmt)
        if fixed is None or int(fixed[1] or 1) < 1:
            raise ValueError(f"Greenbank column {name} requires a fixed positive TFORM")
        count, type_code = int(fixed[1] or 1), fixed[2]
        kind = self.cards[name].kind
        if kind == "text" and type_code == "A":
            value = _row_text(values[0], name)
            if len(value) > count:
                raise ValueError(f"Greenbank string {name} exceeds its TFORM width")
            return value
        if kind == "number" and type_code in "BIJKED" and count == 1:
            return _row_number(values[0], name)
        if kind == "array" and type_code in "BIJKED":
            shape = _vector_shape(self.header, columns[0])
            value = values[0].tolist() if hasattr(values[0], "tolist") else values[0]
            if (
                shape != (count,)
                or not isinstance(value, (list, tuple))
                or len(value) != count
            ):
                raise ValueError(
                    f"Greenbank parameter array {name} must have shape ({count},)"
                )
            return [_row_number(element, name) for element in value]
        raise ValueError(f"Greenbank column {name} has incompatible TFORM {fmt!r}")

    def materialize(self, column: int, key: str) -> dict[str, Any]:
        selected = {
            name: card
            for name, card in self.cards.items()
            if card.column == column
            and (
                card.key == key
                or any(
                    name == f"{base}{column}" for base in _OBSERVATION_CARDS.values()
                )
            )
        }
        seen: dict[str, str] = {}
        header = dict(self.header)
        for name, card in selected.items():
            previous = seen.get(card.alias)
            if previous is not None and (
                previous in self.columns or name in self.columns
            ):
                raise ValueError(f"conflicting Greenbank aliases {previous} and {name}")
            seen[card.alias] = name
            if card.kind != "array":
                header[name] = self.read(name)
                continue
            if name not in self.columns:
                raise ValueError(
                    f"Greenbank parameter array {name} requires a named table column"
                )
            match = _PARAMETER_KEYWORD.fullmatch(name)
            assert match is not None
            prefix = f"{match['axis']}V{column}_"
            scalar = re.compile(rf"{prefix}\d+{key}")
            if any(scalar.fullmatch(card_name) for card_name in selected):
                raise ValueError(
                    f"Greenbank parameter array {name} conflicts with indexed parameters"
                )
            for number, value in enumerate(self.read(name)):
                header[f"{prefix}{number}{key}"] = value
        return header


def _resolve_table_wcs_reference(
    row: _GreenbankRow,
    column: int,
    key: str,
) -> tuple[int, str]:
    origin = (column, key)
    visited: set[tuple[int, str]] = set()
    mixed: list[str] = []
    while (ref := f"WCSX{column}{key}") in row.cards:
        node = (column, key)
        if node in visited:
            raise ValueError(f"cyclic FITS table WCS reference at {ref}")
        visited.add(node)
        token = _row_text(row.read(ref), ref)
        if not token:
            raise ValueError(f"missing FITS table WCS target token for {ref}")
        targets = [
            (card.column, card.key)
            for name, card in row.cards.items()
            if name.startswith("WCST") and _row_text(row.read(name), name) == token
        ]
        if len(targets) != 1:
            reason = "missing" if not targets else "ambiguous"
            raise ValueError(f"{reason} FITS table WCS target {token!r}")
        if any(
            card.column == column
            and card.key == key
            and name != ref
            and name not in {f"{base}{column}" for base in _OBSERVATION_CARDS.values()}
            for name, card in row.cards.items()
        ):
            mixed.append(ref)
        column, key = targets[0]

    if mixed:
        raise ValueError(
            f"{mixed[0]} mixes a FITS table WCS reference with coordinate keywords"
        )
    if origin in visited:
        if column == origin[0]:
            raise ValueError(
                "FITS table WCS reference must target another vector column"
            )
        if _vector_shape(row.header, origin[0]) != _vector_shape(row.header, column):
            raise ValueError(
                "FITS table WCS reference has an incompatible vector column shape"
            )
    return column, key


def _axis_value(
    header: Mapping[str, Any], prefix: str, name: str, column: int, key: str
) -> Any:
    long, short = _AXIS_CARDS[name]
    first, second = (short, long) if key else (long, short)
    return header.get(
        f"{prefix}{first}{column}{key}", header.get(f"{prefix}{second}{column}{key}")
    )


def _vector_shape(header: Mapping[str, Any], column: int) -> tuple[int, ...]:
    shape = header.get(f"TDIM{column}")
    fmt = str(header.get(f"TFORM{column}", "")).strip().upper()
    fixed = _FIXED_FORMAT.fullmatch(fmt)
    repeat = int(fixed[1] or 1) if fixed is not None else None
    if shape is None:
        if fixed is None or fixed[2] == "A" or not repeat:
            raise ValueError(
                f"vector FITS column {column} requires TDIM{column} or a fixed numeric TFORM{column}"
            )
        return (repeat,)
    dimensions = re.fullmatch(r"\(\s*(\d+(?:\s*,\s*\d+)*)\s*\)", str(shape).strip())
    if dimensions is None:
        raise ValueError(f"invalid FITS TDIM{column}: {shape!r}")
    result = tuple(int(size) for size in dimensions[1].split(","))
    if any(size < 1 for size in result) or (
        repeat is not None and prod(result) != repeat
    ):
        raise ValueError(f"incompatible FITS TDIM{column} and TFORM{column}")
    return result


def _normalize_table_wcs_header(
    header: Mapping[str, Any],
    columns: int | Sequence[int],
    key: str,
    *,
    row: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Translate Paper I Table 2 and Paper III Table 13 header cards."""
    header = {str(card).strip().upper(): value for card, value in header.items()}
    vector = isinstance(columns, int)
    column_numbers = (columns,) if vector else tuple(columns)
    if (
        not column_numbers
        or len(set(column_numbers)) != len(column_numbers)
        or any(
            not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= 999
            for n in column_numbers
        )
        or any(n > int(header.get("TFIELDS", 999)) for n in column_numbers)
    ):
        raise ValueError("select distinct, one-based FITS table column numbers")
    greenbank = _GreenbankRow(header, row)

    normalized: dict[str, Any] = {}
    if vector:
        if str(header.get("XTENSION", "BINTABLE")).strip().upper() != "BINTABLE":
            raise ValueError("vector FITS WCS requires a binary table")
        column, key = _resolve_table_wcs_reference(greenbank, column_numbers[0], key)
        header = greenbank.materialize(column, key)
        dimensions = _vector_shape(header, column)
        naxis = len(dimensions)
        inferred_axes = [
            axis
            for axis in range(1, 10)
            if _axis_value(header, str(axis), "CTYPE", column, key) is not None
        ]
        declared = float(header.get(f"WCAX{column}{key}", naxis))
        if not declared.is_integer() or not 1 <= declared <= 9:
            raise ValueError(
                "vector FITS WCS requires a positive integer WCAX with at most nine axes"
            )
        world_axes = max(naxis, int(declared), *inferred_axes)
        if world_axes > 9 or any(size < 1 for size in dimensions):
            raise ValueError(
                "vector FITS WCS requires positive dimensions with at most nine axes"
            )
        normalized.update({"NAXIS": naxis, "WCSAXES": world_axes})
        normalized.update({f"NAXIS{i}": size for i, size in enumerate(dimensions, 1)})
        if f"WCSN{column}{key}" in header:
            normalized["WCSNAME"] = header[f"WCSN{column}{key}"]
        column_numbers = (column,) * world_axes
    else:
        if any(f"WCSX{n}{key}" in greenbank.cards for n in column_numbers):
            raise ValueError("FITS table WCS cross-references require vector columns")
        naxis = len(column_numbers)
        normalized["NAXIS"] = naxis

    metadata_column = column_numbers[0]
    for i, column in enumerate(column_numbers, 1):
        prefix = str(i) if vector else "T"
        for name in _AXIS_CARDS:
            if name == "CROTA" and key:
                continue
            value = _axis_value(header, prefix, name, column, key)
            if value is not None:
                normalized[f"{name}{i}"] = value
        ctype = str(normalized.get(f"CTYPE{i}", ""))
        ctype, _ = _translate_aips_spectral_ctype(ctype)
        try:
            canonical_spectral_type(ctype)
            metadata_column = column
        except ValueError:
            pass

        for j, pixel_column in enumerate(column_numbers, 1):
            for name, short in (("PC", "P"), ("CD", "C")):
                card = (
                    f"{i}{j}{name}{column}{key}"
                    if vector
                    else f"T{short}{column}_{pixel_column}{key}"
                )
                if card in header:
                    normalized[f"{name}{i}_{j}"] = header[card]

        for name in ("V", "S"):
            pattern = re.compile(rf"{prefix}{name}{column}_(\d+){key}")
            for card, value in header.items():
                match = pattern.fullmatch(card)
                if match is not None:
                    normalized[f"P{name}{i}_{match[1]}"] = value
    if not any(card.startswith("CTYPE") for card in normalized):
        raise ValueError("selected table columns have no CTYPE in this WCS version")

    for version, cards in ((key, _SPECTRAL_CARDS), ("", _OBSERVATION_CARDS)):
        for name, short in cards.items():
            value = header.get(
                f"{short}{metadata_column}{version}", header.get(f"{name}{version}")
            )
            if value is not None:
                normalized[name] = value
    for card in ("VELREF", "LONPOLE", "LATPOLE", "RADESYS", "EQUINOX"):
        if f"{card}{key}" in header:
            normalized[card] = header[f"{card}{key}"]
    return normalized
