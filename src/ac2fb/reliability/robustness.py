"""Two checks of the verdict that read the committed reports only, for both halves (20 matches).

It takes the bytes of :data:`INPUTS` (``reliability.csv`` and ``amputation.csv`` of the calibration
half in ``reports/``, and of the held-out half in ``reports/heldout/``) and opens nothing, as the
figures do: no match is read, so the held-out data stay shut; the held-out reports are published
derived numbers. The shift of a match is the README's and figure 1's (panel c): V1's mean minus
V0's in ``reliability.csv``, ball stratum ``all``; its error is the fill check's (panel d):
``mean_abs_error`` of ``amputation.csv``, band ``all``.

``empty``: a unit whose metric names no player passes ``seen_whole`` with nothing to check, so it
is in V1 whatever the camera saw. Those units are the stratum ``V2_0of0`` of ``reliability.csv``
(no player, none detected); every one is in V0 and V1. Only ``pressure_index`` has them: a
reception with no rival weighing above ``NEAR_WEIGHT`` within the radius. Its index is the sum of
those weights, at most eleven times ``NEAR_WEIGHT``, so the stratum's mean must be 0 within
``TIE``; a mean beyond it means the stratum is not what this assumes, and it raises. Per match:
the empty units, their share of V1, and the shift with them and without them, dropped from both
V0 and V1 (``(n * mean - n_empty * mean_empty) / (n - n_empty)`` for each), each against the
error. A metric with no such stratum has 0 empty units and the same shift.

``hidden``: the error the README reads the verdict by averages every unit of the fill check, and
those where nobody was hidden (band ``none``) have error 0 by construction (nothing was filled).
Over the hidden units only it is ``mean_abs_error_all * n_all / (n_all - n_none)``. ``n`` is the
right count: a band's mean is over its ``n`` units (the errors measured in it), while ``n_units``
counts every V1 unit, the skipped ones too (``n`` of band ``all`` is ``n_units - n_skipped``). A
band ``none`` with a nonzero error raises. The README's rule is then applied with that error: a
metric inside the error in every match holds up, outside in every match follows the camera (or
is mostly the camera); per metric, the count outside with each error, the hidden-only error's
worst match, whether the rule's outcome changes, the margin ``|shift| - error`` per match and
``range_margin``, how far apart the two ranges are over the matches (the README table's reading).

Exploratory, not pre-registered: added after an outside review.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ac2fb.reliability.metrics import TIE
from ac2fb.reliability.report import JsonCheck, check_json, render_report

__all__ = ["HALVES", "INPUTS", "REPORT_NAME", "check", "robustness_report", "write_report"]

REPORT_NAME = "robustness.json"
HALVES = (("calibration", ""), ("heldout", "heldout/"))  # each half's prefix in reports/
INPUTS = tuple(f"{p}{name}" for _, p in HALVES for name in ("reliability.csv", "amputation.csv"))
EMPTY = "V2_0of0"  # the V2 stratum of the units that name no player
_PRESSURE = "pressure_index"


def _rows(files: Mapping[str, bytes], name: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(files[name].decode("utf-8"), newline="")))


def _outside(shift: float | None, error: float | None) -> bool | None:
    return None if shift is None or error is None else abs(shift) > error


def _without(n: int, mean: float, n_empty: int, mean_empty: float) -> float | None:
    """A variant's mean with its empty units dropped."""
    return None if n == n_empty else (n * mean - n_empty * mean_empty) / (n - n_empty)


def _matches(files: Mapping[str, bytes]) -> dict[str, dict[str, dict[str, Any]]]:
    """Per metric and match, everything both sections need, from the four reports."""
    found: dict[str, dict[str, dict[str, Any]]] = {}
    for half, prefix in HALVES:
        cells: dict[tuple[str, str], dict[str, tuple[int, float]]] = {}
        for r in _rows(files, f"{prefix}reliability.csv"):
            if r["ball_stratum"] == "all" and r["mean"] != "":
                key = (r["metric"], r["match_id"])
                cells.setdefault(key, {})[r["variant"]] = (int(r["n"]), float(r["mean"]))
        bands = {
            (r["metric"], r["match_id"], r["band"]): r
            for r in _rows(files, f"{prefix}amputation.csv")
        }
        for (metric, match), v in sorted(cells.items()):
            (n0, m0), (n1, m1) = v["V0"], v["V1"]
            ne, me = v.get(EMPTY, (0, 0.0))
            if metric == _PRESSURE and abs(me) > TIE:
                raise ValueError(f"{half} {match} {metric}: the empty units' mean is {me}, not 0")
            if ne > n1:
                raise ValueError(f"{half} {match} {metric}: {ne} empty units, {n1} in V1")
            every, none = bands[metric, match, "all"], bands[metric, match, "none"]
            n_none = int(none["n"])
            if none["mean_abs_error"] != "" and float(none["mean_abs_error"]) != 0:
                raise ValueError(f"{half} {match} {metric}: band none has a nonzero error")
            error = None if every["mean_abs_error"] == "" else float(every["mean_abs_error"])
            n_all = int(every["n"])
            hidden = None if error is None or n_all == n_none else error * n_all / (n_all - n_none)
            m0x, m1x = _without(n0, m0, ne, me), _without(n1, m1, ne, me)
            found.setdefault(metric, {})[match] = {
                "half": half,
                "n0": n0,
                "n1": n1,
                "shift": m1 - m0,
                "fill_error": error,
                "n_empty": ne,
                "shift_without_empty": None if m0x is None or m1x is None else m1x - m0x,
                "n_all": n_all,
                "n_none": n_none,
                "hidden_error": hidden,
            }
    return found


def _empty(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    matches = {
        m: {
            "half": r["half"],
            "n1": r["n1"],
            "n_empty": r["n_empty"],
            "empty_share": r["n_empty"] / r["n1"] if r["n1"] else None,
            "shift": r["shift"],
            "shift_without_empty": r["shift_without_empty"],
            "fill_error": r["fill_error"],
            "outside_fill_error": _outside(r["shift"], r["fill_error"]),
            "outside_fill_error_without_empty": _outside(r["shift_without_empty"], r["fill_error"]),
        }
        for m, r in rows.items()
    }

    def summary(half: str | None) -> dict[str, Any]:
        mine = [b for b in matches.values() if half is None or b["half"] == half]
        shares = [b["empty_share"] for b in mine if b["empty_share"] is not None]
        kept = [b["shift_without_empty"] for b in mine if b["shift_without_empty"] is not None]
        return {
            "matches": len(mine),
            "n_empty": sum(b["n_empty"] for b in mine),
            "empty_share_min": min(shares, default=None),
            "empty_share_max": max(shares, default=None),
            "shift_min": min((b["shift"] for b in mine), default=None),
            "shift_max": max((b["shift"] for b in mine), default=None),
            "shift_without_empty_min": min(kept, default=None),
            "shift_without_empty_max": max(kept, default=None),
            "outside_fill_error": sum(b["outside_fill_error"] is True for b in mine),
            "outside_fill_error_without_empty": sum(
                b["outside_fill_error_without_empty"] is True for b in mine
            ),
        }

    return {
        "matches": matches,
        "summary": {"all": summary(None), **{h: summary(h) for h, _ in HALVES}},
    }


def _rule(outside: int, matches: int) -> str:
    """The README's rule on the count of matches outside the error."""
    if outside == 0:
        return "inside_every_match"
    return "outside_every_match" if outside == matches else "mixed"


def _hidden(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    matches = {
        m: {
            "half": r["half"],
            "shift": r["shift"],
            "fill_error": r["fill_error"],
            "n_all": r["n_all"],
            "n_none": r["n_none"],
            "hidden_error": r["hidden_error"],
            "outside_fill_error": _outside(r["shift"], r["fill_error"]),
            "outside_hidden_error": _outside(r["shift"], r["hidden_error"]),
            "margin": None if r["hidden_error"] is None else abs(r["shift"]) - r["hidden_error"],
        }
        for m, r in rows.items()
    }
    n = len(matches)
    outside = sum(b["outside_fill_error"] is True for b in matches.values())
    outside_hidden = sum(b["outside_hidden_error"] is True for b in matches.values())
    errors = {m: b["hidden_error"] for m, b in matches.items() if b["hidden_error"] is not None}
    worst = max(errors, key=lambda m: errors[m]) if errors else None
    margins = [b["margin"] for b in matches.values() if b["margin"] is not None]
    official = [b["fill_error"] for b in matches.values() if b["fill_error"] is not None]
    shifts = [abs(b["shift"]) for b in matches.values()]
    return {
        "matches": matches,
        "summary": {
            "matches": n,
            "outside_fill_error": outside,
            "outside_hidden_error": outside_hidden,
            "rule": _rule(outside, n),
            "rule_hidden": _rule(outside_hidden, n),
            "rule_changes": _rule(outside, n) != _rule(outside_hidden, n),
            "fill_error_max": max(official, default=None),
            "hidden_error_max": None if worst is None else errors[worst],
            "hidden_error_max_match": worst,
            "abs_shift_min": min(shifts, default=None),
            "abs_shift_max": max(shifts, default=None),
            "hidden_error_min": min(errors.values(), default=None),
            "margin_min": min(margins, default=None),
            "margin_max": max(margins, default=None),
            "range_margin": _range_margin(_rule(outside_hidden, n), shifts, list(errors.values())),
        },
    }


def _range_margin(rule: str, shifts: list[float], errors: list[float]) -> float | None:
    """How far apart the ranges of |shift| and of the hidden-only error are across the matches
    (the README table's reading): the smallest |shift| minus the largest error for a metric
    outside in every match, the smallest error minus the largest |shift| for one inside."""
    if not shifts or not errors or rule == "mixed":
        return None
    if rule == "outside_every_match":
        return min(shifts) - max(errors)
    return min(errors) - max(shifts)


def robustness_report(files: Mapping[str, bytes]) -> dict[str, object]:
    """The report from the bytes of :data:`INPUTS`, by name."""
    found = _matches(files)
    return {
        "about": (
            "Robustness of the verdict, exploratory and not pre-registered, from the committed "
            "reports only (reliability.csv and amputation.csv of reports/ and reports/heldout/, "
            "ball stratum all): no match is read. shift is V1 mean minus V0 mean (figure 1, "
            "panel c), fill_error the fill check's mean absolute error, band all (panel d). "
            "empty: units whose metric names no player (stratum V2_0of0, pressure with no "
            "rival in range, value 0) pass seen whole with nothing to check; per match their "
            "count, their share of V1 and the shift with them dropped from both V0 and V1, "
            "against the same error. hidden: the fill check's error over the units where a "
            "player was hidden, mean_abs_error_all * n_all / (n_all - n_none), since band none "
            "has error 0; the README's rule (inside the error in every match: holds up; outside "
            "in every match: follows the camera) with each error, margin = |shift| minus the "
            "hidden-only error per match, and range_margin how far apart the ranges of |shift| "
            "and of that error are over the matches (smallest |shift| minus largest error when "
            "outside in every match, smallest error minus largest |shift| when inside). "
            "Summaries are over the 20 matches (and, for empty, per half)."
        ),
        "inputs": list(INPUTS),
        "empty": {name: _empty(rows) for name, rows in sorted(found.items())},
        "hidden": {name: _hidden(rows) for name, rows in sorted(found.items())},
    }


def write_report(files: Mapping[str, bytes], reports_dir: Path) -> Path:
    """Write ``reports_dir/robustness.json`` (LF); return its path."""
    path = reports_dir / REPORT_NAME
    path.write_bytes(render_report(robustness_report(files)).encode("utf-8"))
    return path


def check(files: Mapping[str, bytes], raw: bytes | None) -> JsonCheck:
    """Recompute the report from the inputs and compare every value with ``raw``, the file."""
    return check_json(REPORT_NAME, lambda: render_report(robustness_report(files)), raw)
