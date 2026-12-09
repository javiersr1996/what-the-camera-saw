"""How much of V1 minus V0 is the game situation, and how much is what the camera saw.

V1 keeps the units whose players were all detected throughout (:func:`seen_whole`), and those
are near the ball, so V1 minus V0 mixes two things: the camera, and the situations that the
camera sees whole. This module separates them with the situation of the unit's frame: the ball's
cell and whether a set play is under way. The ball's cell: ``X_BANDS`` equal bands of x along
the attack of the team in possession (the sign of its attack times the ball's x, over
``[-HALF_LENGTH, HALF_LENGTH]``) by ``Y_BANDS`` equal bands of the ball's distance to the long
axis (``|y|`` over ``[0, HALF_WIDTH]``); a value beyond an edge goes to the last band. A set
play: the frame lies inside a ``phases_of_play`` event of subtype ``set_play`` (any other frame
is open play). The situation is the pair.

Per match and metric, over the units with a cell (the units of V0 and V1 of
``reports/reliability.csv``, minus those left out for lack of an attack sign or of a ball row at
the unit's exact frame, which are counted):

- ``v0``: the mean of all those units; ``v1``: the mean of the units seen whole;
- ``v0_std``: the mean of V0 within each situation, weighted by the number of V1 units in it,
  that is V0 as it would be if it had V1's mix of situations;
- ``gap = v1 - v0``; ``mix = v0_std - v0`` (what the mix of situations explains); ``within = v1 -
  v0_std`` (what remains in the same situation).

Declared: exploratory and not pre-registered (the set-play flag was added after a review found
44% of the blocks seen whole in set plays); the situation is only the ball's cell and the flag
(not the score, the number of players around the ball or the time); calibration
matches only, read through the guarded door. ``fill_error`` is the match's mean absolute error of
the amputation reference on all gaps (``reports/amputation.csv``, band ``all``), the value
figure 1 plots in panel d, so ``within`` can be read against it.
"""

from __future__ import annotations

import bisect
import csv
import io
import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa

from ac2fb.reliability.match import MatchData, load_with_long
from ac2fb.reliability.metrics import metric_units, phases, possessions
from ac2fb.reliability.report import JsonCheck, check_json, render_report
from ac2fb.reliability.sensitivity import seen_whole, window_frames

__all__ = [
    "HALF_LENGTH",
    "HALF_WIDTH",
    "REPORT_NAME",
    "X_BANDS",
    "Y_BANDS",
    "Unit",
    "Units",
    "cell",
    "check",
    "collect",
    "fill_errors",
    "report_of",
    "situation_report",
    "split",
    "write_report",
]

REPORT_NAME = "situation.json"
AMPUTATION_NAME = "amputation.csv"
HALF_LENGTH, HALF_WIDTH = 52.5, 34.0  # metres: half the pitch's length and width
X_BANDS, Y_BANDS = 6, 3
# The metrics whose units are phases of play (metric_units); the others are possessions.
BLOCK_METRICS = ("block_width_m", "block_length_m", "block_area_m2")
_FILL_BAND = "all"


@dataclass(frozen=True)
class Unit:
    """One unit of a metric: its value, whether it is in V1, the ball's cell at its frame and
    whether that frame is in a set play."""

    value: float
    whole: bool
    cell: tuple[int, int]
    set_play: bool = False


@dataclass(frozen=True)
class Units:
    """The units of one metric in one match that have a cell, and how many had none."""

    units: tuple[Unit, ...]
    left_out: int


def cell(x_attack: float, y: float) -> tuple[int, int]:
    """The ball's cell: its band along the attack of the team in possession, and across."""
    i = math.floor((x_attack + HALF_LENGTH) / (2 * HALF_LENGTH) * X_BANDS)
    j = math.floor(abs(y) / HALF_WIDTH * Y_BANDS)
    return min(max(i, 0), X_BANDS - 1), min(max(j, 0), Y_BANDS - 1)


def collect(match: MatchData, table: pa.Table) -> dict[str, Units]:
    """Each metric's units of one match with their cell, as ``metric_units`` and V1 define them.

    A unit the metric cannot measure is no unit (it is skipped as in ``reliability.csv``). A unit
    is left out, and counted, when the team in possession has no attack sign in its period or the
    ball has no row at the unit's frame (``window.frame_end``, the frame of the possession).
    """
    frames_of = window_frames(table)
    # The event each unit starts at, from the families metric_units takes its units from: another
    # family (an engagement by the other team) can start at the same frame.
    held = {e.frame_start: e for e in possessions(match.events)}
    blocks = {e.frame_start: e for e in phases(match.events)}
    ordered = sorted((e.frame_start, e.frame_end, e.subtype == "set_play") for e in blocks.values())
    starts = [s for s, _, _ in ordered]

    def in_set_play(frame: int) -> bool:
        # Consecutive phases share their boundary frame: it belongs to the phase that starts
        # there (a block unit's own phase), so the last phase started at or before the frame.
        k = bisect.bisect_right(starts, frame) - 1
        return k >= 0 and ordered[k][1] >= frame and ordered[k][2]

    found: dict[str, Units] = {}
    for name, (metric, windows) in metric_units(match).items():
        kept: list[Unit] = []
        left_out = 0
        for window in windows:
            frames = frames_of(window)
            reading = metric(frames) if frames is not None else None
            if frames is None or reading is None:
                continue
            e = (blocks if name in BLOCK_METRICS else held)[window.frame_end]
            sign = match.attack_sign.get((e.period, int(e.team or 0)))
            row = int(np.searchsorted(match.ball_frame, window.frame_end))
            if (
                sign is None
                or row >= len(match.ball_frame)
                or match.ball_frame[row] != window.frame_end
            ):
                left_out += 1
                continue
            where = cell(sign * float(match.ball_x[row]), float(match.ball_y[row]))
            whole = seen_whole(frames, reading)
            kept.append(Unit(reading.value, whole, where, in_set_play(window.frame_end)))
        found[name] = Units(tuple(kept), left_out)
    return found


def split(units: Sequence[Unit]) -> dict[str, float | int | None]:
    """V0, V1, V0 standardised to V1's cells and the split of the gap, over one match's units."""
    n1 = sum(u.whole for u in units)
    out: dict[str, float | int | None] = {"n0": len(units), "n1": n1}
    if not units or not n1:
        return {**out, **dict.fromkeys(("v0", "v1", "v0_std", "gap", "mix", "within"))}
    by_cell: dict[tuple[tuple[int, int], bool], list[float]] = defaultdict(list)
    seen: dict[tuple[tuple[int, int], bool], int] = defaultdict(int)
    for u in units:
        by_cell[u.cell, u.set_play].append(u.value)
        seen[u.cell, u.set_play] += u.whole
    v0 = float(np.mean([u.value for u in units]))
    v1 = float(np.mean([u.value for u in units if u.whole]))
    std = sum(n * float(np.mean(by_cell[c])) for c, n in seen.items() if n) / n1
    return {
        **out,
        "v0": v0,
        "v1": v1,
        "v0_std": std,
        "gap": v1 - v0,
        "mix": std - v0,
        "within": v1 - std,
    }


def fill_errors(raw: bytes | None) -> dict[tuple[int, str], float]:
    """The mean absolute error of the amputation on all gaps, by (match, metric), from the CSV."""
    if raw is None:
        return {}
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    return {
        (int(r["match_id"]), r["metric"]): float(r["mean_abs_error"])
        for r in rows
        if r["band"] == _FILL_BAND and r["mean_abs_error"] != ""
    }


def _block(units: Units, fill_error: float | None) -> dict[str, float | int | bool | None]:
    """One match and metric: the split, the units left out and the error to read ``within`` by."""
    block: dict[str, float | int | bool | None] = {**split(units.units), "left_out": units.left_out}
    within = block["within"]
    block["fill_error"] = fill_error
    block["within_outside_fill_error"] = (
        None if within is None or fill_error is None else abs(float(within)) > fill_error
    )
    return block


def _summary(blocks: Mapping[str, Mapping[str, float | int | bool | None]]) -> dict[str, object]:
    """One metric over its matches: the ranges and medians of the split, per match then median."""
    split_ones = [b for b in blocks.values() if b["within"] is not None]

    def column(name: str) -> list[float]:
        return [float(b[name]) for b in split_ones]  # type: ignore[arg-type]

    shares = [float(b["mix"]) / float(b["gap"]) for b in split_ones if b["gap"]]  # type: ignore[arg-type]
    return {
        "matches": len(split_ones),
        "gap_median": statistics.median(column("gap")) if split_ones else None,
        "mix_median": statistics.median(column("mix")) if split_ones else None,
        "within_median": statistics.median(column("within")) if split_ones else None,
        "within_min": min(column("within")) if split_ones else None,
        "within_max": max(column("within")) if split_ones else None,
        "mix_share_median": statistics.median(shares) if shares else None,
        "outside_fill_error": sum(b["within_outside_fill_error"] is True for b in blocks.values()),
    }


def report_of(
    found: Mapping[int, Mapping[str, Units]], fills: Mapping[tuple[int, str], float]
) -> dict[str, object]:
    """The report from the units of each match (by match id and metric) and the fill errors."""
    names = sorted({name for per in found.values() for name in per})
    metrics_out: dict[str, object] = {}
    for name in names:
        blocks = {
            str(m): _block(per[name], fills.get((m, name))) for m, per in sorted(found.items())
        }
        metrics_out[name] = {"matches": blocks, "summary": _summary(blocks)}
    return {
        "about": (
            "Situation check, exploratory and not pre-registered, calibration matches only. "
            "For each metric and match, V1 minus V0 (gap) is split into the part the mix of "
            "situations explains (mix = V0 standardised to V1's situations minus V0) and what "
            "remains in the same situation (within = V1 minus V0 standardised). The situation "
            "of the unit's frame is the ball's cell and whether it lies in a phases_of_play "
            "set_play (the flag was added after a review): 6 equal bands of x along the "
            "attack of the team in possession over [-52.5, 52.5] m by 3 equal bands of |y| over "
            "[0, 34] m, values beyond an edge in the last band. Units with no attack sign or no "
            "ball row at that frame are left out (left_out). v0, v1 and the splits are means "
            "over units; fill_error is the match's mean absolute amputation error on all gaps "
            "(amputation.csv, band all); summary medians and ranges are over matches."
        ),
        "grid": {
            "half_length_m": HALF_LENGTH,
            "half_width_m": HALF_WIDTH,
            "x_bands": X_BANDS,
            "y_bands": Y_BANDS,
            "set_play": "phases_of_play subtype set_play covering the unit's frame; a frame two "
            "phases share belongs to the one that starts there",
        },
        "metrics": metrics_out,
    }


def situation_report(match_ids: Sequence[int], amputation: bytes | None) -> dict[str, object]:
    """Read each match through the guarded door and build the report; ``amputation`` is the bytes
    of ``amputation.csv`` as the command line read them (``None``: there is none)."""
    found: dict[int, Mapping[str, Units]] = {}
    for match_id in match_ids:
        match, long = load_with_long(match_id)
        found[match_id] = collect(match, long)
    return report_of(found, fill_errors(amputation))


def write_report(match_ids: Sequence[int], amputation: bytes | None, reports_dir: Path) -> Path:
    """Write ``reports_dir/situation.json`` (LF); return its path."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / REPORT_NAME
    path.write_bytes(render_report(situation_report(match_ids, amputation)).encode("utf-8"))
    return path


def check(match_ids: Sequence[int], raw: bytes | None, amputation: bytes | None) -> JsonCheck:
    """Recompute the report of the matches and compare every value with ``raw``, the file."""
    return check_json(
        REPORT_NAME, lambda: render_report(situation_report(match_ids, amputation)), raw
    )
