"""V1 with longer player sets: the carrier, then the whole defending team.

V1 (:func:`~ac2fb.reliability.sensitivity.seen_whole`) keeps a unit when every player its reading
names is listed and detected in every frame of the unit's window, and each metric names only the
players that fix its value (:mod:`ac2fb.reliability.metrics`): the rivals that weigh in the
pressure, the nearest rival, the line's four, the block's extreme players. That choice was
declared before the official table, which stays as it is. This module asks how V1 minus V0 moves
when the same metric, with the same value on the same units, names more players, so the only
difference is the set :func:`seen_whole` checks. Three variants (:func:`extended`):

- ``official``: the metric's own players (its V0 and V1 are those of ``reports/reliability.csv``);
- ``carrier``: those and the carrier, the player of the possession event, for the four metrics
  read at a reception (:data:`RECEPTION_METRICS`); a phase of play has no carrier, so the three
  block metrics are the official ones;
- ``strict``: the carrier's set and every player of the defending team listed in the unit's
  window, goalkeeper included. The defending team is the metrics' own rival: the players whose
  team is not the event's (for a phase, the team out of possession). Listed in the window: the
  player has a row at one frame of it at least, which is what makes a player a row of
  :class:`~ac2fb.reliability.sensitivity.WindowFrames`; :func:`seen_whole` then wants that player
  listed and detected at every frame. Six metrics read one frame, ``t``, so there it means listed
  at ``t``. For ``line_reaction_m``, read over ``[t - W, t]``, a defender listed at any frame of
  the window counts, so the unit needs the whole defending team in view over the frames its value
  is read from; ``unlisted_at_t`` counts the units where this differs from taking the defenders
  listed at ``t`` (a defender listed in the window and not at ``t``).

Per match and metric, over the units with a value (the same in every variant): ``n0`` and ``v0``
(V0); per variant ``n1`` and ``v1`` (the units seen whole and their mean), ``shift = v1 - v0``
and whether ``|shift|`` exceeds ``fill_error``, the match's mean absolute error of the amputation
reference on all gaps (``reports/amputation.csv``, band ``all``: figure 1's panel d, the value
the README's table reads the verdict by). Per metric and variant, over the matches: the range of
the shift, how many matches it is outside the fill error in, the range of ``n1`` and of the share
of units kept (``n1 / n0``), and the matches whose ``n1`` is under :data:`FEW`.

Declared: exploratory and not pre-registered (added after two outside reviews objected that V1
checks neither the carrier nor the players who could change the selection); calibration matches
only, read through the guarded door. V0, V1 and the metrics' values are the official ones: the
windows of ``metric_units``, their matrices from ``window_frames`` and V1 by ``seen_whole``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from ac2fb.reliability.match import Event, MatchData, load_with_long
from ac2fb.reliability.metrics import metric_units, phases, possessions
from ac2fb.reliability.report import JsonCheck, check_json, render_report
from ac2fb.reliability.sensitivity import Reading, WindowFrames, seen_whole, window_frames
from ac2fb.reliability.situation import AMPUTATION_NAME, fill_errors

__all__ = [
    "AMPUTATION_NAME",
    "FEW",
    "RECEPTION_METRICS",
    "REPORT_NAME",
    "VARIANTS",
    "Units",
    "check",
    "collect",
    "extended",
    "report_of",
    "strict_report",
    "write_report",
]

REPORT_NAME = "strict.json"
VARIANTS = ("official", "carrier", "strict")
# The metrics whose units are possessions, read at the reception (metric_units); the others are
# phases of play, which have no carrier.
RECEPTION_METRICS = ("pressure_index", "nearest_rival_m", "line_height_m", "line_reaction_m")
FEW = 10  # a match whose V1 has fewer units than this is listed in the summary


@dataclass(frozen=True)
class Units:
    """The units of one metric in one match that have a value: their values in window order,
    whether each is seen whole under each of :data:`VARIANTS`, and how many have a defender
    listed in the window and not at its last frame."""

    values: tuple[float, ...]
    whole: tuple[tuple[bool, ...], ...]
    unlisted_at_t: int


def extended(
    name: str, variant: str, reading: Reading, frames: WindowFrames, event: Event
) -> Reading:
    """The reading of metric ``name`` with the players of ``variant``: the same value, its own
    players and, after them, the carrier (reception metrics) and, for ``strict``, every player of
    the defending team listed in the window (``frames``), goalkeeper included."""
    reception = name in RECEPTION_METRICS
    if variant == "official" or (variant == "carrier" and not reception):
        return reading
    extra = [event.player] if reception and event.player is not None else []
    if variant == "strict":
        extra += [int(p) for p in frames.player_ids[frames.team_ids != event.team]]
    return Reading(reading.value, tuple(dict.fromkeys((*reading.player_ids, *extra))))


def collect(match: MatchData, table: pa.Table) -> dict[str, Units]:
    """Each metric's units of one match, as ``metric_units`` and ``sensitivity`` define them, and
    whether each is seen whole under each variant.

    A unit the metric cannot measure is no unit (it is skipped as in ``reliability.csv``).
    """
    frames_of = window_frames(table)
    # The event each unit starts at, from the family metric_units takes its units from: another
    # family (an engagement by the other team) can start at the same frame.
    held = {e.frame_start: e for e in possessions(match.events)}
    blocks = {e.frame_start: e for e in phases(match.events)}
    found: dict[str, Units] = {}
    for name, (metric, windows) in metric_units(match).items():
        values: list[float] = []
        whole: list[tuple[bool, ...]] = []
        unlisted = 0
        for window in windows:
            frames = frames_of(window)
            reading = metric(frames) if frames is not None else None
            if frames is None or reading is None:
                continue
            e = (held if name in RECEPTION_METRICS else blocks)[window.frame_end]
            values.append(reading.value)
            whole.append(
                tuple(seen_whole(frames, extended(name, v, reading, frames, e)) for v in VARIANTS)
            )
            defenders = frames.team_ids != e.team
            unlisted += bool((defenders & ~frames.present[:, -1]).any())
        found[name] = Units(tuple(values), tuple(whole), unlisted)
    return found


def _block(units: Units, fill_error: float | None) -> dict[str, Any]:
    """One match and metric: V0, and per variant V1, the shift and whether it is outside."""
    v0 = float(np.mean(units.values)) if units.values else None
    block: dict[str, Any] = {
        "n0": len(units.values),
        "v0": v0,
        "fill_error": fill_error,
        "unlisted_at_t": units.unlisted_at_t,
    }
    for i, variant in enumerate(VARIANTS):
        kept = [v for v, w in zip(units.values, units.whole, strict=True) if w[i]]
        v1 = float(np.mean(kept)) if kept else None
        shift = None if v1 is None or v0 is None else v1 - v0
        block[variant] = {
            "n1": len(kept),
            "v1": v1,
            "shift": shift,
            "outside_fill_error": (
                None if shift is None or fill_error is None else abs(shift) > fill_error
            ),
        }
    return block


def _summary(blocks: Mapping[str, Mapping[str, Any]], variant: str) -> dict[str, object]:
    """One metric and variant over its matches: ranges, the count outside, the few-unit ones."""
    rows = {m: b[variant] for m, b in blocks.items()}
    shifts = [r["shift"] for r in rows.values() if r["shift"] is not None]
    kept = [r["n1"] for r in rows.values()]
    shares = [b[variant]["n1"] / b["n0"] for b in blocks.values() if b["n0"]]
    return {
        "matches": len(shifts),
        "shift_min": min(shifts) if shifts else None,
        "shift_max": max(shifts) if shifts else None,
        "outside_fill_error": sum(r["outside_fill_error"] is True for r in rows.values()),
        "n1_min": min(kept) if kept else None,
        "n1_max": max(kept) if kept else None,
        f"n1_below_{FEW}": [m for m, r in rows.items() if r["n1"] < FEW],
        "kept_share_min": min(shares) if shares else None,
        "kept_share_max": max(shares) if shares else None,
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
        metrics_out[name] = {
            "matches": blocks,
            "summary": {variant: _summary(blocks, variant) for variant in VARIANTS},
        }
    return {
        "about": (
            "Strict V1 check, exploratory and not pre-registered, calibration matches only. The "
            "official V1 keeps a unit when the players that fix the metric's value were listed "
            "and detected in every frame of its window; here the same value on the same units "
            "is kept by the same rule with more players (variants). n0 and v0 are V0's units "
            "and mean, the same in every variant; n1 and v1 those of V1; shift = v1 - v0; "
            "fill_error is the match's mean absolute amputation error on all gaps "
            "(amputation.csv, band all) and outside_fill_error whether |shift| exceeds it; "
            "unlisted_at_t counts the units with a defender listed in the window and not at its "
            "last frame. Summary ranges and counts are over matches, per variant; "
            f"n1_below_{FEW} lists the matches whose V1 has fewer than {FEW} units."
        ),
        "variants": {
            "official": "the players that fix the metric's value, as in reliability.csv",
            "carrier": "official plus the carrier (the possession's player) for the four "
            "reception metrics; the block metrics have no carrier and are the official ones",
            "strict": "carrier plus every player of the defending team (team other than the "
            "event's) listed at one frame of the window at least, goalkeeper included",
        },
        "metrics": metrics_out,
    }


def strict_report(match_ids: Sequence[int], amputation: bytes | None) -> dict[str, object]:
    """Read each match through the guarded door and build the report; ``amputation`` is the bytes
    of ``amputation.csv`` as the command line read them (``None``: there is none)."""
    found: dict[int, Mapping[str, Units]] = {}
    for match_id in match_ids:
        match, long = load_with_long(match_id)
        found[match_id] = collect(match, long)
    return report_of(found, fill_errors(amputation))


def write_report(match_ids: Sequence[int], amputation: bytes | None, reports_dir: Path) -> Path:
    """Write ``reports_dir/strict.json`` (LF); return its path."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / REPORT_NAME
    path.write_bytes(render_report(strict_report(match_ids, amputation)).encode("utf-8"))
    return path


def check(match_ids: Sequence[int], raw: bytes | None, amputation: bytes | None) -> JsonCheck:
    """Recompute the report of the matches and compare every value with ``raw``, the file."""
    return check_json(REPORT_NAME, lambda: render_report(strict_report(match_ids, amputation)), raw)
