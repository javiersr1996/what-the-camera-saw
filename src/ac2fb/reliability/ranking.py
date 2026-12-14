"""Does keeping only the moments seen whole change how teams compare?

For the line's depth and the block's length, area and width, each unit (a reception or a phase
of play, as ``metric_units`` makes them) is the official metric's value for the defending team:
the team other than the event's (for a phase, the team out of possession). V0 keeps every unit;
V1 the units seen whole (the official :func:`~ac2fb.reliability.sensitivity.seen_whole`).

Per match and metric, per variant: each team's units and mean, the difference home minus away,
and its 95% percentile interval from a bootstrap of the units within each team
(:data:`RESAMPLES` resamples, numpy's ``default_rng`` seeded with ``[SEED, match id, metric
index, variant index]``, the metric index in :data:`METRICS` order and V0 = 0, V1 = 1; the home
team's resamples drawn before the away team's). The order flips when the sign of the difference
changes from V0 to V1; an interval excludes zero when its low end is above zero or its high end
below. ``fill_error`` is the match's mean absolute amputation error on all gaps
(``reports/amputation.csv``, band ``all``). ``v1_better_seen_whole_more``: the team that looks
better in V1 (the deeper line, the smaller block) is the one with the larger share of its units
seen whole.

Ranking: each team's units pooled over its calibration matches, every unit weighted equally (a
team's mean is the mean of all its units, not of its matches' means); rank 1 is the deepest line
or the smallest block, ties take their average rank. Spearman's correlation of V0 and V1 over
the teams, its 95% percentile interval from a bootstrap of the units within each team and match
(``default_rng([SEED, 99, metric index])``; per resample V0 then V1, the teams by name, their
matches by id), and the same correlation over each team's mean of its match means. Spearman is
the Pearson correlation of the ranks, summed exactly (``math.fsum``), so no BLAS enters it.

Declared: exploratory and not pre-registered; calibration matches only, read through the guarded
door. Consecutive units of a team are not independent (a phase follows the one before it, a
reception the pass before it), so the bootstrap treats correlated units as independent and its
intervals are too narrow: read them as a lower bound of the uncertainty.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from ac2fb.protocol import data
from ac2fb.reliability.match import MatchData, load_with_long
from ac2fb.reliability.metrics import metric_units, phases, possessions
from ac2fb.reliability.report import JsonCheck, check_json, render_report
from ac2fb.reliability.sensitivity import seen_whole, window_frames
from ac2fb.reliability.situation import AMPUTATION_NAME, fill_errors

__all__ = [
    "AMPUTATION_NAME",
    "LEVELS",
    "METRICS",
    "REPORT_NAME",
    "RESAMPLES",
    "SEED",
    "Units",
    "check",
    "collect",
    "compare",
    "rank_teams",
    "ranking_report",
    "ranks",
    "report_of",
    "sides_and_names",
    "spearman",
    "write_report",
]

REPORT_NAME = "ranking.json"
# The order fixes each metric's bootstrap streams (its index in the seed).
METRICS = ("line_height_m", "block_length_m", "block_area_m2", "block_width_m")
SEED = 20261214
RESAMPLES = 2000
LEVELS = (0.025, 0.975)  # the percentiles of the 95% interval
_RANKING_STREAM = 99
_VARIANTS = ("v0", "v1")  # index 0 and 1 in the seed of the per-match streams


@dataclass(frozen=True)
class Units:
    """The units of one metric in one match that have a value: the value, the defending team
    (native id) and whether the unit is seen whole (V1)."""

    value: NDArray[np.float64]
    team: NDArray[np.int64]
    whole: NDArray[np.bool_]


def collect(match: MatchData, table: pa.Table, sides: tuple[int, int]) -> dict[str, Units]:
    """The units of :data:`METRICS` in one match whose teams are ``sides`` (home, away).

    A unit the metric cannot measure is no unit (it is skipped as in ``reliability.csv``).
    """
    frames_of = window_frames(table)
    held = {e.frame_start: e for e in possessions(match.events)}
    blocks = {e.frame_start: e for e in phases(match.events)}
    home, away = sides
    found: dict[str, Units] = {}
    for name, (metric, windows) in metric_units(match).items():
        if name not in METRICS:
            continue
        values: list[float] = []
        teams: list[int] = []
        whole: list[bool] = []
        for window in windows:
            frames = frames_of(window)
            reading = metric(frames) if frames is not None else None
            if frames is None or reading is None:
                continue
            e = (held if name == "line_height_m" else blocks)[window.frame_end]
            if e.team not in sides:
                raise ValueError(f"match {match.match_id}: team {e.team} is neither side")
            values.append(reading.value)
            teams.append(away if e.team == home else home)
            whole.append(seen_whole(frames, reading))
        found[name] = Units(
            np.array(values, dtype=np.float64),
            np.array(teams, dtype=np.int64),
            np.array(whole, dtype=np.bool_),
        )
    return found


def _resampled_means(x: NDArray[np.float64], rng: np.random.Generator) -> NDArray[np.float64]:
    return np.asarray(x[rng.integers(0, len(x), (RESAMPLES, len(x)))].mean(axis=1))


def compare(
    units: Units, sides: tuple[int, int], rng: np.random.Generator, v1: bool
) -> dict[str, Any]:
    """One variant of one match: each team's units and mean, home minus away and its interval."""
    home, away = sides
    keep = units.whole if v1 else np.ones(len(units.value), dtype=np.bool_)
    xh = units.value[keep & (units.team == home)]
    xa = units.value[keep & (units.team == away)]
    bh = _resampled_means(xh, rng) if len(xh) else None
    ba = _resampled_means(xa, rng) if len(xa) else None
    out: dict[str, Any] = {
        "n_home": len(xh),
        "n_away": len(xa),
        "mean_home": float(xh.mean()) if len(xh) else None,
        "mean_away": float(xa.mean()) if len(xa) else None,
        "diff": None,
        "diff_low": None,
        "diff_high": None,
        "excludes_zero": None,
    }
    if bh is not None and ba is not None:
        low, high = (float(q) for q in np.quantile(bh - ba, LEVELS))
        out["diff"] = float(xh.mean() - xa.mean())
        out["diff_low"], out["diff_high"] = low, high
        out["excludes_zero"] = low > 0 or high < 0
    return out


def ranks(a: Sequence[float] | NDArray[np.float64]) -> NDArray[np.float64]:
    """Ranks from 1 (the smallest); tied values share the mean of their ranks."""
    x = np.asarray(a, dtype=np.float64)
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        tie = x == v
        if tie.sum() > 1:
            r[tie] = r[tie].mean()
    return r


def spearman(
    a: Sequence[float] | NDArray[np.float64], b: Sequence[float] | NDArray[np.float64]
) -> float | None:
    """Spearman's correlation: Pearson's of the ranks, summed exactly; ``None`` if flat."""
    ra, rb = ranks(a), ranks(b)
    if len(ra) < 2:
        return None
    da, db = ra - math.fsum(ra) / len(ra), rb - math.fsum(rb) / len(rb)
    saa, sbb = math.fsum(da * da), math.fsum(db * db)
    if saa == 0 or sbb == 0:
        return None
    return math.fsum(da * db) / math.sqrt(saa * sbb)


def _better_seen_more(name: str, v0: Mapping[str, Any], v1: Mapping[str, Any]) -> bool | None:
    """Whether the team that looks better in V1 has the larger share of its units seen whole."""
    if v1["diff"] is None:
        return None
    home_better = v1["diff"] > 0 if name == "line_height_m" else v1["diff"] < 0
    kept_home, kept_away = v1["n_home"] / v0["n_home"], v1["n_away"] / v0["n_away"]
    return bool(kept_home > kept_away if home_better else kept_away > kept_home)


def _match_block(
    name: str, units: Units, sides: tuple[int, int], match_id: int, names: Mapping[int, str]
) -> dict[str, Any]:
    mi = METRICS.index(name)
    v0, v1 = (
        compare(units, sides, np.random.default_rng([SEED, match_id, mi, vi]), vi == 1)
        for vi in range(len(_VARIANTS))
    )
    v1["kept_home"] = v1["n_home"] / v0["n_home"] if v0["n_home"] else None
    v1["kept_away"] = v1["n_away"] / v0["n_away"] if v0["n_away"] else None
    flip = (
        None
        if v0["diff"] is None or v1["diff"] is None
        else bool(np.sign(v0["diff"]) != np.sign(v1["diff"]))
    )
    return {
        "home": names[sides[0]],
        "away": names[sides[1]],
        "v0": v0,
        "v1": v1,
        "flip": flip,
        "v1_better_seen_whole_more": _better_seen_more(name, v0, v1),
    }


def rank_teams(
    name: str,
    found: Mapping[int, Mapping[str, Units]],
    sides: Mapping[int, tuple[int, int]],
    names: Mapping[int, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The teams of metric ``name`` pooled over the matches of ``found``: the table by team name
    and the correlations of V0 and V1 (with the bootstrap interval of the pooled one). A team
    with no unit seen whole has no V1 mean and is left out."""
    matches = sorted(found)
    everyone = sorted({t for m in matches for t in sides[m]}, key=lambda t: names[t])

    def units_of(team: int, variant: str) -> list[NDArray[np.float64]]:
        """The team's values in each of its matches, by match id (V1: those seen whole)."""
        out = []
        for m in matches:
            if team in sides[m]:
                u = found[m][name]
                mine = u.team == team
                out.append(u.value[mine & u.whole] if variant == "v1" else u.value[mine])
        return out

    groups = {v: {t: units_of(t, v) for t in everyone} for v in _VARIANTS}
    teams = [t for t in everyone if any(len(g) for g in groups["v1"][t])]
    pooled = {v: np.array([np.concatenate(groups[v][t]).mean() for t in teams]) for v in _VARIANTS}
    of_matches = {
        v: np.array([np.mean([g.mean() for g in groups[v][t] if len(g)]) for t in teams])
        for v in _VARIANTS
    }
    sign = -1.0 if name == "line_height_m" else 1.0  # rank 1: the deepest line, smallest block
    r0, r1 = ranks(sign * pooled["v0"]), ranks(sign * pooled["v1"])
    rng = np.random.default_rng([SEED, _RANKING_STREAM, METRICS.index(name)])
    rhos: list[float] = []
    for _ in range(RESAMPLES):
        means: dict[str, list[float]] = {}
        for variant in _VARIANTS:
            means[variant] = []
            for t in teams:
                total = count = 0.0
                for g in groups[variant][t]:
                    if len(g):
                        total += g[rng.integers(0, len(g), len(g))].sum()
                        count += len(g)
                means[variant].append(total / count)
        rho = spearman(means["v0"], means["v1"])
        if rho is not None:
            rhos.append(rho)
    low, high = (float(q) for q in np.quantile(rhos, LEVELS)) if rhos else (None, None)
    table = {
        names[t]: {
            "matches": len(groups["v0"][t]),
            "n0": sum(len(g) for g in groups["v0"][t]),
            "n1": sum(len(g) for g in groups["v1"][t]),
            "v0": float(pooled["v0"][i]),
            "v1": float(pooled["v1"][i]),
            "rank_v0": float(r0[i]),
            "rank_v1": float(r1[i]),
            "rank_move": float(r1[i] - r0[i]),
        }
        for i, t in enumerate(teams)
    }
    correlations = {
        "spearman": spearman(pooled["v0"], pooled["v1"]),
        "spearman_low": low,
        "spearman_high": high,
        "spearman_match_means": spearman(of_matches["v0"], of_matches["v1"]),
        "max_rank_move": float(np.max(np.abs(r1 - r0))) if teams else None,
    }
    return table, correlations


def _summary(blocks: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(blocks.values())
    return {
        "matches": len(rows),
        "flips": sum(b["flip"] is True for b in rows),
        "flips_v1_excludes_zero": sum(
            b["flip"] is True and b["v1"]["excludes_zero"] is True for b in rows
        ),
        "v0_excludes_zero": sum(b["v0"]["excludes_zero"] is True for b in rows),
        "v1_excludes_zero": sum(b["v1"]["excludes_zero"] is True for b in rows),
        "v1_confirms_v0": sum(
            b["flip"] is False
            and b["v0"]["excludes_zero"] is True
            and b["v1"]["excludes_zero"] is True
            for b in rows
        ),
        "v1_better_seen_whole_more": sum(b["v1_better_seen_whole_more"] is True for b in rows),
    }


def report_of(
    found: Mapping[int, Mapping[str, Units]],
    sides: Mapping[int, tuple[int, int]],
    names: Mapping[int, str],
    fills: Mapping[tuple[int, str], float],
) -> dict[str, object]:
    """The report from the units of each match (by match id and metric), each match's (home,
    away) team ids, the teams' names and the fill errors."""
    metrics_out: dict[str, object] = {}
    for name in METRICS if found else ():
        blocks = {
            str(m): {
                **_match_block(name, per[name], sides[m], m, names),
                "fill_error": fills.get((m, name)),
            }
            for m, per in sorted(found.items())
        }
        table, correlations = rank_teams(name, found, sides, names)
        metrics_out[name] = {
            "matches": blocks,
            "teams": table,
            "summary": {**_summary(blocks), **correlations},
        }
    return {
        "about": (
            "Ranking check, exploratory and not pre-registered, calibration matches only: does "
            "keeping the moments seen whole (V1) change how the defending teams compare? Per "
            "match, v0 and v1 hold each team's units and mean, diff = home minus away and its "
            "95% percentile interval from a bootstrap of units within each team (consecutive "
            "units are not independent, so the intervals are too narrow); flip: the sign of "
            "diff changes from v0 to v1; excludes_zero: the interval's low end above 0 or high "
            "end below; kept_home and kept_away: the share of each team's units seen whole; "
            "v1_better_seen_whole_more: the team better in v1 (deeper line, smaller block) has "
            "the larger share; fill_error: the match's mean absolute amputation error on all "
            "gaps (amputation.csv, band all). teams: each team's units pooled over its matches, "
            "every unit weighted equally, rank 1 the deepest line or the smallest block, ties "
            "at their mean rank. Summary counts are over matches; spearman is over teams, its "
            "interval from a bootstrap of units within each team and match, "
            "spearman_match_means over each team's mean of its match means."
        ),
        "bootstrap": {
            "seed": SEED,
            "resamples": RESAMPLES,
            "percentiles": [100 * q for q in LEVELS],
            "streams": "numpy default_rng([seed, match id, metric index, variant index]) per "
            "match (v0 0, v1 1; home drawn before away); default_rng([seed, 99, metric index]) "
            "for the ranking; metric index in the order of metric_order",
            "metric_order": list(METRICS),
        },
        "metrics": metrics_out,
    }


def sides_and_names(
    match_ids: Sequence[int],
) -> tuple[dict[int, tuple[int, int]], dict[int, str]]:
    """Each match's (home, away) team ids and each team's short name, from the silver dims read
    through the guarded door."""
    matches = data.read_dim("dim_match", match_ids).to_pylist()
    teams = data.read_dim("dim_team", match_ids).to_pylist()

    def native(value: str) -> int:
        return int(value.split(":", 1)[1])

    sides = {
        native(r["match_id"]): (native(r["home_team_id"]), native(r["away_team_id"]))
        for r in matches
    }
    return sides, {int(r["native_team_id"]): str(r["short_name"]) for r in teams}


def ranking_report(match_ids: Sequence[int], amputation: bytes | None) -> dict[str, object]:
    """Read each match through the guarded door and build the report; ``amputation`` is the bytes
    of ``amputation.csv`` as the command line read them (``None``: there is none)."""
    sides, names = sides_and_names(match_ids)
    found: dict[int, Mapping[str, Units]] = {}
    for match_id in match_ids:
        match, long = load_with_long(match_id)
        found[match_id] = collect(match, long, sides[match_id])
    return report_of(found, sides, names, fill_errors(amputation))


def write_report(match_ids: Sequence[int], amputation: bytes | None, reports_dir: Path) -> Path:
    """Write ``reports_dir/ranking.json`` (LF); return its path."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / REPORT_NAME
    path.write_bytes(render_report(ranking_report(match_ids, amputation)).encode("utf-8"))
    return path


def check(match_ids: Sequence[int], raw: bytes | None, amputation: bytes | None) -> JsonCheck:
    """Recompute the report of the matches and compare every value with ``raw``, the file."""
    return check_json(
        REPORT_NAME, lambda: render_report(ranking_report(match_ids, amputation)), raw
    )
