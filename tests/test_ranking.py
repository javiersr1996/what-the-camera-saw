"""The ranking check (``reports/ranking.json``) on planted worlds: no real data.

Units are planted by hand: a defending team, a value and whether the unit was seen whole. Every
expected number is written here from the plant; the bootstrap intervals that are not a single
point are recomputed here from the documented rule (``default_rng([seed, match id, metric index,
variant index])``, the home team's resamples first), never read from the code under test.

Mutations, each run on a copy of the module and seen to fail, then restored:

* home and away swapped (the defending team, or the difference taken away minus home):
  ``test_the_defending_team_is_the_one_out_of_possession``,
  ``test_a_match_where_the_order_flips``;
* teams pooled by match (the mean of match means) instead of by unit:
  ``test_the_ranking_pools_every_unit_with_equal_weight``;
* another seed or random stream, the percentiles swapped or 5/95 for 2.5/97.5:
  ``test_a_match_where_the_order_flips`` (its V0 interval is recomputed from the rule);
* Spearman replaced by Pearson: ``test_spearman_on_planted_rankings``,
  ``test_the_ranking_pools_every_unit_with_equal_weight``;
* ``>=`` for ``>`` in the exclusion of zero:
  ``test_an_interval_that_touches_zero_does_not_exclude_it``;
* any one of the three conditions of ``v1_confirms_v0`` dropped (no flip, V0 clear of zero, V1
  clear of zero): ``test_confirming_needs_each_of_its_three_conditions``;
* the ranking's bootstrap replaced by the point estimate:
  ``test_the_spearman_interval_comes_from_the_resamples``.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import json
from pathlib import Path

import numpy as np
import pytest
from gate_helpers import HELD, Checkout
from test_reliability_metrics import long_of, planted_match

from ac2fb import cli
from ac2fb.protocol.data import HeldOutLocked
from ac2fb.reliability import ranking
from ac2fb.reliability.match import Event
from ac2fb.reliability.ranking import Units

LENGTH = "block_length_m"  # rank 1 and "better": the smaller block
NAMES = {1: "Alpha", 2: "Bravo", 3: "Charlie", 4: "Delta", 5: "Echo", 6: "Foxtrot"}
T, F = True, False


def units(*groups: tuple[int, float, int, bool]) -> Units:
    """Units from (defending team, value, how many, seen whole), in that order."""
    values: list[float] = []
    teams: list[int] = []
    whole: list[bool] = []
    for team, value, k, seen in groups:
        values += [value] * k
        teams += [team] * k
        whole += [seen] * k
    return Units(np.array(values), np.array(teams, dtype=np.int64), np.array(whole))


def per_metric(u: Units) -> dict[str, Units]:
    """The same units for each metric (the report needs all four)."""
    return dict.fromkeys(ranking.METRICS, u)


# --- one match ------------------------------------------------------------------------------------

# home: three 10s seen whole and 21.25, 28.5, 40.25 not (mean 20), distinct so that the V0
# interval depends on the random stream; away: 15 throughout
FLIP = units(
    (1, 10.0, 3, T),
    (1, 21.25, 1, F),
    (1, 28.5, 1, F),
    (1, 40.25, 1, F),
    (2, 15.0, 2, T),
    (2, 15.0, 1, F),
)
AGREE = units((3, 12.0, 4, T), (4, 20.0, 2, T), (4, 20.0, 2, F))
EVEN = units((5, 5.0, 3, T), (6, 5.0, 3, T))
SIDES = {7: (1, 2), 8: (3, 4), 9: (5, 6)}


def report() -> dict[str, object]:
    found = {7: per_metric(FLIP), 8: per_metric(AGREE), 9: per_metric(EVEN)}
    fills = {(7, LENGTH): 1.5}
    return ranking.report_of(found, SIDES, NAMES, fills)


def match_of(rep: dict[str, object], name: str, match_id: int) -> dict[str, object]:
    return rep["metrics"][name]["matches"][str(match_id)]  # type: ignore[index, no-any-return]


def test_a_match_where_the_order_flips() -> None:
    """Home 20 against away 15 in V0 (+5); in V1 home keeps only its 10s: -5, a flip. The V1
    resamples are constant, so its interval is the point; V0's is recomputed from the rule."""
    block = match_of(report(), LENGTH, 7)
    v0, v1 = block["v0"], block["v1"]  # type: ignore[index]
    assert (block["home"], block["away"], block["fill_error"]) == ("Alpha", "Bravo", 1.5)
    assert (v0["n_home"], v0["n_away"], v0["mean_home"], v0["mean_away"]) == (6, 3, 20.0, 15.0)
    assert (v1["n_home"], v1["n_away"], v1["mean_home"], v1["mean_away"]) == (3, 2, 10.0, 15.0)
    assert (v0["diff"], v1["diff"], block["flip"]) == (5.0, -5.0, True)
    assert (v1["diff_low"], v1["diff_high"], v1["excludes_zero"]) == (-5.0, -5.0, True)
    assert (v1["kept_home"], v1["kept_away"]) == (0.5, pytest.approx(2 / 3))

    assert ranking.SEED == 20261214 and ranking.RESAMPLES == 2000
    rng = np.random.default_rng([20261214, 7, ranking.METRICS.index(LENGTH), 0])
    home = np.array([10.0] * 3 + [21.25, 28.5, 40.25])
    away = np.array([15.0] * 3)
    bh = home[rng.integers(0, 6, (2000, 6))].mean(axis=1)
    ba = away[rng.integers(0, 3, (2000, 3))].mean(axis=1)
    low, high = np.quantile(bh - ba, [0.025, 0.975])
    assert low < 0 < high  # the planted V0 difference is not clear of zero
    assert (v0["diff_low"], v0["diff_high"], v0["excludes_zero"]) == (low, high, False)


def test_a_match_where_the_orders_agree() -> None:
    """Home 12 against away 20 in V0 and V1: -8 both, every resample the same, no flip."""
    block = match_of(report(), LENGTH, 8)
    for v in ("v0", "v1"):
        got = block[v]  # type: ignore[index]
        assert (got["diff"], got["diff_low"], got["diff_high"]) == (-8.0, -8.0, -8.0), v
        assert got["excludes_zero"] is True, v
    assert block["flip"] is False and block["fill_error"] is None


def test_an_interval_that_touches_zero_does_not_exclude_it() -> None:
    """Both teams at 5 in every unit: the interval is [0, 0], which does not exclude zero."""
    block = match_of(report(), LENGTH, 9)
    for v in ("v0", "v1"):
        got = block[v]  # type: ignore[index]
        assert (got["diff"], got["diff_low"], got["diff_high"]) == (0.0, 0.0, 0.0), v
        assert got["excludes_zero"] is False, v
    assert block["flip"] is False


def test_the_summary_counts_and_the_better_team() -> None:
    """Better in V1 is the smaller block, the deeper line: the flip match's home is better for
    length (-5) and its away for line depth; the team seen whole more often is the away."""
    rep = report()
    v0_lo, v0_hi = (match_of(rep, LENGTH, 7)["v0"][k] for k in ("diff_low", "diff_high"))  # type: ignore[index]
    s = rep["metrics"][LENGTH]["summary"]  # type: ignore[index]
    assert s["matches"] == 3 and s["flips"] == 1 and s["flips_v1_excludes_zero"] == 1
    assert s["v1_excludes_zero"] == 2 and s["v1_confirms_v0"] == 1
    assert s["v0_excludes_zero"] == 1 + (v0_lo > 0 or v0_hi < 0)
    assert [match_of(rep, LENGTH, m)["v1_better_seen_whole_more"] for m in (7, 8, 9)] == [F, T, F]
    line = [match_of(rep, "line_height_m", m)["v1_better_seen_whole_more"] for m in (7, 8, 9)]
    assert line == [T, F, F]
    assert rep["metrics"]["line_height_m"]["summary"]["v1_better_seen_whole_more"] == 1  # type: ignore[index]
    about = str(rep["about"])
    assert "exploratory" in about and "calibration matches only" in about
    assert rep["bootstrap"]["seed"] == 20261214 and rep["bootstrap"]["resamples"] == 2000  # type: ignore[index]
    assert rep["bootstrap"]["percentiles"] == [2.5, 97.5]  # type: ignore[index]


# One match per condition of ``v1_confirms_v0`` that fails alone, and one where the three hold.
# 21: V0 +62.5 and V1 -5, both clear of zero: a flip. 22: -2.6 in V0, its interval across zero
# (the 30 is drawn twice often enough), -5 in V1. 23: clear of zero in V0 (twenty 0s), -4.33 in V1
# with an interval across zero (two 22s of three). 24: -8 in both.
CONFIRM_SIDES = {21: (1, 2), 22: (3, 4), 23: (5, 6), 24: (1, 3)}
CONFIRM_WORLD = {
    21: per_metric(units((1, 10.0, 3, T), (1, 100.0, 9, F), (2, 15.0, 3, T))),
    22: per_metric(units((3, 10.0, 3, T), (3, 2.0, 1, F), (3, 30.0, 1, F), (4, 15.0, 3, T))),
    23: per_metric(units((5, 5.0, 2, T), (5, 22.0, 1, T), (5, 0.0, 20, F), (6, 15.0, 3, T))),
    24: per_metric(units((1, 12.0, 4, T), (3, 20.0, 2, T), (3, 20.0, 2, F))),
}


def test_confirming_needs_each_of_its_three_conditions() -> None:
    rep = ranking.report_of(CONFIRM_WORLD, CONFIRM_SIDES, NAMES, {})
    held = {}
    for m in CONFIRM_SIDES:
        block = match_of(rep, LENGTH, m)
        held[m] = (block["flip"], block["v0"]["excludes_zero"], block["v1"]["excludes_zero"])  # type: ignore[index]
    # (flip, V0 clear of zero, V1 clear of zero): each of 21, 22, 23 misses exactly one condition
    assert held == {21: (T, T, T), 22: (F, F, T), 23: (F, T, F), 24: (F, T, T)}
    assert rep["metrics"][LENGTH]["summary"]["v1_confirms_v0"] == 1  # type: ignore[index]


# --- across matches -------------------------------------------------------------------------------


def test_spearman_on_planted_rankings() -> None:
    assert ranking.spearman([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == pytest.approx(0.8)
    assert ranking.spearman([1, 2, 3, 4, 5], [1, 2, 3, 4, 100]) == 1.0  # Pearson's is below 1
    # ties share their mean rank: ranks 1, 2.5, 2.5, 4 against 1 to 4, rho = 3 / sqrt(10)
    assert ranking.spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(3 / 10**0.5)
    assert list(ranking.ranks([3.0, 1.0, 3.0])) == [2.5, 1.0, 2.5]
    assert ranking.spearman([1, 1, 1], [1, 2, 3]) is None


RANK_SIDES = {101: (1, 2), 102: (3, 1), 103: (2, 4), 104: (4, 3)}
RANK_WORLD = {  # every group of a team in a match is one value, so every resample is the same
    101: per_metric(units((1, 10.0, 1, T), (2, 50.0, 2, F))),
    102: per_metric(units((3, 22.0, 1, T), (1, 40.0, 3, T))),
    103: per_metric(units((2, 30.0, 2, T), (4, 26.0, 1, T))),
    104: per_metric(units((4, 26.0, 1, T), (3, 100.0, 1, F))),
}


def test_the_ranking_pools_every_unit_with_equal_weight() -> None:
    """Alpha: one unit of 10 and three of 40, so 32.5 (not 25, the mean of its match means).
    Pooled, V0: Delta 26, Alpha 32.5, Bravo 40, Charlie 61 (ranks 2, 3, 4, 1 for A, B, C, D);
    V1: Charlie 22, Delta 26, Bravo 30, Alpha 32.5 (4, 3, 1, 2): rho = 1 - 6 * 14 / 60 = -0.4.
    Means of match means, V0: Alpha 25, Delta 26, Bravo 40, Charlie 61 (1, 3, 4, 2); V1:
    Charlie 22, Alpha 25, Delta 26, Bravo 30 (2, 4, 1, 3): rho = 1 - 6 * 12 / 60 = -0.2."""
    table, corr = ranking.rank_teams(LENGTH, RANK_WORLD, RANK_SIDES, NAMES)
    assert list(table) == ["Alpha", "Bravo", "Charlie", "Delta"]
    alpha = table["Alpha"]
    assert (alpha["matches"], alpha["n0"], alpha["n1"], alpha["v0"], alpha["v1"]) == (
        2, 4, 4, 32.5, 32.5,
    )  # fmt: skip
    assert (table["Bravo"]["n0"], table["Bravo"]["n1"]) == (4, 2)
    assert (table["Bravo"]["v0"], table["Bravo"]["v1"]) == (40.0, 30.0)
    assert (table["Charlie"]["v0"], table["Charlie"]["v1"]) == (61.0, 22.0)
    assert [table[t]["rank_v0"] for t in table] == [2.0, 3.0, 4.0, 1.0]
    assert [table[t]["rank_v1"] for t in table] == [4.0, 3.0, 1.0, 2.0]
    assert [table[t]["rank_move"] for t in table] == [2.0, 0.0, -3.0, 1.0]
    assert corr["spearman"] == -0.4 and corr["max_rank_move"] == 3.0
    assert corr["spearman_match_means"] == -0.2
    assert (corr["spearman_low"], corr["spearman_high"]) == (-0.4, -0.4)


SPREAD_WORLD = {  # groups of unequal values, so the resamples differ and the interval has a width
    101: per_metric(
        units((1, 10.0, 1, T), (1, 30.0, 1, T), (1, 50.0, 1, F), (2, 20.0, 1, T), (2, 75.0, 2, T))
    ),
    102: per_metric(
        units((3, 5.0, 1, T), (3, 45.0, 1, T), (3, 70.0, 1, F), (1, 15.0, 1, T), (1, 55.0, 1, T))
    ),
    103: per_metric(
        units((2, 25.0, 1, T), (2, 35.0, 1, F), (4, 12.0, 1, T), (4, 48.0, 1, T), (4, 80.0, 1, F))
    ),
    104: per_metric(units((4, 8.0, 1, T), (4, 66.0, 1, T), (3, 33.0, 1, T), (3, 41.0, 1, F))),
}


def test_the_spearman_interval_comes_from_the_resamples() -> None:
    """The interval of the pooled Spearman, recomputed here from the documented rule:
    ``default_rng([seed, 99, metric index])``; per resample, V0 then V1, the teams by name, each
    team's matches by id, every group redrawn with replacement at its own size; the team's mean
    is the sum of its draws over their count; the 2.5 and 97.5 percentiles of the correlations."""
    table, corr = ranking.rank_teams(LENGTH, SPREAD_WORLD, RANK_SIDES, NAMES)
    teams = [1, 2, 3, 4]  # Alpha to Delta, by name
    assert list(table) == [NAMES[t] for t in teams]
    groups: dict[str, dict[int, list[np.ndarray]]] = {"v0": {}, "v1": {}}  # type: ignore[type-arg]
    for t in teams:
        for m in sorted(SPREAD_WORLD):
            if t in RANK_SIDES[m]:
                u = SPREAD_WORLD[m][LENGTH]
                groups["v0"].setdefault(t, []).append(u.value[u.team == t])
                groups["v1"].setdefault(t, []).append(u.value[(u.team == t) & u.whole])
    rng = np.random.default_rng([20261214, 99, ranking.METRICS.index(LENGTH)])
    rhos = []
    for _ in range(2000):
        means: dict[str, list[float]] = {"v0": [], "v1": []}
        for variant in ("v0", "v1"):
            for t in teams:
                total = count = 0.0
                for g in groups[variant][t]:
                    total += g[rng.integers(0, len(g), len(g))].sum()
                    count += len(g)
                means[variant].append(total / count)
        rho = ranking.spearman(means["v0"], means["v1"])
        if rho is not None:
            rhos.append(rho)
    low, high = (float(q) for q in np.quantile(rhos, [0.025, 0.975]))
    assert low < high  # not the point estimate twice
    assert (corr["spearman_low"], corr["spearman_high"]) == (low, high)
    assert low <= corr["spearman"] <= high


def test_the_line_ranks_the_deepest_first() -> None:
    table, _ = ranking.rank_teams("line_height_m", RANK_WORLD, RANK_SIDES, NAMES)
    assert [table[t]["rank_v0"] for t in table] == [3.0, 2.0, 1.0, 4.0]


# --- the units of a real match's shape ------------------------------------------------------------


def test_the_defending_team_is_the_one_out_of_possession() -> None:
    """Team 1 has the ball in both possessions and the phase: team 2 defends every unit."""
    phase = Event("phases_of_play", None, 100, 100, 1, 1, None)
    match = planted_match(not_detected=[(11, 200)])
    match = dataclasses.replace(match, events=(*match.events, phase))
    for sides in ((1, 2), (2, 1)):
        found = ranking.collect(match, long_of(match), sides)
        assert set(found) == set(ranking.METRICS)
        line = found["line_height_m"]
        assert list(line.team) == [2, 2] and list(line.value) == [20.25, 20.25]
        assert list(line.whole) == [True, False]  # 11 is in the line, extrapolated at t = 200
        assert list(found[LENGTH].team) == [2] and list(found[LENGTH].value) == [50.0]
    with pytest.raises(ValueError, match="neither side"):
        ranking.collect(match, long_of(match), (3, 4))


# --- the file and the command ---------------------------------------------------------------------

MATCH = 7


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    phase = Event("phases_of_play", None, 100, 100, 1, 1, None)
    match = planted_match()
    match = dataclasses.replace(match, events=(*match.events, phase))
    monkeypatch.setattr(ranking, "load_with_long", lambda match_id: (match, long_of(match)))
    monkeypatch.setattr(ranking, "sides_and_names", lambda ids: ({MATCH: (1, 2)}, NAMES))
    rows = [
        "match_id,metric,band,mean_abs_error",
        f"{MATCH},block_length_m,le_1s,9.0",
        f"{MATCH},block_length_m,all,0.5",
    ]
    (tmp_path / ranking.AMPUTATION_NAME).write_bytes(("\n".join(rows) + "\n").encode("utf-8"))
    return tmp_path


def test_the_command_writes_checks_and_names_what_differs(
    world: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = world / ranking.REPORT_NAME
    args = ["ranking", "--match", str(MATCH), "--reports-dir", str(world)]
    assert cli.main([*args, "--check"]) == 1
    assert "ranking.json does not exist" in capsys.readouterr().out
    assert not path.exists()
    assert cli.main(args) == 0 and "wrote" in capsys.readouterr().out
    raw = path.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    block = json.loads(raw)["metrics"][LENGTH]["matches"][str(MATCH)]
    assert block["fill_error"] == 0.5  # the band all, not le_1s
    assert block["v0"]["n_away"] == 1 and block["v0"]["n_home"] == 0  # team 2 defends

    assert cli.main([*args, "--check"]) == 0
    out = capsys.readouterr().out
    assert "ranking: OK" in out and "verified:" in out and " 0 values" not in out

    edited = raw.replace(b'"fill_error": 0.5', b'"fill_error": 0.5000001', 1)
    assert edited != raw
    path.write_bytes(edited)
    assert cli.main([*args, "--check"]) == 1
    out = capsys.readouterr().out
    assert "ranking: FAILED" in out
    assert f"metrics.{LENGTH}.matches.{MATCH}.fill_error: file 0.5000001, code 0.5" in out
    assert path.read_bytes() == edited

    path.write_bytes(raw.replace(b"\n", b"\r\n"))
    assert cli.main([*args, "--check"]) == 1
    assert "carriage return" in capsys.readouterr().out


def test_a_missing_amputation_file_is_refused_and_nothing_is_written(
    world: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (world / ranking.AMPUTATION_NAME).unlink()
    args = ["ranking", "--match", str(MATCH), "--reports-dir", str(world)]
    assert cli.main(args) == 2
    assert "amputation.csv not found" in capsys.readouterr().err
    assert not (world / ranking.REPORT_NAME).exists()
    assert cli.main([*args, "--check"]) == 2


def test_a_heldout_match_is_refused_and_nothing_is_written(
    poisoned_gate: Checkout, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The held-out's files are garbage here: an unguarded read would fail with another error."""
    (tmp_path / ranking.AMPUTATION_NAME).write_bytes(b"match_id,metric,band,mean_abs_error\n")
    args = ["ranking", "--match", str(HELD), "--reports-dir", str(tmp_path)]
    assert cli.main(args) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and f"held-out match(es) [{HELD}] refused" in err
    assert not (tmp_path / ranking.REPORT_NAME).exists()
    (tmp_path / ranking.REPORT_NAME).write_bytes(b"{}\n")
    assert cli.main([*args, "--check"]) == 2
    with pytest.raises(HeldOutLocked):
        ranking.ranking_report([HELD], None)
    with pytest.raises(HeldOutLocked):
        ranking.sides_and_names([HELD])


# --- the committed file ---------------------------------------------------------------------------

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def test_both_teams_together_are_the_official_table() -> None:
    """Per metric and calibration match, the two teams' units and means put together are V0 and
    the official V1 of ``reliability.csv`` (ball stratum ``all``), to the files' rounding."""
    rep = json.loads((REPORTS / ranking.REPORT_NAME).read_bytes())
    table = {
        (r["match_id"], r["metric"], r["variant"]): r
        for r in csv.DictReader(io.StringIO((REPORTS / "reliability.csv").read_text("utf-8")))
        if r["ball_stratum"] == "all"
    }
    compared = 0
    for name, per in rep["metrics"].items():
        for m, block in per["matches"].items():
            for v, variant in (("v0", "V0"), ("v1", "V1")):
                b, row = block[v], table[m, name, variant]
                n = b["n_home"] + b["n_away"]
                mean = (b["n_home"] * b["mean_home"] + b["n_away"] * b["mean_away"]) / n
                assert n == int(row["n"]), (name, m, v)
                assert mean == pytest.approx(float(row["mean"]), abs=1e-4), (name, m, v)
                compared += 1
    assert compared == 80  # 4 metrics, 10 calibration matches, 2 variants


@pytest.mark.realdata
def test_the_committed_ranking_is_what_the_code_writes_for_the_calibration_matches() -> None:
    from test_split import CALIBRATION

    raw = (REPORTS / ranking.REPORT_NAME).read_bytes()
    result = ranking.check(CALIBRATION, raw, (REPORTS / ranking.AMPUTATION_NAME).read_bytes())
    assert result.ok, result.problems
    assert result.values > 0 and b"\r" not in raw
    report = json.loads(raw)
    assert list(report["metrics"]) == sorted(ranking.METRICS)
    for per in report["metrics"].values():
        assert sorted(per["matches"]) == sorted(str(m) for m in CALIBRATION)
        assert per["summary"]["matches"] == 10 and len(per["teams"]) == 12
