"""The situation check (``reports/situation.json``) on planted worlds: no real data.

Every expected number is written here by hand from the planted units, never taken from the code
under test. A world is a list of units, each one player standing in one frame of its own, whose x
is the metric's value, with a detected flag (V1) and the ball's position at that frame.

Mutations, each with the test that kills it (all run on a copy, see the task's record):

* a V0 standardised with V0's count per cell instead of V1's (mix is then 0, within is the gap):
  ``test_a_gap_that_is_all_mix_has_no_within`` and ``test_a_planted_difference_within_a_cell_...``;
* the x and y bands swapped, a missing ``abs`` on y, a missing clip at either edge, six bands
  made five, an edge that goes to the lower band: ``test_the_cell_edges_and_the_clipping``;
* a ball x that ignores the attack sign of the team in possession, a unit with no ball row or no
  sign that is kept (or not counted): ``test_a_unit_with_no_cell_is_left_out_and_counted``;
* a V1 that ignores ``detected``, one that accepts a player the reading used but the window lacks,
  or that needs any (not every) player or frame: ``test_seen_whole_is_every_player_in_every_frame``;
* a ``within`` read against the fill error with ``>=`` instead of ``>``, a share of mix over
  within, a summary that counts a match with no V1 unit: ``test_the_report_and_its_summary``;
* a check that compares nothing, or a command that writes in --check:
  ``test_the_command_writes_checks_and_names_what_differs``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from layer2_helpers import event, make_match
from test_reliability_metrics import long_of
from test_reliability_table import world

from ac2fb import cli
from ac2fb.reliability import situation
from ac2fb.reliability.match import MatchData
from ac2fb.reliability.sensitivity import Reading, Window, WindowFrames, seen_whole
from ac2fb.reliability.situation import Unit, Units

MATCH = 7
SIGNS = {1: 1, 2: -1}  # team 1 attacks +x, team 2 attacks -x


# --- a world of single-frame units whose value is the player's x ------------------------------


def one_value(frames: WindowFrames) -> Reading:
    return Reading(float(frames.x[0, 0]), (int(frames.player_ids[0]),))


def plant(
    monkeypatch: pytest.MonkeyPatch,
    units: list[tuple[float, bool, float, float, int]],
    no_ball: tuple[int, ...] = (),
    engaged: tuple[int, ...] = (),
    set_plays: tuple[int, ...] = (),
    phases: tuple[tuple[int, int, bool], ...] = (),
) -> tuple[MatchData, list[Window]]:
    """Unit k: player k+1 of team ``team`` stands at x = value at frame 100 + 10 k, detected or
    not, with the ball at (x, y) at that frame (no ball row for k in ``no_ball``; for k in
    ``engaged``, an engagement by team 2 listed after the possession, at the same frame; for k in
    ``set_plays``, a set-play phase of play over frames f - 2 to f + 2). ``phases`` adds phases of
    play of team 1 as (first frame, last frame, set play)."""
    frames = [100 + 10 * k for k in range(len(units))]
    players = {k + 1: [(frames[k], u[0], 0.0, u[1])] for k, u in enumerate(units)}
    teams = {k + 1: u[4] for k, u in enumerate(units)}
    ball = [(frames[k], u[2], u[3], True) for k, u in enumerate(units) if k not in no_ball]
    events = [
        event("player_possession", frames[k], frames[k], u[4], k + 1) for k, u in enumerate(units)
    ]
    events += [event("on_ball_engagement", frames[k], frames[k], 2, 99) for k in engaged]
    for k in set_plays:
        phase = event("phases_of_play", frames[k] - 2, frames[k] + 2, units[k][4], None)
        events.append({**phase, "native_subtype": "set_play"})
    for start, end, set_play in phases:
        phase = event("phases_of_play", start, end, 1, None)
        events.append({**phase, "native_subtype": "set_play" if set_play else "build_up"})
    match = make_match(players, teams, ball=ball, events=events, signs=SIGNS)
    windows = [Window(MATCH, f, f) for f in frames]
    monkeypatch.setattr(situation, "metric_units", lambda m: {"m": (one_value, windows)})
    return match, windows


def split_of(
    monkeypatch: pytest.MonkeyPatch, units: list[tuple[float, bool, float, float, int]]
) -> dict[str, float | int | None]:
    match, _ = plant(monkeypatch, units)
    return situation.split(situation.collect(match, long_of(match))["m"].units)


A, B = (-40.0, 0.0), (40.0, 0.0)  # the ball's cells (0, 0) and (5, 0) for team 1


def test_a_gap_that_is_all_mix_has_no_within(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation: V0 standardised by V0's counts per cell (mix 0, within = gap).

    Value 10 in cell A, 50 in cell B, whatever the camera saw: V1 is mostly A, V0 half and half.
    """
    units = [(10.0, True, *A, 1)] * 3 + [(10.0, False, *A, 1)]
    units += [(50.0, True, *B, 1)] + [(50.0, False, *B, 1)] * 3
    got = split_of(monkeypatch, units)
    assert (got["n0"], got["n1"]) == (8, 4)
    assert got["v0"] == pytest.approx(30.0) and got["v1"] == pytest.approx(20.0)
    assert got["v0_std"] == pytest.approx(20.0)  # (3 * 10 + 1 * 50) / 4
    assert got["gap"] == pytest.approx(-10.0) and got["mix"] == pytest.approx(-10.0)
    assert got["within"] == pytest.approx(0.0, abs=1e-12)


def test_a_planted_difference_within_a_cell_is_what_remains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation: V0 standardised by V0's counts per cell; or V1 not taken at the same cell.

    Cell A: seen 10, 10, 10, unseen 22 (mean 13). Cell B: seen 50, unseen 50, 50, 50 (mean 50).
    """
    units = [(10.0, True, *A, 1)] * 3 + [(22.0, False, *A, 1)]
    units += [(50.0, True, *B, 1)] + [(50.0, False, *B, 1)] * 3
    got = split_of(monkeypatch, units)
    assert got["v0"] == pytest.approx(31.5)  # 252 / 8
    assert got["v1"] == pytest.approx(20.0)  # 80 / 4
    assert got["v0_std"] == pytest.approx(22.25)  # (3 * 13 + 1 * 50) / 4
    assert got["gap"] == pytest.approx(-11.5)
    assert got["mix"] == pytest.approx(-9.25)
    assert got["within"] == pytest.approx(-2.25)  # 3 * (10 - 13) / 4, written from the plant
    assert got["gap"] == pytest.approx(got["mix"] + got["within"])  # type: ignore[operator]


def test_a_match_with_no_seen_unit_has_no_split() -> None:
    got = situation.split([Unit(1.0, False, (0, 0))])
    assert got["n0"] == 1 and got["n1"] == 0
    assert all(got[k] is None for k in ("v0", "v1", "v0_std", "gap", "mix", "within"))
    assert situation.split([])["n0"] == 0


# --- the ball's cell ----------------------------------------------------------------------------


def test_the_cell_edges_and_the_clipping() -> None:
    """Mutations: x and y swapped; y without abs; no clip at either edge; 5 bands for 6; an edge
    that belongs to the lower band; a half length that is not 52.5."""
    cell = situation.cell
    assert (situation.HALF_LENGTH, situation.HALF_WIDTH) == (52.5, 34.0)
    assert (situation.X_BANDS, situation.Y_BANDS) == (6, 3)
    assert cell(-52.5, 0.0) == (0, 0) and cell(52.5, 0.0) == (5, 0)
    assert cell(-60.0, 0.0) == (0, 0) and cell(60.0, 0.0) == (5, 0)  # clipped
    edges = {-35.0: 1, -17.5: 2, 0.0: 3, 17.5: 4, 35.0: 5}  # exact thirds: the upper band
    for x, band in edges.items():
        assert cell(x, 0.0)[0] == band, x
        assert cell(x - 0.01, 0.0)[0] == band - 1, x
    assert cell(40.0, 0.0) == (5, 0) and cell(0.0, 30.0) == (3, 2)  # x along, y across
    for y, band in {0.0: 0, 11.3: 0, 11.4: 1, 22.6: 1, 22.7: 2, 34.0: 2, 50.0: 2}.items():
        assert cell(0.0, y)[1] == band and cell(0.0, -y)[1] == band, y


def test_a_unit_with_no_cell_is_left_out_and_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutations: a ball x that ignores the attack sign; a unit with no ball row, or with no sign
    for its team, that is kept or not counted."""
    units = [
        (1.0, True, 40.0, 0.0, 1),  # team 1 attacks +x: x_attack 40, band 5
        (2.0, True, 40.0, 0.0, 2),  # team 2 attacks -x: x_attack -40, band 0
        (3.0, True, -40.0, -30.0, 1),  # band 0, |y| 30: band 2
        (4.0, True, 0.0, 0.0, 1),  # no ball row at its frame
        (5.0, True, 0.0, 0.0, 3),  # team 3 has no attack sign
    ]
    match, _ = plant(monkeypatch, units, no_ball=(3,))
    found = situation.collect(match, long_of(match))["m"]
    assert [u.cell for u in found.units] == [(5, 0), (0, 0), (0, 2)]
    assert [u.value for u in found.units] == [1.0, 2.0, 3.0]
    assert found.left_out == 2


def test_a_set_play_is_a_situation_of_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation: the set-play flag left out of the situation (within 10, mix 0).

    All in one ball cell: open play 10 (one of four seen), set plays 50 (three of four seen).
    """
    units = [(10.0, True, *A, 1)] + [(10.0, False, *A, 1)] * 3
    units += [(50.0, True, *A, 1)] * 3 + [(50.0, False, *A, 1)]
    match, _ = plant(monkeypatch, units, set_plays=(4, 5, 6, 7))
    found = situation.collect(match, long_of(match))["m"].units
    assert [u.set_play for u in found] == [False] * 4 + [True] * 4
    got = situation.split(found)
    assert got["v0"] == pytest.approx(30.0) and got["v1"] == pytest.approx(40.0)
    assert got["mix"] == pytest.approx(10.0) and got["within"] == pytest.approx(0.0, abs=1e-12)


def test_a_frame_two_phases_share_belongs_to_the_phase_that_starts_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutations: only set plays looked up (100 falls in the set play that ends there); the end
    taken as exclusive (120 is no longer the set play's); ``bisect_left`` (110 goes to the open
    phase that ends there).

    Consecutive phases share their boundary frame in the data (6,767 of 8,834 phases end on the
    frame the next one starts). Units at 100, 110, 120 and 130.
    """
    units = [(10.0, True, *A, 1)] * 4
    phases = (
        (90, 100, True),  # a set play ends at 100 ...
        (100, 105, False),  # ... where open play starts: 100 is open play
        (105, 110, False),  # open play ends at 110 ...
        (110, 115, True),  # ... where a set play starts: 110 is a set play
        (116, 120, True),  # a set play's last frame, no phase starting there: 120 is a set play
        (125, 140, False),
    )
    match, _ = plant(monkeypatch, units, phases=phases)
    found = situation.collect(match, long_of(match))["m"].units
    assert [u.set_play for u in found] == [False, True, True, False]


def test_an_engagement_at_the_frame_of_a_possession_does_not_take_its_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation: the unit's event looked up among every family, so team 2's engagement, listed
    after team 1's possession at the same frame, gives its attack sign: cell (0, 0), not (5, 0)."""
    match, _ = plant(monkeypatch, [(1.0, True, 40.0, 0.0, 1)], engaged=(0,))
    found = situation.collect(match, long_of(match))["m"]
    assert [u.cell for u in found.units] == [(5, 0)] and found.left_out == 0


# --- the V1 rule ----------------------------------------------------------------------------------


def window(present: list[list[bool]], detected: list[list[bool]]) -> WindowFrames:
    shape = np.array(present).shape
    ids = np.arange(1, shape[0] + 1, dtype=np.int64)
    return WindowFrames(
        Window(1, 0, shape[1] - 1),
        np.arange(shape[1], dtype=np.int64),
        ids,
        ids,
        np.zeros(shape),
        np.zeros(shape),
        np.array(present),
        np.array(detected),
        np.zeros(shape, dtype=np.int64),
    )


def test_seen_whole_is_every_player_in_every_frame() -> None:
    """Mutations: ``detected`` ignored; ``any`` for ``all`` over players or frames; a player of
    the reading with no row in the window accepted; the players of the window, not of the
    reading, decide."""
    both, yes = [[True] * 3, [True] * 3], [[True] * 3, [True] * 3]
    reading = Reading(1.0, (1, 2))
    assert seen_whole(window(both, yes), reading)
    assert not seen_whole(window(both, [[True, True, False], [True] * 3]), reading)  # one frame
    assert not seen_whole(window(both, [[True] * 3, [False] * 3]), reading)  # one player
    assert not seen_whole(window([[True] * 3, [True, False, True]], yes), reading)  # unlisted frame
    assert not seen_whole(window(both, yes), Reading(1.0, (1, 9)))  # player 9 has no row
    # a player the metric did not use does not count
    assert seen_whole(window(both, [[True] * 3, [False] * 3]), Reading(1.0, (1,)))


# --- the report -----------------------------------------------------------------------------------


def u(value: float, whole: bool, cell: tuple[int, int]) -> Unit:
    return Unit(value, whole, cell)


def test_the_report_and_its_summary() -> None:
    """Mutations: ``>=`` for ``>`` against the fill error; the share as within over mix; a match
    with no V1 unit counted in ``matches``; the fill error of another match or metric."""
    a, b = (0, 0), (5, 0)
    found = {
        1: {"m": Units((u(10.0, True, a), u(12.0, False, a)), 0)},  # within -1, mix 0
        2: {  # v0 16, v1 40/3, std 44/3: gap -8/3, mix -4/3, within -4/3
            "m": Units(
                (u(10, True, a), u(10, True, a), u(16, False, a))
                + (u(20, True, b), u(20, False, b), u(20, False, b)),
                3,
            )
        },
        3: {"m": Units((u(5.0, False, a),), 0)},  # nothing seen whole
    }
    fills = {(1, "m"): 1.0, (2, "m"): 1.0, (1, "other"): 99.0}
    report = situation.report_of(found, fills)
    metric = report["metrics"]["m"]  # type: ignore[index]
    one, two, three = (metric["matches"][k] for k in ("1", "2", "3"))
    assert (one["gap"], one["mix"], one["within"]) == (-1.0, 0.0, -1.0)
    assert one["within_outside_fill_error"] is False  # |-1| is not above 1
    assert two["within"] == pytest.approx(-4 / 3) and two["mix"] == pytest.approx(-4 / 3)
    assert two["gap"] == pytest.approx(-8 / 3) and two["left_out"] == 3
    assert two["fill_error"] == 1.0 and two["within_outside_fill_error"] is True
    assert three["within"] is None and three["fill_error"] is None
    assert three["within_outside_fill_error"] is None and (three["n0"], three["n1"]) == (1, 0)
    s = metric["summary"]
    assert s["matches"] == 2 and s["outside_fill_error"] == 1
    assert s["within_min"] == pytest.approx(-4 / 3) and s["within_max"] == -1.0
    assert s["within_median"] == pytest.approx(-7 / 6)
    assert s["gap_median"] == pytest.approx((-1 - 8 / 3) / 2)
    assert s["mix_median"] == pytest.approx(-2 / 3)
    assert s["mix_share_median"] == pytest.approx(0.25)  # shares 0 and 1/2


def test_the_fill_error_is_the_mean_abs_error_on_all_gaps_of_the_csv() -> None:
    raw = (
        b"match_id,metric,band,n,mean_error,mean_abs_error\n"
        b"7,m,all,5,0.1,0.25\n7,m,le_1s,2,0.1,9.0\n8,m,all,5,0.1,\n8,k,all,5,0.1,0.5\n"
    )
    assert situation.fill_errors(raw) == {(7, "m"): 0.25, (8, "k"): 0.5}
    assert situation.fill_errors(None) == {}


# --- the file and the command ---------------------------------------------------------------------


@pytest.fixture
def planted(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    match = world()
    monkeypatch.setattr(situation, "load_with_long", lambda match_id: (match, long_of(match)))
    rows = ["match_id,metric,band,mean_abs_error", f"{MATCH},line_height_m,all,0.5"]
    (tmp_path / situation.AMPUTATION_NAME).write_bytes(("\n".join(rows) + "\n").encode("utf-8"))
    return tmp_path


def test_the_command_writes_checks_and_names_what_differs(
    planted: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Mutations: a check that compares nothing; a --check that writes; a file that is not LF."""
    path = planted / situation.REPORT_NAME
    args = ["situation", "--match", str(MATCH), "--reports-dir", str(planted)]
    assert cli.main([*args, "--check"]) == 1  # nothing written yet: the file is named
    assert "situation.json does not exist" in capsys.readouterr().out
    assert not path.exists()
    assert cli.main(args) == 0 and "wrote" in capsys.readouterr().out
    raw = path.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    data = json.loads(raw)
    line = data["metrics"]["line_height_m"]["matches"][str(MATCH)]
    assert (line["n0"], line["left_out"], line["fill_error"]) == (2, 0, 0.5)
    assert data["metrics"]["block_length_m"]["matches"][str(MATCH)]["n0"] == 1
    assert data["grid"] == {
        "half_length_m": 52.5,
        "half_width_m": 34.0,
        "x_bands": 6,
        "y_bands": 3,
        "set_play": "phases_of_play subtype set_play covering the unit's frame; a frame two "
        "phases share belongs to the one that starts there",
    }

    assert cli.main([*args, "--check"]) == 0
    out = capsys.readouterr().out
    assert "situation: OK" in out and "verified:" in out and " 0 values" not in out

    edited = raw.replace(b'"fill_error": 0.5', b'"fill_error": 0.5000001', 1)
    assert edited != raw
    path.write_bytes(edited)
    assert cli.main([*args, "--check"]) == 1
    out = capsys.readouterr().out
    assert "situation: FAILED" in out
    assert f"metrics.line_height_m.matches.{MATCH}.fill_error: file 0.5000001, code 0.5" in out
    assert path.read_bytes() == edited  # --check wrote nothing

    path.write_bytes(raw.replace(b"\n", b"\r\n"))
    assert cli.main([*args, "--check"]) == 1
    assert "carriage return" in capsys.readouterr().out


def test_a_missing_amputation_file_is_refused_and_nothing_is_written(
    planted: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without the fill error there is nothing to compare ``within`` with: exit 2, no file."""
    (planted / situation.AMPUTATION_NAME).unlink()
    (planted / situation.REPORT_NAME).unlink(missing_ok=True)
    args = ["situation", "--match", str(MATCH), "--reports-dir", str(planted)]
    assert cli.main(args) == 2
    assert "amputation.csv not found" in capsys.readouterr().err
    assert not (planted / situation.REPORT_NAME).exists()
    assert cli.main([*args, "--check"]) == 2


# --- the committed file ---------------------------------------------------------------------------

REPORTS = Path(__file__).resolve().parent.parent / "reports"


@pytest.mark.realdata
def test_the_committed_situation_is_what_the_code_writes_for_the_calibration_matches() -> None:
    from test_split import CALIBRATION

    raw = (REPORTS / situation.REPORT_NAME).read_bytes()
    result = situation.check(CALIBRATION, raw, (REPORTS / situation.AMPUTATION_NAME).read_bytes())
    assert result.ok, result.problems
    assert result.values > 0 and b"\r" not in raw
    report = json.loads(raw)
    assert len(report["metrics"]) == 7
    for per in report["metrics"].values():
        assert sorted(per["matches"]) == sorted(str(m) for m in CALIBRATION)
        assert per["summary"]["matches"] == 10


@pytest.mark.realdata
def test_the_gap_medians_are_the_medians_of_panel_c_of_figure_1() -> None:
    """The units and the V1 rule are the repo's: the medians of V1 minus V0 are figure 1's."""
    report = json.loads((REPORTS / situation.REPORT_NAME).read_bytes())
    figure = json.loads((REPORTS / "figures" / "fig1_layer2.json").read_bytes())
    medians = {
        s["match"]: s["points"][0]["value"]
        for s in figure["series"]
        if s["panel"] == "c" and s["group"] == "calibration" and s["kind"] == "median"
    }
    assert set(medians) == set(report["metrics"])
    for name, value in medians.items():
        assert report["metrics"][name]["summary"]["gap_median"] == pytest.approx(value, abs=2e-6)
