"""The strict V1 check (``reports/strict.json``) on planted worlds: no real data.

The world is the hand-made match of ``test_reliability_metrics``: a carrier (player 1, team 1),
six outfield rivals (11 to 16) and their goalkeeper (20), two possessions of player 1 (t = 100 and
t = 200) with every player listed from t - W to t, plus a phase of play of team 1 at frame 100.
At t = 100 the nearest rival is 14, the pressure's rivals are 14 and 15, the line is 11, 12, 13
and 15, and the block's ends are 13 and 12 (width) and 16 and 20 (length). Every expected value is
written here from that geometry, never taken from the code under test. A unit's ``whole`` is
whether it is seen whole under (official, carrier, strict).

Mutations, each run on a copy of the module and seen to fail, then restored:

* the carrier left out of ``carrier`` and ``strict``:
  ``test_a_carrier_extrapolated_at_the_reception_is_out_of_carrier_and_strict``;
* the goalkeeper left out of the defending team:
  ``test_an_extrapolated_goalkeeper_is_out_of_strict_only``;
* V1 by ``present`` alone instead of ``seen_whole`` (listed and detected): every test of the
  planted worlds that hides a player;
* the defenders listed at t taken for those listed in the window:
  ``test_a_defender_listed_in_the_window_counts_even_if_not_at_t``;
* ``>=`` for ``>`` against the fill error, ``<=`` for ``<`` in the few-unit listing:
  ``test_the_report_its_boundary_and_the_few_units``;
* the fill error of another band than ``all`` (in ``situation.fill_errors``, which this reads):
  ``test_the_command_writes_checks_and_names_what_differs``.

Nothing here is random, so there is no seed to vary.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from gate_helpers import HELD, Checkout
from test_reliability_metrics import INDEX, long_of, planted_match

from ac2fb import cli
from ac2fb.protocol.data import HeldOutLocked
from ac2fb.reliability import strict
from ac2fb.reliability.match import Event, MatchData
from ac2fb.reliability.strict import Units

MATCH = 7
PHASE = Event("phases_of_play", None, 100, 100, 1, 1, None)  # team 1 in possession at frame 100
BLOCKS = ("block_width_m", "block_length_m", "block_area_m2")
ALL = (True, True, True)
T, F = True, False


def planted(
    not_detected: Sequence[tuple[int, int]] = (), unlisted: Sequence[tuple[int, int]] = ()
) -> MatchData:
    """The world with its phase of play; ``(player, frame)`` pairs to extrapolate or unlist."""
    match = planted_match(not_detected, unlisted)
    return dataclasses.replace(match, events=(*match.events, PHASE))


def collected(match: MatchData) -> dict[str, Units]:
    return strict.collect(match, long_of(match))


def wholes(match: MatchData) -> dict[str, tuple[tuple[bool, ...], ...]]:
    return {name: units.whole for name, units in collected(match).items()}


# --- the player sets ------------------------------------------------------------------------------


def test_every_defender_and_the_carrier_detected_is_in_all_three() -> None:
    assert strict.VARIANTS == ("official", "carrier", "strict")
    found = collected(planted())
    for name in strict.RECEPTION_METRICS:
        assert found[name].whole == (ALL, ALL), name
    for name in BLOCKS:
        assert found[name].whole == (ALL,), name
    # the values are the metrics' own, whatever the variant
    assert found["pressure_index"].values == pytest.approx((INDEX, INDEX))
    assert found["nearest_rival_m"].values == (3.0, 3.0)
    assert found["line_height_m"].values == (20.25, 20.25)  # (30 + 25 + 20 + 6) / 4
    assert found["line_reaction_m"].values == (1.5, 1.5)  # the line was (3 + 2 + 1) / 4 shallower
    assert found["block_width_m"].values == (10.0,)  # y from -5 (13) to 5 (12)
    assert found["block_length_m"].values == (50.0,)  # x from -5 (16) to 45 (20)
    assert found["block_area_m2"].values == (500.0,)
    assert all(units.unlisted_at_t == 0 for units in found.values())


def test_a_carrier_extrapolated_at_the_reception_is_out_of_carrier_and_strict() -> None:
    """The nearest rival (14) is detected, the carrier is not at t = 100: in the official V1, out
    of the other two. The phase has no carrier, so its block is in all three."""
    found = wholes(planted(not_detected=[(1, 100)]))
    for name in strict.RECEPTION_METRICS:
        assert found[name] == ((T, F, F), ALL), name
    for name in BLOCKS:
        assert found[name] == (ALL,), name


def test_a_non_extreme_defender_extrapolated_at_a_phase_is_out_of_strict_only() -> None:
    """Defender 14 fixes no end of the block (13, 12, 16, 20 do): the block is in the official V1
    and in carrier (the official one for blocks), out of strict. 14 is the nearest rival and
    weighs in the pressure, so those are out of all three; the line does not use 14."""
    found = wholes(planted(not_detected=[(14, 100)]))
    for name in BLOCKS:
        assert found[name] == ((T, T, F),), name
    assert found["nearest_rival_m"] == ((F, F, F), ALL)
    assert found["pressure_index"] == ((F, F, F), ALL)
    assert found["line_height_m"] == ((T, T, F), ALL)
    assert found["line_reaction_m"] == ((T, T, F), ALL)


def test_an_extrapolated_goalkeeper_is_out_of_strict_only() -> None:
    """The goalkeeper (20) is in no reception metric's set and fixes the block's length."""
    found = wholes(planted(not_detected=[(20, 100)]))
    for name in strict.RECEPTION_METRICS:
        assert found[name] == ((T, T, F), ALL), name
    assert found["block_width_m"] == ((T, T, F),)
    assert found["block_length_m"] == ((F, F, F),)
    assert found["block_area_m2"] == ((F, F, F),)


def test_a_defender_listed_in_the_window_counts_even_if_not_at_t() -> None:
    """Defender 16 is listed from t - W to t - 1 and not at t = 100: the reaction's window holds
    it, so strict wants it listed throughout (out, and counted in ``unlisted_at_t``); the windows
    of one frame, t, do not hold it, so there it is in no set."""
    found = collected(planted(unlisted=[(16, 100)]))
    assert found["line_reaction_m"].whole == ((T, T, F), ALL)
    assert found["line_reaction_m"].unlisted_at_t == 1
    for name in ("pressure_index", "nearest_rival_m", "line_height_m", *BLOCKS):
        assert found[name].whole[0] == ALL, name
        assert found[name].unlisted_at_t == 0, name


# --- the report -----------------------------------------------------------------------------------


def units(values: list[float], whole: list[tuple[bool, ...]]) -> Units:
    return Units(tuple(values), tuple(whole), 0)


def test_the_report_its_boundary_and_the_few_units() -> None:
    """Mutations: ``>=`` for ``>`` against the fill error (match 1 sits on it); a match without a
    fill error counted outside; a summary over the matches with a shift for ``n1``."""
    found = {
        1: {"m": units([1.0, 3.0], [(T, F, F), (F, T, F)])},  # v0 2; shifts -1, +1, none
        2: {"m": units([1.0, 3.5], [(T, T, F), (F, T, F)])},  # v0 2.25; shifts -1.25, 0, none
        3: {"m": units([2.0] * 10, [ALL] * 9 + [(T, F, F)])},  # n1 10, 9, 9; shifts 0
        4: {"m": units([5.0], [ALL])},  # no fill error
    }
    fills = {(1, "m"): 1.0, (2, "m"): 1.0, (3, "m"): 0.5, (1, "other"): 99.0}
    report = strict.report_of(found, fills)
    metric = report["metrics"]["m"]  # type: ignore[index]
    one, two, three, four = (metric["matches"][k] for k in ("1", "2", "3", "4"))
    assert (one["n0"], one["v0"], one["fill_error"]) == (2, 2.0, 1.0)
    assert one["official"] == {"n1": 1, "v1": 1.0, "shift": -1.0, "outside_fill_error": False}
    assert one["carrier"] == {"n1": 1, "v1": 3.0, "shift": 1.0, "outside_fill_error": False}
    assert one["strict"] == {"n1": 0, "v1": None, "shift": None, "outside_fill_error": None}
    assert two["official"]["shift"] == -1.25 and two["official"]["outside_fill_error"] is True
    assert two["carrier"]["shift"] == 0.0 and two["carrier"]["outside_fill_error"] is False
    assert [three[v]["n1"] for v in strict.VARIANTS] == [10, 9, 9]
    assert four["fill_error"] is None and four["official"]["outside_fill_error"] is None
    s = metric["summary"]
    assert s["official"] == {
        "matches": 4,
        "shift_min": -1.25,
        "shift_max": 0.0,
        "outside_fill_error": 1,
        "n1_min": 1,
        "n1_max": 10,
        "n1_below_10": ["1", "2", "4"],
        "kept_share_min": 0.5,
        "kept_share_max": 1.0,
    }
    assert s["carrier"]["outside_fill_error"] == 0  # +1 sits on the error, like official's -1
    assert (s["carrier"]["shift_min"], s["carrier"]["shift_max"]) == (0.0, 1.0)
    assert s["carrier"]["n1_below_10"] == ["1", "2", "3", "4"]
    assert s["strict"]["matches"] == 2 and s["strict"]["n1_min"] == 0
    assert (s["strict"]["kept_share_min"], s["strict"]["kept_share_max"]) == (0.0, 1.0)


def test_an_empty_report_has_its_texts_and_no_metric() -> None:
    report = strict.report_of({}, {})
    assert report["metrics"] == {}
    about = str(report["about"])
    assert "exploratory" in about and "calibration matches only" in about
    assert set(report["variants"]) == set(strict.VARIANTS)  # type: ignore[arg-type]


# --- the file and the command ---------------------------------------------------------------------


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """The planted world behind the guarded reader, and a fill check with two bands."""
    match = planted(not_detected=[(1, 200)])
    monkeypatch.setattr(strict, "load_with_long", lambda match_id: (match, long_of(match)))
    rows = [
        "match_id,metric,band,mean_abs_error",
        f"{MATCH},line_height_m,le_1s,9.0",
        f"{MATCH},line_height_m,all,0.5",
    ]
    (tmp_path / strict.AMPUTATION_NAME).write_bytes(("\n".join(rows) + "\n").encode("utf-8"))
    return tmp_path


def test_the_command_writes_checks_and_names_what_differs(
    world: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Mutations: a fill error from another band; a check that compares nothing; a --check that
    writes; a file that is not LF."""
    path = world / strict.REPORT_NAME
    args = ["strict", "--match", str(MATCH), "--reports-dir", str(world)]
    assert cli.main([*args, "--check"]) == 1  # nothing written yet: the file is named
    assert "strict.json does not exist" in capsys.readouterr().out
    assert not path.exists()
    assert cli.main(args) == 0 and "wrote" in capsys.readouterr().out
    raw = path.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    data = json.loads(raw)
    line = data["metrics"]["line_height_m"]["matches"][str(MATCH)]
    assert (line["n0"], line["v0"], line["fill_error"]) == (2, 20.25, 0.5)
    # the carrier is extrapolated at t = 200: that unit leaves carrier and strict
    assert [line[v]["n1"] for v in strict.VARIANTS] == [2, 1, 1]
    assert data["metrics"]["block_length_m"]["matches"][str(MATCH)]["fill_error"] is None

    assert cli.main([*args, "--check"]) == 0
    out = capsys.readouterr().out
    assert "strict: OK" in out and "verified:" in out and " 0 values" not in out

    edited = raw.replace(b'"fill_error": 0.5', b'"fill_error": 0.5000001', 1)
    assert edited != raw
    path.write_bytes(edited)
    assert cli.main([*args, "--check"]) == 1
    out = capsys.readouterr().out
    assert "strict: FAILED" in out
    assert f"metrics.line_height_m.matches.{MATCH}.fill_error: file 0.5000001, code 0.5" in out
    assert path.read_bytes() == edited  # --check wrote nothing

    path.write_bytes(raw.replace(b"\n", b"\r\n"))
    assert cli.main([*args, "--check"]) == 1
    assert "carriage return" in capsys.readouterr().out


def test_a_missing_amputation_file_is_refused_and_nothing_is_written(
    world: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without the fill error there is nothing to read the shift against: exit 2, no file."""
    (world / strict.AMPUTATION_NAME).unlink()
    args = ["strict", "--match", str(MATCH), "--reports-dir", str(world)]
    assert cli.main(args) == 2
    assert "amputation.csv not found" in capsys.readouterr().err
    assert not (world / strict.REPORT_NAME).exists()
    assert cli.main([*args, "--check"]) == 2


def test_a_heldout_match_is_refused_and_nothing_is_written(
    poisoned_gate: Checkout, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The held-out's files are garbage here: an unguarded read would fail with another error."""
    (tmp_path / strict.AMPUTATION_NAME).write_bytes(b"match_id,metric,band,mean_abs_error\n")
    args = ["strict", "--match", str(HELD), "--reports-dir", str(tmp_path)]
    assert cli.main(args) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and f"held-out match(es) [{HELD}] refused" in err
    assert not (tmp_path / strict.REPORT_NAME).exists()
    (tmp_path / strict.REPORT_NAME).write_bytes(b"{}\n")
    assert cli.main([*args, "--check"]) == 2
    with pytest.raises(HeldOutLocked):
        strict.strict_report([HELD], None)


# --- the committed file ---------------------------------------------------------------------------

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def test_the_official_variant_is_the_official_table() -> None:
    """The units, the values and the V1 rule are the repo's: V0 and the official V1 of every
    metric and calibration match are ``reliability.csv``'s (ball stratum ``all``)."""
    import csv
    import io

    report = json.loads((REPORTS / strict.REPORT_NAME).read_bytes())
    table = {
        (r["match_id"], r["metric"], r["variant"]): r
        for r in csv.DictReader(io.StringIO((REPORTS / "reliability.csv").read_text("utf-8")))
        if r["ball_stratum"] == "all"
    }
    compared = 0
    for name, per in report["metrics"].items():
        for m, block in per["matches"].items():
            v0, v1 = table[m, name, "V0"], table[m, name, "V1"]
            assert block["n0"] == int(v0["n"]) and block["v0"] == float(v0["mean"])
            official = block["official"]
            assert official["n1"] == int(v1["n"]) and official["v1"] == float(v1["mean"])
            compared += 1
    assert compared == 70  # 7 metrics, 10 calibration matches


@pytest.mark.realdata
def test_the_committed_strict_is_what_the_code_writes_for_the_calibration_matches() -> None:
    from test_split import CALIBRATION

    raw = (REPORTS / strict.REPORT_NAME).read_bytes()
    result = strict.check(CALIBRATION, raw, (REPORTS / strict.AMPUTATION_NAME).read_bytes())
    assert result.ok, result.problems
    assert result.values > 0 and b"\r" not in raw
    report = json.loads(raw)
    assert len(report["metrics"]) == 7
    for per in report["metrics"].values():
        assert sorted(per["matches"]) == sorted(str(m) for m in CALIBRATION)
        assert per["summary"]["official"]["matches"] == 10
