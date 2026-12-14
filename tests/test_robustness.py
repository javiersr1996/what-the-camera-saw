"""The robustness report (``reports/robustness.json``) on planted CSVs: no match is read.

Each test plants the two halves' ``reliability.csv`` and ``amputation.csv`` by hand and writes the
expected numbers from them, never from the code under test.

Mutations, each run on a copy of the module and seen to fail, then restored:

* the empty units dropped from V1 only: ``test_an_empty_stratum_that_hides_a_shift``;
* ``n_units`` for ``n`` in the hidden-only rescale: ``test_the_hidden_only_error_on_a_known_case``;
* ``>=`` for ``>`` against the error: ``test_a_rule_that_changes_at_the_boundary``;
* no check that band ``none`` has error 0: ``test_a_none_band_with_an_error_raises``;
* ``outside >= 1`` for ``outside == matches`` in the rule:
  ``test_some_matches_outside_and_some_inside_is_mixed``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from ac2fb import cli
from ac2fb.reliability import robustness

Rel = tuple[str, str, str, int, float]  # match, metric, variant, n, mean (ball stratum all)
Amp = tuple[str, str, str, int, str, int]  # match, metric, band, n, mean_abs_error, n_units


def planted(
    rel: list[Rel],
    amp: list[Amp],
    held_rel: Sequence[Rel] = (),
    held_amp: Sequence[Amp] = (),
) -> dict[str, bytes]:
    """The four inputs: the calibration half from ``rel`` and ``amp``, the held-out from the rest.
    Each reliability.csv also holds a row of another ball stratum, which must be ignored."""

    def rel_csv(rows: Sequence[Rel]) -> bytes:
        lines = ["match_id,metric,ball_stratum,variant,n,mean"]
        lines += [f"{m},{k},all,{v},{n},{mean}" for m, k, v, n, mean in rows]
        lines += [f"{m},{k},forward,{v},1,99.0" for m, k, v, _, _ in rows[:1]]
        return ("\n".join(lines) + "\n").encode("utf-8")

    def amp_csv(rows: Sequence[Amp]) -> bytes:
        lines = ["match_id,metric,band,n,mean_abs_error,n_units"]
        lines += [f"{m},{k},{b},{n},{e},{u}" for m, k, b, n, e, u in rows]
        return ("\n".join(lines) + "\n").encode("utf-8")

    return {
        "reliability.csv": rel_csv(rel),
        "amputation.csv": amp_csv(amp),
        "heldout/reliability.csv": rel_csv(held_rel),
        "heldout/amputation.csv": amp_csv(held_amp),
    }


def bands(match: str, metric: str, error: str, n: int, n_none: int, n_units: int) -> list[Amp]:
    return [
        (match, metric, "none", n_none, "0.0" if n_none else "", n_units),
        (match, metric, "all", n, error, n_units),
    ]


P = "pressure_index"


def test_an_empty_stratum_that_hides_a_shift() -> None:
    """V0: 10 units, 4 empty (0) and 6 at 0.5, mean 0.3; V1: the 4 empty and 4 at 0.6, mean 0.3.
    With them the shift is 0; without them, 0.6 - 0.5 = 0.1, outside an error of 0.05."""
    rel = [("1", P, "V0", 10, 0.3), ("1", P, "V1", 8, 0.3), ("1", P, "V2_0of0", 4, 0.0)]
    report = robustness.robustness_report(planted(rel, bands("1", P, "0.05", 8, 2, 8)))
    block = report["empty"][P]["matches"]["1"]  # type: ignore[index]
    assert (block["n1"], block["n_empty"], block["empty_share"]) == (8, 4, 0.5)
    assert block["shift"] == 0.0 and block["shift_without_empty"] == pytest.approx(0.1)
    assert block["outside_fill_error"] is False
    assert block["outside_fill_error_without_empty"] is True
    summary = report["empty"][P]["summary"]  # type: ignore[index]
    assert summary["calibration"]["outside_fill_error_without_empty"] == 1
    assert summary["heldout"]["matches"] == 0 and summary["all"]["n_empty"] == 4


def test_a_metric_with_no_empty_stratum() -> None:
    k = "nearest_rival_m"
    rel = [("1", k, "V0", 10, 3.0), ("1", k, "V1", 5, 2.5)]
    report = robustness.robustness_report(planted(rel, bands("1", k, "0.4", 5, 1, 5)))
    block = report["empty"][k]["matches"]["1"]  # type: ignore[index]
    assert (block["n_empty"], block["empty_share"]) == (0, 0.0)
    assert block["shift"] == -0.5 and block["shift_without_empty"] == -0.5
    assert block["outside_fill_error"] is True and block["outside_fill_error_without_empty"] is True


def test_a_pressure_empty_stratum_with_a_nonzero_mean_raises() -> None:
    rel = [("1", P, "V0", 10, 0.3), ("1", P, "V1", 8, 0.3), ("1", P, "V2_0of0", 4, 0.001)]
    with pytest.raises(ValueError, match="empty units' mean"):
        robustness.robustness_report(planted(rel, bands("1", P, "0.05", 8, 2, 8)))


def test_the_hidden_only_error_on_a_known_case() -> None:
    """10 units measured (n), 6 of them unhidden at 0: 0.2 * 10 / 4 = 0.5, not over the 12 V1
    units (``n_units``, skipped ones included: 0.2 * 12 / 6 = 0.4)."""
    k = "line_height_m"
    rel = [("1", k, "V0", 20, 10.0), ("1", k, "V1", 12, 10.45)]
    report = robustness.robustness_report(planted(rel, bands("1", k, "0.2", 10, 6, 12)))
    block = report["hidden"][k]["matches"]["1"]  # type: ignore[index]
    assert (block["n_all"], block["n_none"], block["fill_error"]) == (10, 6, 0.2)
    assert block["hidden_error"] == pytest.approx(0.5)
    assert block["outside_fill_error"] is True and block["outside_hidden_error"] is False


def test_a_rule_that_changes_at_the_boundary() -> None:
    """|shift| 0.5 against the official error 0.25 (outside) and the hidden-only 0.25 * 8 / 4 =
    0.5 (on it: not outside), so the rule goes from outside to inside in every match."""
    k = "line_reaction_m"
    rel = [("1", k, "V0", 20, 0.5), ("1", k, "V1", 8, 1.0)]
    rel_held = [("2", k, "V0", 20, 0.5), ("2", k, "V1", 8, 1.0)]
    files = planted(rel, bands("1", k, "0.25", 8, 4, 8), rel_held, bands("2", k, "0.25", 8, 4, 8))
    summary = robustness.robustness_report(files)["hidden"][k]["summary"]  # type: ignore[index]
    assert (summary["matches"], summary["outside_fill_error"], summary["outside_hidden_error"]) == (
        2, 2, 0,
    )  # fmt: skip
    assert summary["rule"] == "outside_every_match"
    assert summary["rule_hidden"] == "inside_every_match" and summary["rule_changes"] is True
    assert (summary["hidden_error_max"], summary["hidden_error_max_match"]) == (0.5, "1")
    assert (summary["margin_min"], summary["margin_max"], summary["range_margin"]) == (0, 0, 0)
    assert (summary["fill_error_max"], summary["abs_shift_min"]) == (0.25, 0.5)


def test_a_none_band_with_an_error_raises() -> None:
    k = "line_height_m"
    rel = [("1", k, "V0", 20, 10.0), ("1", k, "V1", 12, 10.45)]
    amp = [("1", k, "none", 6, "0.01", 12), ("1", k, "all", 10, "0.2", 12)]
    with pytest.raises(ValueError, match="band none has a nonzero error"):
        robustness.robustness_report(planted(rel, amp))


def test_an_empty_none_band_means_every_unit_was_hidden() -> None:
    k = "block_area_m2"
    rel = [("1", k, "V0", 20, 1800.0), ("1", k, "V1", 10, 900.0)]
    report = robustness.robustness_report(planted(rel, bands("1", k, "100.0", 9, 0, 10)))
    block = report["hidden"][k]["matches"]["1"]  # type: ignore[index]
    assert (block["n_none"], block["hidden_error"]) == (0, 100.0)


# --- the file and the command ---------------------------------------------------------------------


@pytest.fixture
def reports(tmp_path: Path) -> Path:
    rel = [("1", P, "V0", 10, 0.3), ("1", P, "V1", 8, 0.3), ("1", P, "V2_0of0", 4, 0.0)]
    (tmp_path / "heldout").mkdir()
    for name, content in planted(rel, bands("1", P, "0.05", 8, 2, 8)).items():
        (tmp_path / name).write_bytes(content)
    return tmp_path


def test_the_command_writes_checks_and_names_what_differs(
    reports: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = reports / robustness.REPORT_NAME
    args = ["robustness", "--reports-dir", str(reports)]
    assert cli.main([*args, "--check"]) == 1
    assert "robustness.json does not exist" in capsys.readouterr().out
    assert cli.main(args) == 0 and "wrote" in capsys.readouterr().out
    raw = path.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    assert json.loads(raw)["inputs"] == list(robustness.INPUTS)

    assert cli.main([*args, "--check"]) == 0
    out = capsys.readouterr().out
    assert "robustness: OK" in out and "verified:" in out and " 0 values" not in out

    edited = raw.replace(b'"empty_share": 0.5', b'"empty_share": 0.5000001', 1)
    assert edited != raw
    path.write_bytes(edited)
    assert cli.main([*args, "--check"]) == 1
    out = capsys.readouterr().out
    assert "robustness: FAILED" in out
    assert f"empty.{P}.matches.1.empty_share: file 0.5000001, code 0.5" in out
    assert path.read_bytes() == edited  # --check wrote nothing

    path.write_bytes(raw.replace(b"\n", b"\r\n"))
    assert cli.main([*args, "--check"]) == 1
    assert "carriage return" in capsys.readouterr().out


def test_a_missing_input_is_refused_and_nothing_is_written(
    reports: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (reports / "heldout" / "amputation.csv").unlink()
    assert cli.main(["robustness", "--reports-dir", str(reports)]) == 2
    assert "missing in" in capsys.readouterr().err
    assert not (reports / robustness.REPORT_NAME).exists()


def test_some_matches_outside_and_some_inside_is_mixed() -> None:
    """Match 1 shifts 0.5 against an error of 0.25 (outside), match 2 shifts 0.125 (inside); nobody
    unhidden, so the hidden-only error is the official one: mixed by both, no range margin."""
    k = "line_height_m"
    rel = [("1", k, "V0", 20, 10.0), ("1", k, "V1", 8, 10.5)]
    rel_held = [("2", k, "V0", 20, 10.0), ("2", k, "V1", 8, 10.125)]
    files = planted(rel, bands("1", k, "0.25", 8, 0, 8), rel_held, bands("2", k, "0.25", 8, 0, 8))
    summary = robustness.robustness_report(files)["hidden"][k]["summary"]  # type: ignore[index]
    assert (summary["matches"], summary["outside_fill_error"], summary["outside_hidden_error"]) == (
        2, 1, 1,
    )  # fmt: skip
    assert (summary["rule"], summary["rule_hidden"]) == ("mixed", "mixed")
    assert summary["rule_changes"] is False and summary["range_margin"] is None


# --- the committed file ---------------------------------------------------------------------------

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def test_the_committed_robustness_is_what_the_code_writes_from_the_committed_reports() -> None:
    files = {name: (REPORTS / name).read_bytes() for name in robustness.INPUTS}
    raw = (REPORTS / robustness.REPORT_NAME).read_bytes()
    result = robustness.check(files, raw)
    assert result.ok, result.problems
    assert result.values > 0 and b"\r" not in raw
    report = json.loads(raw)
    assert len(report["hidden"]) == 7
    for section in ("empty", "hidden"):
        for per in report[section].values():
            assert len(per["matches"]) == 20
    empty = report["empty"]
    assert empty[P]["summary"]["all"]["n_empty"] > 0
    assert all(per["summary"]["all"]["n_empty"] == 0 for k, per in empty.items() if k != P)
    # what the README says of it: no verdict of the table changes, pressure holds without empties
    inside = {P, "nearest_rival_m", "block_width_m"}
    for k, per in report["hidden"].items():
        s = per["summary"]
        assert s["rule_changes"] is False, k
        assert s["rule"] == ("inside_every_match" if k in inside else "outside_every_match"), k
        assert s["outside_hidden_error"] == s["outside_fill_error"] == (0 if k in inside else 20)
    for half in ("all", "calibration", "heldout"):
        s = empty[P]["summary"][half]
        assert s["outside_fill_error_without_empty"] == s["outside_fill_error"] == 0, half
