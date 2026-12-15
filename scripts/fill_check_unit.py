"""The video's fill check (rows 10 and 11): one unit of the amputation reference, as it ran.

    uv run python scripts/fill_check_unit.py           # writes reports/fill_check.json
    uv run python scripts/fill_check_unit.py --check   # recomputes and compares, writes nothing

The fill check is ``ac2fb amputation`` (``ac2fb.reliability.amputate``): in each unit the camera
saw whole it hides some of the metric's players, puts each on the straight line between its
detections before and after, and computes the metric again; ``reports/amputation.csv`` keeps
each match's errors. The video shows one unit as it ran: line depth at the page's second
reception (``reports/camera/camera.json``, ``second``: its back four all seen). ``amputate`` runs
over the match's line depth units as the command runs it (its seed, its draws, its order), with
its ``fill`` observed for the call (``src/`` is frozen, so nothing there changes), and the script
keeps what the fill did at that reception: the players hidden, the two detections each straight
line joins, where it puts each at the reception, and the line depth seen and filled. The run is
the reference's own only if it gives the match's mean absolute error of ``amputation.csv`` (band
``all``, to its six decimals); if not, or if the fill hid nobody there, nothing is written.
Positions are in the frame of the page's sidecar, the provider's x and y times its ``sign``, to
the centimetre. Needs the match's data, as ``ac2fb amputation`` does.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from ac2fb.reliability import amputate, metrics
from ac2fb.reliability.amputate import Ends
from ac2fb.reliability.match import load_with_long
from ac2fb.reliability.sensitivity import Metric, WindowFrames, window_frames
from ac2fb.reliability.table import cell

CAMERA = Path("reports") / "camera" / "camera.json"
AMPUTATION = Path("reports") / amputate.REPORT_NAME
OUT = Path("reports") / "fill_check.json"
METRIC = "line_height_m"  # the page's ``line`` unit

Call = tuple[WindowFrames, dict[int, Ends], WindowFrames]  # a window, its ends, the window filled


class Refused(ValueError):
    """The run is not the reference's, or the unit has nothing to show."""


@contextmanager
def observed(calls: list[Call]) -> Iterator[None]:
    """``amputate.fill`` records every call (the window, the ends, the result) while it lasts."""
    real = amputate.fill

    def fill(window: WindowFrames, ends: Mapping[int, Ends]) -> WindowFrames:
        filled = real(window, ends)
        calls.append((window, dict(ends), filled))
        return filled

    amputate.fill = fill
    try:
        yield
    finally:
        amputate.fill = real


def _xy(x: float, y: float, sign: int) -> list[float]:
    return [round(x * sign, 2), round(y * sign, 2)]


def unit(calls: Sequence[Call], metric: Metric, frame: int, sign: int) -> dict[str, Any]:
    """What the fill did in the unit read at ``frame``: refused if no unit is there or nobody
    was hidden in it."""
    found = [c for c in calls if c[0].window.frame_end == frame]
    if len(found) != 1:
        raise Refused(f"{len(found)} units of the fill check at frame {frame}, not one")
    window, ends, filled = found[0]
    if not ends:
        raise Refused(f"the fill check hid nobody at frame {frame}: nothing to show")
    seen, after = metric(window), metric(filled)
    assert seen is not None and after is not None, "amputate measured both"
    row = {int(p): i for i, p in enumerate(window.player_ids)}
    hidden = []
    for player, e in sorted(ends.items()):
        i = row[player]
        hidden.append(
            {
                "player": player,
                "seen_xy": _xy(window.x[i, -1], window.y[i, -1], sign),
                "filled_xy": _xy(filled.x[i, -1], filled.y[i, -1], sign),
                "before": {"frame": e.lo, "xy": _xy(e.lo_x, e.lo_y, sign)},
                "after": {"frame": e.hi, "xy": _xy(e.hi_x, e.hi_y, sign)},
            }
        )
    return {
        "frame": frame,
        "seen": {"value": round(seen.value, 6), "players": list(seen.player_ids)},
        "filled": {"value": round(after.value, 6), "players": list(after.player_ids)},
        "error": round(after.value - seen.value, 6),
        "hidden": hidden,
    }


def reference(path: Path, match_id: int, metric: str) -> dict[str, str]:
    """The row of ``amputation.csv`` for the match, the metric and band ``all``."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if (r["match_id"], r["metric"], r["band"]) == (str(match_id), metric, "all")
        ]
    if len(rows) != 1:
        raise Refused(f"{path.as_posix()}: {len(rows)} rows for match {match_id}, {metric}, all")
    return rows[0]


def same_run(errors: Sequence[float], row: Mapping[str, str]) -> dict[str, Any]:
    """The run's count and mean absolute error, refused unless they are the CSV row's."""
    mean = cell(float(np.mean(np.abs(errors)))) if errors else ""
    if (str(len(errors)), mean) != (row["n"], row["mean_abs_error"]):
        raise Refused(
            f"the run gives {len(errors)} units and a mean absolute error of {mean}; "
            f"amputation.csv says {row['n']} and {row['mean_abs_error']}: not the reference's run"
        )
    return {"units": len(errors), "mean_abs_error": float(mean)}


def build(root: Path) -> dict[str, Any]:
    """The sidecar, recomputed from the match's data."""
    page = json.loads((root / CAMERA).read_text(encoding="utf-8"))
    second, match_id = page["second"], int(page["match_id"])
    line = second["units"]["line"]
    if line["metric"] != METRIC or not line["v1"]:
        raise Refused("the page's second reception has no line depth unit seen whole")
    match, long = load_with_long(match_id)
    metric, windows = metrics.metric_units(match)[METRIC]
    rng = np.random.default_rng([amputate.SEED, match_id, metrics.METRICS.index(METRIC)])
    calls: list[Call] = []
    with observed(calls):
        run = amputate.amputate(
            match, window_frames(long), metric, windows, amputate.hiding(match), rng
        )
    checked = same_run(run.errors, reference(root / AMPUTATION, match_id, METRIC))
    found = unit(calls, metric, int(line["frame"]), int(second["sign"]))
    if (found["seen"]["players"], found["seen"]["value"]) != (line["player_ids"], line["value"]):
        raise Refused("the unit's back four or line depth is not the page's")
    return {
        "about": (
            "One unit of the fill check (ac2fb amputation) as it ran, drawn by the video on rows "
            "10 and 11: line depth at the page's second reception. hidden: the players the fill "
            "check hid there, where the camera saw each (seen_xy), where the straight line "
            "between its detections before and after puts it (filled_xy). seen, filled: line "
            "depth and its players, then error = filled minus seen, in metres. match: the run's "
            "units and mean absolute error, equal to reports/amputation.csv's. Positions are "
            "metres in the page's clip frame (the provider's x and y times sign). Written by "
            "scripts/fill_check_unit.py."
        ),
        "match_id": match_id,
        "metric": METRIC,
        "sign": int(second["sign"]),
        **found,
        "match": checked,
    }


def render(doc: Mapping[str, Any]) -> str:
    return json.dumps(doc, indent=1, ensure_ascii=False) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--check", action="store_true", help="recompute and compare, write nothing")
    args = parser.parse_args(argv)
    try:
        text = render(build(args.root))
    except Refused as exc:
        print(f"REFUSED {exc}")
        return 1
    path = args.root / OUT
    if args.check:
        committed = path.read_text(encoding="utf-8") if path.exists() else ""
        if committed != text:
            print(f"FAIL {OUT.as_posix()} differs from its recomputation")
            return 1
        print(f"fill_check_unit: OK ({OUT.as_posix()} equals its recomputation, {len(text)} bytes)")
        return 0
    path.write_bytes(text.encode("utf-8"))
    print(f"wrote {OUT.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
