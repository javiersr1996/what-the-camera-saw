"""``scripts/fill_check_unit.py``: the one unit of the fill check the video draws (rows 10, 11).

The committed sidecar, ``reports/fill_check.json``, is held to the page's sidecar it draws on
(``reports/camera/camera.json``, ``second``) and to its own arithmetic: the straight line between
the two detections at the reception's frame, the back four after the fill and their mean, the
error. The pure parts refuse what they must: a run that is not ``amputation.csv``'s, a frame with
no unit or nobody hidden; the observer puts ``amputate.fill`` back. Recomputing it from the data
is ``-m realdata``.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from ac2fb.reliability import amputate
from ac2fb.reliability.amputate import Ends
from ac2fb.reliability.sensitivity import Reading, Window, WindowFrames

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "fill_check_unit", ROOT / "scripts" / "fill_check_unit.py"
)
assert _spec is not None and _spec.loader is not None
fcu: ModuleType = importlib.util.module_from_spec(_spec)
sys.modules["fill_check_unit"] = fcu
_spec.loader.exec_module(fcu)

DOC = json.loads((ROOT / fcu.OUT).read_text(encoding="utf-8"))
SECOND = json.loads((ROOT / fcu.CAMERA).read_text(encoding="utf-8"))["second"]


def test_the_unit_is_the_page_second_reception_line_as_the_page_draws_it() -> None:
    """Same match, frame, sign, back four and line depth as the page's second reception; each
    hidden player was seen there, at the position the page draws."""
    line = SECOND["units"]["line"]
    assert (DOC["metric"], DOC["frame"], DOC["sign"]) == ("line_height_m", line["frame"], -1)
    assert DOC["sign"] == SECOND["sign"] and DOC["frame"] == SECOND["key"]["frame"]
    assert (DOC["seen"]["players"], DOC["seen"]["value"]) == (line["player_ids"], line["value"])
    assert all(line["seen"]) and DOC["hidden"]
    k = SECOND["frames"].index(DOC["frame"])
    ids, xys = SECOND["entities"]["rivals"]["ids"], SECOND["entities"]["rivals"]["xy"][k]
    rivals = dict(zip(ids, xys, strict=True))
    for h in DOC["hidden"]:
        assert h["player"] in line["player_ids"] and h["seen_xy"] == rivals[h["player"]]
        assert SECOND["entities"]["rivals"]["detected"][k][
            SECOND["entities"]["rivals"]["ids"].index(h["player"])
        ]


def test_the_fill_its_back_four_and_its_error_add_up() -> None:
    """Each hidden player is on the straight line between its two detections, at the frame's
    share of the gap; after the fill the back four are the four outfield defenders nearest their
    goal (largest x), their mean x is the filled line depth, and the error is filled minus
    seen. Against a moved copy the same arithmetic fails."""

    def problems(doc: dict) -> list[str]:
        out = []
        k = SECOND["frames"].index(doc["frame"])
        ids = SECOND["entities"]["rivals"]["ids"]
        xy = {p: list(v) for p, v in zip(ids, SECOND["entities"]["rivals"]["xy"][k], strict=True)}
        for h in doc["hidden"]:
            b, a = h["before"], h["after"]
            w = (doc["frame"] - b["frame"]) / (a["frame"] - b["frame"])
            line = [b["xy"][j] + w * (a["xy"][j] - b["xy"][j]) for j in (0, 1)]
            if (
                not 0 < w < 1
                or max(abs(u - v) for u, v in zip(line, h["filled_xy"], strict=True)) > 0.01
            ):
                out.append(f"{h['player']} is not on its straight line")
            xy[h["player"]] = h["filled_xy"]
        keeper = SECOND["units"]["block"]["phase"]["keeper_id"]
        four = sorted((p for p in ids if p != keeper), key=lambda p: -xy[p][0])[:4]
        if sorted(four) != sorted(doc["filled"]["players"]):
            out.append("the filled back four are not the four deepest")
        mean = sum(xy[p][0] for p in four) / 4
        if abs(mean - doc["filled"]["value"]) > 0.005:
            out.append(f"filled line depth {doc['filled']['value']} is not their mean {mean}")
        if not math.isclose(doc["error"], doc["filled"]["value"] - doc["seen"]["value"]):
            out.append("error is not filled minus seen")
        return out

    assert problems(DOC) == []
    assert DOC["error"] == pytest.approx(-1.035) and DOC["match"]["units"] > 0
    moved = json.loads(json.dumps(DOC))
    moved["hidden"][0]["filled_xy"][0] += 3.0
    assert len(problems(moved)) == 3  # off its line, out of the back four's mean, the four
    moved = json.loads(json.dumps(DOC))
    moved["error"] = -1.2
    assert problems(moved) == ["error is not filled minus seen"]


def test_a_run_that_is_not_the_reference_is_refused() -> None:
    row = {"n": "3", "mean_abs_error": "0.5"}
    assert fcu.same_run([0.5, -0.5, 0.5], row) == {"units": 3, "mean_abs_error": 0.5}
    for errors in ([0.5, -0.5], [0.5, -0.5, 0.6]):
        with pytest.raises(fcu.Refused, match="not the reference's run"):
            fcu.same_run(errors, row)


def _window(frame: int, xs: list[float]) -> WindowFrames:
    n = len(xs)
    return WindowFrames(
        window=Window(1, frame, frame),
        frames=np.array([frame]),
        player_ids=np.arange(1, n + 1),
        team_ids=np.ones(n, dtype=np.int64),
        x=np.array(xs, dtype=float)[:, None],
        y=np.zeros((n, 1)),
        present=np.ones((n, 1), dtype=bool),
        detected=np.ones((n, 1), dtype=bool),
        gap_len=np.zeros((n, 1), dtype=np.int64),
    )


def test_the_unit_is_read_at_its_frame_and_refused_without_one_or_nobody_hidden() -> None:
    def deepest(w: WindowFrames) -> Reading:
        i = int(np.argmax(w.x[:, -1]))
        return Reading(float(w.x[i, -1]), (int(w.player_ids[i]),))

    ends = {2: Ends(90, 40.0, 1.0, 130, 20.0, 3.0)}
    calls = [
        (_window(100, [10.0, 50.0]), {}, _window(100, [10.0, 50.0])),
        (_window(110, [10.0, 50.0]), ends, _window(110, [10.0, 35.0])),
    ]
    found = fcu.unit(calls, deepest, 110, -1)
    assert found["seen"] == {"value": 50.0, "players": [2]}
    assert found["filled"] == {"value": 35.0, "players": [2]} and found["error"] == -15.0
    (h,) = found["hidden"]
    assert h["seen_xy"] == [-50.0, -0.0] and h["filled_xy"] == [-35.0, -0.0]
    assert h["before"] == {"frame": 90, "xy": [-40.0, -1.0]}
    assert h["after"] == {"frame": 130, "xy": [-20.0, -3.0]}
    with pytest.raises(fcu.Refused, match="hid nobody at frame 100"):
        fcu.unit(calls, deepest, 100, -1)
    with pytest.raises(fcu.Refused, match="0 units of the fill check at frame 120"):
        fcu.unit(calls, deepest, 120, -1)


def test_the_observer_records_the_fills_and_puts_fill_back() -> None:
    real = amputate.fill
    calls: list[fcu.Call] = []
    w = _window(5, [1.0])
    with pytest.raises(RuntimeError), fcu.observed(calls):
        assert amputate.fill is not real
        amputate.fill(w, {})
        raise RuntimeError("stop")
    assert amputate.fill is real and len(calls) == 1 and calls[0][0] is w


@pytest.mark.realdata
def test_the_sidecar_is_its_recomputation() -> None:
    assert fcu.render(fcu.build(ROOT)) == (ROOT / fcu.OUT).read_text(encoding="utf-8")
