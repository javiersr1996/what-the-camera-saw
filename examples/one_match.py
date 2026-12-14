"""Line depth tagged on a real match: the README's snippet on the quick block's match.

Run it right after the README's quick block, from the clone:
``uv run python examples/one_match.py``. That block ingests match 1874553 and builds the base's
bronze and silver; this reads the match's silver frames, events and team periods through the
guarded door (``ac2fb.protocol.data``, the readers every ``ac2fb`` command reads through, so a
held-out match is refused), runs the README's "Use it on your data" snippet on them and prints the
tag of line depth (``line_height_m``): V0 (every reception), V1 (the receptions whose four line
players the camera saw throughout) and V2 (the receptions by how many of the four it saw
throughout). They are this match's rows of ``reports/reliability.csv``, rounded.
"""

from __future__ import annotations

from ac2fb.protocol import data
from ac2fb.reliability.long import long_table
from ac2fb.reliability.match import build_match
from ac2fb.reliability.metrics import LINE_SIZE, metric_units
from ac2fb.reliability.sensitivity import sensitivity

MATCH_ID = 1874553  # the match of the README's quick block
METRIC = "line_height_m"  # line depth: the mean depth of the last line's four players, metres


def metres(mean: float | None) -> str:
    return "n/a" if mean is None else f"{mean:.2f}"


def main() -> list[str]:
    ids = [MATCH_ID]
    frames = data.read_frames(ids)  # the base's silver, from $FTBASE_DATA_ROOT or data/
    events = data.read_events(ids)
    team_periods = data.read_dim("dim_team_period", ids)  # which way each team attacks
    match = build_match(MATCH_ID, frames, events, team_periods)
    metric, units = metric_units(match)[METRIC]  # one unit per reception
    tagged = sensitivity(metric, long_table(frames), units)[MATCH_ID]
    lines = [
        f"match {MATCH_ID}, {METRIC} (line depth, m)",
        f"V0 all receptions: n={tagged.v0.n} mean={metres(tagged.v0.mean)}",
        f"V1 seen whole: n={tagged.v1.n} mean={metres(tagged.v1.mean)}",
    ]
    # V2: k = how many of the line's four players the camera saw in the whole window
    for s in tagged.v2:
        lines.append(
            f"V2 {s.detected_players} of {LINE_SIZE} detected: n={s.n} mean={metres(s.mean)}"
        )
    return lines


if __name__ == "__main__":
    print("\n".join(main()))
