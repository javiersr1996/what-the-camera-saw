# What the camera saw: a reliability tag for defensive metrics

**If you keep only what the camera saw, your block length describes the camera, not your team.** Broadcast tracking shows about half the player positions; SkillCorner fills in the rest. This entry tags seven metrics of Defensive Positioning with how much each changes on the moments the camera saw whole. Keep the fill-in; report the tag.

## Why this problem

Defending happens away from the ball, where the camera sees least (Figure 1a): in the Cup's 20 A-League 2024/25 matches it saw 56% and 57% of the player positions (per-match medians: my ten working matches, the ten held out). I wanted to know how much of a defensive metric is the camera.

## Try it on one match

One match, 96 MB of SkillCorner data, 9 s on a GitHub runner with packages cached.

<!-- clean-clone:quick:start -->
```bash
git clone https://github.com/javiersr1996/what-the-camera-saw
cd what-the-camera-saw
uv sync --locked
uv run ftbase ingest --match 1874553
uv run ftbase bronze && uv run ftbase silver && uv run ac2fb layer2 --match 1874553 --reports-dir ../reports-quick
```
<!-- clean-clone:quick:end -->

## What I built, and how

A reliability tag for seven metrics, per reception (pressure on the receiver, nearest rival, line depth, line reaction to the ball) or per defensive phase (block width, length and area). The code computes each twice: on all moments, fill-in kept, and on moments seen whole (the camera saw every player the metric uses).

![Figure 1](reports/figures/fig1_layer2.svg)

*Figure 1, per match: (a) positions seen by distance to the ball, (b) filled frames by gap length, (c) seen whole minus all moments, (d) the fill check's error.*

[The page](https://javiersr1996.github.io/what-the-camera-saw/) draws two receptions inside the camera's frame.

**First, the fill-in can misplace a hidden player.** The fill check hides players the camera saw, refills them with a straight line and measures the error: 0.8 to 1.4 m per match on line depth, at most 6 m on block length. Its limit: it only tests players the camera did see. SkillCorner's fill-in joins the next detection: after a gap over 20 s a player reappears a median 0.19 to 0.20 m from its filled position, one step between detections (0.20 m). So it reads the future: a model predicting from filled positions sees part of its answer.

**Second, the selection.** The camera follows the ball, so whole lines and blocks are seen mostly near it. The whole block was seen in 2% to 3% of phases, the back four in 33% and 36% of receptions.

## The verdict per metric

Over the 20 matches; fill check's error: worst match. Same ball zone: the shift left with ball zone and set plays matched (`reports/situation.json`, exploratory):

|Metric|Seen whole minus all moments|Same ball zone (my 10)|Fill check's error|Verdict|
|---|---|---|---|---|
|Pressure on the receiver|0.004 to 0.04 lower|0.003 to 0.02 lower|0.05|holds up|
|Nearest rival|0.16 m nearer to 0.04 m farther|0.14 m nearer to 0.03 m farther|0.5 m|holds up|
|Line depth|7 to 14 m deeper|0.2 to 2.0 m less deep|1.4 m|follows the camera|
|Line reaction|0.6 to 1.9 m larger|0.1 to 0.6 m larger|0.5 m|follows the camera|
|Block width|2.6 m narrower to 0.7 m wider|1.7 m narrower to 1.0 m wider|3.3 m|holds up, sign mixed|
|Block length|17 to 37 m shorter|2 to 9 m shorter|6 m|mostly the camera|
|Block area|724 to 1,554 m² smaller|65 to 336 m² smaller|246 m²|mostly the camera|

Holds up: inside the fill check's error in every match (nearest rival nearer in 9 of 10). Follows the camera: outside it in every match. Mostly the camera: outside it, and rarely seen whole.

Line depth's shift is mostly where the ball was: what remains exceeds each match's fill check error in 4 of 10; block length's in 8, area's in 6.

## One question, killed by its own rule

I asked one tactical question, its kill rule written first (`protocol/protocol.json`): does pressure reduce the ball's advance over the next 1.3 s? The effect (-0.19 sd, 8 of 10 matches) was 95% there before the reception (0.18 sd); my rule required half at most, so it died.

## What it means

Keep the fill-in; never report only what was seen. Tag each metric with how much it changes when seen whole. With only what was seen, compare at the same ball zone: it mostly fixes line depth, the block partly.

## Use it on your data

A metric is a function of a window of frames returning its value and the players it used (`ac2fb.reliability.sensitivity.Metric`); plug in your own and `sensitivity` tags it:

```python
from ac2fb.reliability.long import long_table
from ac2fb.reliability.match import build_match
from ac2fb.reliability.metrics import metric_units
from ac2fb.reliability.sensitivity import sensitivity

match = build_match(match_id, frames, events, team_periods)  # ftbase's silver tables
metric, units = metric_units(match)["line_height_m"]  # line depth
tagged = sensitivity(metric, long_table(frames), units)[match_id]
tagged.v0.mean, tagged.v1.mean, [(s.detected_players, s.n, s.mean) for s in tagged.v2]
```

`examples/sensitivity.py` runs this on a synthetic match; `CONTRIBUTING.md`, how to propose a metric.

## Reproduce

Needs [uv](https://docs.astral.sh/uv/), git, Python 3.13+ and ffmpeg; CI on Linux and macOS. The full build (1.9 GB, about 3.5 min with data cached):

<!-- clean-clone:full:start -->
```bash
git clone https://github.com/javiersr1996/what-the-camera-saw
cd what-the-camera-saw
uv sync --locked
uv run ftbase ingest
uv run ftbase bronze && uv run ftbase silver && uv run ac2fb layer2 && uv run ac2fb reliability && uv run ac2fb amputation && uv run ac2fb calibration && uv run ac2fb situation
```
<!-- clean-clone:full:end -->

`ac2fb` commands take `--check`; scripts check the numbers here and in the video against `reports/`. The held-out opens only inside `ac2fb heldout read` (`docs/heldout.md`).

## Provenance and license

Ingestion and conformed data come from [`ftbase`](https://github.com/javiersr1996/football-tracking-base), my MIT pipeline, pinned at `v0.1.0`, extracted in October 2026 from my private repository *tracklab*, which measured the proportion of detected rows; everything here was written for the Cup.

Code: MIT (`LICENSE.md`, `CITATION.cff`). Data: SkillCorner's open data (MIT per `ftbase`'s manifest); `reports/` holds only derived numbers and two receptions, an excerpt redistributed with SkillCorner's licence (`DATA_LICENSE.md`). Synthetic fixtures are used only for tests and produce no figure in this README.
