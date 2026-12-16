# What the camera saw: a reliability tag for defensive metrics

**If you keep only what the camera saw, your block length describes the camera, not your team.** Broadcast tracking shows about half the player positions; SkillCorner fills in the rest. This entry tags seven metrics of Defensive Positioning with how much each changes on the moments the camera saw whole. Keep the fill-in; report the tag.

Video: https://youtu.be/lSOX9LbVrPc

## Why this problem

Defending happens away from the ball, where the camera sees least (Figure 1a): in the Cup's 20 A-League 2024/25 matches it saw 56% and 57% of player positions (per-match medians: my ten working matches, the ten held out).

## Try one match

One match, 96 MB, 9 s on a GitHub runner.

<!-- clean-clone:quick:start -->
```bash
git clone https://github.com/javiersr1996/what-the-camera-saw
cd what-the-camera-saw
uv sync --locked
uv run ftbase ingest --match 1874553
uv run ftbase bronze && uv run ftbase silver && uv run ac2fb layer2 --match 1874553 --reports-dir ../reports-quick
```
<!-- clean-clone:quick:end -->

## What I built

I built a reliability tag for seven metrics, each computed twice:

- **All moments**: every reception or defensive phase, **fill-in** (SkillCorner's estimates) kept.
- **Seen whole**: only moments where the camera saw the players that fix the value: pressure's rivals in range, the nearest rival, the back four (line depth, reaction), the block's end players. The carrier and the rest of the team go unchecked.

![Figure 1](reports/figures/fig1_layer2.svg)

[The page](https://javiersr1996.github.io/what-the-camera-saw/) draws two receptions.

**First, the fill-in can misplace a hidden player.** The fill check hides players the camera saw, refills them with a straight line and measures the error, averaged over all of a match's seen-whole moments: 0.8 to 1.4 m on line depth, at most 6 m on block length. Averaged only where it hid someone, it grows (line reaction's worst 0.58 m, its smallest shift 0.63), yet the table's verdicts hold. It tests only players the camera saw. SkillCorner's fill-in joins the next detection (after a gap over 20 s a player reappears a median 0.19 to 0.20 m from its filled position), so it reads the future: a model predicting from it sees part of its answer.

**Second, the selection.** The camera follows the ball, so it sees whole lines and blocks mostly near it: every defender in 2% to 3% of phases, the back four in 33% and 36% of receptions. A block seen whole must fit the frame, so filtering selects short blocks.

## Verdict

The table covers the 20 matches with the pre-registered definition; a stricter one needs the held-out data, which `ac2fb heldout read` opened once (`docs/heldout.md`).

|Metric|Seen whole minus all moments|Fill check's error (worst match)|Verdict|
|---|---|---|---|
|Pressure on the receiver|0.004 to 0.04 lower|0.05|holds up|
|Nearest rival|0.16 m nearer to 0.04 m farther|0.5 m|holds up|
|Line depth|7 to 14 m deeper|1.4 m|follows the camera|
|Line reaction|0.6 to 1.9 m larger|0.5 m|follows the camera|
|Block width|2.6 m narrower to 0.7 m wider|3.3 m|holds up, sign mixed|
|Block length|17 to 37 m shorter|6 m|mostly the camera|
|Block area|724 to 1,554 m² smaller|246 m²|mostly the camera|

A metric holds up when its shift stays inside the fill check's error in every match (nearest rival is nearer in 18 of 20). Outside in every match it follows the camera; when also rarely seen whole, mostly the camera. Pressure with no rival in range has nobody to check and counts as seen whole (16% to 33% of its seen-whole receptions); without them it holds up in all 20 matches.

With ball zone and set plays matched (`ac2fb situation`, exploratory, my 10 working matches), line depth's shift reverses and falls under 2 m, beyond its error in 4; block length stays 2 to 9 m shorter, beyond it in 8.

Stricter filters (`ac2fb strict`, exploratory, same matches): requiring the carrier too changes only nearest rival's verdict, outside in 2 matches. Requiring the whole defending team (3 to 23 phases a match) keeps the verdicts of line depth, block length and area; pressure, nearest rival and width lose theirs (8, 9 and 6 matches outside) and line reaction's shift fades (4).

## One question, killed

I asked one tactical question, its kill rule written first (`protocol/protocol.json`): does pressure reduce the ball's advance over the next 1.3 s? The effect was -0.19 sd, but pressed and free receptions already differed beforehand by 0.18 sd the other way, 95% of its size. My rule allowed half.

## What it means

Keep the fill-in; never report only what was seen. The strictest filter keeps at most 8% of receptions: I read it as a warning, not a replacement.

To compare teams (`ac2fb ranking`, exploratory, same matches): line depth's level moves but its order mostly holds (Spearman 0.90 across 12 teams, interval 0.78 to 0.94; 7 of 10 matches confirm it); seen whole, block length reorders the teams (Spearman 0.47; 2 of 10).

## Use it on your data

A metric is a function of a window of frames returning its value and its players (`ac2fb.reliability.sensitivity.Metric`):

```python
from ac2fb.reliability.long import long_table
from ac2fb.reliability.sensitivity import sensitivity

tagged = sensitivity(metric, long_table(frames), units)[match_id]
tagged.v0.mean, tagged.v1.mean
```

After the quick block, `uv run python examples/one_match.py` runs it; `examples/sensitivity.py`, a synthetic match.

## Reproduce

Needs [uv](https://docs.astral.sh/uv/), git, Python 3.13+ and ffmpeg. The full build (1.9 GB, about 3.5 min with data cached):

<!-- clean-clone:full:start -->
```bash
git clone https://github.com/javiersr1996/what-the-camera-saw
cd what-the-camera-saw
uv sync --locked
uv run ftbase ingest
uv run ftbase bronze && uv run ftbase silver && (set -e; for c in layer2 reliability amputation calibration situation strict ranking robustness; do uv run ac2fb $c; done)
```
<!-- clean-clone:full:end -->

`scripts/readme_check.py` checks these numbers.

## Provenance and license

Ingestion and conformed data come from [`ftbase`](https://github.com/javiersr1996/football-tracking-base), pinned at `v0.1.2` and extracted in October 2026 from my private *tracklab*, which only counted detected rows (`ftbase`'s `docs/provenance.md` lists each imported file). The reliability analysis was written here, for the Cup.

Code: MIT. Data: SkillCorner's open data (MIT); see `DATA_LICENSE.md`. Synthetic fixtures are used only for tests and produce no figure in this README.
