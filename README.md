# What the camera saw: a reliability tag for defensive metrics

**If you keep only what the camera saw, your block length describes the camera, not your team.** Broadcast tracking shows about half the player positions; SkillCorner fills in the rest. This entry tags seven metrics of Defensive Positioning with how much each changes on the moments the camera saw whole. Keep the fill-in; report the tag.

## Why this problem

Defending happens away from the ball, where the camera sees least (Figure 1a): in the Cup's 20 A-League 2024/25 matches it saw 56% and 57% of player positions (per-match medians: my ten working matches, the ten held out). I asked how much of a defensive metric is the camera.

## Try it on one match

One match, 96 MB, 9 s on a GitHub runner with packages cached.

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

I built a reliability tag for seven metrics, each computed twice:

- **All moments**: every reception or defensive phase, **fill-in** (SkillCorner's estimates) kept.
- **Seen whole**: only moments where the camera saw the players that fix the value: pressure's rivals in range, the nearest rival, the back four (line depth, reaction), the block's end players. It does not check the carrier or the rest of the team.

The **tag** is the difference, read against the **fill check**'s error.

![Figure 1](reports/figures/fig1_layer2.svg)

[The page](https://javiersr1996.github.io/what-the-camera-saw/) draws two receptions.

**First, the fill-in can misplace a hidden player.** The fill check hides players the camera saw, refills them with a straight line and measures the error, averaged over all of a match's seen-whole moments, those where it hid nobody included: 0.8 to 1.4 m on line depth, at most 6 m on block length. It tests only players the camera saw.

**Second, the selection.** The camera follows the ball, so whole lines and blocks are seen mostly near it: the block in 2% to 3% of phases, the back four in 33% and 36% of receptions.

## The verdict per metric

The table covers the 20 matches with the pre-registered definition; its fill check's error is the worst match's.

|Metric|Seen whole minus all moments|Fill check's error|Verdict|
|---|---|---|---|
|Pressure on the receiver|0.004 to 0.04 lower|0.05|holds up|
|Nearest rival|0.16 m nearer to 0.04 m farther|0.5 m|holds up|
|Line depth|7 to 14 m deeper|1.4 m|follows the camera|
|Line reaction|0.6 to 1.9 m larger|0.5 m|follows the camera|
|Block width|2.6 m narrower to 0.7 m wider|3.3 m|holds up, sign mixed|
|Block length|17 to 37 m shorter|6 m|mostly the camera|
|Block area|724 to 1,554 m² smaller|246 m²|mostly the camera|

A metric holds up when its shift stays inside the fill check's error in every match (nearest rival is nearer in 18 of 20). It follows the camera when it is outside in every match, and is mostly the camera when also rarely seen whole.

Part of the shift is where the ball was: with ball zone and set plays matched (`ac2fb situation`, exploratory, my 10 working matches), line depth's shift exceeds its fill check error in 4 matches, block length's in 8.

The stricter the filter, the more it selects one situation (`ac2fb strict`, exploratory, same matches). Requiring the carrier too only moves nearest rival, outside its error in 2 matches. Requiring the whole defending team too (at most 8% of receptions kept) keeps the verdicts of line depth, block length and area; pressure, nearest rival and width lose theirs (8, 9 and 6 matches outside the error) and line reaction's shift fades (4).

## One question, killed by its own rule

I asked one tactical question, its kill rule written first (`protocol/protocol.json`): does pressure reduce the ball's advance over the next 1.3 s? The effect was -0.19 sd, but pressed and free receptions already differed before the reception by 0.18 sd the other way, 95% of its size. My rule allowed half at most, so it died.

## What it means

Keep the fill-in; never report only what was seen. Report each metric with its tag.

To compare teams (`ac2fb ranking`, exploratory, same matches), line depth works either way: it ranks the 12 teams almost alike (Spearman 0.90, interval 0.78 to 0.94), though its level shifts. Block compactness needs the fill-in: seen whole, block length confirms a match's order in 2 of 10 matches.

## Use it on your data

A metric is a function of a window of frames returning its value and the players it used (`ac2fb.reliability.sensitivity.Metric`). Plug in your own:

```python
from ac2fb.reliability.sensitivity import sensitivity

tagged = sensitivity(metric, long_table(frames), units)[match_id]
tagged.v0.mean, tagged.v1.mean  # all moments, seen whole
```

`examples/sensitivity.py` runs it on a synthetic match and, after the quick block, `uv run python examples/one_match.py` on that match.

## Reproduce

Needs [uv](https://docs.astral.sh/uv/), git, Python 3.13+ and ffmpeg; CI on Linux and macOS. The full build (1.9 GB, about 3 min with data cached):

<!-- clean-clone:full:start -->
```bash
git clone https://github.com/javiersr1996/what-the-camera-saw
cd what-the-camera-saw
uv sync --locked
uv run ftbase ingest
uv run ftbase bronze && uv run ftbase silver && uv run ac2fb layer2 && uv run ac2fb reliability && uv run ac2fb amputation && uv run ac2fb calibration && uv run ac2fb situation
```
<!-- clean-clone:full:end -->

`ac2fb` commands take `--check`; scripts check this README's and the video's numbers. The held-out opens only inside `ac2fb heldout read` (`docs/heldout.md`).

## Provenance and license

Ingestion and conformed data come from [`ftbase`](https://github.com/javiersr1996/football-tracking-base), my MIT pipeline, pinned at `v0.1.1`. I extracted it in October 2026 from my private repository *tracklab*, which only counted detected rows (`ftbase`'s `docs/provenance.md` lists each imported file). The reliability analysis was written here, for the Cup.

Code: MIT (`LICENSE.md`, `CITATION.cff`). Data: SkillCorner's open data (MIT); `reports/` holds derived numbers and two receptions under SkillCorner's licence (`DATA_LICENSE.md`). Synthetic fixtures are used only for tests and produce no figure in this README.
