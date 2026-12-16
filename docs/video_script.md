# Video script

Published: https://youtu.be/lSOX9LbVrPc

The video of the entry, at most three minutes, in Javier's voice. It covers what was done, why
this problem, how it was solved, and ends on the implications and the open-source potential, as
the Cup's rules ask. One row per sentence: the time window at 150 words per minute, the shot, the
sentence as spoken, and for every number in it the artefact and key it comes from, in the `src`
syntax of `README.src.json`, one backticked citation per number, in order.
`scripts/video_script_check.py` counts the spoken words (at most 450), keeps the line below true
and checks every number of the Sentence column against its citation; the other columns are not
checked.

**391 spoken words, 156 s at 150 words per minute**; the margin to three minutes is for the
pauses between sentences and a slower narrator.

Rows 1 to 5, the problem; 6, why; 7 and 8, what; 9 to 13, how; 14 to 19, the results (16, 17 and
19, the same ball zone and the teams' ranking, on the calibration matches); 20 and 21, the one
question the entry killed; 22 and 23, the implications; 24 to 26, open source.

Shots: the reception is the one `reports/clip/clip.json` picks (match 1874553), drawn from above
by `scripts/video_panels.py` from the page's sidecar, `reports/camera/camera.json` (10 s at
10 fps, the reception at second 3.0); the rendered `reports/clip/clip.mp4` is no longer on
screen. The same script draws figure 1 again (`reports/figures/fig1_layer2.svg`, panels a to d),
the bars of row 8 and the slope charts of row 19. Numerals are read as words; `37` is "thirty-seven".

| # | Time | Shot | Sentence | Sources |
|---|---|---|---|---|
| 1 | 0:00 to 0:07 | The reception from above (`reports/camera/camera.json`), dimmed, the claim set large over it, aimed at the filter, not at the fill-in: the plan held 2 s on the clip's first frame, then in real time; no right column, no caption | If you keep only what the camera saw, your block length describes the camera, not your team. |  |
| 2 | 0:07 to 0:12 | The same plan goes on where row 1 left it, no longer dimmed: the camera's frame on the pitch follows the ball in real time; seen defenders are green discs, filled-in ones orange rings | Broadcast tracking comes from the TV picture, and the camera follows the ball. |  |
| 3 | 0:12 to 0:18 | The same plan frozen at the reception: 7 orange rings filled in, 4 green discs seen, of 11 defenders | At this reception SkillCorner filled in 7 of these 11 defenders; the camera saw 4. | `reports/clip/clip.json:key.defenders_extrapolated`, `reports/clip/clip.json:n_defenders`, `reports/clip/clip.json:key.defenders_seen` |
| 4 | 0:18 to 0:24 | Figure 1, panel a: detection falls with the distance to the ball | In 20 matches the camera saw about half the positions; the rest is filled in. | `protocol/split.json:calibration,heldout` |
| 5 | 0:24 to 0:28 | Figure 1, panel a, held | Defending happens away from the ball, where the camera sees least. |  |
| 6 | 0:28 to 0:36 | Typographic card: why this problem, the Cup's theme and the question | So for the Cup's theme, defensive positioning, I asked: how much of a defensive metric is the camera? |  |
| 7 | 0:36 to 0:42 | Typographic card: what was built, the seven metrics named, then line depth and block length defined in a line each, in the words of `ac2fb.reliability.metrics` | I built a reliability tag for 7 defensive metrics, from pressure on the receiver to block length. | `reports/camera/camera.json:match.rows` |
| 8 | 0:42 to 0:48 | Bars: line depth in match 1874553 by how many of the back four the camera saw, 0 to 4 of 4 (`reports/reliability.csv`); all moments dashed, seen whole green, the tag +10.0 m; under the title, what seen whole means here: the camera saw all 4 of the back four | It says how much a metric changes when you keep only the moments seen whole. |  |
| 9 | 0:48 to 0:55 | Typographic card: the first way to go wrong, the fill-in | Two things can go wrong. First, the fill-in can put a hidden player in the wrong place. |  |
| 10 | 0:55 to 1:03 | One unit of the fill check as it ran (`reports/fill_check.json`, written by `scripts/fill_check_unit.py`) on the page's second reception from above, closer in and frozen, each step as the sentence says it: the back four seen, their line depth dashed; one hidden, a grey ghost; the fill's straight line between his detections and the orange ring where it puts him; line depth measured again, 46.2 to 45.2 m, an error of 1.0 m | So I ran a fill check: hide players the camera did see, fill them back in, measure the error: |  |
| 11 | 1:03 to 1:08 | The same plan, every step shown, beside the fill check's mean absolute error per match on the moments seen whole: line depth about 1 m, block length at most 6 m | about 1 metre on line depth, at most 6 on block length. | `reports/figures/fig1_layer2.json:series.65.points.0.of.*(max)`, `reports/figures/fig1_layer2.json:series.91.points.0.of.*(max)` |
| 12 | 1:08 to 1:13 | Typographic card: the second way to go wrong, the selection | Second, the selection: whole lines and blocks are seen mostly near the ball. |  |
| 13 | 1:13 to 1:18 | Code card: the README's call to `sensitivity` and its two means for block length in the reception's match, as `reports/camera/camera.json` holds them (`match.rows`) | The code computes each metric twice, on all moments and on those seen whole. |  |
| 14 | 1:18 to 1:24 | Figure 1, panel c, the line depth strip, "7 to 14 m deeper" large above it (the least and most of its 20 matches); the panel's title says "seen whole minus all moments" and its grey band is the fill check's error | Seen whole, the back four sit 7 to 14 metres deeper than on all moments, | `reports/figures/fig1_layer2.json:series.63.points.0.of.*(min)`, `reports/figures/fig1_layer2.json:series.61.points.0.of.*(max)` |
| 15 | 1:24 to 1:29 | Figure 1, panel c, the block length strip, "17 to 37 m shorter" large above it | the block is 17 to 37 metres shorter, in all 20 matches. | `reports/figures/fig1_layer2.json:series.87.points.0.of.*(max)`, `reports/figures/fig1_layer2.json:series.87.points.0.of.*(min)`, `protocol/split.json:calibration,heldout` |
| 16 | 1:29 to 1:39 | Typographic card: ball zone and set plays matched, line depth: "The shift reverses", "under 2 m" large (`reports/situation.json`, the calibration matches) | Part of that is where the ball was. With the ball zone and set plays matched, the line's shift reverses and falls under 2 metres. | `reports/situation.json:metrics.line_height_m.summary.within_min` |
| 17 | 1:39 to 1:48 | Typographic card: ball zone and set plays matched, block length: "The shift shrinks but stays", "2 to 9 m shorter" large, beyond the fill check's error in 8 of 10 working matches (`reports/situation.json`, the calibration matches) | The block's shift shrinks but stays: 2 to 9 metres shorter, beyond the fill check's error in 8 of 10 working matches. | `reports/situation.json:metrics.block_length_m.summary.within_max`, `reports/situation.json:metrics.block_length_m.summary.within_min`, `reports/situation.json:metrics.block_length_m.summary.outside_fill_error`, `reports/situation.json:metrics.block_length_m.summary.matches` |
| 18 | 1:48 to 1:55 | Figure 1, panel c, the pressure and nearest rival strips: every match inside the fill check's band (`tests/test_claims.py` holds it) | Pressure and nearest rival move less than the fill check's error. By my pre-registered definition, both hold up. |  |
| 19 | 1:55 to 2:01 | Two slope charts of the 12 teams' rank on all moments and seen whole (`reports/ranking.json`, exploratory, 10 working matches): line depth, Spearman 0.90, beside block length, Spearman 0.47 | To compare teams, line depth mostly keeps its order; block length, seen whole, reorders them. |  |
| 20 | 2:01 to 2:08 | Typographic card: the one tactical question and its rule, written before the data | I also asked one question, with a kill rule written first: does pressure reduce the ball's advance? |  |
| 21 | 2:08 to 2:13 | Typographic card: what killed it | My own rule killed it: the ball's advance already differed before the reception. |  |
| 22 | 2:13 to 2:18 | The reception plan again, frozen, beside "For an analyst: Keep the fill-in. Don't filter it out." | What this means for an analyst: keep the fill-in, don't filter it out, |  |
| 23 | 2:18 to 2:21 | Typographic card: the recommendation, the tag | and report each metric with its tag. |  |
| 24 | 2:21 to 2:28 | Typographic card: open source, the licence and the two scripts that check the numbers | It is all open source under MIT, and a script checks the numbers you just heard. |  |
| 25 | 2:28 to 2:33 | Typographic card: the open-source potential, a metric is a function | A metric is just a function: plug in your own and get its tag. |  |
| 26 | 2:33 to 2:36 | Card: the closing line "Before trusting what the data says about the defence, ask what the camera saw." (shown, not spoken), then the call to action, the repo URL, "Code and protocol under MIT", "Presented by" and the author, the data's name | Clone it, run one match, tag your metrics. |  |
