"""The pure parts of ``scripts/make_video.py``, without ffmpeg, the figures or the speech model.

The aligner on a fake list of words heard, built from the committed script with made-up times,
then one change at a time: a misread word, a filler, a long pause, numerals read as words, a
missing sentence (named). The minute: the trim, the hold, ``--speed-up`` at 5 % at most. The shot
timeline from the script table, the storyboard against it, every caption in two lines, and the
teleprompter saying the script's sentences. The panels drawn from a report show its numbers,
pinned here, so a report that changes fails a test: the reception's 7 defenders filled in and 4
seen (``camera.json``, ``clip.json``), the ladder's five means of line depth
(``reliability.csv``) and the 12 teams' two rankings with their Spearman (``ranking.json``);
a copy of a report with one value moved moves what is drawn. Last, the command: a recording
that does not exist is refused before a font is fetched or a panel drawn, and a tool that
fails is reported with its own stderr (the one test here that runs ffmpeg, on a file that is
not audio).
"""

from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import matplotlib
import matplotlib.text
import pytest
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import ImageChops

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "make_video.py"

_spec = importlib.util.spec_from_file_location("make_video", SCRIPT)
assert _spec is not None and _spec.loader is not None
mv: ModuleType = importlib.util.module_from_spec(_spec)
sys.modules["make_video"] = mv
_spec.loader.exec_module(mv)

ROWS = mv.rows_of((ROOT / "docs" / "video_script.md").read_text(encoding="utf-8"))
SENTENCES = [r.sentence for r in ROWS]
REPORTS = ROOT / "reports"
CAMERA = json.loads((ROOT / mv.CAMERA).read_text(encoding="utf-8"))
CLIP = json.loads((REPORTS / "clip" / "clip.json").read_text(encoding="utf-8"))
FILL_UNIT = json.loads((ROOT / mv.FILL_CHECK).read_text(encoding="utf-8"))


def heard(
    sentences: list[str], pause: float = 0.5, pauses: dict[int, float] | None = None
) -> tuple[list[mv.Word], list[float]]:
    """Words at 0.3 s each with 0.05 s between them, ``pause`` between sentences (or ``pauses``
    before a sentence, from 1), and the second each sentence starts at."""
    words, starts, t = [], [], 0.4
    for k, sentence in enumerate(sentences, 1):
        t += (pauses or {}).get(k, pause) if k > 1 else 0.0
        starts.append(round(t, 3))
        for word in sentence.split():
            words.append(mv.Word(word, t, t + 0.3))
            t += 0.35
    return words, starts


def starts_of(spans: list[mv.Span]) -> list[float]:
    return [round(s.start, 3) for s in spans]


# --- the aligner ---------------------------------------------------------------------------------


def test_the_script_read_verbatim_is_found_where_it_is_spoken() -> None:
    words, starts = heard(SENTENCES)
    spans = mv.align(words, SENTENCES)
    assert starts_of(spans) == starts
    assert all(s.heard == s.words for s in spans)
    assert spans[0].end == pytest.approx(words[len(SENTENCES[0].split()) - 1].end)


def test_a_misread_word_a_filler_and_a_long_pause_do_not_move_the_starts() -> None:
    # "defenders" read as "defendants" in sentence 3, "metres" as "meters" in 11, 14, 15.
    spoken = [s.replace("defenders", "defendants").replace("metres", "meters") for s in SENTENCES]
    words, starts = heard(spoken)
    assert starts_of(mv.align(words, SENTENCES)) == starts
    # Fillers: "um" before sentence 4 and "you know" inside sentence 18.
    spoken = list(SENTENCES)
    spoken[3] = "um " + spoken[3]
    assert "error." in spoken[17]
    spoken[17] = spoken[17].replace("error.", "error, you know.")
    words, starts = heard(spoken)
    expected = list(starts)
    expected[3] += 0.35  # the sentence starts at its own first word, after the filler
    assert starts_of(mv.align(words, SENTENCES)) == [round(s, 3) for s in expected]
    # A 4 s pause before sentence 7 and a 2.5 s one before 11.
    words, starts = heard(SENTENCES, pauses={7: 4.0, 11: 2.5})
    assert starts_of(mv.align(words, SENTENCES)) == starts
    assert starts[6] - starts[5] > 4.0


def test_numerals_read_as_words_match_the_script() -> None:
    assert mv.tokens_of("filled in 7 of these 11 defenders.") == mv.tokens_of(
        "filled in seven of these eleven defenders"
    )
    assert (
        mv.tokens_of("-0.19 and 0.18")
        == "minus zero point one nine and zero point one eight".split()
    )
    assert mv.tokens_of("17 to 37 metres") == "seventeen to thirty seven metres".split()
    assert mv.tokens_of("in 2% to 3% of") == "in two percent to three percent of".split()
    assert mv.tokens_of("SkillCorner's player-frames") == ["skillcorners", "player", "frames"]
    spoken = [
        s.replace("7 of these 11", "seven of these eleven")
        .replace("saw 4.", "saw four.")
        .replace("all 20", "all twenty")
        .replace("In 20", "In twenty")
        .replace("about 1 metre", "about one metre")
        .replace("at most 6", "at most six")
        .replace("17 to 37", "seventeen to thirty-seven")
        .replace("7 to 14", "seven to fourteen")
        .replace("for 7 defensive", "for seven defensive")
        .replace("2 to 9", "two to nine")
        .replace("under 2 metres", "under two metres")
        .replace("8 of 10 working", "eight of ten working")
        for s in SENTENCES
    ]
    assert not any(c.isdigit() for s in spoken for c in s)  # every numeral of the script is read
    words, starts = heard(spoken)
    spans = mv.align(words, SENTENCES)
    assert starts_of(spans) == starts
    assert all(s.heard == s.words for s in spans)


def test_a_skipped_word_is_tolerated_and_a_missing_sentence_is_named() -> None:
    spoken = list(SENTENCES)
    spoken[3] = spoken[3].replace("about half", "half")
    words, starts = heard(spoken)
    spans = mv.align(words, SENTENCES)
    assert starts_of(spans) == starts and spans[3].heard == spans[3].words - 1
    spoken = [s for k, s in enumerate(SENTENCES, 1) if k != 11]
    words, _ = heard(spoken)
    with pytest.raises(mv.NotFound) as caught:
        mv.align(words, SENTENCES)
    assert str(caught.value).startswith("sentence 11 not found in the recording")
    assert SENTENCES[10] in str(caught.value)


# --- the three minutes ---------------------------------------------------------------------------


def spans_lasting(voice: float) -> list[mv.Span]:
    """A span per sentence whose trimmed voice (lead, pad included) lasts ``voice`` seconds; the
    6th is the longest and the last the second longest."""
    n = len(SENTENCES)
    each = (voice - mv.LEAD - mv.PAD - (n - 1) * 0.5) / n
    spans, t = [], 1.0
    for k in range(1, n + 1):
        length = each + (1.0 if k == 6 else 0.5 if k == n else -1.5 / (n - 2))
        spans.append(mv.Span(t, t + length, 10, 10))
        t += length + 0.5
    return spans


def test_the_voice_is_trimmed_to_its_words_and_the_hold_added() -> None:
    spans = spans_lasting(55.0)
    timing = mv.fit(spans, SENTENCES)
    assert timing.trim_start == pytest.approx(spans[0].start - mv.LEAD)
    assert timing.trim_end == pytest.approx(spans[-1].end + mv.PAD)
    assert timing.factor == 1.0 and timing.voice == pytest.approx(55.0)
    assert timing.total == pytest.approx(55.0 + mv.TAIL)
    assert timing.clock(spans[0].start) == pytest.approx(mv.LEAD)
    # A recording that starts speaking at once cannot be trimmed before zero.
    early = [mv.Span(0.1, 3.0, 5, 5), *spans[1:]]
    assert mv.fit(early, SENTENCES).trim_start == 0.0


def test_three_minutes_pass_and_a_frame_more_fails_naming_the_longest() -> None:
    assert mv.LIMIT == 180.0  # the Cup's rule: a video of at most three minutes
    assert mv.fit(spans_lasting(180.0 - mv.TAIL), SENTENCES).total == pytest.approx(180.0)
    with pytest.raises(mv.TooLong) as caught:
        mv.fit(spans_lasting(180.0 - mv.TAIL + 0.1), SENTENCES)
    message = str(caught.value)
    assert "would last 180.1 s, over 180 s" in message and "--speed-up" in message
    lines = message.split("Longest sentences:\n")[1].splitlines()
    assert lines[0].startswith("  6:") and lines[1].startswith(f"  {len(SENTENCES)}:")
    assert SENTENCES[5] in lines[0]


def test_speed_up_is_off_by_default_and_gives_five_percent_at_most() -> None:
    spans = spans_lasting(180.0)  # 1.2 s over with the hold
    with pytest.raises(mv.TooLong):
        mv.fit(spans, SENTENCES)
    timing = mv.fit(spans, SENTENCES, speed_up=True)
    assert 1.0 < timing.factor <= mv.MAX_SPEED_UP
    assert timing.total == pytest.approx(180.0)
    assert timing.clock(timing.trim_end) == pytest.approx(timing.voice)
    # Under the limit the flag changes nothing; too far over, it is not enough and says so.
    assert mv.fit(spans_lasting(50.0), SENTENCES, speed_up=True).factor == 1.0
    with pytest.raises(mv.TooLong) as caught:
        mv.fit(spans_lasting(190.0), SENTENCES, speed_up=True)
    assert "even at 1.050 of tempo" in str(caught.value)


# --- the shots -----------------------------------------------------------------------------------


def test_the_committed_script_gives_a_planned_shot_per_row() -> None:
    assert [r.number for r in ROWS] == list(range(1, 27))
    shots = mv.planned(ROWS)
    assert [s.start for s in shots][:5] == [0, 7, 12, 18, 24]
    assert shots[-1].end == ROWS[-1].end + mv.TAIL <= mv.LIMIT
    assert all(s.end == t.start for s, t in zip(shots, shots[1:], strict=False))
    assert all(s.scene is mv.STORYBOARD[s.row.number] for s in shots)
    assert "7 of these 11" in shots[2].row.sentence


def test_the_shots_follow_the_voice() -> None:
    spans = spans_lasting(52.0)
    timing = mv.fit(spans, SENTENCES)
    shots = mv.voiced(ROWS, spans, timing)
    assert shots[0].start == 0.0
    assert [s.start for s in shots[1:]] == [pytest.approx(timing.clock(x.start)) for x in spans[1:]]
    assert shots[-1].end == pytest.approx(timing.total)


def test_a_broken_table_is_refused() -> None:
    text = (ROOT / "docs" / "video_script.md").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="row 3: time '0:12 - 0:18'"):
        mv.rows_of(text.replace("0:12 to 0:18", "0:12 - 0:18"))
    with pytest.raises(ValueError, match="row 2 ends at 12 s, row 3 starts at 13 s"):
        mv.rows_of(text.replace("| 0:12 to 0:18 |", "| 0:13 to 0:18 |"))
    with pytest.raises(ValueError, match="the storyboard"):
        mv.shots_of(ROWS[:-1], [r.start for r in ROWS[:-1]], 50.0)
    with pytest.raises(ValueError, match="increasing"):
        mv.shots_of(ROWS, [*range(len(ROWS) - 1), len(ROWS) - 2], 50.0)


def test_the_storyboard_is_consistent() -> None:
    """Every panel shot names a drawn panel; once resolved, every box lies inside the panel, every
    start box holds its end box and every mark lies inside its box."""
    drawn = mv.panels.draw_all(REPORTS)
    scenes = mv.resolve(mv.STORYBOARD, drawn)
    width, height = mv.panels.SIZE
    reception = mv.panels.CameraPlan(CAMERA).reception
    for number, scene in scenes.items():
        if scene.source == "card":
            assert scene.card and scene.box is None, number
        elif scene.source in mv.PLAN:
            assert scene.box is None and (not scene.card or number == 1), number
            assert mv.PLAN[scene.source] in mv.panels.FRAME_MODES, number
            if number > 2:  # rows 1 and 2: the claim, then on; test_row_1_sets_the_claim...
                assert scene.clip_from == reception, number  # each starts at the reception
            assert scene.clip_stop in (None, reception), number  # and freezes there, if it does
        elif scene.source in mv.FILL:
            assert scene.box is None and not scene.card, number
        else:
            assert scene.source in drawn and isinstance(scene.box, tuple), number
            left, top, right, bottom = scene.box
            assert 0 <= left < right <= width and 0 <= top < bottom <= height, number
            if scene.start is not None:
                assert scene.start[0] <= left and scene.start[1] <= top, number
                assert right <= scene.start[2] and bottom <= scene.start[3], number
            if scene.mark is not None:
                assert isinstance(scene.mark, tuple), number
                assert left <= scene.mark[0] < scene.mark[2] <= right, number
                assert top <= scene.mark[1] < scene.mark[3] <= bottom, number
    # The why, the tag, its code and its use are cards; the last one carries the
    # closing line (not spoken), the repository and names the data, in words only.
    assert all(mv.STORYBOARD[k].source == "card" for k in (6, 7, 13, 23, 26))
    last = [t for _, t in mv.STORYBOARD[26].card]
    closing = "Before trusting what the data says about the defence, ask what the camera saw."
    assert " ".join(last[:2]) == closing and closing not in SENTENCES
    assert any("github.com/javiersr1996/what-the-camera-saw" in t for t in last)
    assert any(t.startswith("Data: SkillCorner open data") for t in last)
    # The reception plays on row 2, frozen and counted on 3, and frozen again on 22.
    assert [mv.STORYBOARD[k].source for k in (2, 3, 22)] == [
        "camera",
        "camera_count",
        "camera_keep",
    ]
    assert mv.STORYBOARD[2].clip_stop is None
    assert mv.STORYBOARD[3].clip_stop == mv.STORYBOARD[22].clip_stop == reception


def font_path(name: str) -> Path:
    """The video's face when a render fetched it into build/fonts, else DejaVu Sans, which is
    wider than Chakra Petch and Roboto at the same size, so a width that passes here passes."""
    if name not in mv.FONTS:  # the code card's face ships with matplotlib
        return Path(mv.MONO)
    fetched = ROOT / "build" / "fonts" / mv.FONTS[name][0].rsplit("/", 1)[1]
    dejavu = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    stand_in = dejavu / ("DejaVuSans-Bold.ttf" if name == "heading" else "DejaVuSans.ttf")
    return fetched if fetched.exists() else stand_in


def face(name: str, size: int) -> mv.ImageFont.FreeTypeFont:
    return mv.font(font_path(name), size)


def bare_pictures() -> Any:
    """A ``Pictures`` with no font fetched and no figure drawn: the faces of ``font_path``, the
    camera plan, and every figure a blank panel of the stage's size, enough to draw any shot."""
    pictures = object.__new__(mv.Pictures)
    pictures.fonts = {name: font_path(name) for name in (*mv.FONTS, "mono")}
    pictures.plan = mv.panels.CameraPlan(CAMERA)
    pictures.fill = mv.panels.FillCheck(CAMERA, FILL_UNIT)
    pictures.size = (mv.STAGE[2] - mv.STAGE[0], mv.STAGE[3] - mv.STAGE[1])
    pictures.scenes = mv.STORYBOARD
    blank = mv.Image.new("RGB", pictures.size, mv.BG)
    pictures.fig = {s.source: (blank, 100) for s in mv.STORYBOARD.values()}
    pictures._cards, pictures._captions = {}, {}
    return pictures


def test_row_1_sets_the_claim_over_the_plan_in_motion_and_row_2_goes_on() -> None:
    """The video opens on the reception from above, not on a card: the claim, row 1's sentence
    word for word, over the plan with its right column empty, held on the clip's first frame and
    then moving; row 2 goes on from the second of the clip where row 1 ends, planned or voiced,
    and only row 2 has a caption, the claim being on screen."""
    one, two = mv.STORYBOARD[1], mv.STORYBOARD[2]
    assert one.source in mv.PLAN and mv.PLAN[one.source] == "bare"
    assert " ".join(text for _, text in one.card) == SENTENCES[0]
    assert two.source in mv.PLAN and two.clip_from is None and not two.card
    reception = mv.panels.CameraPlan(CAMERA).reception
    spans = spans_lasting(52.0)
    for shots in (mv.planned(ROWS), mv.voiced(ROWS, spans, mv.fit(spans, SENTENCES))):
        assert shots[0].clip_from == one.clip_from < 0  # a still first frame, then real time
        assert shots[1].clip_from == pytest.approx(shots[0].clip_from + shots[0].length)
        assert shots[2].clip_from == reception  # row 3 goes back to the reception
    pictures = bare_pictures()
    shots = mv.planned(ROWS)
    still, moving = (mv.compose(t, shots, pictures) for t in (0.0, shots[0].length - 0.5))
    assert ImageChops.difference(still, moving).getbbox() is not None
    # The claim in the text colour: no pixel of the dimmed plan is that bright.
    ink = int((mv.np.asarray(still.crop(mv.STAGE)).min(axis=2) >= min(mv.INK) - 8).sum())
    assert ink > 5000
    below = (0, mv.STAGE[3], mv.WIDTH, mv.HEIGHT)  # the caption's band, under the stage
    assert ImageChops.difference(still.crop(below), blank(below)).getbbox() is None
    caption = mv.compose(shots[1].start + 1.0, shots, pictures).crop(below)
    assert ImageChops.difference(caption, blank(below)).getbbox() is not None
    for k in (1, 5):  # the first shot, and one after a figure
        with pytest.raises(ValueError, match=f"row {k} goes on with the clip of no plan shot"):
            mv.shots_of(ROWS, [r.start for r in ROWS], 200.0, {**mv.STORYBOARD, k: two})


def blank(box: tuple[int, int, int, int]) -> mv.Image.Image:
    return mv.Image.new("RGB", (box[2] - box[0], box[3] - box[1]), mv.BG)


def test_every_caption_fits_in_two_lines_and_every_card_line_in_the_stage() -> None:
    body = face("body", mv.CAPTION_SIZE)
    for sentence in SENTENCES:
        assert 1 <= len(mv.wrap(sentence, body)) <= 2, sentence
    with pytest.raises(ValueError, match=r"needs \d lines"):
        mv.wrap(" ".join(SENTENCES[:3]), body)
    # Two lines are balanced: a caption one word too long for a line splits near its middle.
    words = "one two three four five six seven eight nine ten eleven twelve thirteen".split()
    width = round(body.getlength(" ".join(words[:-1])))
    first, second = mv.wrap(" ".join(words), body, width)
    assert abs(len(first.split()) - len(second.split())) <= 2
    stage = mv.STAGE[2] - mv.STAGE[0]
    for scene in mv.STORYBOARD.values():
        for style, text in scene.card:
            name, size, _ = mv.CARD_STYLE[style]
            assert size >= 28 and face(name, size).getlength(text) <= stage, text


def test_the_theme_is_named_in_the_margin_until_the_row_that_says_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ "Defensive Positioning" stands left of the stage from the first frame to row 6, whose
    sentence names the theme, on cards, the plan and figures alike; from row 7 it is gone. The
    label is what a frame gains over the same frame drawn without it."""
    assert "defensive positioning" in SENTENCES[mv.THEME_UNTIL - 1].lower()
    assert " ".join(mv.THEME).lower() == "defensive positioning"  # the label says it too
    shots = mv.planned(ROWS)
    sources = set()
    for shot in shots[: mv.THEME_UNTIL + 1]:
        labelled = bare_pictures().stage(shot, 1.0)
        with monkeypatch.context() as m:
            m.setattr(mv, "THEME_UNTIL", 0)
            plain = bare_pictures().stage(shot, 1.0)
        label = ImageChops.difference(labelled, plain).getbbox()
        if shot.row.number > mv.THEME_UNTIL:
            assert label is None, shot.row.number
            continue
        assert label is not None, shot.row.number
        assert label[2] <= mv.STAGE[0] and label[3] <= mv.STAGE[3], (shot.row.number, label)
        sources.add("plan" if shot.scene.source in mv.PLAN else shot.scene.source)
    assert {"card", "plan", "panel_a"} <= sources


def test_every_card_is_drawn_inside_the_stage() -> None:
    """Every shot with card lines draws them, none wider or taller than the stage: what the card
    adds to the frame lies inside the stage."""
    pictures = bare_pictures()
    for shot in mv.planned(ROWS):
        if not shot.scene.card:
            continue
        canvas = mv.Image.new("RGB", (mv.WIDTH, mv.HEIGHT), mv.BG)
        pictures._lines(canvas, shot.scene.card)
        left, top, right, bottom = ImageChops.difference(
            canvas, blank((0, 0, *canvas.size))
        ).getbbox()
        assert mv.STAGE[0] <= left and right <= mv.STAGE[2], shot.row.number
        assert mv.STAGE[1] <= top and bottom <= mv.STAGE[3], shot.row.number
    tall = (("title", "a line"),) * 8
    with pytest.raises(ValueError, match="card taller than the stage"):
        pictures._lines(mv.Image.new("RGB", (mv.WIDTH, mv.HEIGHT), mv.BG), tall)


def test_row_7_defines_line_depth_and_block_length_and_row_8_seen_whole() -> None:
    """The two metrics the results speak of are defined on row 7's card, in a line each that
    starts with the name the card's list gives them; row 8's bars say what seen whole means for
    line depth, all of the back four (``LINE_SIZE``), with no text of the panel over another."""
    card = mv.STORYBOARD[7].card
    named = " · ".join(text for style, text in card if style == "small").split(" · ")
    defined = [text.split(": ", 1) for style, text in card if style == "define"]
    assert [term for term, _ in defined] == ["line depth", "block length"]
    assert all(term in named and len(words.split()) >= 5 for term, words in defined)
    assert all(term in " ".join(SENTENCES[10:]) for term, _ in defined)  # said after row 7
    # checked by hand against ac2fb.reliability.metrics: x by the attack's sign, zero at the
    # halfway line (so not a distance to goal); block length's x extent, keeper included
    assert dict(defined) == {
        "line depth": "how deep in their own half the back four stand",
        "block length": "the defending team, end to end, keeper included",
    }
    ladder = mv.panels.draw_all(REPORTS)["ladder"].fig
    assert f"seen whole: the camera saw all {mv.panels.LINE_SIZE} of the back four" in shown(ladder)
    assert overlapping(ladder) == []


def overlapping(fig: Figure) -> list[tuple[str, str]]:
    """The pairs of texts of a drawn figure whose boxes overlap by more than a pixel."""
    canvas = mv.panels.FigureCanvasAgg(fig)
    with matplotlib.style.context("default"), matplotlib.rc_context(mv.panels.RC):
        canvas.draw()
        renderer = canvas.get_renderer()
        boxes = [
            (t.get_text(), t.get_window_extent(renderer))
            for t in fig.findobj(matplotlib.text.Text)
            if t.get_visible() and t.get_text().strip()
        ]
    return [
        (a, b)
        for k, (a, one) in enumerate(boxes)
        for b, two in boxes[k + 1 :]
        if min(one.x1, two.x1) - max(one.x0, two.x0) > 1
        and min(one.y1, two.y1) - max(one.y0, two.y0) > 1
    ]


def test_the_teleprompter_says_the_script() -> None:
    lines = (ROOT / "docs" / "voice_recording.md").read_text(encoding="utf-8").splitlines()
    spoken = [line[3:] for line in lines if line.startswith("## ")]
    assert len(spoken) == len(SENTENCES)
    for line, sentence in zip(spoken, SENTENCES, strict=True):
        assert mv.tokens_of(line) == mv.tokens_of(sentence), line
        assert not any(c.isdigit() for c in line), line  # numerals written as they are read


# --- the panels drawn from a report: their numbers, pinned ---------------------------------------


def shown(fig: Figure) -> list[str]:
    """Every text a figure shows, tick labels included, in drawing order."""
    return [
        t.get_text()
        for t in fig.findobj(matplotlib.text.Text)
        if t.get_visible() and t.get_text().strip()
    ]


def test_the_reception_counts_7_filled_in_and_4_seen_as_its_reports_say() -> None:
    """Rows 2, 3 and 22: the camera plan counts the reception's own flags; the counts are the
    sentence's 7 of 11 and 4, ``camera.json``'s key and ``clip.json``'s, and as many rings and
    discs are drawn as the counter says."""
    plan = mv.panels.CameraPlan(CAMERA)
    assert (plan.filled, plan.seen, plan.defenders) == (7, 4, 11)
    key = CLIP["key"]
    assert (key["defenders_extrapolated"], key["defenders_seen"], CLIP["n_defenders"]) == (7, 4, 11)
    assert plan.reception == key["index"] / CLIP["video"]["fps"] == 3.0
    assert "7 of these 11" in ROWS[2].sentence and ROWS[2].sentence.endswith("saw 4.")
    plan.draw(plan.reception, "count")
    assert len(plan.rings.get_offsets()) == 7 and len(plan.seen_dots.get_offsets()) == 4
    assert {"7", "filled in", "4", "seen", "of 11 defenders"} <= set(shown(plan.fig))
    assert "after the reception" not in shown(plan.fig)  # the clock is row 2's
    plan.draw(plan.reception + 2.5, "frame")
    assert "+2.5 s" in shown(plan.fig) and "7" not in shown(plan.fig)
    plan.draw(plan.reception + 2.5, "bare")  # under row 1's claim: the key and the side only
    assert shown(plan.fig) == ["camera side", "the camera's\nframe"]


def test_rows_10_and_11_draw_one_fill_check_unit_as_it_ran_step_by_step() -> None:
    """Row 10 plays one unit of the fill check (``reports/fill_check.json``) in the order its
    sentence says the steps: the back four seen; one hidden, his disc gone and a ghost where the
    camera saw him; the fill's straight line between his detections and the ring where it puts
    him; line depth measured again, and the error. Row 11 keeps the last step beside the error
    per match in its sentence's words. Every point lies in the view; a moved copy of the sidecar
    moves what is said."""
    assert [mv.STORYBOARD[k].source for k in (10, 11)] == ["fill_check", "fill_error"]
    sentence = SENTENCES[9]
    shares = (0.0, 0.32, 0.64, 0.85)  # hide, fill and measure are its words 7, 13 and 17 of 19
    assert [mv.fill_step(sentence, x) for x in shares] == list(mv.panels.FILL_STEPS)
    assert mv.fill_step(sentence, 0.31) == "seen" and mv.fill_step(sentence, 0.84) == "filled"
    with pytest.raises(ValueError, match="does not say 'measure' in order"):
        mv.fill_step(sentence.replace("measure", "gauge"), 0.5)
    fill = mv.panels.FillCheck(CAMERA, FILL_UNIT)
    (hidden,) = FILL_UNIT["hidden"]

    def dots() -> list[list[float]]:
        return mv.np.asarray(fill.seen_dots.get_offsets()).tolist()

    fill.draw_step("seen")
    assert hidden["seen_xy"] in dots() and "hidden" not in shown(fill.fig)
    assert "The fill check" in shown(fill.fig) and "1. hide a seen player" not in shown(fill.fig)
    fill.draw_step("hidden")
    assert hidden["seen_xy"] not in dots() and "hidden" in shown(fill.fig)
    assert "2. fill him back in" not in shown(fill.fig)
    fill.draw_step("filled")
    line, ring = fill.steps["filled"]
    assert list(line.get_xdata()) == [hidden["before"]["xy"][0], hidden["after"]["xy"][0]]
    assert mv.np.asarray(ring.get_offsets()).tolist() == [hidden["filled_xy"]]
    assert "3. measure the error" not in shown(fill.fig)
    fill.draw_step("measured")
    texts = shown(fill.fig)
    assert (FILL_UNIT["seen"]["value"], FILL_UNIT["filled"]["value"]) == (46.19, 45.155)
    assert {"46.2 → 45.2 m", "error 1.0 m", "3. measure the error"} <= set(texts)
    fill.draw_step("measured", summary=True)
    texts = shown(fill.fig)
    assert {"about 1 m", "at most 6 m", "this moment: 1.0 m"} <= set(texts)
    assert (
        "error 1.0 m" not in texts and "about 1 metre on line depth, at most 6 on" in SENTENCES[10]
    )
    (x0, x1), (y0, y1) = fill.view
    points = [
        *fill.seen_xy.values(),
        *fill.filled_xy.values(),
        hidden["seen_xy"],
        hidden["filled_xy"],
    ]
    assert all(x0 < x < x1 and y0 < y < y1 for x, y in points)
    moved = _moved(FILL_UNIT, lambda doc: doc["filled"].update(value=45.6))
    other = mv.panels.FillCheck(CAMERA, moved)
    other.draw_step("measured")
    assert {"46.2 → 45.6 m", "error 0.6 m"} <= set(shown(other.fig))
    # The shots draw these steps at their share of the sentence, and row 11 the summary.
    pictures, shots = bare_pictures(), mv.planned(ROWS)
    for k, share, step, summary in ((9, 0.7, "filled", False), (10, 0.5, "measured", True)):
        frame = pictures.stage(shots[k], share * shots[k].length).crop(mv.STAGE)
        drawn = mv.Image.fromarray(mv.panels.FillCheck(CAMERA, FILL_UNIT).draw_step(step, summary))
        assert ImageChops.difference(frame, drawn).getbbox() is None, k + 1


def test_a_fill_check_unit_that_is_not_the_page_s_is_refused() -> None:
    """The unit must be the page's second reception: its frame, its back four, and each hidden
    player where the page saw him."""

    def frame(doc: dict[str, Any]) -> None:
        doc["frame"] += 1

    def four(doc: dict[str, Any]) -> None:
        doc["seen"]["players"] = doc["seen"]["players"][::-1]

    def where(doc: dict[str, Any]) -> None:
        doc["hidden"][0]["seen_xy"][0] += 0.5

    for change, words in ((frame, "frame"), (four, "back four"), (where, "where the page saw")):
        with pytest.raises(ValueError, match=words):
            mv.panels.FillCheck(CAMERA, _moved(FILL_UNIT, change))


def _moved(doc: dict[str, Any], change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    copy: dict[str, Any] = json.loads(json.dumps(doc))
    change(copy)
    return copy


def test_a_reception_whose_flags_and_key_disagree_is_refused() -> None:
    def key_says_8(doc: dict[str, Any]) -> None:
        doc["key"]["defenders_extrapolated"] = 8

    def a_ring_seen(doc: dict[str, Any]) -> None:
        doc["entities"]["rivals"]["detected"][doc["key"]["index"]][1] = True

    for change in (key_says_8, a_ring_seen):
        with pytest.raises(ValueError, match="the key says"):
            mv.panels.CameraPlan(_moved(CAMERA, change))


LADDER = ["7.4 m", "9.8 m", "16.0 m", "21.4 m", "26.7 m"]  # line depth, 0 to 4 of 4 seen


def test_the_ladder_shows_line_depth_in_the_clip_match_as_reliability_csv_holds_it() -> None:
    """Row 8: the five V2 means of the clip's match (1874553), the V0 line and the V1 minus V0 tag,
    labelled as pinned here and drawn at the CSV's own values."""
    with (REPORTS / "reliability.csv").open(encoding="utf-8", newline="") as f:
        mine = {
            r["variant"]: float(r["mean"])
            for r in csv.DictReader(f)
            if (r["match_id"], r["metric"], r["ball_stratum"])
            == ("1874553", "line_height_m", "all")
        }
    assert CLIP["match_id"] == 1874553
    steps = [mine[f"V2_{k}of4"] for k in range(5)]
    assert [round(v, 2) for v in steps] == [7.39, 9.78, 16.02, 21.43, 26.73]  # one_match.py's
    drawn = mv.panels.draw_all(REPORTS)["ladder"]
    ax = drawn.axes["ladder"]
    assert [p.get_height() for p in ax.patches if isinstance(p, Rectangle)] == steps
    texts = shown(drawn.fig)
    assert [t for t in texts if t in LADDER] == LADDER == [f"{v:.1f} m" for v in steps]
    assert "all moments 16.7 m" in texts and f"{mine['V0']:.1f}" == "16.7"
    assert "+10.0 m" in texts and f"{mine['V1'] - mine['V0']:+.1f}" == "+10.0"
    assert "4 of 4\nseen whole" in texts and mine["V1"] == steps[-1]


def test_the_rankings_show_the_12_teams_and_the_two_spearman_of_ranking_json() -> None:
    """Row 19: per metric, a line per team from its rank on all moments to seen whole, the team's
    name at its left end, and the Spearman; the scope is the report's 10 working matches."""
    ranking = json.loads((REPORTS / "ranking.json").read_text(encoding="utf-8"))
    drawn = mv.panels.draw_all(REPORTS)["ranking"]
    texts = shown(drawn.fig)
    assert "Spearman 0.90" in texts and "Spearman 0.47" in texts
    assert "no team moves more than 2 places" in texts  # line depth; block length: 10
    assert "no team moves more than 10 places" in texts
    assert any(t.startswith("exploratory, 10 working matches") for t in texts)
    for metric, words in (("line_height_m", "Line depth"), ("block_length_m", "Block length")):
        report = ranking["metrics"][metric]
        assert f"Spearman {report['summary']['spearman']:.2f}" in texts and words in texts
        assert report["summary"]["matches"] == 10 and len(report["teams"]) == 12
        moves = max(abs(t["rank_move"]) for t in report["teams"].values())
        assert moves == report["summary"]["max_rank_move"]
        assert f"no team moves more than {moves:.0f} places" in texts
        ax = drawn.axes[metric]
        lines = {tuple(line.get_ydata()) for line in ax.get_lines()}
        assert lines == {(t["rank_v0"], t["rank_v1"]) for t in report["teams"].values()}
        names = {t.get_text(): t.get_position()[1] for t in ax.texts if t.get_position()[0] < 0}
        assert names == {club: t["rank_v0"] for club, t in report["teams"].items()}
    assert "compare teams" in ROWS[18].sentence and mv.STORYBOARD[19].source == "ranking"


def test_rows_14_to_17_show_their_numbers_large_as_the_sentence_says_them() -> None:
    """Each result sentence's numbers stand large on its shot: on the strips of rows 14 and 15,
    the least to the most shift of the 20 matches the strip plots, which way it goes; on the
    cards of rows 16 and 17, one big line. Read with "m" as "metres", each is in its sentence,
    whose numbers ``video_script_check`` holds to their sources."""
    drawn = mv.panels.draw_all(REPORTS)
    doc = json.loads((REPORTS / "figures" / "fig1_layer2.json").read_text(encoding="utf-8"))
    for row, (panel, key, big) in {
        14: ("line_height", "line_height_m", "7 to 14 m deeper"),
        15: ("block_length", "block_length_m", "17 to 37 m shorter"),
    }.items():
        assert mv.STORYBOARD[row].source == panel
        fig = drawn[panel].fig
        assert big in shown(fig) and overlapping(fig) == []
        (headline,) = [t for t in fig.findobj(matplotlib.text.Text) if t.get_text() == big]
        strip = drawn[panel].axes[key].get_window_extent()
        assert headline.get_window_extent().y0 > strip.y1  # above the strip, not over its marks
        assert big.replace(" m ", " metres ") in SENTENCES[row - 1]
        values = [
            p["value"]
            for s in doc["series"]
            if (s["panel"], s["match"]) == ("c", key) and s["kind"] == "match"
            for p in s["points"]
        ]
        assert len(values) == 20 and mv.panels.shift_words(key, values) == big
    situation = json.loads((REPORTS / "situation.json").read_text(encoding="utf-8"))
    for row, big, key in (
        (16, "under 2 m", "line_height_m"),
        (17, "2 to 9 m shorter", "block_length_m"),
    ):
        card = mv.STORYBOARD[row].card
        lines = [text for style, text in card if style == "big"]
        assert lines == [big] and big.replace(" m", " metres") in SENTENCES[row - 1]
        assert card[0][1].lower().startswith("ball zone and set plays matched")
        beyond = situation["metrics"][key]["summary"]["outside_fill_error"]
        assert card[-1][1].endswith(f"error in {beyond} of 10 working matches")
    assert "set plays matched" in SENTENCES[15] and "8 of 10 working matches" in SENTENCES[16]
    assert mv.CARD_STYLE["big"][1] == max(size for _, size, _ in mv.CARD_STYLE.values())
    with pytest.raises(ValueError, match="both ways"):
        mv.panels.shift_words("line_height_m", [7.2, -0.4, 13.9])
    assert mv.panels.shift_words("line_height_m", [-7.2, -13.9]) == "7 to 14 m higher"


def test_a_report_with_a_value_moved_moves_what_is_drawn(tmp_path: Path) -> None:
    """The pinned numbers above are read, not typed: a copy of the reports with one ladder mean
    and one Spearman moved draws the moved values, so the pinned tests would fail on it."""
    for name in ("figures/fig1_layer2.json", "clip/clip.json", "reliability.csv", "ranking.json"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPORTS / name, tmp_path / name)
    csv_path = tmp_path / "reliability.csv"
    text = csv_path.read_text(encoding="utf-8")
    row = "1874553,line_height_m,all,V2_2of4,107,16.017593,"
    assert text.count(row) == 1
    csv_path.write_text(text.replace(row, row.replace("16.017593", "17.017593")), encoding="utf-8")
    ranking = json.loads((tmp_path / "ranking.json").read_text(encoding="utf-8"))
    ranking["metrics"]["line_height_m"]["summary"]["spearman"] = 0.795105
    (tmp_path / "ranking.json").write_text(json.dumps(ranking), encoding="utf-8")
    fig1 = json.loads((tmp_path / "figures/fig1_layer2.json").read_text(encoding="utf-8"))
    strip = [
        s
        for s in fig1["series"]
        if (s["panel"], s["match"], s["kind"]) == ("c", "line_height_m", "match")
    ]
    strip[0]["points"][0]["value"] = 15.2  # one match's line depth shift, beyond the most
    (tmp_path / "figures/fig1_layer2.json").write_text(json.dumps(fig1), encoding="utf-8")
    drawn = mv.panels.draw_all(tmp_path)
    ladder, ranks = shown(drawn["ladder"].fig), shown(drawn["ranking"].fig)
    assert "17.0 m" in ladder and "16.0 m" not in ladder
    assert "Spearman 0.80" in ranks and "Spearman 0.90" not in ranks
    assert "7 to 15 m deeper" in shown(drawn["line_height"].fig)


# --- the command and the tools it runs ------------------------------------------------------------


def test_a_missing_recording_is_refused_before_anything_is_drawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With or without ``--words``, a ``--voice`` that does not exist stops the build at once,
    naming the file, with exit 2: no font is fetched, no panel is drawn, and faster-whisper is
    not blamed."""
    monkeypatch.setattr(mv.shutil, "which", lambda tool: f"/usr/bin/{tool}")

    def drawn(*args: object, **kwargs: object) -> None:
        raise AssertionError("the pictures were built before the recording was checked")

    monkeypatch.setattr(mv, "Pictures", drawn)
    missing = tmp_path / "memo.m4a"
    words = tmp_path / "words.json"
    words.write_text('{"words": []}', encoding="utf-8")
    for extra in ([], ["--words", str(words)]):
        assert mv.main(["--root", str(ROOT), "--voice", str(missing), *extra]) == 2
        out, err = capsys.readouterr()
        assert str(missing) in err and "faster-whisper" not in out + err


def test_a_tool_that_fails_is_reported_with_its_stderr(tmp_path: Path) -> None:
    """``run`` raises one error that carries the exit code and the tool's stderr, text or bytes;
    ``prepare_voice`` on a file that is not audio shows ffmpeg's own reason."""
    boom = "import sys; sys.stderr.write('boom: not a file'); sys.exit(3)"
    fake = [sys.executable, "-c", boom]
    for text in (True, False):
        with pytest.raises(RuntimeError, match="failed with 3") as caught:
            mv.run(fake, text=text)
        assert "boom: not a file" in str(caught.value)
    assert mv.run(fake[:2] + ["pass"]).returncode == 0
    garbage = tmp_path / "voice.m4a"
    garbage.write_bytes(b"not audio at all\n")
    with pytest.raises(RuntimeError, match="ffmpeg failed with") as caught:
        mv.prepare_voice(garbage, mv.Timing(0.0, 1.0, 1.0), tmp_path / "voice.wav")
    assert "Invalid data found when processing input" in str(caught.value)
