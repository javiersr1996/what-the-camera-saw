"""The pure parts of ``scripts/make_video.py``, without ffmpeg, the figures or the speech model.

The aligner on a fake list of words heard, built from the committed script with made-up times,
then one change at a time: a misread word, a filler, a long pause, numerals read as words, a
missing sentence (named). The minute: the trim, the hold, ``--speed-up`` at 5 % at most. The shot
timeline from the script table, the storyboard against it, every caption in two lines, and the
teleprompter saying the script's sentences. Last, the command: a recording that does not exist
is refused before a font is fetched or a panel drawn, and a tool that fails is reported with its
own stderr (the one test here that runs ffmpeg, on a file that is not audio).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import matplotlib
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "make_video.py"

_spec = importlib.util.spec_from_file_location("make_video", SCRIPT)
assert _spec is not None and _spec.loader is not None
mv: ModuleType = importlib.util.module_from_spec(_spec)
sys.modules["make_video"] = mv
_spec.loader.exec_module(mv)

ROWS = mv.rows_of((ROOT / "docs" / "video_script.md").read_text(encoding="utf-8"))
SENTENCES = [r.sentence for r in ROWS]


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
    drawn = mv.panels.draw_all(ROOT / "reports" / "figures")
    scenes = mv.resolve(mv.STORYBOARD, drawn)
    width, height = mv.panels.SIZE
    for number, scene in scenes.items():
        if scene.source == "card":
            assert scene.card and scene.box is None, number
        elif scene.source == "clip":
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
    # The claim, the why, the tag, its code and its use are cards; the last one carries the
    # repository and names the data, in words only.
    assert all(mv.STORYBOARD[k].source == "card" for k in (1, 6, 7, 13, 22, 26))
    last = [t for _, t in mv.STORYBOARD[26].card]
    assert any("github.com/javiersr1996/what-the-camera-saw" in t for t in last)
    assert any(t.startswith("Data: SkillCorner open data") for t in last)


def face(name: str, size: int) -> mv.ImageFont.FreeTypeFont:
    """The video's face when a render fetched it into build/fonts, else DejaVu Sans, which is
    wider than Chakra Petch and Roboto at the same size, so a width that passes here passes."""
    if name not in mv.FONTS:  # the code card's face ships with matplotlib
        return mv.font(mv.MONO, size)
    fetched = ROOT / "build" / "fonts" / mv.FONTS[name][0].rsplit("/", 1)[1]
    dejavu = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    stand_in = dejavu / ("DejaVuSans-Bold.ttf" if name == "heading" else "DejaVuSans.ttf")
    return mv.font(fetched if fetched.exists() else stand_in, size)


def test_every_caption_fits_in_two_lines_and_every_card_line_in_the_stage() -> None:
    body = face("body", mv.CAPTION_SIZE)
    for sentence in SENTENCES:
        assert 1 <= len(mv.wrap(sentence, body)) <= 2, sentence
    with pytest.raises(ValueError, match=r"needs \d lines"):
        mv.wrap(" ".join(SENTENCES[:3]), body)
    stage = mv.STAGE[2] - mv.STAGE[0]
    for scene in mv.STORYBOARD.values():
        for style, text in scene.card:
            name, size, _ = mv.CARD_STYLE[style]
            assert size >= 28 and face(name, size).getlength(text) <= stage, text


def test_the_teleprompter_says_the_script() -> None:
    lines = (ROOT / "docs" / "voice_recording.md").read_text(encoding="utf-8").splitlines()
    spoken = [line[3:] for line in lines if line.startswith("## ")]
    assert len(spoken) == len(SENTENCES)
    for line, sentence in zip(spoken, SENTENCES, strict=True):
        assert mv.tokens_of(line) == mv.tokens_of(sentence), line
        assert not any(c.isdigit() for c in line), line  # numerals written as they are read


def test_the_team_comparison_card_says_what_ranking_json_holds() -> None:
    # row 23 speaks no number; its card's counts are the report's, on the calibration matches
    ranking = json.loads((ROOT / "reports" / "ranking.json").read_text(encoding="utf-8"))
    line, block = (ranking["metrics"][m]["summary"] for m in ("line_height_m", "block_length_m"))
    scope, small = mv.STORYBOARD[23].card[-3][1], mv.STORYBOARD[23].card[-1][1]
    assert f"line depth {line['v1_confirms_v0']} of {line['matches']}," in small
    assert small.endswith(f"block length {block['v1_confirms_v0']} of {block['matches']}")
    assert f"exploratory, my {block['matches']} working matches" in scope
    assert f"Spearman {line['spearman']:.2f} and {block['spearman']:.2f};" in scope
    assert "compare teams" in ROWS[22].sentence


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
