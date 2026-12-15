"""The panels of the video, drawn at the stage's size in large type from the repository's files.

The committed figures are drawn for a page: at 1080p their 8 pt labels are 20 px tall and one
panel fills half the frame. Each shot of the video gets its own panel at the stage's size
(15.2 x 8.55 in, 100 px per inch) with 22 pt type: the same values, read from
``reports/figures/*.json`` (the contract of the figures, every plotted value with its source),
the same markers and wording, and no neighbour cut at an edge; a strip of one metric can carry its
shift in large type above it, the least to the most of its matches. The theme is the video's: a
near-black ground, light text, neon green for the calibration half and orange for the held-out
half (circles and squares as in the figures; the two keep a clear lightness gap under a
deuteranopia simulation, which green and the palette's light orange do not).

Four panels have no committed figure and read a report: the clip's reception from above with
the camera's frame (``reports/camera/camera.json``, the companion page's sidecar), one unit of
the fill check on the page's second reception (``reports/fill_check.json``), line depth in the
clip's match by how many of the back four the camera saw (``reports/reliability.csv``) and the
teams' two rankings (``reports/ranking.json``). The committed SVGs are not touched.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import matplotlib
import matplotlib.style
import numpy as np
from matplotlib import font_manager, patheffects
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as Outline

from ac2fb import figures
from ac2fb.figures import CAL, HELD, MARKER, STYLE
from ac2fb.reliability.metrics import LINE_SIZE

SIZE = (15.2, 8.55)  # inches: the stage of the video at 100 px per inch
BG, PANEL = "#0B0F0D", "#0A0E0C"
TEXT, MUTED, FAINT = "#DDE5DF", "#AAB7AF", "#7D8C83"
AXES = "#5F6E65"
GREEN, ORANGE = "#32FE6B", "#FF8A3D"
COLOUR = {CAL: GREEN, HELD: ORANGE}
HEADING = "Chakra Petch"  # the heading face when its files are given; DejaVu Sans otherwise
RC: dict[str, Any] = {
    "font.family": ["DejaVu Sans"],
    "font.size": 22,
    "axes.titlesize": 24,
    "axes.titleweight": "bold",
    "xtick.labelsize": 22,
    "ytick.labelsize": 22,
    "axes.edgecolor": AXES,
    "axes.linewidth": 1.2,
    "axes.unicode_minus": False,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "xtick.color": AXES,
    "ytick.color": AXES,
    "xtick.labelcolor": TEXT,
    "ytick.labelcolor": TEXT,
    "legend.labelcolor": TEXT,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
}
Box = tuple[float, float, float, float]  # left, top, right, bottom, inches from the top left


@dataclass(frozen=True)
class Drawn:
    """A panel and the axes a window of the video can name."""

    fig: Figure
    axes: dict[str, Axes]

    def window(
        self,
        name: str,
        x: tuple[float, float],
        y: tuple[float, float],
        pad: Box = (0.0, 0.0, 0.0, 0.0),
    ) -> Box:
        """The data rectangle of axes ``name`` as inches from the top left, padded outwards."""
        points = self.axes[name].transData.transform([(x[0], y[0]), (x[1], y[1])]) / self.fig.dpi
        (x0, y0), (x1, y1) = points.tolist()
        height = float(self.fig.get_figheight())
        return x0 - pad[0], height - y1 - pad[1], x1 + pad[2], height - y0 + pad[3]

    def save(self, path: Path, dpi: int) -> None:
        with matplotlib.style.context("default"), matplotlib.rc_context(cast("Any", RC)):
            self.fig.savefig(path, dpi=dpi)


def _axes(fig: Figure, left: float, bottom: float, width: float, height: float) -> Axes:
    """An axes at a place in inches from the lower left corner, as ``ac2fb.figures`` places them."""
    w, h = fig.get_size_inches()
    ax = fig.add_axes((left / w, bottom / h, width / w, height / h))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=6, width=1.2, color=AXES, labelcolor=TEXT, pad=8)
    return ax


def _text(fig: Figure, x: float, y: float, s: str, **kw: Any) -> None:
    w, h = fig.get_size_inches()
    kw.setdefault("color", TEXT)
    fig.text(x / w, y / h, s, **kw)


def _series(doc: Mapping[str, Any], panel: str) -> list[dict[str, Any]]:
    return [s for s in doc["series"] if s["panel"] == panel]


def panel_a(doc: Mapping[str, Any]) -> Drawn:
    """Figure 1, panel a: detection by distance to the ball, a line per match, medians thick."""
    fig = Figure(figsize=SIZE)
    ax = _axes(fig, 1.9, 1.45, 12.7, 6.1)
    index = {name: i for i, (_, name) in enumerate(figures.BINS)}
    for s in _series(doc, "a"):
        med, g = s["kind"] == "median", s["group"]
        ax.plot(
            [index[p["x"]] for p in s["points"]],
            [p["value"] for p in s["points"]],
            color=COLOUR[g],
            ls=STYLE[g] if med else "-",
            lw=5 if med else 1.8,
            alpha=1.0 if med else 0.5,
            marker=MARKER[g] if med else None,
            ms=12,
            zorder=3 if med else 2,
        )
    ax.set_xticks(range(len(figures.BINS)), [name for _, name in figures.BINS])
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("distance of the player to the ball (m)")
    ax.set_ylabel("share of player-frames detected")
    ax.set_title("The camera loses the players far from the ball", loc="left", pad=16)
    key = [
        Line2D([], [], color=COLOUR[g], ls=STYLE[g], lw=5, marker=MARKER[g], ms=12, label=label)
        for g, label in ((CAL, doc["labels"][0]["text"]), (HELD, doc["labels"][1]["text"]))
    ]
    key.append(Line2D([], [], color=MUTED, lw=1.8, alpha=0.8, label="thin: one match"))
    ax.legend(handles=key, loc="upper right", frameon=False, handlelength=2.2)
    return Drawn(fig, {"a": ax})


# The words of a shift, as the script says it: (when every match is above zero, when below).
SHIFT = {"line_height_m": ("deeper", "higher"), "block_length_m": ("longer", "shorter")}


def shift_words(key: str, values: Sequence[float]) -> str:
    """The least to the most shift of the matches, in whole metres, and which way it goes:
    "7 to 14 m deeper". Refused when the matches do not all go the same way."""
    if all(v > 0 for v in values):
        word = SHIFT[key][0]
    elif all(v < 0 for v in values):
        word = SHIFT[key][1]
    else:
        raise ValueError(f"{key}: the matches shift both ways, no single headline")
    size = [abs(v) for v in values]
    return f"{min(size):.0f} to {max(size):.0f} m {word}"


def strips(doc: Mapping[str, Any], keys: Sequence[str], headline: bool = False) -> Drawn:
    """Figure 1, panel c, the strips of ``keys``: V1 minus V0 per match, calibration above, over a
    grey band of panel d's fill-in error (amputation), from 0 to its worst match of the split.
    With ``headline`` (one key), the shift of its matches in large type above the strip."""
    fig = Figure(figsize=SIZE)
    names = dict(figures.METRICS)
    height, gap = 2.0, 1.2  # the strip, then its tick labels
    total = len(keys) * height + (len(keys) - 1) * gap
    head, foot = 2.3, 0.5  # the four title lines above the strips; the last tick labels below
    top = SIZE[1] - head - (SIZE[1] - head - foot - total) / 2  # centred between the two
    _text(fig, 0.7, SIZE[1] - 0.7, "Seen whole minus all moments, per match", weight="bold")
    # The definition the sentence leans on, in the text colour (24 pt here is 33 px on screen).
    _text(
        fig,
        0.7,
        SIZE[1] - 1.2,
        "seen whole: every player of the metric seen · all moments: the fill-in kept",
        fontsize=24,
    )
    for line, words in enumerate(
        (
            "metric's own unit · grey band: the fill check's mean absolute error, worst match",
            "upper strip: calibration, lower strip: held-out, tick: median, line: no change",
        )
    ):
        _text(fig, 0.7, SIZE[1] - 1.65 - 0.45 * line, words, fontsize=24, color=MUTED)
    axes = {}
    for i, key in enumerate(keys):
        bottom = top - height - i * (height + gap)
        ax = _axes(fig, 4.7, bottom, 10.0, height)
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
        ax.set_ylim(-0.5, 0.5)
        mine = [s for s in _series(doc, "c") if s["match"] == key]
        values = [p["value"] for s in mine for p in s["points"]]
        error = {  # panel d: each match's mean absolute amputation error, its worst per split
            s["group"]: max(p["value"] for p in s["points"])
            for s in _series(doc, "d")
            if s["match"] == key and s["kind"] == "match"
        }
        for g, (low, high) in ((CAL, (0.5, 1.0)), (HELD, (0.0, 0.5))):
            ax.axvspan(-error[g], error[g], low, high, color=TEXT, alpha=0.16, lw=0, zorder=0)
        ax.axvline(0, color=MUTED, lw=1.5, zorder=1)
        ax.set_xlim(*figures._strip_xlim([*values, *error.values(), *(-e for e in error.values())]))
        ax.ticklabel_format(useOffset=False, style="plain", axis="x")
        for s in mine:
            g, y = s["group"], 0.2 if s["group"] == CAL else -0.2
            xs = [p["value"] for p in s["points"]]
            if s["kind"] == "median":
                ax.plot(xs, [y], ls="", marker="|", ms=50, mew=6, c=COLOUR[g], zorder=3)
            else:
                ax.plot(
                    xs,
                    [y] * len(xs),
                    ls="",
                    marker=MARKER[g],
                    ms=13,
                    c=COLOUR[g],
                    mec=BG,
                    mew=1.0,
                    alpha=0.9,
                    zorder=2,
                )
        _text(fig, 4.4, bottom + height / 2, names[key], ha="right", va="center", fontsize=26)
        if headline:
            matches = [p["value"] for s in mine if s["kind"] != "median" for p in s["points"]]
            words = shift_words(key, matches)
            _text(fig, 9.7, top + 0.45, words, ha="center", fontsize=72, weight="bold")
        axes[key] = ax
    return Drawn(fig, axes)


LADDER = "line_height_m"  # the metric of the ladder: line depth, its V2 rows by players seen
LABEL_BOX = {"facecolor": BG, "edgecolor": "none", "pad": 2.0}  # a label over a line


def ladder(rows: Sequence[Mapping[str, str]], match_id: int) -> Drawn:
    """Line depth in the clip's match by how many of the back four the camera saw: the means of
    ``reliability.csv`` (ball stratum all) for V2 0 to 4 of 4 as bars labelled in place, the
    mean on all moments (V0) dashed across, seen whole (V1, the four seen) in green and its
    difference from all moments, the metric's tag in that match."""
    mean = {
        r["variant"]: float(r["mean"])
        for r in rows
        if r["match_id"] == str(match_id) and r["metric"] == LADDER and r["ball_stratum"] == "all"
    }
    steps = [mean[f"V2_{k}of{LINE_SIZE}"] for k in range(LINE_SIZE + 1)]
    v0, v1 = mean["V0"], mean["V1"]
    if v1 != steps[-1]:
        raise ValueError(f"match {match_id}: V1 {v1} is not V2 {LINE_SIZE} of {LINE_SIZE}")
    fig = Figure(figsize=SIZE)
    _text(
        fig,
        0.7,
        SIZE[1] - 0.85,
        "The more the camera saw, the deeper the line",
        fontsize=32,
        weight="bold",
    )
    _text(
        fig,
        0.7,
        SIZE[1] - 1.4,
        f"line depth in match {match_id}, by how many of the back four the camera saw",
        fontsize=22,
        color=MUTED,
    )
    # what seen whole means here (metrics.line_height: the line's players are the back four)
    _text(fig, 0.7, SIZE[1] - 1.85, f"seen whole: the camera saw all {LINE_SIZE} of the back four")
    ax = _axes(fig, 1.3, 1.95, 12.2, 4.3)
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    top = max(steps) * 1.16
    ax.set_ylim(0, top)
    ax.set_xlim(-0.7, LINE_SIZE + 1.35)
    for k, value in enumerate(steps):
        whole = k == LINE_SIZE
        ax.bar(k, value, width=0.62, color=GREEN if whole else AXES, zorder=2)
        ax.text(
            k,
            value + top * 0.02,
            f"{value:.1f} m",
            ha="center",
            va="bottom",
            fontsize=30,
            weight="bold",
            color=GREEN if whole else TEXT,
            zorder=4,
            bbox=LABEL_BOX,
        )
    ticks = [f"{k} of {LINE_SIZE}" for k in range(LINE_SIZE + 1)]
    ticks[-1] += "\nseen whole"
    ax.set_xticks(range(LINE_SIZE + 1), ticks)
    ax.tick_params(axis="x", labelsize=26, length=0, pad=12)
    ax.get_xticklabels()[-1].set_color(GREEN)
    ax.set_xlabel("players of the back four the camera saw", fontsize=22, color=MUTED, labelpad=12)
    ax.axhline(v0, color=TEXT, lw=2.5, ls=(0, (6, 5)), zorder=3)
    ax.text(
        -0.62,
        v0 + top * 0.02,
        f"all moments {v0:.1f} m",
        ha="left",
        va="bottom",
        fontsize=24,
        color=TEXT,
        zorder=4,
        bbox=LABEL_BOX,
    )
    # the tag: seen whole minus all moments, a bracket from the dashed line to the green bar
    x = LINE_SIZE + 0.45
    ax.annotate(
        "",
        xy=(x, v1),
        xytext=(x, v0),
        zorder=4,
        arrowprops={
            "arrowstyle": "<->",
            "color": GREEN,
            "lw": 3,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 26,
        },
    )
    ax.text(
        x + 0.12,
        (v0 + v1) / 2,
        f"{v1 - v0:+.1f} m",
        ha="left",
        va="bottom",
        fontsize=30,
        weight="bold",
        color=GREEN,
        zorder=4,
    )
    ax.text(
        x + 0.12, (v0 + v1) / 2, "the tag", ha="left", va="top", fontsize=22, color=GREEN, zorder=4
    )
    return Drawn(fig, {"ladder": ax})


RANKED = (("line_height_m", "Line depth", GREEN), ("block_length_m", "Block length", ORANGE))


def ranking(doc: Mapping[str, Any]) -> Drawn:
    """The teams' rank on all moments (left end) and seen whole (right end), a line per team, for
    line depth beside block length, each with its Spearman: ``ranking.json``, exploratory."""
    metrics = [doc["metrics"][m] for m, _, _ in RANKED]
    teams = [m["teams"] for m in metrics]
    matches = {m["summary"]["matches"] for m in metrics}
    if len(matches) != 1 or set(teams[0]) != set(teams[1]):
        raise ValueError("the two rankings are not over the same matches and teams")
    n = len(teams[0])
    fig = Figure(figsize=SIZE)
    _text(
        fig,
        0.7,
        SIZE[1] - 0.85,
        f"The {n} teams ranked on all moments, then seen whole",
        fontsize=32,
        weight="bold",
    )
    _text(
        fig,
        0.7,
        SIZE[1] - 1.4,
        f"exploratory, {matches.pop()} working matches  ·  "
        "rank 1: the deepest line, the shortest block",
        fontsize=25,
        color=MUTED,
    )
    axes = {}
    for (metric, name, colour), summary, team, left in zip(
        RANKED, (m["summary"] for m in metrics), teams, (0.7, 7.75), strict=True
    ):
        _text(fig, left, 6.35, name, fontsize=30, weight="bold")
        _text(
            fig,
            left + 6.3,
            6.35,
            f"Spearman {summary['spearman']:.2f}",
            fontsize=30,
            weight="bold",
            color=colour,
            ha="right",
        )
        _text(
            fig,
            left + 6.3,
            5.88,
            f"no team moves more than {summary['max_rank_move']:.0f} places",
            fontsize=24,
            color=MUTED,
            ha="right",
        )
        ax = _axes(fig, left + 2.55, 0.5, 3.3, 4.7)
        ax.set_axis_off()
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(n + 0.6, 0.4)
        for x, words in ((0, "all moments"), (1, "seen whole")):
            ax.text(x, 0.15, words, ha="center", va="bottom", fontsize=24, color=MUTED)
        for club, v in team.items():
            ax.plot(
                [0, 1],
                [v["rank_v0"], v["rank_v1"]],
                color=colour,
                lw=3.2,
                marker="o",
                ms=10,
                solid_capstyle="round",
                alpha=0.9,
            )
            ax.text(-0.09, v["rank_v0"], club, ha="right", va="center", fontsize=21, color=TEXT)
        axes[metric] = ax
    return Drawn(fig, axes)


def _rc(fonts: Mapping[str, Path] | None) -> dict[str, Any]:
    """The panels' rc, with the heading face once ``fonts`` are registered."""
    rc = dict(RC)
    if fonts:
        for path in fonts.values():
            font_manager.fontManager.addfont(str(path))
        rc["font.family"] = [HEADING]
    return rc


def _pitch(ax: Axes, colour: str) -> None:
    """The pitch of ``ac2fb.clip`` (metres, its centre at 0), in ``colour``."""
    half_l, half_w = 105.0 / 2, 68.0 / 2
    line: dict[str, Any] = {"fill": False, "edgecolor": colour, "linewidth": 2.0, "zorder": 1}
    ax.add_patch(Rectangle((-half_l, -half_w), 105.0, 68.0, facecolor=GRASS, zorder=0))
    ax.add_patch(Rectangle((-half_l, -half_w), 105.0, 68.0, **line))
    ax.plot([0, 0], [-half_w, half_w], color=colour, linewidth=2.0, zorder=1)
    ax.add_patch(Circle((0, 0), 9.15, **line))
    ax.add_patch(Circle((0, 0), 0.4, facecolor=colour, edgecolor="none", zorder=1))
    for side in (-1, 1):
        for depth, width in ((16.5, 40.32), (5.5, 18.32)):
            x0 = -half_l if side < 0 else half_l - depth
            ax.add_patch(Rectangle((x0, -width / 2), depth, width, **line))
        spot = side * (half_l - 11.0)
        ax.add_patch(Circle((spot, 0), 0.4, facecolor=colour, edgecolor="none", zorder=1))
        theta = (-53.0, 53.0) if side < 0 else (127.0, 233.0)
        ax.add_patch(
            Arc(
                (spot, 0),
                18.3,
                18.3,
                theta1=theta[0],
                theta2=theta[1],
                edgecolor=colour,
                linewidth=2.0,
                zorder=1,
            )
        )


GRASS = "#0F1913"  # the pitch, a shade off the ground
PLAN_X, PLAN_Y = (-54.5, 54.5), (-36.0, 36.0)  # metres shown: the pitch and a margin
PLAN_AXES = (0.3, 0.75, 10.3, 6.8)  # inches: left, bottom, width, height (10.6 px per metre)
# the right column: the frame named, the reception counted, what an analyst keeps of it, or none
FRAME_MODES = ("frame", "count", "keep", "bare")


def _signed_area(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)) / 2


class CameraPlan:
    """Rows 1, 2, 3 and 22: the clip's reception from above, with the camera's frame on the pitch.

    Read from ``reports/camera/camera.json``, the companion page's sidecar: per frame of the clip,
    the four corners of the camera's image on the pitch, where its side edges meet, and every
    player's position and ``is_detected``. Drawn as the page draws it: the clip's frame, y down,
    so the receiving team attacks to the right and the camera's side is at the bottom, and the
    pitch outside the frame faded. The defenders the camera saw are green discs, the ones filled
    in orange rings; the receiver's team small grey dots, hollow when filled in; the ball white.
    ``draw`` moves everything to a second of the clip, a straight line between two frames as the
    page's markers glide, with the flags of the nearest frame. The right column names the frame
    (``frame``), counts the defenders (``count``), gives the analyst's advice in row 22's words
    (``keep``) or is empty (``bare``, under row 1's claim); the counts are the reception's flags,
    checked against the sidecar's key.
    """

    def __init__(self, doc: Mapping[str, Any], fonts: Mapping[str, Path] | None = None) -> None:
        self.fps = int(doc["fps"])
        self.key = int(doc["key"]["index"])
        e = doc["entities"]
        self.rival_xy = np.asarray(e["rivals"]["xy"], dtype=float)
        self.rival_seen = np.asarray(e["rivals"]["detected"], dtype=bool)
        mates = np.asarray(e["mates"]["xy"], dtype=float)
        self.mate_xy = np.concatenate([np.asarray(e["me"]["xy"], dtype=float)[:, None], mates], 1)
        self.mate_seen = np.concatenate(
            [
                np.asarray(e["me"]["detected"], dtype=bool)[:, None],
                np.asarray(e["mates"]["detected"], dtype=bool),
            ],
            1,
        )
        self.ball_xy = np.asarray(e["ball"]["xy"], dtype=float)
        self.corners = np.asarray(doc["camera"]["corners"], dtype=float)
        self.apex = np.asarray(doc["camera"]["apex"], dtype=float)
        self.frames = len(self.corners)
        seen = self.rival_seen[self.key]
        self.defenders, self.seen = len(seen), int(seen.sum())
        self.filled = self.defenders - self.seen
        key = doc["key"]
        said = (key["defenders_extrapolated"], key["defenders_seen"], doc["n_defenders"])
        if (self.filled, self.seen, self.defenders) != said:
            raise ValueError(
                f"the reception's flags give {self.filled} filled in and {self.seen} seen of "
                f"{self.defenders}; the key says {said[0]} and {said[1]} of {said[2]}"
            )
        self.rc = _rc(fonts)
        with matplotlib.style.context("default"), matplotlib.rc_context(cast("Any", self.rc)):
            self._build()
        self._last: tuple[float, str, np.ndarray] | None = None

    @property
    def reception(self) -> float:
        """The second of the clip the reception is at."""
        return self.key / self.fps

    def _build(self) -> None:
        fig = Figure(figsize=SIZE, dpi=100)
        self.fig, self.canvas = fig, FigureCanvasAgg(fig)
        w, h = SIZE
        ax = fig.add_axes((PLAN_AXES[0] / w, PLAN_AXES[1] / h, PLAN_AXES[2] / w, PLAN_AXES[3] / h))
        ax.set_xlim(*PLAN_X)
        ax.set_ylim(PLAN_Y[1], PLAN_Y[0])  # y down, as the page draws it
        ax.set_aspect("equal")
        ax.set_axis_off()
        _pitch(ax, MUTED)
        self.fade = PathPatch(Outline([(0.0, 0.0)]), facecolor=BG, alpha=0.62, lw=0, zorder=2)
        ax.add_patch(self.fade)
        self.frame = Polygon(
            np.zeros((4, 2)), closed=True, facecolor=GREEN, alpha=0.07, edgecolor="none", zorder=2.5
        )
        self.edge = Polygon(
            np.zeros((4, 2)), closed=True, fill=False, edgecolor=GREEN, lw=3.2, zorder=3
        )
        ax.add_patch(self.frame)
        ax.add_patch(self.edge)
        pitch = Rectangle((-105.0 / 2, -68.0 / 2), 105.0, 68.0, transform=ax.transData)
        for patch in (self.frame, self.edge):
            patch.set_clip_path(pitch)  # the frame on the grass; beyond the touchlines, nothing
        self.rays = [
            ax.plot(
                [], [], color=GREEN, lw=1.8, alpha=0.55, ls=(0, (4, 4)), clip_on=False, zorder=3
            )[0]
            for _ in range(2)
        ]
        self.mates_seen = ax.scatter([], [], s=110, c=MUTED, lw=0, zorder=4)
        self.mates_filled = ax.scatter(
            [], [], s=110, facecolors=BG, edgecolors=MUTED, lw=2, zorder=4
        )
        self.seen_dots = ax.scatter([], [], s=420, c=GREEN, edgecolors=BG, lw=1.5, zorder=5)
        self.rings = ax.scatter([], [], s=420, facecolors=BG, edgecolors=ORANGE, lw=3.6, zorder=5)
        self.ball = ax.scatter([], [], s=150, c="#FFFFFF", edgecolors=BG, lw=1.5, zorder=6)
        self.ball_name = ax.text(
            0,
            0,
            "ball",
            fontsize=22,
            weight="bold",
            color="#FFFFFF",
            ha="right",
            va="bottom",
            zorder=6,
            path_effects=[patheffects.withStroke(linewidth=5, foreground=BG)],
        )
        _text(
            fig,
            PLAN_AXES[0] + PLAN_AXES[2] / 2,
            0.22,
            "camera side",
            ha="center",
            fontsize=21,
            color=MUTED,
            bbox=LABEL_BOX,
        )
        # the right column, in inches from the lower left; one group of artists per mode
        key = fig.add_axes((0, 0, 1, 1), facecolor="none")
        key.set_axis_off()
        key.set_xlim(0, w)
        key.set_ylim(0, h)
        x = 11.1
        swatch = [(x, 6.95), (x + 0.75, 6.95), (x + 0.95, 7.55), (x - 0.2, 7.55)]
        key.add_patch(Polygon(swatch, closed=True, facecolor=GREEN, alpha=0.12, lw=0))
        key.add_patch(Polygon(swatch, closed=True, fill=False, edgecolor=GREEN, lw=3.2))
        _text(
            fig,
            x + 1.2,
            7.25,
            "the camera's\nframe",
            va="center",
            fontsize=26,
            weight="bold",
            color=GREEN,
            linespacing=1.05,
        )
        self.groups: dict[str, list[Any]] = {mode: [] for mode in FRAME_MODES}
        clock = fig.text((x - 0.2) / w, 5.95 / h, "", fontsize=40, weight="bold", color=TEXT)
        after = fig.text((x - 0.2) / w, 5.45 / h, "after the reception", fontsize=22, color=MUTED)
        self.clock = clock
        self.groups["frame"] += [clock, after, self.ball_name]
        for y, number, colour, glyph, words in (
            (4.55, self.filled, ORANGE, "ring", "filled in"),
            (2.75, self.seen, GREEN, "disc", "seen"),
        ):
            big = fig.text(
                (x - 0.25) / w,
                y / h,
                f"{number}",
                fontsize=110,
                weight="bold",
                color=colour,
                va="baseline",
            )
            if glyph == "ring":
                mark = key.scatter(
                    [x + 1.35], [y + 0.55], s=900, facecolors=BG, edgecolors=ORANGE, lw=6
                )
            else:
                mark = key.scatter([x + 1.35], [y + 0.55], s=900, c=GREEN, lw=0)
            label = fig.text(
                (x + 1.75) / w, (y + 0.55) / h, words, fontsize=34, color=TEXT, va="center"
            )
            self.groups["count"] += [big, mark, label]
        self.groups["count"].append(
            fig.text(
                (x - 0.2) / w, 2.0 / h, f"of {self.defenders} defenders", fontsize=30, color=TEXT
            )
        )
        self.groups["count"].append(
            fig.text((x - 0.2) / w, 1.45 / h, "at the reception", fontsize=22, color=MUTED)
        )
        keep = [
            fig.text((x - 0.2) / w, 5.85 / h, "For an analyst", fontsize=26, color=MUTED),
            fig.text((x - 0.2) / w, 4.95 / h, "Keep the", fontsize=46, weight="bold", color=TEXT),
            key.scatter([x + 0.1], [4.47], s=900, facecolors=BG, edgecolors=ORANGE, lw=6),
            fig.text((x + 0.5) / w, 4.2 / h, "fill-in.", fontsize=46, weight="bold", color=ORANGE),
            fig.text(
                (x - 0.2) / w, 2.85 / h, "Don't filter", fontsize=46, weight="bold", color=TEXT
            ),
            fig.text((x - 0.2) / w, 2.1 / h, "it out.", fontsize=46, weight="bold", color=TEXT),
        ]
        self.groups["keep"] += keep

    def _at(self, second: float) -> tuple[int, int, int, float]:
        """The two frames ``second`` falls between, the nearest one and the weight of the later."""
        t = min(max(second * self.fps, 0.0), self.frames - 1.0)
        i0 = min(math.floor(t + 1e-9), self.frames - 1)
        return i0, min(i0 + 1, self.frames - 1), round(t), max(0.0, t - i0)

    def draw(self, second: float, mode: str) -> np.ndarray:
        """The panel ``second`` into the clip, its right column in ``mode``: RGB, stage-sized."""
        if mode not in FRAME_MODES:
            raise ValueError(f"mode {mode!r} is not one of {FRAME_MODES}")
        if self._last is not None and self._last[:2] == (second, mode):
            return self._last[2]
        self._place(second, mode)
        image = self._render()
        self._last = (second, mode, image)
        return image

    def _place(self, second: float, mode: str) -> None:
        """Every artist moved to ``second`` of the clip, the right column's ``mode`` shown."""
        i0, i1, i, a = self._at(second)

        def blend(series: np.ndarray) -> np.ndarray:
            return cast("np.ndarray", (1 - a) * series[i0] + a * series[i1])

        corners, apex = blend(self.corners), blend(self.apex)
        outer = np.array([(-200.0, -200.0), (200.0, -200.0), (200.0, 200.0), (-200.0, 200.0)])
        inner = corners if _signed_area(corners) < 0 else corners[::-1]  # a hole: the other way
        self.fade.set_path(
            Outline.make_compound_path(Outline(outer, closed=False), Outline(inner, closed=False))
        )
        self.frame.set_xy(corners)
        self.edge.set_xy(corners)
        end = PLAN_Y[1] + PLAN_AXES[1] * (PLAN_X[1] - PLAN_X[0]) / PLAN_AXES[2]  # the panel's foot
        for ray, near in zip(self.rays, corners[:2], strict=True):
            p = min(1.0, (end - near[1]) / (apex[1] - near[1]))
            ray.set_data([near[0], near[0] + p * (apex[0] - near[0])], [near[1], end])
        rivals, seen = blend(self.rival_xy), self.rival_seen[i]
        self.seen_dots.set_offsets(rivals[seen])
        self.rings.set_offsets(rivals[~seen])
        mates, mates_seen = blend(self.mate_xy), self.mate_seen[i]
        self.mates_seen.set_offsets(mates[mates_seen])
        self.mates_filled.set_offsets(mates[~mates_seen])
        ball = blend(self.ball_xy)
        self.ball.set_offsets(ball[None])
        self.ball_name.set_position((ball[0] - 1.2, ball[1] - 1.2))  # above it and to its left
        self.clock.set_text(f"{(i - self.key) / self.fps:+.1f} s")
        for name, group in self.groups.items():
            for artist in group:
                artist.set_visible(name == mode)

    def _render(self) -> np.ndarray:
        with matplotlib.style.context("default"), matplotlib.rc_context(cast("Any", self.rc)):
            canvas = cast("Any", self.canvas)  # matplotlib's Agg canvas is untyped
            canvas.draw()
        return np.ascontiguousarray(np.asarray(canvas.buffer_rgba())[:, :, :3])


#: The fill check's steps, as row 10 says them; row 11 adds the error per match (``summary``).
FILL_STEPS = ("seen", "hidden", "filled", "measured")


class FillCheck(CameraPlan):
    """Rows 10 and 11: one unit of the fill check as it ran (``reports/fill_check.json``), on the
    page's second reception from above (``camera.json``'s ``second``, its back four all seen),
    frozen at the reception and closer in.

    Step by step (:data:`FILL_STEPS`): the back four seen, ringed, their line depth a dashed
    green line; a player hidden, a grey dashed ghost where the camera saw him; the fill's
    straight line between his two detections and the orange ring where it puts him; the line
    depth measured again on the four deepest after the fill, a dashed orange line, and the error.
    The right column says each step; in ``summary`` it gives the error per match instead, the
    words of row 11. Every position, value and player is the sidecar's, checked against the
    page's: the reception's frame, the back four, where the camera saw each hidden player.
    """

    def __init__(
        self,
        page: Mapping[str, Any],
        unit: Mapping[str, Any],
        fonts: Mapping[str, Path] | None = None,
    ) -> None:
        second = page["second"]
        k = second["frames"].index(unit["frame"]) if unit["frame"] in second["frames"] else -1
        ids = list(second["entities"]["rivals"]["ids"])
        line = second["units"]["line"]
        problems = [
            what
            for what, bad in (
                ("its frame is not the second reception's", k != second["key"]["index"]),
                ("its back four are not the page's", unit["seen"]["players"] != line["player_ids"]),
                (
                    "a hidden player is not where the page saw him",
                    any(
                        h["player"] not in unit["seen"]["players"]
                        or second["entities"]["rivals"]["xy"][k][ids.index(h["player"])]
                        != h["seen_xy"]
                        for h in unit["hidden"]
                    ),
                ),
            )
            if bad
        ]
        if problems:
            raise ValueError(f"fill_check.json: {'; '.join(problems)}")
        self.unit = unit
        xy = {p: list(v) for p, v in zip(ids, second["entities"]["rivals"]["xy"][k], strict=True)}
        self.seen_xy = {p: xy[p] for p in unit["seen"]["players"]}
        self.hidden = {h["player"]: h for h in unit["hidden"]}
        self.filled_xy = {
            p: self.hidden[p]["filled_xy"] if p in self.hidden else xy[p]
            for p in unit["filled"]["players"]
        }
        super().__init__({**second, "fps": page["fps"]}, fonts)
        with matplotlib.style.context("default"), matplotlib.rc_context(cast("Any", self.rc)):
            self._build_fill()

    def _view(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """The plan's limits: the back fours, the fill (the hidden players' rings too, in or
        out of the four) and the ball, 6 m around, at the axes' aspect, inside the pitch's
        margin."""
        fill = [h["filled_xy"] for h in self.hidden.values()]
        points = np.array(
            [*self.seen_xy.values(), *self.filled_xy.values(), *fill, self.ball_xy[self.key]]
        )
        (x0, y0), (x1, y1) = points.min(axis=0) - 6.0, points.max(axis=0) + 6.0
        aspect = PLAN_AXES[2] / PLAN_AXES[3]
        if (x1 - x0) / (y1 - y0) < aspect:  # too narrow: wider, keeping the centre
            half = (y1 - y0) * aspect / 2
            x0, x1 = (x0 + x1) / 2 - half, (x0 + x1) / 2 + half
        else:
            half = (x1 - x0) / aspect / 2
            y0, y1 = (y0 + y1) / 2 - half, (y0 + y1) / 2 + half
        dx = max(0.0, PLAN_X[0] - x0) + min(0.0, PLAN_X[1] - x1)  # shifted back inside
        dy = max(0.0, PLAN_Y[0] - y0) + min(0.0, PLAN_Y[1] - y1)
        return (x0 + dx, x1 + dx), (y0 + dy, y1 + dy)

    def _build_fill(self) -> None:
        ax = self.edge.axes
        assert ax is not None
        self.view = self._view()
        ax.set_xlim(*self.view[0])
        ax.set_ylim(self.view[1][1], self.view[1][0])  # y down, as the plan
        for ray in self.rays:  # they reach the panel's foot of the whole pitch, not of this view
            ray.set_visible(False)
        (x0, x1), (y0, y1) = self.view  # the frame on the grass of this view only
        x0, x1, y0, y1 = max(x0, -105 / 2), min(x1, 105 / 2), max(y0, -68 / 2), min(y1, 68 / 2)
        grass = Rectangle((x0, y0), x1 - x0, y1 - y0, transform=ax.transData)
        for patch in (self.frame, self.edge):
            patch.set_clip_path(grass)
        seen, filled = self.unit["seen"]["value"], self.unit["filled"]["value"]
        top = self.view[1][0] + 0.8
        self.steps: dict[str, list[Any]] = {step: [] for step in FILL_STEPS}
        dashed: dict[str, Any] = {"lw": 3, "ls": (0, (5, 4)), "zorder": 3.5}
        name: dict[str, Any] = {
            "fontsize": 22,
            "weight": "bold",
            "va": "top",
            "zorder": 6,
            "path_effects": [patheffects.withStroke(linewidth=5, foreground=BG)],
        }
        halo: dict[str, Any] = {"s": 1500, "facecolors": "none", "lw": 2.5, "zorder": 4.5}
        self.seen_line = [
            ax.axvline(seen, color=GREEN, **dashed),
            ax.text(seen + 0.4, top, "seen", color=GREEN, ha="left", **name),
            ax.scatter(*np.array(list(self.seen_xy.values())).T, edgecolors=GREEN, **halo),
        ]
        ghost = [
            ax.scatter(
                *np.array([h["seen_xy"] for h in self.hidden.values()]).T,
                s=420,
                facecolors=BG,
                edgecolors=MUTED,
                lw=2.5,
                linestyle=(0, (2, 2)),
                zorder=5.5,
            ),
            *(
                ax.text(
                    h["seen_xy"][0] + 1.0,
                    h["seen_xy"][1],
                    "hidden",
                    color=MUTED,
                    ha="left",
                    **{**name, "va": "center", "fontsize": 20},
                )
                for h in self.hidden.values()
            ),
        ]
        fill = [
            *(
                ax.plot(
                    [h["before"]["xy"][0], h["after"]["xy"][0]],
                    [h["before"]["xy"][1], h["after"]["xy"][1]],
                    color=ORANGE,
                    lw=2.2,
                    ls=(0, (2, 3)),
                    zorder=3.6,
                )[0]
                for h in self.hidden.values()
            ),
            ax.scatter(
                *np.array([h["filled_xy"] for h in self.hidden.values()]).T,
                s=420,
                facecolors=BG,
                edgecolors=ORANGE,
                lw=3.6,
                zorder=6,
            ),
        ]
        measured = [
            ax.axvline(filled, color=ORANGE, **dashed),
            ax.text(filled - 0.4, top, "filled", color=ORANGE, ha="right", **name),
            ax.scatter(*np.array(list(self.filled_xy.values())).T, edgecolors=ORANGE, **halo),
        ]
        self.steps["seen"] = self.seen_line
        self.steps["hidden"] = ghost
        self.steps["filled"] = fill
        self.steps["measured"] = measured
        fig, (w, h), x = self.fig, SIZE, 11.1
        error = abs(filled - seen)

        def say(y: float, words: str, size: int, colour: str = TEXT, bold: bool = False) -> Any:
            return fig.text(
                (x - 0.2) / w,
                y / h,
                words,
                fontsize=size,
                color=colour,
                weight="bold" if bold else "normal",
            )

        self.column: dict[str, list[Any]] = {
            "seen": [
                say(6.25, "The fill check", 32, bold=True),
                say(5.85, "another reception, same match:", 19, MUTED),
                say(5.55, "its back four all seen", 19, MUTED),
            ],
            "hidden": [say(4.85, "1. hide a seen player", 26)],
            "filled": [
                say(4.25, "2. fill him back in", 26),
                say(3.94, "on the straight line between", 19, MUTED),
                say(3.62, "his two detections", 19, MUTED),
            ],
            "measured": [
                say(3.0, "3. measure the error", 26),
                say(2.45, "line depth", 22, MUTED),
                say(1.85, f"{seen:.1f} → {filled:.1f} m", 34, bold=True),
                say(0.95, f"error {error:.1f} m", 44, ORANGE, bold=True),
            ],
            "summary": [
                say(6.25, "The fill check's error", 28, bold=True),
                say(5.85, f"this moment: {error:.1f} m", 22, MUTED),
                say(5.0, "per match, on average:", 22, MUTED),
                say(4.4, "line depth", 30),
                say(3.6, "about 1 m", 46, bold=True),
                say(2.75, "block length", 30),
                say(1.95, "at most 6 m", 46, bold=True),
                say(1.2, "mean absolute error,", 19, MUTED),
                say(0.9, "moments seen whole", 19, MUTED),
            ],
        }

    def draw_step(self, step: str, summary: bool = False) -> np.ndarray:
        """The unit at ``step`` (every step before it shown too); with ``summary`` all of them,
        the right column giving the error per match. RGB, stage-sized."""
        if step not in FILL_STEPS:
            raise ValueError(f"step {step!r} is not one of {FILL_STEPS}")
        key = (FILL_STEPS.index(step) + (len(FILL_STEPS) if summary else 0), "fill")
        if self._last is not None and self._last[:2] == key:
            return self._last[2]
        self._place(self.reception, "bare")
        upto = FILL_STEPS[: FILL_STEPS.index(step) + 1]
        if "hidden" in upto:  # the hidden players' discs go; their ghosts stay
            gone = [h["seen_xy"] for h in self.hidden.values()]
            dots = np.asarray(self.seen_dots.get_offsets()).tolist()
            self.seen_dots.set_offsets(np.array([xy for xy in dots if xy not in gone]))
        for name, artists in self.steps.items():
            for artist in artists:
                artist.set_visible(name in upto)
        self.seen_line[2].set_visible("measured" not in upto)  # the halos move to the new four
        for name, texts in self.column.items():
            for text in texts:
                text.set_visible(name == "summary" if summary else name in upto)
        image = self._render()
        self._last = (*key, image)
        return image


def draw_all(reports: Path, fonts: Mapping[str, Path] | None = None) -> dict[str, Drawn]:
    """Every still panel the video shows, keyed by its name in the storyboard, from ``reports``:
    figure 1's sidecar, the clip's match, ``reliability.csv`` and ``ranking.json``.

    ``fonts`` are TTF files to register; with them the heading face is used, without them the
    panels are drawn in DejaVu Sans (the geometry the tests check does not depend on the face).
    """
    doc1 = json.loads((reports / "figures" / "fig1_layer2.json").read_text(encoding="utf-8"))
    clip = json.loads((reports / "clip" / "clip.json").read_text(encoding="utf-8"))
    with (reports / "reliability.csv").open(encoding="utf-8", newline="") as f:
        cells = list(csv.DictReader(f))
    ranked = json.loads((reports / "ranking.json").read_text(encoding="utf-8"))
    with matplotlib.style.context("default"), matplotlib.rc_context(cast("Any", _rc(fonts))):
        return {
            "panel_a": panel_a(doc1),
            "line_height": strips(doc1, ["line_height_m"], headline=True),
            "block_length": strips(doc1, ["block_length_m"], headline=True),
            "pressure_rival": strips(doc1, ["pressure_index", "nearest_rival_m"]),
            "ladder": ladder(cells, int(clip["match_id"])),
            "ranking": ranking(ranked),
        }
