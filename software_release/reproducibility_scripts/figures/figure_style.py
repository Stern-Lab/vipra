"""Shared publication styling for every thesis figure generator.

The benchmark PR/ROC figure is the typography reference: 14 pt tick labels,
15 pt body text, 17 pt axis labels, and 14.5 pt legends.  Styling is applied
immediately before saving so it also covers artists with locally specified
font sizes and keeps old plotting functions consistent.
"""

from __future__ import annotations

from pathlib import Path
import re

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.text import Text


BODY_SIZE = 15.0
TICK_SIZE = 14.0
LABEL_SIZE = 17.0
LEGEND_SIZE = 14.5
PNG_DPI = 400
MAX_WIDTH_IN = 15.8
MAX_HEIGHT_IN = 16.8

# Shared biological-category vocabulary and palette.  Figure generators import
# these definitions so category names, ordering, and colors cannot drift.
CATEGORY_ORDER = [
    "1. Virion structure",
    "2. Entry & trafficking",
    "3. Assembly & release",
    "4. Genome replication & viral enzymes",
    "5. Transcription & gene regulation",
    "6. Membrane association & subcellular localization",
    "7. Host subversion & immune antagonism",
    "8. Molecular binding",
]
CATEGORY_COLORS = dict(
    zip(
        CATEGORY_ORDER,
        [
            "#e5c494",  # former Viral structure
            "#fc8d62",  # former Entry, assembly & release
            "#ECA82C",  # companion amber for the split assembly/release category
            "#e78ac3",  # former Genome processing & enzymatic activity
            "#8da0cb",  # former Gene expression & regulation
            "#a6d854",  # former Host interaction & localization
            "#ffd92f",  # former Immune modulation
            "#66c2a5",  # former Binding & molecular interaction
        ],
    )
)

# Historical aliases are retained only for rendering preserved old result
# tables; new analyses consume the exact approved Column-F labels above.
RAW_TO_DISPLAY_CATEGORY = {}

_CATEGORY_NUMBER_PREFIX = re.compile(r"^(\s*)\d+\.\s+")


def display_category(category: str) -> str:
    """Return a presentation-only category label without its sort prefix."""
    rendered = RAW_TO_DISPLAY_CATEGORY.get(category, category)
    if not isinstance(rendered, str):
        return rendered
    # Replace approved labels even when they are embedded in a longer legend
    # entry (for example ``A: GO term (7. Host subversion ...)``).
    for internal_label in CATEGORY_ORDER:
        display_label = _CATEGORY_NUMBER_PREFIX.sub("", internal_label, count=1)
        rendered = rendered.replace(internal_label, display_label)
    return _CATEGORY_NUMBER_PREFIX.sub(r"\1", rendered, count=1)


def apply_category_display_labels(frame, columns=("category",)):
    """Normalize historical aliases while preserving approved analysis keys."""
    updated = frame.copy()
    for column in columns:
        if column in updated.columns:
            updated[column] = updated[column].replace(RAW_TO_DISPLAY_CATEGORY)
    return updated


def _prepare_figure(fig: Figure) -> None:
    """Normalize typography, remove headings, and bound the paper canvas."""
    # Categorical tick labels can be created lazily by Matplotlib/Seaborn.
    # Materialize them before applying the presentation-only text formatter.
    fig.canvas.draw()
    axis_label_size = float(getattr(fig, "_thesis_axis_label_size", LABEL_SIZE))
    xtick_label_size = float(getattr(fig, "_thesis_xtick_label_size", TICK_SIZE))
    ytick_label_size = float(getattr(fig, "_thesis_ytick_label_size", TICK_SIZE))
    legend_size = float(getattr(fig, "_thesis_legend_size", LEGEND_SIZE))
    legend_title_size = float(getattr(fig, "_thesis_legend_title_size", BODY_SIZE))
    if fig._suptitle is not None:
        fig._suptitle.set_text("")

    # CATEGORY_ORDER remains numbered so every analysis keeps its established
    # sorting and grouping keys.  Strip the ordinal only from rendered text;
    # this covers tick labels, legends, titles, and free annotations without
    # modifying any category-valued data frame or result table.
    for artist in fig.findobj(match=Text):
        artist.set_text(display_category(artist.get_text()))

    for ax in fig.axes:
        local_axis_label_size = float(
            getattr(ax, "_thesis_axis_label_size", axis_label_size)
        )
        xlabels = [tick.get_text() for tick in ax.get_xticklabels()]
        display_xlabels = [display_category(label) for label in xlabels]
        if display_xlabels != xlabels:
            ax.set_xticks(ax.get_xticks(), display_xlabels)
        ylabels = [tick.get_text() for tick in ax.get_yticklabels()]
        display_ylabels = [display_category(label) for label in ylabels]
        if display_ylabels != ylabels:
            ax.set_yticks(ax.get_yticks(), display_ylabels)
        for location in ("left", "center", "right"):
            ax.set_title("", loc=location)
        ax.xaxis.label.set_fontsize(local_axis_label_size)
        ax.yaxis.label.set_fontsize(local_axis_label_size)
        for tick in ax.get_xticklabels():
            tick.set_fontsize(xtick_label_size)
        for tick in ax.get_yticklabels():
            tick.set_fontsize(ytick_label_size)
        for text in ax.texts:
            x, y = text.get_position()
            content = text.get_text().strip()
            # Some composite generators implemented headings as free text
            # above an axes rather than with set_title().  Keep only compact
            # panel letters in that heading position.
            if (
                text.get_transform() == ax.transAxes
                and y >= 0.95
                and x <= 0.2
                and not (
                len(content) == 1 and content.isalpha()
                )
            ):
                text.set_text("")
            # Preserve panel letters and annotations, but never let them become
            # smaller than the readable body size used by the reference figure.
            text.set_fontsize(max(float(text.get_fontsize()), BODY_SIZE))
        legend = ax.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_fontsize(legend_size)
            legend.get_title().set_fontsize(legend_title_size)

    for legend in fig.legends:
        for text in legend.get_texts():
            text.set_fontsize(legend_size)
        legend.get_title().set_fontsize(legend_title_size)

    width, height = fig.get_size_inches()
    # Composite figures with a long axis label can opt into a wider canvas.
    # The default remains unchanged for every other manuscript figure.
    max_width = float(getattr(fig, "_thesis_max_width_in", MAX_WIDTH_IN))
    max_height = float(getattr(fig, "_thesis_max_height_in", MAX_HEIGHT_IN))
    scale = min(1.0, max_width / width, max_height / height)
    if scale < 1.0:
        fig.set_size_inches(width * scale, height * scale, forward=True)


_original_savefig = Figure.savefig


def _publication_savefig(self: Figure, fname, *args, **kwargs):
    _prepare_figure(self)
    if Path(str(fname)).suffix.lower() == ".png":
        kwargs["dpi"] = PNG_DPI
    kwargs.setdefault("bbox_inches", "tight")
    return _original_savefig(self, fname, *args, **kwargs)


def apply_thesis_figure_style() -> None:
    """Activate the shared style; safe to call more than once."""
    mpl.rcParams.update(
        {
            "font.size": BODY_SIZE,
            "axes.labelsize": LABEL_SIZE,
            "axes.titlesize": BODY_SIZE,
            "xtick.labelsize": TICK_SIZE,
            "ytick.labelsize": TICK_SIZE,
            "legend.fontsize": LEGEND_SIZE,
            "figure.titlesize": BODY_SIZE,
            "savefig.dpi": PNG_DPI,
            "savefig.bbox": "tight",
        }
    )
    if Figure.savefig is not _publication_savefig:
        Figure.savefig = _publication_savefig
