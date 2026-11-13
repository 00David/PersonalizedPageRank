from typing import Literal

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.typing import LegendLocType

# Colors: chart surface, ink for title / labels
SURFACE_COLOR = "#fcfcfb"
TEXT_PRIMARY_COLOR = "#0b0b0b"
TEXT_SECONDARY_COLOR = "#52514e"

# Fixed color of each curve, the same in every figure: the start vertices (keys: their position, see
# _start_vertices_by_degree in src/experiments.py) and the reference curve (PageRank)
CURVE_COLORS: dict[str, str] = {
	"PageRank": TEXT_SECONDARY_COLOR,
	"max degree": "#1f77b4",  # blue
	"3rd quartile degree": "#ff7f0e",  # orange
	"median degree": "#2ca02c",  # green
	"1st quartile degree": "#d62728",  # red
}


def create_figure() -> tuple[Figure, Axes]:
	"""Create an empty figure with a single plot, on the chart surface color.

	Returns
	-------
	tuple[Figure, Axes]
		Returns the pair made of:
			- The figure, to save with figure.savefig(filepath).
			- Its plot, where the data are drawn.
	"""
	# Figure (not pyplot): no global state, no display needed
	figure = Figure(figsize=(8, 6), dpi=150, facecolor=SURFACE_COLOR, layout="constrained")
	axes = figure.subplots()
	axes.set_facecolor(SURFACE_COLOR)
	return figure, axes


def style_axes(
	axes: Axes,
	title: str,
	xlabel: str,
	ylabel: str,
	title_fontsize: float = 12,
	grid_axis: Literal["x", "y", "both"] = "both",
	legend_loc: LegendLocType = "best",
):
	"""Add the title, the axis labels and the legend (if some data have a label) of a plot, and make its grid and axes
	recessive.

	Parameters
	----------
	axes : Axes
		Plot, whose data are already drawn (with a label, to appear in the legend).
	title : str
		Title of the plot.
	xlabel : str
		Label of the X axis.
	ylabel : str
		Label of the Y axis.
	title_fontsize : float, default 12
		Font size of the title, e.g. smaller for the subplots of a figure.
	grid_axis : {"x", "y", "both"}, default "both"
		Axes whose grid lines are drawn, e.g. "y" only for bars.
	legend_loc : LegendLocType, default "best"
		Location of the legend (see matplotlib legend 'loc'), e.g. "center right" to keep it off the curves.
	"""
	axes.set_facecolor(SURFACE_COLOR)
	axes.set_title(title, color=TEXT_PRIMARY_COLOR, loc="left", fontsize=title_fontsize)
	axes.set_xlabel(xlabel, color=TEXT_SECONDARY_COLOR)
	axes.set_ylabel(ylabel, color=TEXT_SECONDARY_COLOR)
	# No legend for unlabeled data, e.g. a single series named in the title
	if axes.get_legend_handles_labels()[0]:
		axes.legend(loc=legend_loc, frameon=False, labelcolor=TEXT_PRIMARY_COLOR)

	# Recessive grid and axes: the data stands out
	axes.grid(True, axis=grid_axis, which="major", color=TEXT_SECONDARY_COLOR, alpha=0.15, linewidth=0.6, zorder=0)
	axes.tick_params(colors=TEXT_SECONDARY_COLOR, which="both")
	for side in ("top", "right"):
		axes.spines[side].set_visible(False)
	for side in ("left", "bottom"):
		axes.spines[side].set_color(TEXT_SECONDARY_COLOR)
		axes.spines[side].set_alpha(0.4)
