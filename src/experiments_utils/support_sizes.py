import csv
from pathlib import Path

import numpy as np

from src.experiments_utils.plot_style import CURVE_COLORS, TEXT_SECONDARY_COLOR, create_figure, style_axes


def read_support_sizes(
	filepath: Path,
) -> tuple[dict[str, dict[float, int]], dict[str, str], str, float]:
	"""Read the PPR support sizes of a convergence CSV (convergence.csv or push_convergence.csv), PageRank excluded.

	Parameters
	----------
	filepath : Path
		CSV file written by analyze_convergence or analyze_personalized_pagerank_convergence_push (src/experiments.py).

	Returns
	-------
	tuple[dict[str, dict[float, int]], dict[str, str], str, float]
		Returns the tuple made of:
			- Start vertex label (e.g. "Vertex having degree 7 (3rd quartile degree)") -> precision -> support size.
			- Start vertex label -> its color (see CURVE_COLORS).
			- The graph name.
			- The teleportation probability.
	"""
	sizes: dict[str, dict[float, int]] = {}
	colors: dict[str, str] = {}
	name = ""
	tp_probability = 0.0
	with filepath.open(newline="") as file:
		for row in csv.DictReader(file):
			if row["start_vertex"] == "":
				continue  # PageRank: no start vertex
			# Curve label ending with the position of the start vertex, e.g. "... (3rd quartile degree)"
			position = row["curve"].rsplit("(", 1)[1].removesuffix(")")
			label = f"Vertex having degree {row['degree']} ({position})"
			sizes.setdefault(label, {})[float(row["precision"])] = int(row["support_size"])
			colors[label] = CURVE_COLORS[position]
			name = row["graph"]
			tp_probability = float(row["tp_probability"])
	return sizes, colors, name, tp_probability


def plot_support_sizes(
	precisions: list[float],
	power_iteration_sizes: dict[str, list[int]],
	push_sizes: dict[str, list[int]],
	colors: dict[str, str],
	title: str,
	filepath: str | Path,
):
	"""Plot, for each start vertex, the support size of its Personalized PageRank by power iteration (dotted, square
	markers) and by push (dashed, round markers) against the precision (log-log scales), and save it as an image.

	Parameters
	----------
	precisions : list[float]
		Precisions (X axis), e.g. [1e-1, 1e-2, ...].
	power_iteration_sizes : dict[str, list[int]]
		Start vertex label -> number of vertices of non-null rank by power iteration, for each precision (same order
		as 'precisions').
	push_sizes : dict[str, list[int]]
		Start vertex label -> number of vertices of non-null rank by push, for each precision. Same labels as
		'power_iteration_sizes'.
	colors : dict[str, str]
		Start vertex label -> its color (see CURVE_COLORS). Same labels as 'power_iteration_sizes'.
	title : str
		Title of the plot.
	filepath : str or Path
		Image file to create, e.g. "support_sizes.png".
	"""
	figure, axes = create_figure()

	# Large hollow markers: the curves of several start vertices often overlap
	hollow_marker = {"markersize": 10, "markerfacecolor": "none", "markeredgewidth": 1.5}
	power_iteration_style = {"linestyle": ":", "marker": "s", **hollow_marker}
	push_style = {"linestyle": "--", "marker": "o", **hollow_marker}

	# Null sizes (e.g. empty support: start vertex never pushed) cannot be shown on a log scale: not drawn (NaN)
	for label in power_iteration_sizes:
		color = colors[label]
		power_iteration = np.where(np.asarray(power_iteration_sizes[label]) > 0, power_iteration_sizes[label], np.nan)
		push = np.where(np.asarray(push_sizes[label]) > 0, push_sizes[label], np.nan)
		axes.plot(precisions, power_iteration, color=color, linewidth=1.5, **power_iteration_style)
		axes.plot(precisions, push, color=color, linewidth=1.5, **push_style)

	# Legend: one entry per start vertex (its color), then one per method (its curve style); empty plots, only shown
	# in the legend
	for label in power_iteration_sizes:
		axes.plot([], [], color=colors[label], linewidth=2, label=label)
	axes.plot(
		[],
		[],
		color=TEXT_SECONDARY_COLOR,
		linewidth=1.5,
		label="PPR power iteration support",
		**power_iteration_style,
	)
	axes.plot([], [], color=TEXT_SECONDARY_COLOR, linewidth=1.5, label="PPR push support", **push_style)

	axes.set_xscale("log")
	# Inverted: from the coarsest precision (e.g. 1e-1) on the left to the finest on the right
	axes.invert_xaxis()
	axes.set_yscale("log")

	# Center left: between the power iteration supports (top) and the push ones (bottom left, inverted X axis)
	style_axes(axes, title, "Precision", "Number of vertices", legend_loc="center left")
	figure.savefig(filepath)
