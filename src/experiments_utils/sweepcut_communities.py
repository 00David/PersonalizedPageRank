from pathlib import Path

import numpy as np

from src.experiments_utils.plot_style import TEXT_PRIMARY_COLOR, TEXT_SECONDARY_COLOR, create_figure, style_axes


def plot_communities(
	sizes: list[int],
	conductances: list[float],
	color: str,
	max_degree: int,
	n_vertices: int,
	title: str,
	filepath: str | Path,
):
	"""Plot the conductance of communities against their size (log-log scales), and save it as an image.

	One point per community; the community of smallest conductance is circled. Vertical reference lines at the
	maximum degree and at half the number of vertices (as in Gleich, Seshadhri 2012, Figure 3).

	Parameters
	----------
	sizes : list[int]
		Number of vertices of each community.
	conductances : list[float]
		Conductance of each community, in [0, 1] (same order as 'sizes').
	color : str
		Color of the points, e.g. "#2a78d6": the color of the graph.
	max_degree : int
		Maximum degree of the graph.
	n_vertices : int
		Number of vertices of the graph.
	title : str
		Title of the plot.
	filepath : str or Path
		Image file to create, e.g. "sweepcut_communities/graph-sigma_100.png".
	"""
	figure, axes = create_figure()

	sizes_array = np.asarray(sizes)
	conductances_array = np.asarray(conductances)
	# Log scales: a community of conductance 0 (e.g. a whole connected component) cannot be shown
	shown = (sizes_array > 0) & (conductances_array > 0)
	sizes_array, conductances_array = sizes_array[shown], conductances_array[shown]

	axes.scatter(
		sizes_array,
		conductances_array,
		s=18,
		marker="x",
		linewidths=1,
		color=color,
		alpha=0.7,
		label=f"PPR communities ({len(sizes_array)})",
		zorder=2,
	)

	if len(sizes_array) > 0:
		best = int(np.argmin(conductances_array))
		axes.scatter(
			sizes_array[best],
			conductances_array[best],
			s=120,
			facecolors="none",
			edgecolors=TEXT_PRIMARY_COLOR,
			linewidths=1.5,
			label=f"Smallest conductance ({conductances_array[best]:.2e}, {sizes_array[best]} vertices)",
			zorder=3,
		)

	# Reference lines, labeled at their bottom
	for x, text in ((max_degree, "max deg"), (n_vertices / 2, "verts / 2")):
		axes.axvline(x, color=TEXT_SECONDARY_COLOR, linewidth=1, linestyle="--", zorder=1)
		axes.annotate(
			text,
			xy=(x, 0),
			xycoords=("data", "axes fraction"),
			xytext=(4, 6),
			textcoords="offset points",
			color=TEXT_SECONDARY_COLOR,
			fontsize=9,
		)

	axes.set_xscale("log")
	axes.set_yscale("log")
	axes.set_xlim(1, n_vertices)
	axes.set_ylim(top=1.0)

	style_axes(axes, title, "Community size (vertices)", "Conductance")
	# Legend below the plot: the points can fill the whole plot area
	axes.legend(
		frameon=False,
		labelcolor=TEXT_PRIMARY_COLOR,
		markerscale=1.5,
		loc="upper center",
		bbox_to_anchor=(0.5, -0.1),
		ncols=2,
	)
	figure.savefig(filepath)
