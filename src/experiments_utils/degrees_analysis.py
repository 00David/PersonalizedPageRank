from pathlib import Path

import numpy as np
import numpy.typing as npt

from src.experiments_utils.plot_style import create_figure, style_axes


def plot_degree_distribution(degree: npt.NDArray[np.int64], title: str, filepath: str | Path):
	"""Plot the degree distribution of a graph (log-log scales), and save it as an image.

	Parameters
	----------
	degree : npt.NDArray[np.int64]
		Degree of every vertex of the graph (see src.common.compute_degrees).
	title : str
		Title of the plot, e.g. "Degree distribution (dblp-undirected)".
	filepath : str or Path
		Image file to create, e.g. "degree_distribution.png".
	"""
	figure, axes = create_figure()

	# vertices_count[d] = number of vertices of degree d
	vertices_count = np.bincount(degree)
	# Only the degrees having at least 1 vertex; degree 0 cannot be shown on a log scale
	degree_values = np.flatnonzero(vertices_count)
	degree_values = degree_values[degree_values > 0]

	axes.scatter(degree_values, vertices_count[degree_values], s=10, edgecolors="none", zorder=2)

	# Axes fitted to the data, with a margin: the extreme points (e.g. degree 1, single vertex) are not cut
	axes.set_xscale("log")
	axes.set_yscale("log")

	style_axes(axes, title, "Degree", "Number of vertices")
	figure.savefig(filepath)
