from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

from src.common import csr_size
from src.experiments_utils.plot_style import create_figure, style_axes


def is_directed(graph: csr_array) -> bool:
	"""Tell whether a graph is directed, i.e. whether its adjacency matrix is not symmetric.

	Parameters
	----------
	graph : csr_array
		Adjacency matrix of shape (n, n); CSR format.

	Returns
	-------
	bool
		False if for every edge u -> v, the edge v -> u exists too; True otherwise.
	"""
	# graph != graph.T is sparse: it only stores the differences, nnz (number of non-zeros) counts them.
	# cast: SciPy does not annotate '!=', type checkers would wrongly infer a bool.
	differences = cast("csr_array", graph != graph.T)
	return differences.nnz > 0


def compute_degrees(graph: csr_array, directed: bool) -> npt.NDArray[np.int64]:
	"""Compute the degree of every vertex of a graph: number of incident edges (in + out if directed).

	Parameters
	----------
	graph : csr_array
		Adjacency matrix of shape (n, n); CSR format.
	directed : bool
		Whether the graph is directed (see is_directed).

	Returns
	-------
	npt.NDArray[np.int64]
		Vector of length n: degree of every vertex.
	"""
	# Row u of the CSR stores the edges leaving u: their count is indptr[u + 1] - indptr[u]
	out_degree = np.diff(graph.indptr).astype(np.int64)

	if directed:
		# Column v appears once in 'indices' for each edge entering v
		in_degree = np.bincount(graph.indices, minlength=csr_size(graph))
		return in_degree + out_degree

	# Undirected: each edge {u, v} is stored twice (u -> v and v -> u), except a loop {u, u} stored once,
	# whereas a loop counts twice in the degree of u
	loops = (graph.diagonal() != 0).astype(np.int64)
	return out_degree + loops


def plot_degree_distribution(degree: npt.NDArray[np.int64], title: str, filepath: str | Path):
	"""Plot the degree distribution of a graph (log-log scales), and save it as an image.

	Parameters
	----------
	degree : npt.NDArray[np.int64]
		Degree of every vertex of the graph (see compute_degrees).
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
