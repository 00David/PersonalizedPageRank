from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

from src.common import csr_size
from src.experiments_utils.plot_style import create_figure, style_axes

type GraphStats = dict[str, bool | int | float]
"""Graph characteristics: name of the characteristic -> its value (one CSV row)."""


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


def compute_graph_stats(graph: csr_array, directed: bool, degree: npt.NDArray[np.int64]) -> GraphStats:
	"""Compute the main characteristics of a graph.

	Parameters
	----------
	graph : csr_array
		Adjacency matrix of shape (n, n); CSR format.
	directed : bool
		Whether the graph is directed (see is_directed).
	degree : npt.NDArray[np.int64]
		Degree of every vertex (see compute_degrees).

	Returns
	-------
	GraphStats
		In this order: directed, number of vertices, number of edges (arcs if directed), density,
		min / max / mean / median of the degrees, number of vertices without any outgoing edge.
	"""
	n = csr_size(graph)
	n_loops = int(np.count_nonzero(graph.diagonal()))

	if directed:
		# One arc u -> v = one stored value
		n_edges = graph.nnz
		max_edges = n * (n - 1)
	else:
		# Edge {u, v} stored twice, loop {u, u} stored once
		n_edges = (graph.nnz + n_loops) // 2
		max_edges = n * (n - 1) // 2

	return {
		"directed": directed,
		"vertices": n,
		"edges": n_edges,
		"density": n_edges / max_edges if max_edges > 0 else 0.0,
		"degree_min": int(degree.min()),
		"degree_max": int(degree.max()),
		"degree_mean": float(degree.mean()),
		"degree_median": float(np.median(degree)),
		# Row u of the CSR is empty <=> u has no outgoing edge
		"vertices_without_out_edge": int(np.count_nonzero(np.diff(graph.indptr) == 0)),
	}


# Bounds of both axes (log scales: 0 cannot be shown, 10^0 = 1 instead)
_AXES_MIN: int = 1
_AXE_Y_MAX: int = 10**6
_AXE_X_MAX: int = 10**4


def plot_degree_distributions(degrees: dict[str, npt.NDArray[np.int64]], colors: dict[str, str], filepath: str | Path):
	"""Plot the degree distributions of one or several graphs in a same figure (log-log scales), save it as an image.

	Parameters
	----------
	degrees : dict[str, npt.NDArray[np.int64]]
		Graph name -> degree of every vertex of this graph (usual definition).
		A single graph for its own figure, e.g. {name: degree}.
	colors : dict[str, str]
		Graph name -> color of its points, e.g. "#2a78d6". Must contain every graph of 'degrees'.
	filepath : str or Path
		Image file to create, e.g. "degrees_distribution/graph.png".
	"""
	figure, axes = create_figure()

	for name, degree in degrees.items():
		# vertices_count[d] = number of vertices of degree d
		vertices_count = np.bincount(degree)
		# Only the degrees having at least 1 vertex; degree 0 cannot be shown on a log scale
		degree_values = np.flatnonzero(vertices_count)
		degree_values = degree_values[degree_values > 0]

		axes.scatter(
			degree_values,
			vertices_count[degree_values],
			s=10,
			color=colors[name],
			edgecolors="none",  # no contour
			alpha=0.8 if len(degrees) > 1 else 1.0,  # overlapping points of different graphs stay visible
			label=name,
			zorder=2,
		)

	axes.set_xscale("log")
	axes.set_yscale("log")
	axes.set_xlim(_AXES_MIN, _AXE_X_MAX)
	axes.set_ylim(_AXES_MIN, _AXE_Y_MAX)

	style_axes(axes, "Degree distribution", "Degree", "Number of vertices", legend_marker_scale=2)
	figure.savefig(filepath)
