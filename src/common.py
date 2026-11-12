import math
from typing import cast

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

type Vertex = int
"""A graph vertex corresponds to a unique integer (in the graph)"""

type AdjacencyMatrix = npt.NDArray[np.int64]
"""A graph corresponds to an adjacency matrix of shape (n, n).
Considering G an AdjacencyMatrix:
For a given vertex i and its G[i] vector, for each index j in this vector,
if G[i][j] == 1, then j is a neighbor of i. The relation is symmetrical.
"""

type PageRankResult = npt.NDArray[np.float64]
"""A page rank result corresponds to a vector of 'n' probabilities:
for an input graph containing 'n' vertices, the page rank algorithm should return
a result having their respective ranking, as probabilities."""


def csr_size(matrix: csr_array) -> int:
	"""Return the number of rows (equivalently, columns) of a square sparse adjacency matrix.

	Parameters
	----------
	matrix : csr_array
		Adjacency matrix of shape (n, n); CSR format.

	Returns
	-------
	int
		The number of rows (equivalently, columns) of the given square matrix.
	"""
	return len(matrix.indptr) - 1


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

	Loops are not handled specially: in an undirected graph, a loop {u, u} is stored once in row u, so it counts once
	in the degree of u (twice by the usual convention).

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
	# Row u of the CSR stores the edges leaving u (undirected: all the edges of u): their count is
	# indptr[u + 1] - indptr[u]
	out_degree = np.diff(graph.indptr).astype(np.int64)
	if not directed:
		return out_degree

	# Column v appears once in 'indices' for each edge entering v
	in_degree = np.bincount(graph.indices, minlength=csr_size(graph))
	return in_degree + out_degree


def precisions_up_to(finest_precision: float) -> list[float]:
	"""Return the precisions of an experiment: the powers of 10 from 1e-1 down to finest_precision.

	E.g. 1e-4 -> [1e-1, 1e-2, 1e-3, 1e-4].

	Raises
	------
	ValueError
		If finest_precision is not a power of 10 at most 0.1.
	"""
	exponent = round(-math.log10(finest_precision)) if finest_precision > 0 else 0
	if exponent < 1 or not math.isclose(finest_precision, 10.0**-exponent, rel_tol=1e-9):
		raise ValueError(f"the finest precision must be a power of 10, at most 0.1 (e.g. 1e-6), not {finest_precision}")
	return [10.0**-k for k in range(1, exponent + 1)]
