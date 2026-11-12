from typing import cast

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

from src.common import AdjacencyMatrix, PageRankResult, csr_size


def transition_matrix_from_AdjacencyMatrix(matrix: AdjacencyMatrix) -> csr_array:
	"""Build the transition matrix T from a dense adjacency matrix.

	Parameters
	----------
	matrix : AdjacencyMatrix
		Adjacency matrix of shape (n, n).

	Returns
	-------
	csr_array
		T in CSR format: T[v, u] = 1 / out_degree(u) if edge u -> v.
	"""
	n = len(matrix)
	out_degree = matrix.sum(axis=1)  # for each matrix row, computes the sum

	values = []
	column_index = []
	row_index = [0]  # row 0 starts at position 0 in 'values'

	# Build T row by row: row v of T = predecessors of v
	# <=> iterate over the input matrix column by column
	for v in range(n):
		for u in range(n):
			# Edge u -> v: T[v, u] = 1 / out_degree(u), stored in column u
			if matrix[u, v] != 0:
				values.append(1 / out_degree[u])
				column_index.append(u)

		# Row v ends here: the next row starts after all values stored so far
		row_index.append(len(values))

	return csr_array((values, column_index, row_index), shape=(n, n))


def transition_matrix_from_CSR(matrix: csr_array) -> csr_array:
	"""Build the transition matrix T from a sparse adjacency matrix.

	Parameters
	----------
	matrix : csr_array
		Adjacency matrix of shape (n, n); CSR format.

	Returns
	-------
	csr_array
		T in CSR format: T[v, u] = 1 / out_degree(u) if edge u -> v.
	"""
	n = csr_size(matrix)

	# Explicit list of edges u -> v
	coo = matrix.tocoo()
	src, dst = coo.row, coo.col

	# out_degree[u] = number of edges leaving u
	out_degree = np.bincount(src, minlength=n)

	# Edge u -> v gives T[v, u] = 1 / out_degree(u): row = dst, column = src
	# No division by zero: every u in src has at least one outgoing edge
	values = 1 / out_degree[src]

	# Built as COO then converted to CSR by SciPy
	return csr_array((values, (dst, src)), shape=(n, n))


def _dangling_vertices(T: csr_array) -> npt.NDArray[np.bool_]:
	"""Return a boolean mask where True indicates a dangling vertex.

	Parameters
	----------
	T : csr_array
		Transition matrix of shape (n, n); CSR format. A zero column
		corresponds to a dangling vertex.

	Returns
	-------
	npt.NDArray[np.bool_]
		A boolean mask where True indicates a dangling vertex.
	"""
	n = csr_size(T)
	has_outgoing = np.zeros(n, dtype=np.bool_)
	has_outgoing[T.indices] = True
	return ~has_outgoing


def run_pagerank(
	T: csr_array,
	tp_vector: npt.NDArray[np.float64],
	tp_probability: float,
	precision: float,
	max_iterations: int | None,
) -> tuple[PageRankResult, int]:
	"""Compute the PageRank vector by power iteration.

	Parameters
	----------
	T : csr_array
		Transition matrix of shape (n, n); CSR format. A zero column
		corresponds to a dangling vertex.
	tp_vector : npt.NDArray[np.float64]
		Probability distribution of length n: tp_vector[i] = probability of landing on i when teleporting.
		Also the initial rank vector.
	tp_probability : float
		Probability of teleporting instead of following an edge. Must be in ]0, 1].
	precision : float
		Stops when the L1 distance between successive vectors is below precision.
	max_iterations : int or None
		Maximum number of iterations. If None, iterate until convergence.

	Returns
	-------
	tuple[PageRankResult, int]
		Returns the pair made of:
			- Rank vector of length n, whose entries sum to 1.
			- The number of pagerank iterations done.
	"""
	shape = cast(tuple[int, ...], T.shape)  # SciPy does not annotate `shape`: Pylance infers None, hence the cast
	if len(shape) != 2 or shape[0] != shape[1]:
		raise ValueError("T must be a square matrix")
	if not np.isclose(tp_vector.sum(), 1.0):
		raise ValueError("tp_vector probabilities must sum to 1")
	if csr_size(T) == 0:
		raise ValueError("T must contain at least one vertex")
	if not 0 < tp_probability <= 1:
		raise ValueError("tp_probability must be in ]0, 1]")
	if precision <= 0:
		raise ValueError("precision must be strictly positive")
	if max_iterations is not None and max_iterations < 0:
		raise ValueError("max_iterations must be non-negative")

	ranks = tp_vector.copy()
	dangling_mask = _dangling_vertices(T)

	# Probability of following an edge instead of teleporting
	following_edges_probability = 1.0 - tp_probability

	delta = np.inf  # delta >= precision necessarily True at first iteration
	iterations = 0

	while delta >= precision and (max_iterations is None or iterations < max_iterations):
		previous_ranks = ranks

		# Probability of being on a dangling vertex: T sends its rank nowhere
		dangling_probability = previous_ranks[dangling_mask].sum()

		# Probability of following an edge and being on a dangling vertex
		redirected_dangling_probability = following_edges_probability * dangling_probability

		# Ranks following the edges (dangling vertices excluded)
		edges_ranks = following_edges_probability * (T @ previous_ranks)

		# Ranks teleported along tp_vector: random teleportation + redirected dangling probability
		teleported_ranks = (tp_probability + redirected_dangling_probability) * tp_vector

		# Ranks still sum to 1, no renormalization needed
		ranks = edges_ranks + teleported_ranks

		delta = float(np.linalg.norm(ranks - previous_ranks, ord=1))
		iterations += 1

	return ranks, iterations
