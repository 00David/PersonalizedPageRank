from pathlib import Path

import numpy as np
import numpy.typing as npt

from src.types.common import AdjacencyMatrix, PageRankResult
from src.types.page_rank_initializer import PageRankInitializer, PageRankUniformInitializer
from src.types.sparse_matrix import SparseMatrix


def T_initialization_from_AdjacencyMatrix(matrix: AdjacencyMatrix) -> SparseMatrix:
	"""Build the transition matrix T from a dense adjacency matrix.

	Parameters
	----------
	matrix : AdjacencyMatrix
		Adjacency matrix of shape (n, n).

	Returns
	-------
	SparseMatrix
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

	return SparseMatrix(values, column_index, row_index)


def T_initialization_from_FilePath(filepath: str | Path, undirected: bool = False) -> SparseMatrix:
	"""Build the transition matrix T from an edge list file (SNAP format).

	Parameters
	----------
	filepath : str or Path
		File with one edge "u v" per line. Lines starting with '#' are ignored.
	undirected : bool, default False
		If True, each edge is added in both directions.

	Returns
	-------
	SparseMatrix
		T in CSR format, vertices renumbered in [0, n[.
	"""
	# edges: [[0, 1], [0, 2], [1, 3], ...]
	edges = np.loadtxt(filepath, comments="#", dtype=np.int64, ndmin=2)

	# Renumber vertices in [0, n[, n being the number of distinct vertex ids
	# ids[i] = original id of vertex i ; edges now uses the new ids
	ids, edges = np.unique(edges, return_inverse=True)
	n = len(ids)

	if undirected:
		# Add each edge in both directions
		reversed_edges = edges[:, ::-1]  # ':' for evry line ; '::-1' reverse the edge
		edges = np.concatenate([edges, reversed_edges])

		# Then remove duplicates
		# (in case the file already contains both "u v" and "v u")
		edges = np.unique(edges, axis=0)

	src, dst = edges[:, 0], edges[:, 1]
	out_degree = np.bincount(src, minlength=n)

	# Row v of T = predecessors of v: sort edges by dst, then by src
	order = np.lexsort((src, dst))
	src, dst = src[order], dst[order]

	# T[v, u] = 1 / out_degree(u)
	values = 1 / out_degree[src]
	# row_index[v] = number of values in rows before v
	row_index = np.concatenate([[0], np.cumsum(np.bincount(dst, minlength=n))])

	return SparseMatrix(values, src, row_index)


def _I_initialization(n: int) -> npt.NDArray[np.float64]:
	"""Build the vector of length n, containing only "1/n".

	Parameters
	----------
	n : int
		The resulting vector length.

	Returns
	-------
	npt.NDArray[np.float64]
		The vector of length n, containing only "1/n".
	"""
	return np.full(n, 1 / n)


def _sparse_prod_mat_vect(matrix: SparseMatrix, vector: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
	"""Compute matrix @ vector, visiting only the non-zero values.

	Parameters
	----------
	matrix : SparseMatrix
		Matrix of shape (n, n).
	vector : npt.NDArray[np.float64]
		Vector of length n.

	Returns
	-------
	npt.NDArray[np.float64]
		Vector of length n.
	"""
	n = len(matrix)

	U = np.zeros(n)
	for row in range(n):
		start_row = matrix.row_index[row]
		end_row = matrix.row_index[row + 1]
		for k in range(start_row, end_row):
			value = matrix.values[k]
			value_column = matrix.column_index[k]
			U[row] += value * vector[value_column]
	return U


def _normalize(vector: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
	"""Normalize a vector.

	Parameters
	----------
	vector : npt.NDArray[np.float64]
		Vector of length n.

	Returns
	-------
	npt.NDArray[np.float64]
		The normalized vector of length n.
	"""
	total = np.abs(vector).sum()
	return vector / total


def pagerank(
	T: SparseMatrix,
	tp_probability: float = 0.15,
	epsilon: float = 1e-10,
	max_iterations: float | None = None,
	initializer: PageRankInitializer | None = None,
) -> tuple[PageRankResult, int]:
	"""Compute the PageRank vector by power iteration.

	Parameters
	----------
	T : SparseMatrix
		Transition matrix of shape (n, n).
	tp_probability : float, default 0.15
		Probability of teleporting instead of following an edge. Must be in ]0, 1].
	epsilon : float, default 1e-10
		Stops when the distance between two successive vectors is below epsilon.
	max_iterations : int or None, default None
		Maximum number of iterations. If None, iterate until convergence.
	initializer : PageRankInitializer or None, default None
		Initial vector. If None, uniform (1/n).

	Returns
	-------
	tuple[PageRankResult, int]
		Returns the couple made of:
			- Rank vector of length n, whose entries sum to 1.
			- The number of pagerank iterations done.
	"""

	n = len(T)

	X_previous = initializer.initialize() if initializer is not None else PageRankUniformInitializer(n).initialize()
	X = X_previous

	I = _I_initialization(n)

	delta = np.inf  # delta >= epsilon necessarily True at first iteration
	iterations = 0
	remaining_iterations = np.inf if max_iterations is None else max_iterations

	while delta >= epsilon and remaining_iterations > 0:
		X_previous = X

		X = _sparse_prod_mat_vect(T, X_previous) * (1 - tp_probability) + tp_probability * I
		X = _normalize(X)

		delta = np.linalg.norm(X - X_previous, ord=1)
		iterations += 1
		remaining_iterations -= 1

	return X, iterations


if __name__ == "__main__":
	# same graph as the one slide 105 in the 3rd course
	# example: AdjacencyMatrix = np.array([[0, 1, 1, 1, 0, 0, 0, 0],
	# 									 [0, 0, 1, 0, 1, 0, 0, 0],
	# 									 [0, 0, 0, 0, 0, 0, 1, 1],
	# 									 [0, 0, 1, 0, 0, 1, 0, 0],
	# 									 [1, 0, 0, 0, 0, 0, 0, 0],
	# 									 [1, 0, 0, 0, 0, 0, 0, 0],
	# 									 [1, 0, 0, 0, 0, 0, 0, 0],
	# 									 [1, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int64)

	example: AdjacencyMatrix = np.array([[0, 1, 1, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 1, 0]], dtype=np.int64)
	T = T_initialization_from_AdjacencyMatrix(example)
	# T = T_initialization_from_FilePath("data/com-dblp.ungraph.txt")

	PR, iter_PR = pagerank(T)
	print(f"After {iter_PR} iterations, got {PR}")
