import numpy as np
import numpy.typing as npt

from src.types import AdjacencyMatrix, PageRankInitializer, PageRankUniformInitializer


def _compute_nb_neighbors(matrix: AdjacencyMatrix, i: int) -> np.int64:
	"""Return the out-degree of vertex i.

	Parameters
	----------
	matrix : AdjacencyMatrix
		Adjacency matrix of shape (n, n): matrix[u, v] = 1 if there is
		an edge u -> v.
	i : int
		Index of the vertex, in [0, n).

	Returns
	-------
	np.int64
		Number of edges leaving vertex i (sum of row i).
	"""
	return np.sum(matrix[i])


def _j_links_to_i(matrix: AdjacencyMatrix, j: int, i: int) -> bool:
	"""Tell whether there is an edge from vertex j to vertex i.

	Parameters
	----------
	matrix : AdjacencyMatrix
		Adjacency matrix of shape (n, n): matrix[u, v] = 1 if there is
		an edge u -> v.
	j : int
		Index of the source vertex, in [0, n).
	i : int
		Index of the target vertex, in [0, n).

	Returns
	-------
	bool
		True if the edge j -> i exists, False otherwise.
	"""
	return bool(matrix[j, i] == 1)


def _compute_M(matrix: AdjacencyMatrix) -> npt.NDArray[np.float64]:
	"""Build the column-stochastic transition matrix of the graph.

	M[i, j] is the probability that the random surfer moves from vertex j
	to vertex i.

	Parameters
	----------
	matrix : AdjacencyMatrix
		Adjacency matrix of shape (n, n).

	Returns
	-------
	npt.NDArray[np.float64]
		Transition matrix of shape (n, n), column-stochastic.
	"""
	n = len(matrix)

	M = np.zeros((n, n))
	for j in range(n):
		nb_neighbors_j = _compute_nb_neighbors(matrix, j)
		if nb_neighbors_j == 0:
			for i in range(n):
				M[i, j] = 1 / n
		else:
			for i in range(n):
				if _j_links_to_i(matrix, j, i):
					M[i, j] = 1 / nb_neighbors_j

	return M


def pagerank(
	matrix: AdjacencyMatrix,
	damping_factor: float = 0.85,
	epsilon: float = 1e-10,
	max_iterations: float | None = None,
	initializer: PageRankInitializer | None = None,
):
	"""Compute the PageRank vector of a graph by power iteration.

	Parameters
	----------
	matrix : AdjacencyMatrix
		Sparse adjacency matrix of shape (n, n).
	damping_factor : float, default 0.85
		Probability of following an edge rather than teleporting.
		Must be in [0, 1).
	epsilon : float, default 1e-10
		Convergence threshold, on the difference between two successive rank vectors.
	max_iterations : int or None, default None
		Maximum number of iterations. If None, iterate until convergence.
	initializer : PageRankInitializer or None, default None
		Provides the rank vector at iteration 0. Its entries must sum
		to 1. If None, a uniform initializer is used (every vertex
		starts with rank 1/n).

	Returns
	-------
	PageRankResult
		Rank vector of shape (n,), whose entries sum to 1.
	"""

	n = len(matrix)

	R = initializer.initialize() if initializer is not None else PageRankUniformInitializer(n).initialize()
	R_next = R
	delta = np.inf  # delta >= epsilon necessarily True at first iteration

	# M computation
	M = _compute_M(matrix)

	remaining_iterations = np.inf if max_iterations is None else max_iterations

	while delta >= epsilon and remaining_iterations > 0:
		# The current R becomes the previous R_next
		R = R_next

		# R_next computation
		R_next = damping_factor * (M @ R) + (1 - damping_factor) / n

		# delta update
		delta = np.linalg.norm(R_next - R, ord=1)

		remaining_iterations -= 1

	return R_next  # R ?


if __name__ == "__main__":
	example = np.array([[0, 1, 1, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 1, 0]], dtype=np.int64)

	R = pagerank(example)
	print(R)
