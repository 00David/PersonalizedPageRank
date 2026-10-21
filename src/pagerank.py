import numpy as np
import numpy.typing as npt

from src.types import AdjacencyMatrix, PageRankInitializer, PageRankResult, PageRankUniformInitializer


def _compute_nb_successors(matrix: AdjacencyMatrix, i: int) -> np.int64:
	"""Return the out-degree of vertex i.

	Parameters
	----------
	matrix : AdjacencyMatrix
		Adjacency matrix of shape (n, n): matrix[u, v] = 1 if there is
		an edge u -> v.
	i : int
		Index of the vertex, in [0, n[.

	Returns
	-------
	np.int64
		Number of edges leaving vertex i (sum of row i).
	"""
	return np.sum(matrix[i])


def _u_links_to_v(matrix: AdjacencyMatrix, u: int, v: int) -> np.bool:
	"""Tell whether there is an edge from vertex u to vertex v.

	Parameters
	----------
	matrix : AdjacencyMatrix
		Adjacency matrix of shape (n, n): matrix[u, v] = 1 if there is
		an edge u -> v.
	u : int
		Index of the source vertex, in [0, n[.
	v : int
		Index of the target vertex, in [0, n[.

	Returns
	-------
	np.bool
		True if the edge j -> i exists, False otherwise.
	"""
	return matrix[u, v] == 1


def _T_initialization(matrix: AdjacencyMatrix) -> npt.NDArray[np.float64]:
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

	T = np.zeros((n, n))
	# Fill the matrix T column by column
	for u in range(n):
		nb_successors_u = _compute_nb_successors(matrix, u)
		if nb_successors_u == 0:
			continue

		# If u has successors, each one gets probability "1/out_degree(u)"
		proba_successors_u = 1 / nb_successors_u
		for v in range(n):
			if _u_links_to_v(matrix, u, v):
				T[v, u] = proba_successors_u

	return T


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


def _sparse_prod_mat_vect(matrix: npt.NDArray[np.float64], vector: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
	"""Compute the product between a (sparse) matrix and a vector.

	Parameters
	----------
	matrix : npt.NDArray[np.float64]
		Matrix of shape (n, n).
	vector : npt.NDArray[np.float64]
		Vector of length n.

	Returns
	-------
	npt.NDArray[np.float64]
		The product between given matrix and vector, being a vector of length n.
	"""
	n = len(matrix)

	U = np.zeros(n)
	for i in range(n):
		for j in range(n):
			if matrix[i, j] != 0:
				U[i] = U[i] + matrix[i, j] * vector[j]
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
	matrix: AdjacencyMatrix,
	tp_probability: float = 0.15,
	epsilon: float = 1e-10,
	max_iterations: float | None = None,
	initializer: PageRankInitializer | None = None,
) -> tuple[PageRankResult, int]:
	"""Compute the PageRank vector of a graph using power iteration method.

	Parameters
	----------
	matrix : AdjacencyMatrix
		Sparse adjacency matrix of shape (n, n).
	tp_probability : float, default 0.15
		Probability of teleporting instead of following an edge.
		Must be in ]0, 1].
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
	tuple[PageRankResult, int]
		Returns the couple made of:
			- Rank vector of length n, whose entries sum to 1.
			- The number of pagerank iterations done.
	"""

	n = len(matrix)

	X_previous = initializer.initialize() if initializer is not None else PageRankUniformInitializer(n).initialize()
	X = X_previous

	T = _T_initialization(matrix)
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
	example = np.array([[0, 1, 1, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 1, 0]], dtype=np.int64)

	R, iter_R = pagerank(example)
	print(f"After {iter_R} iterations, got {R}")
