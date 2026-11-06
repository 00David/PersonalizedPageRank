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


def _PR_teleportation_vector(n: int) -> npt.NDArray[np.float64]:
	"""Build the uniform teleportation vector, where every entry is 1/n.

	Parameters
	----------
	n : int
		Number of vertices, i.e. the resulting vector length.

	Returns
	-------
	npt.NDArray[np.float64]
		Teleportation probability vector of length n, whose entries sum to 1.
	"""
	return np.full(n, 1 / n)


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


DEFAULT_PR_TP_PROBABILITY: float = 0.15
DEFAULT_PR_PRECISION: float = 1e-10
DEFAULT_PR_MAX_ITERATIONS: None = None


def old_pagerank(
	T: csr_array,
	tp_probability: float = DEFAULT_PR_TP_PROBABILITY,
	epsilon: float = DEFAULT_PR_PRECISION,
	max_iterations: float | None = DEFAULT_PR_MAX_ITERATIONS,
) -> tuple[PageRankResult, int]:
	"""Compute the PageRank vector by power iteration.

	Parameters
	----------
	T : csr_array
		Transition matrix of shape (n, n); CSR format. A zero column
		corresponds to a dangling vertex.
	tp_probability : float, default 0.15
		Probability of teleporting instead of following an edge. Must be in ]0, 1].
	epsilon : float, default 1e-10
		Stops when the L1 distance between successive vectors is below epsilon.
	max_iterations : int or None, default None
		Maximum number of iterations. If None, iterate until convergence.

	Returns
	-------
	tuple[PageRankResult, int]
		Returns the pair made of:
			- Rank vector of length n, whose entries sum to 1.
			- The number of pagerank iterations done.
	"""

	n = csr_size(T)

	tp_vector = _PR_teleportation_vector(n)
	ranks = tp_vector.copy()

	delta = np.inf  # delta >= epsilon necessarily True at first iteration
	iterations = 0

	while delta >= epsilon and (max_iterations is None or iterations < max_iterations):
		previous_ranks = ranks

		ranks = (1.0 - tp_probability) * (T @ previous_ranks) + tp_probability * tp_vector
		ranks = _normalize(ranks)

		delta = np.linalg.norm(ranks - previous_ranks, ord=1)
		iterations += 1

	return ranks, iterations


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


def pagerank(
	T: csr_array,
	tp_probability: float = DEFAULT_PR_TP_PROBABILITY,
	epsilon: float = DEFAULT_PR_PRECISION,
	max_iterations: int | None = DEFAULT_PR_MAX_ITERATIONS,
) -> tuple[PageRankResult, int]:
	"""Compute the PageRank vector by power iteration.

	Parameters
	----------
	T : csr_array
		Transition matrix of shape (n, n); CSR format. A zero column
		corresponds to a dangling vertex.
	tp_probability : float, default 0.15
		Probability of teleporting instead of following an edge. Must be in ]0, 1].
	epsilon : float, default 1e-10
		Stops when the L1 distance between successive vectors is below epsilon.
	max_iterations : int or None, default None
		Maximum number of iterations. If None, iterate until convergence.

	Returns
	-------
	tuple[PageRankResult, int]
		Returns the pair made of:
			- Rank vector of length n, whose entries sum to 1.
			- The number of pagerank iterations done.
	"""

	n = csr_size(T)

	tp_vector = _PR_teleportation_vector(n)
	ranks = tp_vector.copy()
	dangling_mask = _dangling_vertices(T)

	# Probability of following an edge instead of teleporting
	following_edges_probability = 1.0 - tp_probability

	delta = np.inf  # delta >= epsilon necessarily True at first iteration
	iterations = 0

	while delta >= epsilon and (max_iterations is None or iterations < max_iterations):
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
	T = transition_matrix_from_AdjacencyMatrix(example)
	# T = T_initialization_from_graph(load_graph("data/com-dblp.ungraph.txt"))

	PR, iter_PR = old_pagerank(T)
	print(f"After {iter_PR} iterations, got {PR}")

	PR_correction, iter_PR_correction = pagerank(T)
	print(f"After {iter_PR_correction} iterations, got {PR_correction} (corrected)")

	example_with_dangling = np.array([[0, 1, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 1, 0]], dtype=np.int64)

	T_with_dangling = transition_matrix_from_AdjacencyMatrix(example_with_dangling)
	PR_with_dangling, iter_PR_with_dangling = old_pagerank(T_with_dangling)
	print(f"After {iter_PR_with_dangling} iterations, got {PR_with_dangling} for graph with dangling nodes")
	PR_with_dangling_correction, iter_PR_with_dangling_correction = pagerank(T_with_dangling)
	print(
		f"After {iter_PR_with_dangling_correction} iterations, got {PR_with_dangling_correction} "
		"for graph with dangling nodes (corrected)"
	)
