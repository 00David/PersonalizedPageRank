from collections import deque

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

from src.common import AdjacencyMatrix, PageRankResult, Vertex, csr_size
from src.core_pagerank import run_pagerank
from src.pagerank import transition_matrix_from_AdjacencyMatrix


def undirected_degrees(matrix: csr_array) -> npt.NDArray[np.int64]:
	"""Compute the degree of every vertex of an undirected graph, as used by approximate_personalized_pagerank.

	Parameters
	----------
	matrix : csr_array
		Adjacency matrix of shape (n, n) of an undirected graph; CSR format.

	Returns
	-------
	npt.NDArray[np.int64]
		Vector of length n: degree of every vertex.
	"""
	# Each edge {u, v} is stored in both rows u and v, so the length of row u is the degree of u
	return np.diff(matrix.indptr).astype(np.int64)


def _PPR_teleportation_vector(n: int, v: Vertex) -> npt.NDArray[np.float64]:
	"""Build the personalized teleportation vector,
	where only the given vertex has a probability 1.0, and other vertices have 0.0.

	Parameters
	----------
	n : int
		Number of vertices, i.e. the resulting vector length.
	v : Vertex
		Only vertex having a non-null probability.

	Returns
	-------
	npt.NDArray[np.float64]
		Teleportation probability vector of length n, whose only non-null entry is 1.0 for the given vertex
	"""
	tp_vector = np.zeros(n, dtype=np.float64)
	tp_vector[v] = 1.0
	return tp_vector


DEFAULT_PPR_TP_PROBABILITY: float = 0.15
DEFAULT_PPR_PRECISION: float = 1e-10
DEFAULT_PPR_MAX_ITERATIONS: None = None


def personalized_pagerank(
	T: csr_array,
	start: Vertex | npt.ArrayLike,
	tp_probability: float = DEFAULT_PPR_TP_PROBABILITY,
	epsilon: float = DEFAULT_PPR_PRECISION,
	max_iterations: int | None = DEFAULT_PPR_MAX_ITERATIONS,
) -> tuple[PageRankResult, int]:
	"""Compute the Personalized PageRank vector by power iteration, teleporting to `start`
	(all on the start vertex, or along the given probability vector).

	Parameters
	----------
	T : csr_array
		Transition matrix of shape (n, n); CSR format. A zero column
		corresponds to a dangling vertex.
	start : Vertex or array-like
		Start vertex index, or a non-negative teleportation probability vector of length n.
	tp_probability : float, default 0.15
		Probability of teleporting according to the teleportation vector. Must be in ]0, 1].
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

	Raises
	------
	ValueError
		If the graph, start, or iteration parameters are invalid.
	"""
	n = csr_size(T)
	if isinstance(start, (int, np.integer)):
		if not 0 <= start < n:
			raise ValueError(f"start vertex must be in [0, {n}[")
		tp_vector = _PPR_teleportation_vector(n, int(start))
	else:
		tp_vector = np.asarray(start, dtype=np.float64)
		if tp_vector.shape != (n,):
			raise ValueError(f"teleportation vector must have shape ({n},)")
		if not np.all(np.isfinite(tp_vector)) or np.any(tp_vector < 0):
			raise ValueError("teleportation vector must contain finite, non-negative values")
		if not np.isclose(tp_vector.sum(), 1.0):
			raise ValueError("teleportation vector must sum to 1")

	return run_pagerank(T, tp_vector, tp_probability, epsilon, max_iterations)


DEFAULT_PPR_CLUSTER_SIZE: int = 100


def approximate_personalized_pagerank(
	matrix: csr_array,
	degrees: npt.NDArray[np.int64],
	start: int,
	sigma: int = DEFAULT_PPR_CLUSTER_SIZE,
	tp_probability: float = DEFAULT_PPR_TP_PROBABILITY,
	max_iterations: int | None = DEFAULT_PPR_MAX_ITERATIONS,
) -> tuple[PageRankResult, npt.NDArray[np.float64], int]:
	"""Compute the Personalized PageRank vector by approximation.

	Parameters
	----------
	matrix : csr_array
		Adjacency matrix of shape (n, n); CSR format.
	degrees : npt.NDArray[np.int64]
		Degree of every vertex of 'matrix' (see undirected_degrees).
	start : int
		Start vertex, being its index in the given matrix and returned vectors.
	sigma : int, default 100
		Desired cluster size. Must be at least 1. Gives the residual threshold per degree epsilon = 1 / (10 * sigma):
		stops when every vertex v has residuals[v] < epsilon * degree(v).
	tp_probability : float, default 0.15
		Probability of teleporting instead of following an edge. Must be in ]0, 1].
	max_iterations : int or None, default None
		Maximum number of iterations. If None, iterate until convergence.

	Returns
	-------
	tuple[PageRankResult, npt.NDArray[np.float64], int]
		Returns the triple made of:
			- Rank vector of length n, nonnegative, whose entries with residual entries sum to 1.
			- Residual vector of length n, nonnegative.
			- The number of personalized pagerank iterations done.

	Raises
	------
	ValueError
		If start is not a vertex with at least one neighbor, or if a parameter is out of its range.
	"""
	n = csr_size(matrix)
	if not 0 <= start < n:
		raise ValueError(f"start vertex must be in [0, {n}[")
	if degrees[start] == 0:
		# No neighbor to push to: its residual would never go below the threshold
		raise ValueError("start vertex must have at least one neighbor")
	if sigma < 1:
		raise ValueError("sigma must be at least 1")
	if not 0 < tp_probability <= 1:
		raise ValueError("tp_probability must be in ]0, 1]")
	if max_iterations is not None and max_iterations < 0:
		raise ValueError("max_iterations must be non-negative")

	indptr = matrix.indptr
	indices = matrix.indices

	epsilon = 1.0 / (10.0 * sigma)

	ranks = np.zeros(n, dtype=np.float64)
	residuals = _PPR_teleportation_vector(n, start)

	# At start, only the given 'start' vertex might be pushed
	to_push: deque[Vertex] = deque()
	if residuals[start] >= epsilon * degrees[start]:
		to_push.append(start)

	iterations = 0
	while to_push and (max_iterations is None or iterations < max_iterations):
		# u extracted from the queue
		u = to_push.popleft()

		old_residual_u = residuals[u]

		ranks[u] = ranks[u] + tp_probability * residuals[u]  # update u rank
		residuals[u] = ((1 - tp_probability) * residuals[u]) / 2.0  # update u residual
		# u re-enters the queue when crossing the threshold again
		if residuals[u] >= epsilon * degrees[u]:
			to_push.append(u)

		# Each neighbor v of u receives the same share of residuals(u)
		share = (1 - tp_probability) * old_residual_u / (2.0 * degrees[u])

		# All the neighbors of u receive at once their share
		neighbors = indices[indptr[u] : indptr[u + 1]]
		old_residuals = residuals[neighbors]
		residuals[neighbors] = old_residuals + share

		# Neighbors enter the queue only when crossing the threshold: never twice in the queue
		thresholds = epsilon * degrees[neighbors]
		crossing = (old_residuals < thresholds) & (residuals[neighbors] >= thresholds)
		to_push.extend(neighbors[crossing].tolist())

		iterations += 1

	return ranks, residuals, iterations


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
	# T = T_PR_initialization_from_AdjacencyMatrix("data/com-dblp.ungraph.txt")

	start = 0

	PPR, iter_PPR = personalized_pagerank(T, start)
	print(f"After {iter_PPR} iterations, got {PPR} for start vertex {start}")

	tp_vector = np.array([0.25, 0.25, 0.25, 0.25])

	PPR_vector, iter_PPR_vector = personalized_pagerank(T, tp_vector)
	print(f"After {iter_PPR_vector} iterations, got {PPR_vector} for teleportation vector {tp_vector}")

	example_with_dangling = np.array([[0, 1, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 1, 0]], dtype=np.int64)

	T_with_dangling = transition_matrix_from_AdjacencyMatrix(example_with_dangling)
	PPR_with_dangling, iter_PPR_with_dangling = personalized_pagerank(T_with_dangling, tp_vector)
	print(
		f"After {iter_PPR_with_dangling} iterations, got {PPR_with_dangling} "
		f"for teleportation vector {tp_vector} with dangling node"
	)
