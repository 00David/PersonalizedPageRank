from typing import cast

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

from src.common import AdjacencyMatrix, PageRankResult, Vertex, csr_size
from src.pagerank import _dangling_vertices, transition_matrix_from_AdjacencyMatrix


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
	"""Compute the Personalized PageRank vector by power iteration.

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
	shape = cast(tuple[int, ...], T.shape)  # SciPy does not annotate `shape`: Pylance infers None, hence the cast
	if len(shape) != 2 or shape[0] != shape[1]:
		raise ValueError("T must be a square matrix")
	n = csr_size(T)
	if n == 0:
		raise ValueError("T must contain at least one vertex")
	if not 0 < tp_probability <= 1:
		raise ValueError("tp_probability must be in ]0, 1]")
	if epsilon <= 0:
		raise ValueError("epsilon must be strictly positive")
	if max_iterations is not None and max_iterations < 0:
		raise ValueError("max_iterations must be non-negative")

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
