import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

from src.common import AdjacencyMatrix, PageRankResult, Vertex
from src.pagerank import T_PR_initialization_from_AdjacencyMatrix, _dangling_vertices


DEFAULT_PPR_TP_PROBABILITY: float = 0.15
DEFAULT_PPR_EPSILON: float = 1e-9
DEFAULT_PPR_MAX_ITERATIONS: None = None


def personalized_pagerank(
	T: csr_array,
	personalization: Vertex | npt.ArrayLike,
	tp_probability: float = DEFAULT_PPR_TP_PROBABILITY,
	epsilon: float = DEFAULT_PPR_EPSILON,
	max_iterations: int | None = None,
) -> tuple[PageRankResult, int]:
	"""Compute the Personalized PageRank vector by power iteration.

	Parameters
	----------
	T : csr_array
		Column-stochastic transition matrix in CSR format. A zero column
		corresponds to a dangling vertex.
	personalization : Vertex or array-like
		Vertex index to personalize around, or a non-negative probability
		vector of length ``len(T)``.
	tp_probability : float, default 0.15
		Probability of teleporting to the personalization distribution. Must be
		in ``]0, 1]``.
	epsilon : float, default 1e-10
		Stops when the L1 distance between successive vectors is below epsilon.
	max_iterations : int or None, default None
		Maximum number of iterations. If None, iterate until convergence.

	Returns
	-------
	tuple[PageRankResult, int]
		Personalized rank vector, whose entries sum to 1, and the number of
		iterations performed.

	Raises
	------
	ValueError
		If the graph, personalization distribution, or iteration parameters are
		invalid.
	"""
	if T.ndim != 2 or T.shape[0] != T.shape[1]:
		raise ValueError("T must be a square matrix")
	n = T.shape[0]
	if n == 0:
		raise ValueError("T must contain at least one vertex")
	if not 0 < tp_probability <= 1:
		raise ValueError("tp_probability must be in ]0, 1]")
	if epsilon <= 0:
		raise ValueError("epsilon must be strictly positive")
	if max_iterations is not None and max_iterations < 0:
		raise ValueError("max_iterations must be non-negative")

	if isinstance(personalization, (int, np.integer)):
		if not 0 <= personalization < n:
			raise ValueError(f"personalization vertex must be in [0, {n}[")
		# Create a personalization vector with 1 at the specified vertex and 0 elsewhere
		personalization_vector = np.zeros(n, dtype=np.float64)
		personalization_vector[personalization] = 1.0
	else:
		personalization_vector = np.asarray(personalization, dtype=np.float64)
		if personalization_vector.shape != (n,):
			raise ValueError(f"personalization must have shape ({n},)")
		if not np.all(np.isfinite(personalization_vector)) or np.any(personalization_vector < 0):
			raise ValueError("personalization must contain finite, non-negative values")
		if not np.isclose(personalization_vector.sum(), 1.0):
			raise ValueError("personalization must sum to 1")

	dangling_mask = _dangling_vertices(T)
	rank = personalization_vector.copy()
	delta = np.inf
	iterations = 0

	while delta >= epsilon and (max_iterations is None or iterations < max_iterations):
		dangling_mass = rank[dangling_mask].sum()

		next_rank = (1.0 - tp_probability) * np.asarray(T @ rank).ravel()
		next_rank += (tp_probability + (1.0 - tp_probability) * dangling_mass) * personalization_vector

		delta = float(np.linalg.norm(next_rank - rank, ord=1))
		rank = next_rank
		iterations += 1

	return rank, iterations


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
	T = T_PR_initialization_from_AdjacencyMatrix(example)
	# T = T_PR_initialization_from_AdjacencyMatrix("data/com-dblp.ungraph.txt")

	personalization_vertex = 0

	PPR, iter_PPR = personalized_pagerank(T, personalization=personalization_vertex)
	print(f"After {iter_PPR} iterations, got {PPR} for personalization vertex {personalization_vertex}")

	personalization_vector = np.array([0.25, 0.25, 0.25, 0.25])

	PPR_vector, iter_PPR_vector = personalized_pagerank(T, personalization=personalization_vector)
	print(f"After {iter_PPR_vector} iterations, got {PPR_vector} for personalization vector {personalization_vector}")

	example_with_dangling = np.array([
		[0, 1, 1, 0],
		[0, 0, 1, 0],
		[0, 0, 0, 0],
		[0, 0, 1, 0]
	], dtype=np.int64)

	T_with_dangling = T_PR_initialization_from_AdjacencyMatrix(example_with_dangling)
	PPR_with_dangling, iter_PPR_with_dangling = personalized_pagerank(
		T_with_dangling, personalization=personalization_vector
	)
	print(
		f"After {iter_PPR_with_dangling} iterations, got {PPR_with_dangling} "
		f"for personalization vector {personalization_vector} with dangling node"
	)
