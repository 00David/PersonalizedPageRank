import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

from src.common import AdjacencyMatrix, PageRankResult, csr_size
from src.core_pagerank import run_pagerank, transition_matrix_from_AdjacencyMatrix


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


DEFAULT_PR_TP_PROBABILITY: float = 0.15
DEFAULT_PR_PRECISION: float = 1e-10
DEFAULT_PR_MAX_ITERATIONS: None = None


def pagerank(
	T: csr_array,
	tp_probability: float = DEFAULT_PR_TP_PROBABILITY,
	precision: float = DEFAULT_PR_PRECISION,
	max_iterations: int | None = DEFAULT_PR_MAX_ITERATIONS,
) -> tuple[PageRankResult, int]:
	"""Compute the PageRank vector by power iteration, with a uniform teleportation vector (1/n).

	Parameters
	----------
	T : csr_array
		Transition matrix of shape (n, n); CSR format. A zero column
		corresponds to a dangling vertex.
	tp_probability : float, default 0.15
		Probability of teleporting instead of following an edge. Must be in ]0, 1].
	precision : float, default 1e-10
		Stops when the L1 distance between successive vectors is below precision.
	max_iterations : int or None, default None
		Maximum number of iterations. If None, iterate until convergence.

	Returns
	-------
	tuple[PageRankResult, int]
		Returns the pair made of:
			- Rank vector of length n, whose entries sum to 1.
			- The number of pagerank iterations done.
	"""

	tp_vector = _PR_teleportation_vector(csr_size(T))
	return run_pagerank(T, tp_vector, tp_probability, precision, max_iterations)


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

	# T = transition_matrix_from_CSR(load_graph("data/com-dblp.ungraph.txt"))

	PR, iter_PR = pagerank(T)
	print(f"After {iter_PR} iterations, got {PR}")

	example_with_dangling = np.array([[0, 1, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 1, 0]], dtype=np.int64)

	T_with_dangling = transition_matrix_from_AdjacencyMatrix(example_with_dangling)
	PR_with_dangling, iter_PR_with_dangling = pagerank(T_with_dangling)
	print(f"After {iter_PR_with_dangling} iterations, got {PR_with_dangling} for graph with dangling node")
