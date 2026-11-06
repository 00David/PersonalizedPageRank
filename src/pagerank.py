from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

from src.models.common import AdjacencyMatrix, PageRankResult
from src.models.page_rank_initializer import PageRankInitializer, PageRankUniformInitializer


def T_initialization_from_AdjacencyMatrix(matrix: AdjacencyMatrix) -> csr_array:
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


def T_initialization_from_FilePath(filepath: str | Path, undirected: bool = False) -> csr_array:
	"""Build the transition matrix T from an edge list file (SNAP format).

	Parameters
	----------
	filepath : str or Path
		File with one edge "u v" per line. Lines starting with '#' are ignored.
	undirected : bool, default False
		If True, each edge is added in both directions.

	Returns
	-------
	csr_array
		T in CSR format: T[v, u] = 1 / out_degree(u) if edge u -> v.
		Vertices are renumbered in [0, n[.
	"""
	# edges: [[u0, v0], [u1, v1], ...] with original SNAP ids
	edges = np.loadtxt(filepath, comments="#", dtype=np.int64, ndmin=2)

	# Renumber vertices in [0, n[ (SNAP ids are not contiguous)
	# ids[i] = original id of vertex i
	# reshape: np.unique flattens its input, we restore the (m, 2) shape
	ids, inverse = np.unique(edges, return_inverse=True)
	edges = inverse.reshape(edges.shape)
	n = len(ids)

	if undirected:
		# Add each edge in both directions: u -> v and v -> u
		edges = np.concatenate([edges, edges[:, ::-1]])

	# Remove duplicate edges (repeated lines, or both "u v" and "v u" when undirected)
	edges = np.unique(edges, axis=0)

	src, dst = edges[:, 0], edges[:, 1]

	# out_degree[u] = number of edges leaving u
	out_degree = np.bincount(src, minlength=n)

	# Edge u -> v gives T[v, u] = 1 / out_degree(u): row = dst, column = src
	# No division by zero: every u in src has at least one outgoing edge
	values = 1 / out_degree[src]

	# Built as COO then converted to CSR by SciPy
	return csr_array((values, (dst, src)), shape=(n, n))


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
	T: csr_array,
	tp_probability: float = 0.15,
	epsilon: float = 1e-10,
	max_iterations: float | None = None,
	initializer: PageRankInitializer | None = None,
) -> tuple[PageRankResult, int]:
	"""Compute the PageRank vector by power iteration.

	Parameters
	----------
	T : csr_array
		Transition matrix of shape (n, n); CSR format.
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

	n = len(T.indptr) - 1

	X_previous = initializer.initialize() if initializer is not None else PageRankUniformInitializer(n).initialize()
	X = X_previous

	I = _I_initialization(n)

	delta = np.inf  # delta >= epsilon necessarily True at first iteration
	iterations = 0
	remaining_iterations = np.inf if max_iterations is None else max_iterations

	while delta >= epsilon and remaining_iterations > 0:
		X_previous = X

		X = T @ X_previous * (1 - tp_probability) + tp_probability * I
		X = _normalize(X)

		delta = np.linalg.norm(X - X_previous, ord=1)
		iterations += 1
		remaining_iterations -= 1

	return X, iterations


def _dangling_vertices(T: csr_array) -> npt.NDArray[np.bool_]:
    """Return a boolean mask where True indicates a dangling vertex."""
    n = T.shape[1]
    has_outgoing = np.zeros(n, dtype=np.bool_)
    has_outgoing[T.indices] = True
    return ~has_outgoing

def pagerank_correction(
    T: csr_array,
    tp_probability: float = 0.15,
    epsilon: float = 1e-10,
    max_iterations: int | None = None,
    initializer: PageRankInitializer | None = None,
) -> tuple[PageRankResult, int]:
	
    n = T.shape[0]

    X = (
        initializer.initialize().astype(np.float64)
        if initializer is not None
        else PageRankUniformInitializer(n).initialize()
    )
    I = _I_initialization(n)
    dangling_mask = _dangling_vertices(T)

    delta = np.inf
    iterations = 0

    while delta >= epsilon and (max_iterations is None or iterations < max_iterations):
        X_previous = X
        dangling_mass = X_previous[dangling_mask].sum()

        X = (1.0 - tp_probability) * np.asarray(T @ X_previous).ravel()
        X += (tp_probability + (1.0 - tp_probability) * dangling_mass) * I

        delta = float(np.linalg.norm(X - X_previous, ord=1))
        iterations += 1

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

	PR_correction, iter_PR_correction = pagerank_correction(T)
	print(f"After {iter_PR_correction} iterations, got {PR_correction} (corrected)")

	example_with_dangling = np.array([
		[0, 1, 1, 0],
		[0, 0, 1, 0],
		[0, 0, 0, 0],
		[0, 0, 1, 0]
	], dtype=np.int64)

	T_with_dangling = T_initialization_from_AdjacencyMatrix(example_with_dangling)
	PR_with_dangling, iter_PR_with_dangling = pagerank(T_with_dangling)
	print(f"After {iter_PR_with_dangling} iterations, got {PR_with_dangling} for graph with dangling nodes")
	PR_with_dangling_correction, iter_PR_with_dangling_correction = pagerank_correction(T_with_dangling)
	print(
		f"After {iter_PR_with_dangling_correction} iterations, got {PR_with_dangling_correction} "
		"for graph with dangling nodes (corrected)"
	)