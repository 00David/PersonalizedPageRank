import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

from src.common import PageRankResult, Vertex, csr_size


def sweep_profile(
	matrix: csr_array, degrees: npt.NDArray[np.int64], ranks: PageRankResult
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
	"""Compute the conductance of every sweep set of a rank vector (Andersen, Chung, Lang 2006, section 2.2).

	The vertices of the support of 'ranks' (ranks[v] > 0) are ordered by decreasing ranks[v] / degrees[v]
	(ties: increasing vertex index). The j-th sweep set S_j is made of the first j vertices of this order, and its
	conductance is cut(S_j) / min(vol(S_j), vol(V) - vol(S_j)).

	Computed incrementally: when v is added to S, vol(S) grows by degree(v), and cut(S) grows by the edges from v
	to vertices outside S, minus the edges from v to vertices already in S (no longer cut). Running time
	O(vol(support) + |support| log |support|): only the support of 'ranks' is explored.

	Parameters
	----------
	matrix : csr_array
		Adjacency matrix of shape (n, n) of an undirected graph; CSR format. A loop {v, v} is allowed: stored once,
		it counts once in the degree of v and is never cut.
	degrees : npt.NDArray[np.int64]
		Degree of every vertex of 'matrix' (see compute_degrees, undirected): its number of stored neighbors.
	ranks : PageRankResult
		Non-negative vector of length n, e.g. an (approximate) Personalized PageRank vector.

	Returns
	-------
	tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]
		Returns the pair made of:
			- The sweep order: vertices of the support of 'ranks', by decreasing ranks / degrees.
			- conductances[j]: conductance of the sweep set made of the first j + 1 vertices of the order.
				np.inf when undefined, i.e. when the set or its complement has a null volume (e.g. the whole graph).

	Raises
	------
	ValueError
		If the shapes do not match, if 'ranks' has a negative or non-finite entry, or a vertex of its support has
		no neighbor.
	"""
	n = csr_size(matrix)
	if ranks.shape != (n,) or degrees.shape != (n,):
		raise ValueError(f"ranks and degrees must have shape ({n},)")
	if not np.all(np.isfinite(ranks)) or np.any(ranks < 0):
		raise ValueError("ranks must contain finite, non-negative values")

	support = np.flatnonzero(ranks > 0)
	if np.any(degrees[support] == 0):
		raise ValueError("every vertex with a non-null rank must have at least one neighbor")

	# Sweep order: decreasing rank per degree. Stable sort on the negated values: ties keep the vertex index order
	order = support[np.argsort(-(ranks[support] / degrees[support]), kind="stable")]

	# position[v] = index of v in the order; vertices outside the support come after all of them
	position = np.full(n, len(order), dtype=np.int64)
	position[order] = np.arange(len(order))

	# Rows of the support vertices, in the sweep order: row j holds the neighbors of order[j]
	rows = matrix[order]
	row_of_entry = np.repeat(np.arange(len(order)), np.diff(rows.indptr))
	neighbor_positions = position[rows.indices]

	# For the j-th vertex v: its neighbors already in the sweep set (added before v), and its loops
	earlier_neighbors = np.bincount(row_of_entry, weights=neighbor_positions < row_of_entry, minlength=len(order))
	loops = np.bincount(row_of_entry, weights=neighbor_positions == row_of_entry, minlength=len(order))

	# Adding v: its edges to vertices outside S become cut, its edges to vertices already in S are no longer cut
	order_degrees = degrees[order].astype(np.float64)
	cut = np.cumsum(order_degrees - loops - 2 * earlier_neighbors)
	volume = np.cumsum(order_degrees)
	total_volume = float(degrees.sum())  # vol(V) = 2m, loops counted once

	# Conductance is measured on the side of smaller volume; undefined (np.inf) if one side has a null volume
	smaller_volume = np.minimum(volume, total_volume - volume)
	conductances = np.full(len(order), np.inf)
	defined = smaller_volume > 0
	conductances[defined] = cut[defined] / smaller_volume[defined]

	return order, conductances


def sweepcut(matrix: csr_array, degrees: npt.NDArray[np.int64], ranks: PageRankResult) -> tuple[list[Vertex], float]:
	"""Find the sweep set of smallest conductance of a rank vector (Andersen, Chung, Lang 2006, section 2.2).

	With the (approximate) Personalized PageRank of a start vertex, this is the local community of the start vertex
	(Gleich, Seshadhri 2012, section 2.3). See sweep_profile for the sweep sets and their conductance.

	Parameters
	----------
	matrix : csr_array
		Adjacency matrix of shape (n, n) of an undirected graph; CSR format.
	degrees : npt.NDArray[np.int64]
		Degree of every vertex of 'matrix' (see compute_degrees, undirected).
	ranks : PageRankResult
		Non-negative vector of length n, e.g. an (approximate) Personalized PageRank vector.

	Returns
	-------
	tuple[list[Vertex], float]
		Returns the pair made of:
			- Vertices of the sweep set of smallest conductance, in the sweep order (the first smallest if several).
			- Its conductance, in [0, 1].

	Raises
	------
	ValueError
		If the parameters are invalid (see sweep_profile), or if no sweep set has a defined conductance
		(e.g. the support of 'ranks' is empty).
	"""
	order, conductances = sweep_profile(matrix, degrees, ranks)
	if not np.any(np.isfinite(conductances)):
		raise ValueError("no sweep set with a defined conductance: the support of ranks is empty or the whole graph")

	best = int(np.argmin(conductances))
	return order[: best + 1].tolist(), float(conductances[best])
