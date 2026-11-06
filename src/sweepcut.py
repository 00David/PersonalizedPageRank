from scipy.sparse import csr_array

from src.common import PageRankResult, Vertex


def sweepcut(matrix: csr_array, ranks: PageRankResult) -> tuple[list[Vertex], float]:
	"""Compute the sweepcut.

	Parameters
	----------
	matrix : csr_array
		Adjacency matrix of shape (n, n); CSR format.
	ranks : PageRankResult
		Vector of pagerank results. Each vertex i has its corresponding rank at ranks[i].

	Returns
	-------
	tuple[list[int], float]
		Returns the pair made of:
			- Vertices part of the smallest conductance cut (their indexes in ranks).
			- The conductance value associated to the smallest conductance cut, part of [0, 1].
	"""
	return [0], 0
