import numpy as np
from scipy.sparse import csr_array

from src.common import PageRankResult, Vertex, csr_size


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
	# RANDOM PLACEHOLDER, waiting for the real implementation
	# Community: random vertices, size log-uniform in [1, n/2]. Conductance: log-uniform in [1e-3, 1].
	rng = np.random.default_rng()
	n = csr_size(matrix)
	size = int(10 ** rng.uniform(0, np.log10(max(n // 2, 1))))
	community: list[Vertex] = rng.choice(n, size=size, replace=False).tolist()
	conductance = float(10 ** rng.uniform(-3, 0))
	return community, conductance
