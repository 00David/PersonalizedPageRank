from pathlib import Path

import numpy as np
from scipy.sparse import csr_array


def load_graph(filepath: str | Path, undirected: bool = False) -> csr_array:
	"""Load a graph from an edge list file (SNAP format).

	Parameters
	----------
	filepath : str or Path
		File with one edge "u v" per line. Lines starting with '#' are ignored.
	undirected : bool, default False
		If True, each edge is added in both directions.

	Returns
	-------
	csr_array
		Adjacency matrix of shape (n, n) in CSR format: graph[u, v] = 1 if edge u -> v.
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
	values = np.ones(len(edges), dtype=np.int64)

	# Built as COO then converted to CSR by SciPy
	return csr_array((values, (src, dst)), shape=(n, n))
