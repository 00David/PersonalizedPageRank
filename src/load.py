from pathlib import Path

import numpy as np
from scipy.sparse import csr_array


def _is_undirected_graph_file(filepath: str | Path) -> bool:
	"""Guess from the header of a graph file (SNAP format) whether the graph is undirected.

	Parameters
	----------
	filepath : str or Path
		Graph file. Its first line may be a comment, e.g. "# Undirected graph: ..." or "# Directed graph: ...".

	Returns
	-------
	bool
		True if the first line starts with '#' and mentions "Undirected graph" (case insensitive).
		False otherwise: "Directed graph" header, or no header at all.
	"""
	with Path(filepath).open() as file:
		first_line = file.readline()

	return first_line.startswith("#") and "undirected graph" in first_line.lower()


def load_graph(filepath: str | Path) -> csr_array:
	"""Load a graph from an edge list file (SNAP format).

	Parameters
	----------
	filepath : str or Path
		File with one edge "u v" per line. Lines starting with '#' are ignored.
		Directed by default, unless its first line is "# Undirected graph ...".

	Returns
	-------
	csr_array
		Adjacency matrix of shape (n, n) in CSR format: graph[u, v] = 1 if edge u -> v.
		Vertices are renumbered in [0, n[.
	"""
	# edges: [[u0, v0], [u1, v1], ...] with original SNAP ids
	edges = np.loadtxt(filepath, comments="#", dtype=np.int64, ndmin=2)

	# Renumber vertices in [0, n[ (SNAP ids are not contiguous)
	ids, inverse = np.unique(edges, return_inverse=True)
	edges, n = inverse.reshape(edges.shape), len(ids)

	if _is_undirected_graph_file(filepath):
		# Add each edge in both directions: u -> v and v -> u
		edges = np.concatenate([edges, edges[:, ::-1]])

	src, dst = edges[:, 0], edges[:, 1]
	values = np.ones(len(edges), dtype=np.int64)

	# Built as COO then converted to CSR by SciPy, which sums duplicate edges
	# (repeated lines, or both "u v" and "v u" when undirected): faster than np.unique(edges, axis=0)
	graph = csr_array((values, (src, dst)), shape=(n, n))
	graph.data[:] = 1  # a duplicate edge has been summed to 2 (or more): back to 1
	return graph


def load_graphs(folderpath: str | Path) -> dict[str, csr_array]:
	"""Load every graph file (SNAP format, '.txt' extension) of a folder.

	Parameters
	----------
	folderpath : str or Path
		Folder containing the graph files. Subfolders are not explored.
		Directed or undirected is guessed for each file (see load_graph).

	Returns
	-------
	dict[str, csr_array]
		Graph name (file name without its '.txt' extension) -> adjacency matrix in CSR format.
		Ordered by file name; empty if the folder contains no graph file.
	"""
	# sorted: glob order depends on the file system, sorting makes it deterministic
	filepaths = sorted(path for path in Path(folderpath).glob("*.txt") if path.is_file())
	return {filepath.stem: load_graph(filepath) for filepath in filepaths}
