import math

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

type Vertex = int
"""A graph vertex corresponds to a unique integer (in the graph)"""

type AdjacencyMatrix = npt.NDArray[np.int64]
"""A graph corresponds to an adjacency matrix of shape (n, n).
Considering G an AdjacencyMatrix:
For a given vertex i and its G[i] vector, for each index j in this vector,
if G[i][j] == 1, then j is a neighbor of i. The relation is symmetrical.
"""

type PageRankResult = npt.NDArray[np.float64]
"""A page rank result corresponds to a vector of 'n' probabilities:
for an input graph containing 'n' vertices, the page rank algorithm should return
a result having their respective ranking, as probabilities."""


def csr_size(matrix: csr_array) -> int:
	"""Return the number of rows (equivalently, columns) of a square sparse adjacency matrix.

	Parameters
	----------
	matrix : csr_array
		Adjacency matrix of shape (n, n); CSR format.

	Returns
	-------
	int
		The number of rows (equivalently, columns) of the given square matrix.
	"""
	return len(matrix.indptr) - 1


def precisions_up_to(finest_precision: float) -> list[float]:
	"""Return the precisions of an experiment: the powers of 10 from 1e-1 down to finest_precision.

	E.g. 1e-4 -> [1e-1, 1e-2, 1e-3, 1e-4].

	Raises
	------
	ValueError
		If finest_precision is not a power of 10 at most 0.1.
	"""
	exponent = round(-math.log10(finest_precision)) if finest_precision > 0 else 0
	if exponent < 1 or not math.isclose(finest_precision, 10.0**-exponent, rel_tol=1e-9):
		raise ValueError(f"the finest precision must be a power of 10, at most 0.1 (e.g. 1e-6), not {finest_precision}")
	return [10.0**-k for k in range(1, exponent + 1)]
