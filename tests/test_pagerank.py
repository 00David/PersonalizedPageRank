import numpy as np
import numpy.typing as npt
import pytest

from src.common import AdjacencyMatrix
from src.load import load_graph
from src.pagerank import (
	T_PR_initialization_from_AdjacencyMatrix,
	T_PR_initialization_from_CSR,
	_X_initialization,
	_I_initialization,
	_normalize,
	_dangling_vertices,
	pagerank,
	pagerank_correction
)

# same graph as the one slide 105 in the 3rd course
course3_matrix: AdjacencyMatrix = np.array(
	[
		[0, 1, 1, 1, 0, 0, 0, 0],
		[0, 0, 1, 0, 1, 0, 0, 0],
		[0, 0, 0, 0, 0, 0, 1, 1],
		[0, 0, 1, 0, 0, 1, 0, 0],
		[1, 0, 0, 0, 0, 0, 0, 0],
		[1, 0, 0, 0, 0, 0, 0, 0],
		[1, 0, 0, 0, 0, 0, 0, 0],
		[1, 0, 0, 0, 0, 0, 0, 0],
	],
	dtype=np.int64,
)

expected_course3_sparse_values = np.array(
	[1, 1, 1, 1, 1 / 3, 1 / 3, 1 / 2, 1 / 2, 1 / 3, 1 / 2, 1 / 2, 1 / 2, 1 / 2], dtype=np.float64
)
expected_course3_sparse_column_index = np.array([4, 5, 6, 7, 0, 0, 1, 3, 0, 1, 3, 2, 2], dtype=np.int64)
expected_course3_sparse_row_index = np.array([0, 4, 5, 8, 9, 10, 11, 12, 13], dtype=np.int64)


def test_T_PR_initialization_from_AdjacencyMatrix():
	sparse = T_PR_initialization_from_AdjacencyMatrix(course3_matrix)
	assert sparse.data == pytest.approx(expected_course3_sparse_values)
	assert sparse.indices == pytest.approx(expected_course3_sparse_column_index)
	assert sparse.indptr == pytest.approx(expected_course3_sparse_row_index)


def test_T_PR_initialization_from_CSR():
	sparse = T_PR_initialization_from_CSR(load_graph("tests/data/course3-directed.txt"))
	assert sparse.data == pytest.approx(expected_course3_sparse_values)
	assert sparse.indices == pytest.approx(expected_course3_sparse_column_index)
	assert sparse.indptr == pytest.approx(expected_course3_sparse_row_index)


@pytest.mark.parametrize("n", [10, 5, 1])
def test_X_initialization(n: int):
	X = _X_initialization(n)
	assert len(X) == n
	assert pytest.approx(1 / n) == X  # for every 'X' value


@pytest.mark.parametrize("n", [10, 5, 1])
def test_I_initialization(n: int):
	I = _I_initialization(n)
	assert pytest.approx(1 / n) == I  # for every 'I' value


@pytest.mark.parametrize(
	"vector, expected_normalized_vector",
	[
		(np.array([1.0, 2.0, 3.0]), np.array([1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0])),
		(np.array([0.5, 14.0, 3.0]), np.array([0.5 / 17.5, 14.0 / 17.5, 3.0 / 17.5])),
		(np.array([0.0, 14.0, 3.0]), np.array([0.0, 14.0 / 17.0, 3.0 / 17.0])),
	],
)
def test_normalize(vector: npt.NDArray[np.float64], expected_normalized_vector: npt.NDArray[np.float64]):
	normalized_vector = _normalize(vector)
	assert normalized_vector == pytest.approx(expected_normalized_vector)