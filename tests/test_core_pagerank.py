import numpy as np
import pytest

from src.common import AdjacencyMatrix
from src.core_pagerank import transition_matrix_from_AdjacencyMatrix, transition_matrix_from_CSR
from src.load import load_graph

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


def test_transition_matrix_from_AdjacencyMatrix():
	sparse = transition_matrix_from_AdjacencyMatrix(course3_matrix)
	assert sparse.data == pytest.approx(expected_course3_sparse_values)
	assert sparse.indices == pytest.approx(expected_course3_sparse_column_index)
	assert sparse.indptr == pytest.approx(expected_course3_sparse_row_index)


def test_transition_matrix_from_CSR():
	sparse = transition_matrix_from_CSR(load_graph("tests/data/course3-directed.txt"))
	assert sparse.data == pytest.approx(expected_course3_sparse_values)
	assert sparse.indices == pytest.approx(expected_course3_sparse_column_index)
	assert sparse.indptr == pytest.approx(expected_course3_sparse_row_index)
