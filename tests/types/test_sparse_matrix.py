import pytest

from src.types.sparse_matrix import SparseMatrix


@pytest.mark.parametrize(
	"sparse, expected_length",
	[
		(SparseMatrix([0.0, 1.0, 2.0], [0, 1, 2], [0, 1, 2, 3]), 3),
		(SparseMatrix([0.0, 1.0], [0, 1], [0, 1, 2]), 2),
		(SparseMatrix([], [], []), 0),
	],
)
def test_length(sparse: SparseMatrix, expected_length: int):
	assert len(sparse) == expected_length


@pytest.mark.parametrize(
	"sparse, expected_initialized",
	[
		(SparseMatrix([0.0, 1.0, 2.0], [0, 1, 2], [0, 1, 2, 3]), True),
		(SparseMatrix([0.0], [0], [0, 1]), True),
		(SparseMatrix([], [], []), False),
		(SparseMatrix([1.0], [], []), False),
		(SparseMatrix([], [1], []), False),
		(SparseMatrix([], [], [1]), False),
		(SparseMatrix([0.0, 1.0], [0], [0]), False),
	],
)
def test_initialized(sparse: SparseMatrix, expected_initialized: bool):
	assert sparse.initialized() == expected_initialized


@pytest.mark.parametrize(
	"sparse, expected_nb_values",
	[
		(SparseMatrix([0.0, 1.0, 2.0], [0, 1, 2], [0, 1, 2, 3]), 3),
		(SparseMatrix([0.0], [0], [0, 1]), 1),
		(SparseMatrix([], [], []), 0),
	],
)
def test_nb_values(sparse: SparseMatrix, expected_nb_values: int):
	assert sparse.nb_values() == expected_nb_values


@pytest.mark.parametrize(
	"sparse, y, x, expected_value_got",
	[
		(SparseMatrix([0.0, 1.0, 2.0], [0, 1, 2], [0, 1, 2, 3]), 2, 2, 2.0),
		(SparseMatrix([0.0, 1.0], [0, 1], [0, 1, 2]), 1, 1, 1.0),
		(SparseMatrix([0.0, 1.0], [0, 1], [0, 1, 2]), 1, 0, 0.0),
		(SparseMatrix([1.0], [0], [0, 0, 1]), 0, 0, 0.0),
	],
)
def test_get(sparse: SparseMatrix, y: int, x: int, expected_value_got: float):
	assert sparse.get(y, x) == pytest.approx(expected_value_got)


@pytest.mark.parametrize(
	"sparse, y, x",
	[
		(SparseMatrix([0.0, 1.0], [0, 1], [0, 1, 2]), 2, 0),
		(SparseMatrix([0.0, 1.0], [0, 1], [0, 1, 2]), 0, 2),
		(SparseMatrix([0.0, 1.0], [0, 1], [0, 1, 2]), -1, 1),
		(SparseMatrix([0.0, 1.0], [0, 1], [0, 1, 2]), 1, -1),
		(SparseMatrix([], [], []), 0, 0),
	],
)
def test_get_index_error(sparse: SparseMatrix, y: int, x: int):
	with pytest.raises(IndexError):
		sparse.get(y, x)
