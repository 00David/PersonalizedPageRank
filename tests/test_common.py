import numpy as np
import pytest
from scipy.sparse import csr_array

from src.common import compute_degrees, csr_size, is_directed, precisions_up_to
from src.load import load_graph


@pytest.mark.parametrize(
	"matrix, expected_size",
	[
		(csr_array(np.array([[1]])), 1),
		(csr_array(np.array([[0, 1], [1, 0]])), 2),
		# Rows without any non-zero value are still counted
		(csr_array(np.array([[0, 1, 1], [0, 0, 0], [0, 0, 0]])), 3),
	],
)
def test_csr_size(matrix: csr_array, expected_size: int):
	assert csr_size(matrix) == expected_size


@pytest.mark.parametrize(
	"finest_precision, expected_precisions",
	[
		(1e-1, [1e-1]),
		(1e-4, [1e-1, 1e-2, 1e-3, 1e-4]),
		(0.001, [1e-1, 1e-2, 1e-3]),  # same as 1e-3, written differently
	],
)
def test_precisions_up_to(finest_precision: float, expected_precisions: list[float]):
	assert precisions_up_to(finest_precision) == pytest.approx(expected_precisions)


def test_precisions_up_to_ends_exactly_at_finest_precision():
	# The last precision is compared with == to the finest precision
	precisions = precisions_up_to(1e-10)
	assert len(precisions) == 10
	assert precisions[-1] == 1e-10


@pytest.mark.parametrize(
	"finest_precision",
	[
		2e-4,  # not a power of 10
		0.5,  # not a power of 10
		1.0,  # power of 10, but above 0.1
		0.0,
		-1e-3,
	],
)
def test_precisions_up_to_rejects_invalid_finest_precision(finest_precision: float):
	with pytest.raises(ValueError):
		precisions_up_to(finest_precision)


@pytest.mark.parametrize(
	"filename, directed",
	[
		("course3-directed.txt", True),  # in + out degrees
		("course3-undirected.txt", False),  # same edges, without orientation: same degrees
	],
)
def test_compute_degrees(filename: str, directed: bool):
	degree = compute_degrees(load_graph(f"tests/data/{filename}"), directed)
	assert np.array_equal(degree, [7, 3, 5, 3, 2, 2, 2, 2])


def test_compute_degrees_undirected_loop():
	# Edge {0, 1} and loop {1, 1}: the loop is stored once in row 1, so it counts once in the degree of 1
	graph = csr_array(np.array([[0, 1], [1, 1]]))
	degree = compute_degrees(graph, directed=False)
	assert np.array_equal(degree, [1, 2])


# Path 0 -> 1 -> 2
path_graph = csr_array(np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]]))


@pytest.mark.parametrize(
	"graph, expected_is_directed",
	[
		(load_graph("tests/data/course3-directed.txt"), True),
		(load_graph("tests/data/course3-undirected.txt"), False),
		(path_graph, True),
	],
)
def test_is_directed(graph: csr_array, expected_is_directed: bool):
	assert is_directed(graph) == expected_is_directed
