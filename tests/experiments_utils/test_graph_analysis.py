import numpy as np
import pytest
from scipy.sparse import csr_array

from src.experiments_utils.graph_analysis import compute_degrees, is_directed
from src.load import load_graph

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
	# Edge {0, 1} and loop {1, 1}: the loop counts twice in the degree of 1
	graph = csr_array(np.array([[0, 1], [1, 1]]))
	degree = compute_degrees(graph, directed=False)
	assert np.array_equal(degree, [1, 3])
