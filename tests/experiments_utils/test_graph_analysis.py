import numpy as np
import pytest
from scipy.sparse import csr_array

from src.experiments_utils.graph_analysis import (
	compute_degrees,
	compute_graph_stats,
	is_directed,
)
from src.load import load_graph

# Path 0 -> 1 -> 2: vertex 2 has no outgoing edge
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


def test_compute_graph_stats_directed():
	graph = load_graph("tests/data/course3-directed.txt")
	stats = compute_graph_stats(graph, True, compute_degrees(graph, True))
	assert stats == pytest.approx(
		{
			"directed": True,
			"vertices": 8,
			"edges": 13,
			"density": 13 / (8 * 7),
			"degree_min": 2,
			"degree_max": 7,
			"degree_mean": 26 / 8,
			"degree_median": 2.5,
			"vertices_without_out_edge": 0,
		}
	)


def test_compute_graph_stats_undirected():
	graph = load_graph("tests/data/course3-undirected.txt")
	stats = compute_graph_stats(graph, False, compute_degrees(graph, False))
	assert stats["directed"] is False
	assert stats["vertices"] == 8
	assert stats["edges"] == 13  # the duplicated line "2 1" is counted once
	assert stats["density"] == pytest.approx(13 / (8 * 7 / 2))
	assert stats["degree_mean"] == pytest.approx(2 * 13 / 8)
	assert stats["degree_median"] == 2.5


def test_compute_graph_stats_vertices_without_out_edge():
	stats = compute_graph_stats(path_graph, True, compute_degrees(path_graph, True))
	assert stats["vertices_without_out_edge"] == 1
