from typing import Any

import numpy as np
import pytest
from scipy.sparse import csr_array

from src.core_pagerank import transition_matrix_from_AdjacencyMatrix
from src.pagerank import _PR_teleportation_vector, pagerank


@pytest.mark.parametrize("n", [10, 5, 1])
def test_PR_teleportation_vector(n: int):
	I = _PR_teleportation_vector(n)
	assert pytest.approx(1 / n) == I  # for every value


def test_pagerank_symmetric_graph():
	adjacency_matrix = np.array([[0, 1], [1, 0]], dtype=np.int64)
	T = transition_matrix_from_AdjacencyMatrix(adjacency_matrix)

	ranks, iterations = pagerank(T)

	assert iterations > 0
	assert ranks == pytest.approx([0.5, 0.5])


def test_pagerank_redistributes_dangling_mass():
	adjacency_matrix = np.array([[0, 1], [0, 0]], dtype=np.int64)
	T = transition_matrix_from_AdjacencyMatrix(adjacency_matrix)

	ranks, _ = pagerank(T)

	# Vertex 1 is dangling: its rank is teleported uniformly, so
	# x0 = 0.15 / 2 + 0.85 * x1 / 2, with x0 + x1 = 1
	assert ranks.sum() == pytest.approx(1.0)
	assert ranks == pytest.approx([0.5 / 1.425, 0.925 / 1.425])


def test_pagerank_matches_linear_system():
	adjacency_matrix = np.array([[0, 1, 1], [0, 0, 1], [1, 0, 0]], dtype=np.int64)
	T = transition_matrix_from_AdjacencyMatrix(adjacency_matrix)

	ranks, _ = pagerank(T)

	# Stationary state without dangling vertex: (Id - 0.85 * T) @ ranks = 0.15 / n
	expected_ranks = np.linalg.solve(np.eye(3) - 0.85 * T.toarray(), np.full(3, 0.15 / 3))
	assert ranks == pytest.approx(expected_ranks)


def test_pagerank_stops_at_max_iterations():
	adjacency_matrix = np.array([[0, 1, 1], [0, 0, 1], [1, 0, 0]], dtype=np.int64)
	T = transition_matrix_from_AdjacencyMatrix(adjacency_matrix)

	_, iterations = pagerank(T, precision=1e-300, max_iterations=5)

	assert iterations == 5


@pytest.mark.parametrize(
	"parameters",
	[
		{"tp_probability": 0},
		{"tp_probability": 1.5},
		{"precision": 0},
		{"max_iterations": -1},
	],
)
def test_pagerank_rejects_invalid_parameters(parameters: dict[str, Any]):
	adjacency_matrix = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.int64)
	T = transition_matrix_from_AdjacencyMatrix(adjacency_matrix)

	with pytest.raises(ValueError):
		pagerank(T, **parameters)


def test_pagerank_rejects_non_square_matrix():
	T = csr_array(np.ones((2, 3)))

	with pytest.raises(ValueError):
		pagerank(T)
