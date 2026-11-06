import numpy as np
import pytest

from src.core_pagerank import transition_matrix_from_AdjacencyMatrix
from src.pagerank import pagerank
from src.personalized_pagerank import personalized_pagerank


def test_personalized_pagerank_with_source_vertex():
	adjacency_matrix = np.array([[0, 1], [1, 0]], dtype=np.int64)
	T = transition_matrix_from_AdjacencyMatrix(adjacency_matrix)

	rank, iterations = personalized_pagerank(T, 0)

	assert iterations > 0
	assert rank == pytest.approx([1 / 1.85, 0.85 / 1.85])


def test_personalized_pagerank_redistributes_dangling_mass():
	adjacency_matrix = np.array([[0, 1], [0, 0]], dtype=np.int64)
	T = transition_matrix_from_AdjacencyMatrix(adjacency_matrix)

	rank, _ = personalized_pagerank(T, 0)

	assert rank.sum() == pytest.approx(1.0)
	assert rank[1] == pytest.approx(0.85 * rank[0])


def test_uniform_personalization_matches_pagerank():
	adjacency_matrix = np.array([[0, 1, 1], [0, 0, 1], [1, 0, 0]], dtype=np.int64)
	T = transition_matrix_from_AdjacencyMatrix(adjacency_matrix)
	personalization = np.full(3, 1 / 3)

	personalized_rank, _ = personalized_pagerank(T, personalization)
	rank, _ = pagerank(T)

	assert personalized_rank == pytest.approx(rank)


@pytest.mark.parametrize(
	"personalization",
	[
		-1,
		3,
		[1.0, 0.0],
		[0.5, 0.6, -0.1],
		[0.5, 0.5, np.inf],
	],
)
def test_personalized_pagerank_rejects_invalid_personalization(personalization):
	adjacency_matrix = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.int64)
	T = transition_matrix_from_AdjacencyMatrix(adjacency_matrix)

	with pytest.raises(ValueError):
		personalized_pagerank(T, personalization)
