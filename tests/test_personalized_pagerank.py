import numpy as np
import pytest
from scipy.sparse import csr_array

from src.common import compute_degrees
from src.core_pagerank import transition_matrix_from_AdjacencyMatrix
from src.pagerank import pagerank
from src.personalized_pagerank import personalized_pagerank, personalized_pagerank_push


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


# Approximate Personalized PageRank (push). One push of u, with r = residuals[u] and alpha = tp_probability:
#   ranks[u] += alpha * r, residuals[u] = (1 - alpha) * r / 2,
#   each neighbor v: residuals[v] += (1 - alpha) * r / (2 d(u))
# With alpha = 0.5 and small degrees, every value below is a dyadic fraction or a simple one, computable by hand.

# Single edge {0, 1}: degrees [1, 1]
edge = csr_array(np.array([[0, 1], [1, 0]], dtype=np.int64))
edge_degrees = compute_degrees(edge, False)
# Star centered on 0 with leaves 1, 2, 3: degrees [3, 1, 1, 1]
star = csr_array(
	np.array(
		[
			[0, 1, 1, 1],
			[1, 0, 0, 0],
			[1, 0, 0, 0],
			[1, 0, 0, 0],
		],
		dtype=np.int64,
	)
)
star_degrees = compute_degrees(star, False)


def test_push_single_push_on_a_star():
	# Start 0: 1 >= 0.1 * 3, pushed once: ranks[0] = 0.5, residuals[0] = 0.5 / 2 = 0.25 (< 0.3, not pushed again),
	# each leaf receives 0.5 / (2 * 3) = 1/12 (< 0.1 * 1, not pushed)
	ranks, residuals, iterations = personalized_pagerank_push(star, star_degrees, 0, precision=0.1, tp_probability=0.5)

	assert iterations == 1
	assert ranks == pytest.approx([0.5, 0, 0, 0])
	assert residuals == pytest.approx([0.25, 1 / 12, 1 / 12, 1 / 12])


def test_push_on_an_edge_step_by_step():
	# Threshold 0.25 * 1 for both vertices. Start: residuals [1, 0], queue [0]
	# Push 0 (r = 1):       ranks [0.5, 0],          residuals [0.25, 0.25]          queue [0, 1] (both reach 0.25)
	# Push 0 (r = 0.25):    ranks [0.625, 0],        residuals [0.0625, 0.3125]      queue [1]
	# Push 1 (r = 0.3125):  ranks [0.625, 0.15625],  residuals [0.140625, 0.078125]  queue [] (both below 0.25)
	ranks, residuals, iterations = personalized_pagerank_push(edge, edge_degrees, 0, precision=0.25, tp_probability=0.5)

	assert iterations == 3
	assert ranks == pytest.approx([0.625, 0.15625])
	assert residuals == pytest.approx([0.140625, 0.078125])


def test_push_max_iterations_stops_early():
	# Same as test_push_on_an_edge_step_by_step, stopped after its first push
	ranks, residuals, iterations = personalized_pagerank_push(
		edge, edge_degrees, 0, precision=0.25, tp_probability=0.5, max_iterations=1
	)

	assert iterations == 1
	assert ranks == pytest.approx([0.5, 0])
	assert residuals == pytest.approx([0.25, 0.25])


def test_push_start_vertex_below_threshold_is_never_pushed():
	# Start 0: 1 < 0.5 * 3, nothing to push: all the mass stays in its residual
	ranks, residuals, iterations = personalized_pagerank_push(star, star_degrees, 0, precision=0.5, tp_probability=0.5)

	assert iterations == 0
	assert ranks == pytest.approx([0, 0, 0, 0])
	assert residuals == pytest.approx([1, 0, 0, 0])


def test_push_leaves_of_a_star_get_equal_ranks():
	# The 3 leaves are symmetric from the center: same rank and residual
	ranks, residuals, _ = personalized_pagerank_push(star, star_degrees, 0, precision=1e-6, tp_probability=0.5)

	assert ranks[1] == pytest.approx(ranks[2]) == pytest.approx(ranks[3])
	assert residuals[1] == pytest.approx(residuals[2]) == pytest.approx(residuals[3])


# Two triangles {0, 1, 2} and {3, 4, 5} joined by the edge {2, 3}
two_triangles = csr_array(
	np.array(
		[
			[0, 1, 1, 0, 0, 0],
			[1, 0, 1, 0, 0, 0],
			[1, 1, 0, 1, 0, 0],
			[0, 0, 1, 0, 1, 1],
			[0, 0, 0, 1, 0, 1],
			[0, 0, 0, 1, 1, 0],
		],
		dtype=np.int64,
	)
)
two_triangles_degrees = compute_degrees(two_triangles, False)


@pytest.mark.parametrize("precision", [0.5, 1e-2, 1e-4, 1e-8])
def test_push_conserves_mass(precision: float):
	# A push moves alpha * r to the rank and (1 - alpha) * r between residuals: the total mass stays 1
	ranks, residuals, _ = personalized_pagerank_push(two_triangles, two_triangles_degrees, 0, precision=precision)

	assert ranks.sum() + residuals.sum() == pytest.approx(1.0)
	assert (ranks >= 0).all()
	assert (residuals >= 0).all()


@pytest.mark.parametrize("precision", [1e-2, 1e-4, 1e-8])
def test_push_stops_when_every_residual_is_below_its_threshold(precision: float):
	_, residuals, _ = personalized_pagerank_push(two_triangles, two_triangles_degrees, 0, precision=precision)

	assert (residuals < precision * two_triangles_degrees).all()


def test_push_stays_in_the_component_of_the_start_vertex():
	# Two disconnected triangles: no mass reaches the second one
	graph = csr_array(
		np.array(
			[
				[0, 1, 1, 0, 0, 0],
				[1, 0, 1, 0, 0, 0],
				[1, 1, 0, 0, 0, 0],
				[0, 0, 0, 0, 1, 1],
				[0, 0, 0, 1, 0, 1],
				[0, 0, 0, 1, 1, 0],
			],
			dtype=np.int64,
		)
	)
	ranks, residuals, _ = personalized_pagerank_push(graph, compute_degrees(graph, False), 0, precision=1e-6)

	assert ranks[3:] == pytest.approx([0, 0, 0])
	assert residuals[3:] == pytest.approx([0, 0, 0])
	assert ranks[:3].sum() + residuals[:3].sum() == pytest.approx(1.0)


@pytest.mark.parametrize(
	"start, precision, tp_probability, max_iterations",
	[
		(-1, 1e-3, 0.5, None),  # start out of the graph
		(3, 1e-3, 0.5, None),
		(2, 1e-3, 0.5, None),  # start without neighbor
		(0, 0.0, 0.5, None),  # precision not strictly positive
		(0, -1e-3, 0.5, None),
		(0, 1e-3, 0.0, None),  # tp_probability out of ]0, 1]
		(0, 1e-3, 1.5, None),
		(0, 1e-3, 0.5, -1),  # negative max_iterations
	],
)
def test_push_rejects_invalid_parameters(
	start: int, precision: float, tp_probability: float, max_iterations: int | None
):
	# Edge {0, 1} and vertex 2 without neighbor
	graph = csr_array(np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.int64))

	with pytest.raises(ValueError):
		personalized_pagerank_push(
			graph, compute_degrees(graph, False), start, precision, tp_probability, max_iterations
		)
