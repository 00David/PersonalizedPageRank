import numpy as np
import pytest
from scipy.sparse import csr_array

from src.common import compute_degrees
from src.personalized_pagerank import personalized_pagerank_push
from src.sweepcut import sweep_profile, sweepcut


def undirected_graph(n: int, edges: list[tuple[int, int]]) -> csr_array:
	"""Adjacency matrix of an undirected graph: each edge {u, v} stored in both rows u and v (a loop once)."""
	matrix = np.zeros((n, n), dtype=np.int64)
	for u, v in edges:
		matrix[u, v] = matrix[v, u] = 1
	return csr_array(matrix)


# Two triangles {0, 1, 2} and {3, 4, 5} joined by the edge {2, 3}: vol(V) = 14
two_triangles = undirected_graph(6, [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)])
two_triangles_degrees = compute_degrees(two_triangles, False)  # [2, 2, 3, 3, 2, 2]
# ranks / degrees = [0.15, 0.15, 0.0667, 0.0333, 0.025, 0.025]: sweep order 0, 1, 2, 3, 4, 5
two_triangles_ranks = np.array([0.3, 0.3, 0.2, 0.1, 0.05, 0.05])


def brute_force_conductance(matrix: csr_array, subset: list[int]) -> float:
	"""Conductance of a vertex set, computed from its definition: cut / min(vol(S), vol(V) - vol(S))."""
	dense = matrix.toarray()
	inside = np.zeros(len(dense), dtype=bool)
	inside[subset] = True
	cut = dense[inside][:, ~inside].sum()  # loops {v, v} are on the diagonal: never cut
	volume = dense[inside].sum()
	return cut / min(volume, dense.sum() - volume)


def test_sweep_profile_two_triangles():
	order, conductances = sweep_profile(two_triangles, two_triangles_degrees, two_triangles_ranks)

	assert order.tolist() == [0, 1, 2, 3, 4, 5]
	# Sweep sets: (cut, vol) = (2, 2), (2, 4), (1, 7), (2, 10), (2, 12), (0, 14): the whole graph is undefined
	assert conductances == pytest.approx([1, 1 / 2, 1 / 7, 1 / 2, 1, np.inf])


def test_sweepcut_two_triangles():
	community, conductance = sweepcut(two_triangles, two_triangles_degrees, two_triangles_ranks)

	assert community == [0, 1, 2]
	assert conductance == pytest.approx(1 / 7)


def test_sweepcut_two_triangles_from_approximate_personalized_pagerank():
	# Whole pipeline: the community of a vertex of the first triangle is this triangle
	ranks, _, _ = personalized_pagerank_push(two_triangles, two_triangles_degrees, 0, precision=1e-3)
	community, conductance = sweepcut(two_triangles, two_triangles_degrees, ranks)

	assert sorted(community) == [0, 1, 2]
	assert conductance == pytest.approx(1 / 7)


def test_sweep_order_is_by_rank_per_degree():
	# Star centered on 0 with leaves 1, 2, 3: the center has the highest rank but the lowest rank per degree
	star = undirected_graph(4, [(0, 1), (0, 2), (0, 3)])
	ranks = np.array([0.4, 0.25, 0.2, 0.15])  # ranks / degrees = [0.133, 0.25, 0.2, 0.15]

	order, _ = sweep_profile(star, compute_degrees(star, False), ranks)

	assert order.tolist() == [1, 2, 3, 0]


def test_sweep_only_explores_the_support():
	ranks = np.array([0.5, 0.3, 0.2, 0.0, 0.0, 0.0])

	order, conductances = sweep_profile(two_triangles, two_triangles_degrees, ranks)

	assert order.tolist() == [0, 1, 2]
	assert len(conductances) == 3


def test_sweep_ties_keep_vertex_order():
	ranks = np.full(6, 1 / 6)
	ranks[[0, 1, 4, 5]] *= 2 / 3  # every rank per degree equal

	order, _ = sweep_profile(two_triangles, two_triangles_degrees, ranks / ranks.sum())

	assert order.tolist() == [0, 1, 2, 3, 4, 5]


def test_sweepcut_disconnected_component_has_null_conductance():
	# Two separate triangles: the first one is not connected to the rest of the graph
	graph = undirected_graph(6, [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)])
	ranks = np.array([0.4, 0.3, 0.3, 0.0, 0.0, 0.0])

	community, conductance = sweepcut(graph, compute_degrees(graph, False), ranks)

	assert sorted(community) == [0, 1, 2]
	assert conductance == 0.0


def test_sweep_profile_loop_is_never_cut():
	# Path 0 - 1 - 2 with a loop on 0: degrees [2, 2, 1] (the loop is stored once), vol(V) = 5
	graph = csr_array(np.array([[1, 1, 0], [1, 0, 1], [0, 1, 0]]))
	ranks = np.array([0.6, 0.3, 0.1])

	_, conductances = sweep_profile(graph, compute_degrees(graph, False), ranks)

	# Sweep sets: {0}: cut 1, vol 2; {0, 1}: cut 1, vol 4 -> min(4, 1) = 1; {0, 1, 2}: whole graph
	assert conductances == pytest.approx([1 / 2, 1, np.inf])


@pytest.mark.parametrize("seed", range(20))
def test_sweep_profile_matches_brute_force(seed: int):
	# Random undirected graph with loops, random ranks with some null entries
	rng = np.random.default_rng(seed)
	n = 12
	upper = np.triu(rng.random((n, n)) < 0.3).astype(np.int64)
	matrix = upper + np.triu(upper, k=1).T
	degrees = matrix.sum(axis=1)
	ranks = rng.random(n) * (rng.random(n) < 0.8) * (degrees > 0)
	if not ranks.any():
		pytest.skip("empty support")
	graph = csr_array(matrix)

	order, conductances = sweep_profile(graph, compute_degrees(graph, False), ranks / ranks.sum())

	# Order: the support, by decreasing rank per degree
	assert sorted(order.tolist()) == np.flatnonzero(ranks).tolist()
	scores = ranks[order] / degrees[order]
	assert np.all(scores[:-1] >= scores[1:])

	# Conductance of every sweep set, from its definition (inf when undefined)
	with np.errstate(divide="ignore", invalid="ignore"):
		expected = [brute_force_conductance(graph, order[: j + 1].tolist()) for j in range(len(order))]
	expected = [np.inf if not np.isfinite(value) else value for value in expected]
	assert conductances == pytest.approx(expected)


def test_sweepcut_returns_the_first_smallest_conductance():
	order, conductances = sweep_profile(two_triangles, two_triangles_degrees, two_triangles_ranks)
	community, conductance = sweepcut(two_triangles, two_triangles_degrees, two_triangles_ranks)

	assert conductance == conductances.min()
	assert community == order[: int(np.argmin(conductances)) + 1].tolist()


@pytest.mark.parametrize(
	"graph, ranks",
	[
		(two_triangles, np.zeros(6)),  # empty support
		(two_triangles, np.ones(5) / 5),  # wrong shape
		(two_triangles, np.array([0.5, 0.5, 0.5, -0.5, 0.0, 0.0])),  # negative rank
		(two_triangles, np.array([0.5, 0.5, np.nan, 0.0, 0.0, 0.0])),  # non-finite rank
		(undirected_graph(3, [(0, 1)]), np.array([0.4, 0.4, 0.2])),  # vertex 2 has no neighbor
		(csr_array(np.array([[1]])), np.array([1.0])),  # single vertex with a loop: only the whole graph
	],
)
def test_sweepcut_rejects_invalid_inputs(graph: csr_array, ranks: np.ndarray):
	with pytest.raises(ValueError):
		sweepcut(graph, compute_degrees(graph, False), ranks)
