import numpy as np
import pytest

from src.common import compute_degrees
from src.core_pagerank import transition_matrix_from_CSR
from src.experiments_utils.conductance_profiles import best_sweep_set, lazy_equivalent_tp_probability
from src.personalized_pagerank import personalized_pagerank, personalized_pagerank_push
from tests.test_sweepcut import two_triangles, two_triangles_degrees, undirected_graph


@pytest.mark.parametrize("tp_probability", [0.1, 0.15, 0.5, 1.0])
def test_push_and_power_iteration_agree_with_the_lazy_equivalent_tp_probability(tp_probability: float):
	# The push (lazy walk) and the power iteration (standard walk) compute the same PPR vector, up to precision
	graph = undirected_graph(7, [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5), (5, 6)])
	degrees = compute_degrees(graph, False)

	push_ranks, _, _ = personalized_pagerank_push(graph, degrees, 0, 1e-12, tp_probability)
	power_ranks, _ = personalized_pagerank(
		transition_matrix_from_CSR(graph), 0, lazy_equivalent_tp_probability(tp_probability), 1e-12
	)

	assert push_ranks == pytest.approx(power_ranks, abs=1e-9)


@pytest.mark.parametrize("tp_probability", [0.0, -0.1, 1.5])
def test_lazy_equivalent_tp_probability_rejects_invalid_probabilities(tp_probability: float):
	with pytest.raises(ValueError):
		lazy_equivalent_tp_probability(tp_probability)


def test_best_sweep_set_with_a_volume_limit():
	# Two triangles (vol(V) = 14), sweep order 0..5: conductances [1, 1/2, 1/7, 1/2, 1, inf], volumes below
	conductances = np.array([1, 1 / 2, 1 / 7, 1 / 2, 1, np.inf])
	volumes = np.cumsum(two_triangles_degrees)  # [2, 4, 7, 10, 12, 14]

	assert best_sweep_set(conductances, volumes) == 2
	assert best_sweep_set(conductances, volumes, max_volume=two_triangles_degrees.sum() / 2) == 2
	assert best_sweep_set(conductances, volumes, max_volume=4) == 1


def test_best_sweep_set_without_any_defined_conductance():
	with pytest.raises(ValueError):
		best_sweep_set(np.array([np.inf, np.inf]), np.array([2, 14]), max_volume=14)
	with pytest.raises(ValueError):
		best_sweep_set(np.array([0.5, np.inf]), np.cumsum(compute_degrees(two_triangles, False))[:2], max_volume=1)
