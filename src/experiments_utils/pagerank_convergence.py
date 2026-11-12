import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_array

from src.common import compute_degrees
from src.experiments_utils.plot_style import create_figure, style_axes
from src.pagerank import pagerank
from src.personalized_pagerank import personalized_pagerank, personalized_pagerank_push


def measure_pagerank_time(
	T: csr_array, tp_probability: float, precision: float, n_runs: int, start: int | None = None
) -> tuple[float, int]:
	"""Measure the mean computation time of the PageRank vector (power iteration), over several identical runs.

	Parameters
	----------
	T : csr_array
		Transition matrix of shape (n, n); CSR format (see transition_matrix_from_CSR). Not included in the time.
	tp_probability : float
		Probability of teleporting instead of following an edge. Must be in ]0, 1].
	precision : float
		Stops when the distance between two successive vectors is below this precision (see pagerank).
	n_runs : int
		Number of runs, the time is their mean.
	start : int or None, default None
		If None, global PageRank (uniform teleportation). Otherwise, Personalized PageRank teleporting to this
		start vertex (see personalized_pagerank).

	Returns
	-------
	tuple[float, int]
		Returns the pair made of:
			- The mean computation time, in seconds.
			- The number of pagerank iterations (the same for every run).
	"""
	total_time = 0.0
	iterations = 0
	for _ in range(n_runs):
		start_time = time.perf_counter()
		if start is None:
			_, iterations = pagerank(T, tp_probability, precision)
		else:
			_, iterations = personalized_pagerank(T, start, tp_probability, precision)
		total_time += time.perf_counter() - start_time

	return total_time / n_runs, iterations


def sample_start_vertices(graph: csr_array, n_vertices: int, seed: int) -> list[int]:
	"""Draw start vertices uniformly at random, without replacement, among the vertices having at least one neighbor.

	Parameters
	----------
	graph : csr_array
		Adjacency matrix of shape (n, n); CSR format.
	n_vertices : int
		Number of vertices to draw. If the graph has fewer candidates, all of them are returned.
	seed : int
		Seed of the random generator: the same seed gives the same vertices.

	Returns
	-------
	list[int]
		Indices of the drawn vertices.
	"""
	# Vertices with an empty CSR row have no neighbor: personalized_pagerank_push rejects them
	candidates = np.flatnonzero(np.diff(graph.indptr) > 0)
	rng = np.random.default_rng(seed)
	return rng.choice(candidates, size=min(n_vertices, len(candidates)), replace=False).tolist()


def measure_approximate_ppr(
	graph: csr_array, starts: list[int], precision: float, tp_probability: float, n_runs: int = 1
) -> tuple[float, float]:
	"""Measure the mean computation time and number of iterations of the approximate Personalized PageRank,
	over several start vertices and several identical runs per start vertex.

	Parameters
	----------
	graph : csr_array
		Adjacency matrix of shape (n, n) of an undirected graph; CSR format.
	starts : list[int]
		Start vertices, each having at least one neighbor (see sample_start_vertices).
	precision : float
		Residual threshold per degree (see personalized_pagerank_push).
	tp_probability : float
		Probability of teleporting instead of following an edge. Must be in ]0, 1].
	n_runs : int, default 1
		Number of runs per start vertex, e.g. more than 1 for few start vertices (shorter, noisier times).

	Returns
	-------
	tuple[float, float]
		Returns the pair made of:
			- The mean computation time of one call, in seconds, over the start vertices and runs.
			- The mean number of iterations (pushes) over the start vertices (the same for every run).
	"""
	# Computed once for all the calls, not included in the time
	degrees = compute_degrees(graph, False)

	total_time = 0.0
	total_iterations = 0
	for start in starts:
		iterations = 0
		for _ in range(n_runs):
			start_time = time.perf_counter()
			_, _, iterations = personalized_pagerank_push(graph, degrees, start, precision, tp_probability)
			total_time += time.perf_counter() - start_time
		total_iterations += iterations

	return total_time / (len(starts) * n_runs), total_iterations / len(starts)


def plot_against_precision(
	precisions: list[float] | list[int],
	values: dict[str, list[float]] | dict[str, list[int]],
	colors: dict[str, str],
	title: str,
	ylabel: str,
	log_y: bool,
	filepath: str | Path,
	xlabel: str = "Precision",
):
	"""Plot a measure (time, iterations...) against the precision, one curve per entry of 'values', and save it as an
	image.

	Parameters
	----------
	precisions : list[float] or list[int]
		Precisions (X axis, log scale), e.g. [1e-1, 1e-2, ...].
	values : dict[str, list[float]] or dict[str, list[int]]
		Curve label (e.g. graph name) -> its measure for each precision (same order as 'precisions').
	colors : dict[str, str]
		Curve label -> its color (see CURVE_COLORS). Same labels as 'values'.
	title : str
		Title of the plot.
	ylabel : str
		Label of the Y axis, e.g. "Computation time (s)".
	log_y : bool
		If True, log scale for the Y axis (e.g. times from milliseconds to seconds); linear otherwise.
	filepath : str or Path
		Image file to create, e.g. "pagerank_time.png".
	xlabel : str, default "Precision"
		Label of the X axis, e.g. "Precision (L1 distance)".
	"""
	figure, axes = create_figure()

	for label, curve_values in values.items():
		# Non-positive values (e.g. no push at all) cannot be shown on a log scale: not drawn (NaN)
		shown_values = np.where(np.asarray(curve_values) > 0, curve_values, np.nan) if log_y else curve_values
		axes.plot(precisions, shown_values, color=colors[label], linewidth=2, marker="o", markersize=5, label=label)

	axes.set_xscale("log")
	if log_y:
		axes.set_yscale("log")
	else:
		axes.set_ylim(bottom=0)

	style_axes(axes, title, xlabel, ylabel)
	figure.savefig(filepath)
