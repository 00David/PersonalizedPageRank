import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_array

from src.experiments_utils.plot_style import create_figure, style_axes
from src.pagerank import pagerank
from src.personalized_pagerank import approximate_personalized_pagerank, undirected_degrees


def measure_pagerank_time(T: csr_array, tp_probability: float, precision: float, n_runs: int) -> tuple[float, int]:
	"""Measure the mean computation time of the PageRank vector, over several identical runs.

	Parameters
	----------
	T : csr_array
		Transition matrix of shape (n, n); CSR format (see T_PR_initialization_from_CSR). Not included in the time.
	tp_probability : float
		Probability of teleporting instead of following an edge. Must be in ]0, 1].
	precision : float
		Stops when the distance between two successive vectors is below this precision (epsilon of pagerank).
	n_runs : int
		Number of runs, the time is their mean.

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
		start = time.perf_counter()
		_, iterations = pagerank(T, tp_probability, precision)
		total_time += time.perf_counter() - start

	return total_time / n_runs, iterations


def sample_start_vertices(matrices: dict[str, csr_array], n_vertices: int, seed: int) -> dict[str, list[int]]:
	"""Draw start vertices uniformly at random, without replacement, in every graph, among the vertices having
	at least one neighbor.

	Parameters
	----------
	matrices : dict[str, csr_array]
		Graph name -> its adjacency matrix of shape (n, n); CSR format.
	n_vertices : int
		Number of vertices to draw per graph. If a graph has fewer candidates, all of them are returned.
	seed : int
		Seed of the random generator, restarted for every graph: the same seed gives the same vertices.

	Returns
	-------
	dict[str, list[int]]
		Graph name -> indices of its drawn vertices.
	"""
	start_vertices: dict[str, list[int]] = {}
	for name, graph in matrices.items():
		# Vertices with an empty CSR row have no neighbor: approximate_personalized_pagerank rejects them
		candidates = np.flatnonzero(np.diff(graph.indptr) > 0)
		rng = np.random.default_rng(seed)
		start_vertices[name] = rng.choice(candidates, size=min(n_vertices, len(candidates)), replace=False).tolist()
	return start_vertices


def measure_approximate_ppr(
	graph: csr_array, starts: list[int], sigma: int, tp_probability: float, n_runs: int
) -> tuple[float, float]:
	"""Measure the mean computation time and number of iterations of the approximate Personalized PageRank,
	over several start vertices and several identical runs per start vertex.

	Parameters
	----------
	graph : csr_array
		Adjacency matrix of shape (n, n) of an undirected graph; CSR format.
	starts : list[int]
		Start vertices, each having at least one neighbor (see sample_start_vertices).
	sigma : int
		Desired cluster size (see approximate_personalized_pagerank).
	tp_probability : float
		Probability of teleporting instead of following an edge. Must be in ]0, 1].
	n_runs : int
		Number of runs per start vertex.

	Returns
	-------
	tuple[float, float]
		Returns the pair made of:
			- The mean computation time of one call, in seconds, over every start vertex and run.
			- The mean number of iterations (pushes) over the start vertices (the same for every run).
	"""
	# Computed once for all the calls, not included in the time
	degrees = undirected_degrees(graph)

	total_time = 0.0
	total_iterations = 0
	for start in starts:
		iterations = 0
		for _ in range(n_runs):
			start_time = time.perf_counter()
			_, _, iterations = approximate_personalized_pagerank(graph, degrees, start, sigma, tp_probability)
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
	ylim: tuple[float, float] | None = None,
	xlabel: str = "Precision",
):
	"""Plot a measure (time, iterations...) against the precision, one curve per graph, and save it as an image.

	Parameters
	----------
	precisions : list[float] or list[int]
		Precisions (X axis, log scale), e.g. [1e-1, 1e-2, ...], or any other parameter, e.g. cluster sizes.
	values : dict[str, list[float]] or dict[str, list[int]]
		Graph name -> its measure for each precision (same order as 'precisions').
	colors : dict[str, str]
		Graph name -> color of its curve, e.g. "#2a78d6". Must contain every graph of 'values'.
	title : str
		Title of the plot.
	ylabel : str
		Label of the Y axis, e.g. "Computation time (s)".
	log_y : bool
		If True, log scale for the Y axis (e.g. times from milliseconds to seconds); linear otherwise.
	filepath : str or Path
		Image file to create, e.g. "pagerank_time.png".
	ylim : tuple[float, float] or None, default None
		Fixed (min, max) range of the Y axis, e.g. to compare several plots. If None, automatic (from 0 if linear).
	xlabel : str, default "Precision"
		Label of the X axis, e.g. "Desired cluster size (sigma)".
	"""
	figure, axes = create_figure()

	for name, graph_values in values.items():
		axes.plot(precisions, graph_values, color=colors[name], linewidth=2, marker="o", markersize=5, label=name)

	axes.set_xscale("log")
	if log_y:
		axes.set_yscale("log")
	if ylim is not None:
		axes.set_ylim(ylim)
	elif not log_y:
		axes.set_ylim(bottom=0)

	style_axes(axes, title, xlabel, ylabel)
	figure.savefig(filepath)
