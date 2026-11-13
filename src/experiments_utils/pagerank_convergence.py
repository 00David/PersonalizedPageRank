import time
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

from src.experiments_utils.plot_style import create_figure, style_axes
from src.pagerank import pagerank
from src.personalized_pagerank import personalized_pagerank, personalized_pagerank_push


def measure_pagerank_time(
	T: csr_array, tp_probability: float, precision: float, n_runs: int, start: int | None = None
) -> tuple[float, int, int]:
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
	tuple[float, int, int]
		Returns the triple made of:
			- The mean computation time, in seconds.
			- The number of pagerank iterations (the same for every run).
			- The support size: number of vertices of non-null rank (the same for every run).
	"""
	total_time = 0.0
	iterations = 0
	ranks = np.zeros(0)
	for _ in range(n_runs):
		start_time = time.perf_counter()
		if start is None:
			ranks, iterations = pagerank(T, tp_probability, precision)
		else:
			ranks, iterations = personalized_pagerank(T, start, tp_probability, precision)
		total_time += time.perf_counter() - start_time

	# Not included in the time
	return total_time / n_runs, iterations, int(np.count_nonzero(ranks))


def measure_approximate_ppr(
	graph: csr_array,
	degrees: npt.NDArray[np.int64],
	start: int,
	precision: float,
	tp_probability: float,
	n_runs: int,
) -> tuple[float, int, int]:
	"""Measure the mean computation time of the approximate Personalized PageRank (push), over several identical runs.

	Parameters
	----------
	graph : csr_array
		Adjacency matrix of shape (n, n) of an undirected graph; CSR format.
	degrees : npt.NDArray[np.int64]
		Degree of every vertex (see compute_degrees). Not included in the time.
	start : int
		Start vertex, having at least one neighbor.
	precision : float
		Residual threshold per degree (see personalized_pagerank_push).
	tp_probability : float
		Probability of teleporting instead of following an edge. Must be in ]0, 1].
	n_runs : int
		Number of runs, the time is their mean.

	Returns
	-------
	tuple[float, int, int]
		Returns the triple made of:
			- The mean computation time, in seconds.
			- The number of iterations (pushes, the same for every run).
			- The support size: number of vertices of non-null rank (the same for every run).
	"""
	total_time = 0.0
	iterations = 0
	ranks = np.zeros(0)
	for _ in range(n_runs):
		start_time = time.perf_counter()
		ranks, _, iterations = personalized_pagerank_push(graph, degrees, start, precision, tp_probability)
		total_time += time.perf_counter() - start_time

	# Not included in the time
	return total_time / n_runs, iterations, int(np.count_nonzero(ranks))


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
	# Inverted: from the coarsest precision (e.g. 1e-1) on the left to the finest on the right
	axes.invert_xaxis()
	if log_y:
		axes.set_yscale("log")
	else:
		axes.set_ylim(bottom=0)

	style_axes(axes, title, xlabel, ylabel)
	figure.savefig(filepath)
