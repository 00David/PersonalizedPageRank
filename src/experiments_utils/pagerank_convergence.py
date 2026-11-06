import time
from pathlib import Path

from scipy.sparse import csr_array

from src.experiments_utils.plot_style import create_figure, style_axes
from src.pagerank import pagerank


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


def plot_against_precision(
	precisions: list[float],
	values: dict[str, list[float]] | dict[str, list[int]],
	colors: dict[str, str],
	title: str,
	ylabel: str,
	log_y: bool,
	filepath: str | Path,
	ylim: tuple[float, float] | None = None,
):
	"""Plot a measure (time, iterations...) against the precision, one curve per graph, and save it as an image.

	Parameters
	----------
	precisions : list[float]
		Precisions (X axis, log scale), e.g. [1e-1, 1e-2, ...].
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
	# Precision increasing from left to right: 1e-1 on the left, 1e-12 on the right
	axes.invert_xaxis()

	style_axes(axes, title, "Precision", ylabel)
	figure.savefig(filepath)
