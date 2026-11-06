import csv
import time
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

from src.experiments_utils.colors import generate_colors
from src.experiments_utils.graph_analysis import (
	compute_degrees,
	compute_graph_stats,
	is_directed,
	plot_degree_distributions,
)
from src.experiments_utils.pagerank_convergence import measure_pagerank_time, plot_against_precision
from src.load import load_graphs
from src.pagerank import T_PR_initialization_from_CSR


def run_all_experiments(input_folder: str, output_folder: str, n_runs_per_measure: int, tp_probabilities: list[float]):
	"""Run every experiment on the graphs of input_folder, with outputs in output_folder."""
	print("Running all experiments...")

	input_matrices = load_graphs(input_folder)
	print("Loaded inputs from: " + input_folder)

	colors = generate_colors(input_matrices)

	analyze_graphs(input_folder, output_folder, input_matrices, colors)

	analyze_pagerank_convergence(
		input_folder, output_folder, n_runs_per_measure, tp_probabilities, input_matrices, colors
	)

	analyze_personalized_pagerank_convergence(
		input_folder, output_folder, n_runs_per_measure, tp_probabilities, input_matrices, colors
	)

	return


GRAPH_STATS_FILENAME: str = "graph_stats.csv"
DEGREES_DISTRIBUTION_SUBFOLDER: str = "degrees_distribution"
ALL_GRAPHS_DEGREES_DISTRIBUTION_FILENAME: str = "all_graphs.png"


def analyze_graphs(
	input_folder: str,
	output_folder: str,
	matrices: dict[str, csr_array] | None = None,
	colors: dict[str, str] | None = None,
):
	"""Compute the characteristics of every input graph.

	Creates in output_folder:
		- graph_stats.csv: one row per graph, see compute_graph_stats (src.experiments_utils.graph_analysis).
		- degrees_distribution/<graph name>.png: degree distribution of each graph, log-log scales, in its color.
		- degrees_distribution/all_graphs.png: degree distributions of all the graphs in a same figure.
	"""
	if matrices is None:
		matrices = load_graphs(input_folder)
		print("Loaded inputs from: " + input_folder)

	if colors is None:
		colors = generate_colors(matrices)

	print()
	print("Analyzing input graphs...")

	distribution_folder = Path(output_folder) / DEGREES_DISTRIBUTION_SUBFOLDER
	distribution_folder.mkdir(parents=True, exist_ok=True)

	# Graph name -> degree of every vertex, for the figure with all the graphs
	degrees: dict[str, npt.NDArray[np.int64]] = {}

	# One CSV row per graph: its name, then its stats
	rows: list[dict[str, str | bool | int | float]] = []
	for name, graph in matrices.items():
		start = time.perf_counter()

		directed = is_directed(graph)
		degrees[name] = compute_degrees(graph, directed)
		stats = compute_graph_stats(graph, directed, degrees[name])
		rows.append({"graph": name, **stats})

		plot_degree_distributions({name: degrees[name]}, colors, distribution_folder / f"{name}.png")

		edges_name = "arcs" if directed else "edges"
		print(
			f"  {name}: {'directed' if directed else 'undirected'}, {stats['vertices']} vertices, "
			f"{stats['edges']} {edges_name} ({time.perf_counter() - start:.2f}s)"
		)

	stats_filepath = Path(output_folder) / GRAPH_STATS_FILENAME
	with stats_filepath.open("w", newline="") as file:
		# Columns: the keys of the first row (all rows have the same keys)
		writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else ["graph"])
		writer.writeheader()
		writer.writerows(rows)

	# Plot all degree distributions on the same plot
	plot_degree_distributions(degrees, colors, distribution_folder / ALL_GRAPHS_DEGREES_DISTRIBUTION_FILENAME)

	print("Saved graph stats in: " + str(stats_filepath))
	print("Saved degree distributions in: " + str(distribution_folder))
	print()
	return


PR_CONVERGENCE_PRECISIONS: list[float] = [10.0**-k for k in range(1, 13)]  # 1e-1, 1e-2, ..., 1e-12
PR_CONVERGENCE_FILENAME: str = "pagerank_convergence.csv"
PR_TIME_FILENAME: str = "pagerank_time-tp_{tp_probability}.png"
PR_ITERATIONS_FILENAME: str = "pagerank_iterations-tp_{tp_probability}.png"
PR_TIME_YLIM: tuple[float, float] = (1e-4, 10)  # Y axis range of the time plots, in seconds


def analyze_pagerank_convergence(
	input_folder: str,
	output_folder: str,
	n_runs_per_measure: int,
	tp_probabilities: list[float],
	matrices: dict[str, csr_array] | None = None,
	colors: dict[str, str] | None = None,
):
	"""Measure the PageRank computation time and number of iterations against the precision, for every input graph.

	For every teleportation probability of tp_probabilities (each in ]0, 1]), precisions: PR_CONVERGENCE_PRECISIONS.
	Every time is the mean over n_runs_per_measure runs; the transition matrix initialization is not included.

	Creates in output_folder:
		- pagerank_convergence.csv: one row per (graph, teleportation probability, precision): iterations, mean time.
		- pagerank_time-tp_<probability>.png: computation time against the precision, one curve per graph.
		- pagerank_iterations-tp_<probability>.png: number of iterations against the precision, one curve per graph.
	"""
	if matrices is None:
		matrices = load_graphs(input_folder)
		print("Loaded inputs from: " + input_folder)

	if colors is None:
		colors = generate_colors(matrices)

	print()
	print("Analyzing pagerank convergence...")

	Path(output_folder).mkdir(parents=True, exist_ok=True)

	# Teleportation probability -> graph name -> its mean time / number of iterations for each precision, for the plots
	times: dict[float, dict[str, list[float]]] = {tp_probability: {} for tp_probability in tp_probabilities}
	iterations_counts: dict[float, dict[str, list[int]]] = {tp_probability: {} for tp_probability in tp_probabilities}

	rows: list[dict[str, str | int | float]] = []
	for name, graph in matrices.items():
		start = time.perf_counter()
		print(f"  {name}:")

		# Same transition matrix for every teleportation probability
		T = T_PR_initialization_from_CSR(graph)
		for tp_probability in tp_probabilities:
			print(f"    teleportation probability {tp_probability}:")
			times[tp_probability][name] = []
			iterations_counts[tp_probability][name] = []
			for precision in PR_CONVERGENCE_PRECISIONS:
				mean_time, iterations = measure_pagerank_time(T, tp_probability, precision, n_runs_per_measure)
				times[tp_probability][name].append(mean_time)
				iterations_counts[tp_probability][name].append(iterations)
				rows.append(
					{
						"graph": name,
						"tp_probability": tp_probability,
						"precision": precision,
						"iterations": iterations,
						"mean_time_s": mean_time,
					}
				)
				print(f"      precision {precision:.0e}: {iterations} iterations, {mean_time:.4f}s (mean)")

		print(f"  {name}: done ({time.perf_counter() - start:.2f}s)")

	convergence_filepath = Path(output_folder) / PR_CONVERGENCE_FILENAME
	with convergence_filepath.open("w", newline="") as file:
		writer = csv.DictWriter(file, fieldnames=["graph", "tp_probability", "precision", "iterations", "mean_time_s"])
		writer.writeheader()
		writer.writerows(rows)
	print("Saved pagerank convergence measures in: " + str(convergence_filepath))

	# One time plot and one iterations plot per teleportation probability
	for tp_probability in tp_probabilities:
		title_end = f"(teleportation probability {tp_probability})"

		time_filepath = Path(output_folder) / PR_TIME_FILENAME.format(tp_probability=tp_probability)
		plot_against_precision(
			PR_CONVERGENCE_PRECISIONS,
			times[tp_probability],
			colors,
			f"PageRank computation time {title_end}",
			"Computation time (s)",
			log_y=True,
			filepath=time_filepath,
			ylim=PR_TIME_YLIM,
		)

		iterations_filepath = Path(output_folder) / PR_ITERATIONS_FILENAME.format(tp_probability=tp_probability)
		plot_against_precision(
			PR_CONVERGENCE_PRECISIONS,
			iterations_counts[tp_probability],
			colors,
			f"PageRank number of iterations {title_end}",
			"Number of iterations",
			log_y=False,
			filepath=iterations_filepath,
		)

		print("Saved pagerank computation time plot in: " + str(time_filepath))
		print("Saved pagerank number of iterations plot in: " + str(iterations_filepath))

	print()
	return


def analyze_personalized_pagerank_convergence(
	input_folder: str,
	output_folder: str,
	n_runs_per_measure: int,
	tp_probabilities: list[float],
	matrices: dict[str, csr_array] | None = None,
	colors: dict[str, str] | None = None,
):
	if matrices is None:
		matrices = load_graphs(input_folder)
		print("Loaded inputs from: " + input_folder)

	if colors is None:
		colors = generate_colors(matrices)

	print("Analyzing personalized pagerank convergence...")
	return


def analyze_sweepcut_communities(
	input_folder: str,
	output_folder: str,
	matrices: dict[str, csr_array] | None = None,
	colors: dict[str, str] | None = None,
):
	if matrices is None:
		matrices = load_graphs(input_folder)
		print("Loaded inputs from: " + input_folder)

	if colors is None:
		colors = generate_colors(matrices)

	print("Analyzing personalized pagerank special communities...")
	return


if __name__ == "__main__":
	analyze_pagerank_convergence("data", "results", n_runs_per_measure=1, tp_probabilities=[0.15, 0.85])
