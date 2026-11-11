import csv
import time
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

from src.core_pagerank import transition_matrix_from_CSR
from src.experiments_utils.colors import generate_colors
from src.experiments_utils.graph_analysis import compute_degrees, is_directed, plot_degree_distributions
from src.experiments_utils.pagerank_convergence import (
	measure_approximate_ppr,
	measure_pagerank_time,
	plot_against_precision,
	sample_start_vertices,
)
from src.experiments_utils.sweepcut_communities import plot_communities
from src.load import load_graphs
from src.personalized_pagerank import approximate_personalized_pagerank, undirected_degrees
from src.sweepcut import sweepcut

N_START_VERTICES: int = 1000
START_VERTICES_SEED: int = 0  # same start vertices from one run of the experiments to the next


def run_all_experiments(
	input_folder: str, output_folder: str, n_runs_per_measure: int, tp_probabilities: list[float], sigmas: list[int]
):
	"""Run every experiment on the graphs of input_folder, with outputs in output_folder."""
	print("Running all experiments...")

	input_matrices = load_graphs(input_folder)
	print("Loaded inputs from: " + input_folder)

	colors = generate_colors(input_matrices)

	# Same start vertices for every personalized pagerank experiment
	start_vertices = sample_start_vertices(input_matrices, N_START_VERTICES, START_VERTICES_SEED)

	analyze_degrees(input_folder, output_folder, input_matrices, colors)

	analyze_pagerank_convergence(
		input_folder, output_folder, n_runs_per_measure, tp_probabilities, input_matrices, colors
	)

	analyze_personalized_pagerank_convergence(
		input_folder,
		output_folder,
		n_runs_per_measure,
		tp_probabilities,
		sigmas,
		matrices=input_matrices,
		colors=colors,
		start_vertices=start_vertices,
	)

	analyze_sweepcut_communities(
		input_folder, output_folder, sigmas, matrices=input_matrices, colors=colors, start_vertices=start_vertices
	)

	return


DEGREES_DISTRIBUTION_SUBFOLDER: str = "degrees_distribution"
ALL_GRAPHS_DEGREES_DISTRIBUTION_FILENAME: str = "all_graphs.png"


def analyze_degrees(
	input_folder: str,
	output_folder: str,
	matrices: dict[str, csr_array] | None = None,
	colors: dict[str, str] | None = None,
):
	"""Plot the degree distribution of every input graph.

	Creates in output_folder:
		- degrees_distribution/<graph name>.png: degree distribution of each graph, log-log scales, in its color.
		- degrees_distribution/all_graphs.png: degree distributions of all the graphs in a same figure.
	"""
	if matrices is None:
		matrices = load_graphs(input_folder)
		print("Loaded inputs from: " + input_folder)

	if colors is None:
		colors = generate_colors(matrices)

	print()
	print("Analyzing degree distributions...")

	distribution_folder = Path(output_folder) / DEGREES_DISTRIBUTION_SUBFOLDER
	distribution_folder.mkdir(parents=True, exist_ok=True)

	# Graph name -> degree of every vertex. For the figure with all the graphs
	degrees: dict[str, npt.NDArray[np.int64]] = {}

	for name, graph in matrices.items():
		start = time.perf_counter()

		directed = is_directed(graph)
		degrees[name] = compute_degrees(graph, directed)
		plot_degree_distributions({name: degrees[name]}, colors, distribution_folder / f"{name}.png")

		print(f"  {name}: {'directed' if directed else 'undirected'} ({time.perf_counter() - start:.2f}s)")

	# Plot all degree distributions on the same plot
	plot_degree_distributions(degrees, colors, distribution_folder / ALL_GRAPHS_DEGREES_DISTRIBUTION_FILENAME)

	print("Saved degree distributions in: " + str(distribution_folder))
	print()
	return


PR_CONVERGENCE_PRECISIONS: list[float] = [10.0**-k for k in range(1, 13)]  # 1e-1, 1e-2, ..., 1e-12
PR_CONVERGENCE_FILENAME: str = "pagerank_convergence.csv"
PR_TIME_FILENAME: str = "pagerank_time-tp_{tp_probability}.png"
PR_ITERATIONS_FILENAME: str = "pagerank_iterations-tp_{tp_probability}.png"
PR_TIME_YLIM: tuple[float, float] = (1e-4, 100)  # Y axis range of the time plots, in seconds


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
		T = transition_matrix_from_CSR(graph)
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


PPR_CONVERGENCE_FILENAME: str = "personalized_pagerank_convergence.csv"
PPR_TIME_FILENAME: str = "personalized_pagerank_time-tp_{tp_probability}.png"
PPR_ITERATIONS_FILENAME: str = "personalized_pagerank_iterations-tp_{tp_probability}.png"


def analyze_personalized_pagerank_convergence(
	input_folder: str,
	output_folder: str,
	n_runs_per_measure: int,
	tp_probabilities: list[float],
	sigmas: list[int],
	matrices: dict[str, csr_array] | None = None,
	colors: dict[str, str] | None = None,
	start_vertices: dict[str, list[int]] | None = None,
):
	"""Measure the approximate Personalized PageRank computation time and number of iterations
	against the desired cluster size, for every input graph (undirected).

	start_vertices: graph name -> start vertices of the personalized pageranks (one measure is the mean over them).
	If None, drawn by sample_start_vertices (N_START_VERTICES per graph).

	Creates in output_folder:
		- personalized_pagerank_convergence.csv: one row per (graph, teleportation probability, sigma): mean iterations
			and mean time.
		- personalized_pagerank_time-tp_<probability>.png: time against sigma, one curve per graph.
		- personalized_pagerank_iterations-tp_<probability>.png: iterations against sigma, one curve per graph.
	"""
	if matrices is None:
		matrices = load_graphs(input_folder)
		print("Loaded inputs from: " + input_folder)

	if colors is None:
		colors = generate_colors(matrices)

	if start_vertices is None:
		start_vertices = sample_start_vertices(matrices, N_START_VERTICES, START_VERTICES_SEED)

	print()
	print("Analyzing personalized pagerank convergence...")

	Path(output_folder).mkdir(parents=True, exist_ok=True)

	# Teleportation probability -> graph name -> its mean time / number of iterations for each sigma, for the plots
	times: dict[float, dict[str, list[float]]] = {tp_probability: {} for tp_probability in tp_probabilities}
	iterations_counts: dict[float, dict[str, list[float]]] = {tp_probability: {} for tp_probability in tp_probabilities}

	rows: list[dict[str, str | int | float]] = []
	for name, graph in matrices.items():
		start = time.perf_counter()

		starts = start_vertices[name]
		print(f"  {name}: {len(starts)} start vertices")

		for tp_probability in tp_probabilities:
			print(f"    teleportation probability {tp_probability}:")
			times[tp_probability][name] = []
			iterations_counts[tp_probability][name] = []
			for sigma in sigmas:
				mean_time, mean_iterations = measure_approximate_ppr(
					graph, starts, sigma, tp_probability, n_runs_per_measure
				)
				times[tp_probability][name].append(mean_time)
				iterations_counts[tp_probability][name].append(mean_iterations)
				rows.append(
					{
						"graph": name,
						"tp_probability": tp_probability,
						"sigma": sigma,
						"mean_iterations": mean_iterations,
						"mean_time_s": mean_time,
					}
				)
				print(f"      sigma {sigma}: {mean_iterations:.1f} iterations, {mean_time:.6f}s (mean)")

		print(f"  {name}: done ({time.perf_counter() - start:.2f}s)")

	convergence_filepath = Path(output_folder) / PPR_CONVERGENCE_FILENAME
	with convergence_filepath.open("w", newline="") as file:
		writer = csv.DictWriter(file, fieldnames=["graph", "tp_probability", "sigma", "mean_iterations", "mean_time_s"])
		writer.writeheader()
		writer.writerows(rows)
	print("Saved personalized pagerank convergence measures in: " + str(convergence_filepath))

	# One time plot and one iterations plot per teleportation probability
	for tp_probability in tp_probabilities:
		title_end = f"(teleportation probability {tp_probability})"

		time_filepath = Path(output_folder) / PPR_TIME_FILENAME.format(tp_probability=tp_probability)
		plot_against_precision(
			sigmas,
			times[tp_probability],
			colors,
			f"Approximate PPR computation time {title_end}",
			"Computation time (s)",
			log_y=True,
			filepath=time_filepath,
			xlabel="Desired cluster size (sigma)",
		)

		iterations_filepath = Path(output_folder) / PPR_ITERATIONS_FILENAME.format(tp_probability=tp_probability)
		plot_against_precision(
			sigmas,
			iterations_counts[tp_probability],
			colors,
			f"Approximate PPR number of iterations {title_end}",
			"Number of iterations (pushes)",
			log_y=True,
			filepath=iterations_filepath,
			xlabel="Desired cluster size (sigma)",
		)

		print("Saved personalized pagerank computation time plot in: " + str(time_filepath))
		print("Saved personalized pagerank number of iterations plot in: " + str(iterations_filepath))

	print()
	return


DEFAULT_SWEEPCUT_TP_PROBABILITY: float = 0.01
SWEEPCUT_SUBFOLDER: str = "sweepcut_communities"
SWEEPCUT_FILENAME: str = "sweepcut_communities.csv"
SWEEPCUT_PLOT_FILENAME: str = "{graph}-sigma_{sigma}.png"


def analyze_sweepcut_communities(
	input_folder: str,
	output_folder: str,
	sigmas: list[int],
	tp_probability: float = DEFAULT_SWEEPCUT_TP_PROBABILITY,
	matrices: dict[str, csr_array] | None = None,
	colors: dict[str, str] | None = None,
	start_vertices: dict[str, list[int]] | None = None,
):
	"""Find a local community around many start vertices of every input graph (undirected), by sweepcut over
	the approximate Personalized PageRank vector, and plot their conductance against their size.

	Creates in output_folder:
		- sweepcut_communities.csv: one row per (graph, sigma, start vertex): community size and conductance.
		- sweepcut_communities/<graph name>-sigma_<sigma>.png: conductance against community size, one point per
			start vertex, the smallest conductance circled; vertical lines at the maximum degree and n / 2.
	"""
	if matrices is None:
		matrices = load_graphs(input_folder)
		print("Loaded inputs from: " + input_folder)

	if colors is None:
		colors = generate_colors(matrices)

	if start_vertices is None:
		start_vertices = sample_start_vertices(matrices, N_START_VERTICES, START_VERTICES_SEED)

	print()
	print("Analyzing sweepcut communities...")

	communities_folder = Path(output_folder) / SWEEPCUT_SUBFOLDER
	communities_folder.mkdir(parents=True, exist_ok=True)

	rows: list[dict[str, str | int | float]] = []
	for name, graph in matrices.items():
		start_time = time.perf_counter()

		degrees = undirected_degrees(graph)
		starts = start_vertices[name]
		print(f"  {name}: {len(starts)} start vertices, teleportation probability {tp_probability}")

		for sigma in sigmas:
			# One community per start vertex
			sizes: list[int] = []
			conductances: list[float] = []
			for start in starts:
				ranks, _, _ = approximate_personalized_pagerank(graph, degrees, start, sigma, tp_probability)
				community, conductance = sweepcut(graph, degrees, ranks)
				sizes.append(len(community))
				conductances.append(conductance)
				rows.append(
					{
						"graph": name,
						"sigma": sigma,
						"start_vertex": start,
						"community_size": len(community),
						"conductance": conductance,
					}
				)

			best = int(np.argmin(conductances))
			print(
				f"    sigma {sigma}: smallest conductance {conductances[best]:.2e} ({sizes[best]} vertices), "
				f"median community size {np.median(sizes):.0f}"
			)

			plot_communities(
				sizes,
				conductances,
				colors[name],
				int(degrees.max()),
				len(degrees),
				f"{name}: sweepcut communities (sigma {sigma}, tp probability {tp_probability})",
				communities_folder / SWEEPCUT_PLOT_FILENAME.format(graph=name, sigma=sigma),
			)

		print(f"  {name}: done ({time.perf_counter() - start_time:.2f}s)")

	communities_filepath = Path(output_folder) / SWEEPCUT_FILENAME
	with communities_filepath.open("w", newline="") as file:
		writer = csv.DictWriter(file, fieldnames=["graph", "sigma", "start_vertex", "community_size", "conductance"])
		writer.writeheader()
		writer.writerows(rows)

	print("Saved sweepcut communities in: " + str(communities_filepath))
	print("Saved sweepcut communities plots in: " + str(communities_folder))
	print()
	return


if __name__ == "__main__":
	# analyze_degrees("data", "results")

	# analyze_pagerank_convergence("data", "results", n_runs_per_measure=1, tp_probabilities=[0.01, 0.15, 0.85])

	# analyze_personalized_pagerank_convergence(
	# 	"data", "results", n_runs_per_measure=1, tp_probabilities=[0.01, 0.15, 0.85], sigmas=[10, 100, 1000]
	# )

	analyze_sweepcut_communities("data", "results", sigmas=[10, 100, 1000])
