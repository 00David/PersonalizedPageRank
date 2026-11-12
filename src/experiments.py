import csv
import time
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

from src.common import compute_degrees, is_directed, precisions_up_to
from src.core_pagerank import transition_matrix_from_CSR
from src.experiments_utils.degrees_analysis import plot_degree_distribution
from src.experiments_utils.local_communities import (
	LocalCommunity,
	mass_by_distance,
	plot_community,
	plot_distance_panels,
	plot_sizes_against_precision,
)
from src.experiments_utils.pagerank_convergence import (
	measure_approximate_ppr,
	measure_pagerank_time,
	plot_against_precision,
	sample_start_vertices,
)
from src.experiments_utils.plot_style import CURVE_COLORS
from src.load import load_graph
from src.personalized_pagerank import personalized_pagerank_push
from src.sweepcut import sweepcut

# Default number of runs averaged for each time measure from a single start vertex
DEFAULT_POWER_ITERATION_N_RUNS = 1
DEFAULT_PUSH_N_RUNS = 100

# Default teleportation probability of every experiment
DEFAULT_TP_PROBABILITY = 0.1

# Default finest precision of each experiment
DEFAULT_CONVERGENCE_FINEST_PRECISION = 1e-10
DEFAULT_PUSH_FINEST_PRECISION = 1e-4
DEFAULT_LOCAL_COMMUNITIES_FINEST_PRECISION = 1e-6

# Random start vertices of the push PPR mean curve (fixed seed: same vertices on every run)
N_START_VERTICES = 1000
START_VERTICES_SEED = 0


def run_all_experiments(
	input_file: str,
	output_folder: str,
	power_iteration_n_runs: int = DEFAULT_POWER_ITERATION_N_RUNS,
	push_n_runs: int = DEFAULT_PUSH_N_RUNS,
	tp_probability: float = DEFAULT_TP_PROBABILITY,
	convergence_finest_precision: float = DEFAULT_CONVERGENCE_FINEST_PRECISION,
	push_finest_precision: float = DEFAULT_PUSH_FINEST_PRECISION,
	local_communities_finest_precision: float = DEFAULT_LOCAL_COMMUNITIES_FINEST_PRECISION,
):
	"""Run every experiment on the graph of input_file, the push ones only if the graph is undirected, each up to its
	finest precision (see precisions_up_to).

	Each time measure is averaged over power_iteration_n_runs runs for the PR / PPR (power iteration) convergence, and
	over push_n_runs runs for the approximate PPR (push) convergence from a single start vertex."""
	print("Running all experiments...")

	graph = load_graph(input_file)
	print("Loaded input from: " + input_file)

	# Degree of every vertex, in + out if directed: computed once for every experiment
	directed = is_directed(graph)
	degrees = compute_degrees(graph, directed)

	analyze_degrees(input_file, output_folder, graph, degrees)

	analyze_convergence(
		input_file,
		output_folder,
		power_iteration_n_runs,
		tp_probability,
		convergence_finest_precision,
		graph=graph,
		degrees=degrees,
	)

	if directed:
		print("Skipped approximate PPR (push) and local communities analysis: requires an undirected graph")
		print()
	else:
		analyze_personalized_pagerank_convergence_push(
			input_file,
			output_folder,
			push_n_runs,
			tp_probability,
			push_finest_precision,
			graph=graph,
			degrees=degrees,
			start_vertices=sample_start_vertices(graph, N_START_VERTICES, START_VERTICES_SEED),
		)

		analyze_local_communities(
			input_file,
			output_folder,
			tp_probability,
			local_communities_finest_precision,
			graph=graph,
			degrees=degrees,
		)

	return


def _start_vertices_by_degree(degrees: npt.NDArray[np.int64]) -> dict[str, int]:
	"""Select the vertices of max, 3rd quartile, median and 1st quartile degree: position name -> vertex."""
	# Positions in the vertices sorted by increasing degree, n: number of vertices
	# (stable sort: vertices of a same degree keep their index order, the selection is deterministic)
	n = len(degrees)
	order = np.argsort(degrees, kind="stable")
	return {
		"max degree": order[n - 1],
		"3rd quartile degree": order[3 * n // 4],
		"median degree": order[n // 2],
		"1st quartile degree": order[n // 4],
	}


DEGREES_SUBFOLDER = "degrees"
DEGREE_DISTRIBUTION_FILENAME = "degree_distribution.png"


def analyze_degrees(
	input_file: str,
	output_folder: str,
	graph: csr_array | None = None,
	degrees: npt.NDArray[np.int64] | None = None,
):
	"""Analyze the degree distribution of the graph.

	Creates in output_folder/degrees:
		- degree_distribution.png: number of vertices per degree, log-log scales.
	"""
	if graph is None:
		graph = load_graph(input_file)
		print("Loaded input from: " + input_file)

	name = Path(input_file).stem

	print()
	print(f"Analyzing degree distribution ({name})...")

	output_path = Path(output_folder) / DEGREES_SUBFOLDER
	output_path.mkdir(parents=True, exist_ok=True)

	start = time.perf_counter()

	directed = is_directed(graph)
	if degrees is None:
		degrees = compute_degrees(graph, directed)

	distribution_filepath = output_path / DEGREE_DISTRIBUTION_FILENAME
	plot_degree_distribution(degrees, f"Degree distribution ({name})", distribution_filepath)

	print(f"  {'directed' if directed else 'undirected'}, done ({time.perf_counter() - start:.2f}s)")
	print("Saved degree distribution in: " + str(distribution_filepath))
	print()
	return


CONVERGENCE_SUBFOLDER = "convergence"
CONVERGENCE_FILENAME = "convergence.csv"
CONVERGENCE_TIME_FILENAME = "convergence_time.png"
CONVERGENCE_ITERATIONS_FILENAME = "convergence_iterations.png"


def analyze_convergence(
	input_file: str,
	output_folder: str,
	n_runs_per_measure: int = DEFAULT_POWER_ITERATION_N_RUNS,
	tp_probability: float = DEFAULT_TP_PROBABILITY,
	finest_precision: float = DEFAULT_CONVERGENCE_FINEST_PRECISION,
	graph: csr_array | None = None,
	degrees: npt.NDArray[np.int64] | None = None,
):
	"""Analyze the convergence against the precision (powers of 10 down to finest_precision) of the PageRank and of the
	Personalized PageRank from 4 start vertices (max, 3rd quartile, median and 1st quartile degree), both by power
	iteration.

	Creates in output_folder/convergence:
		- convergence.csv: iterations and mean time per (curve, precision).
		- convergence_time.png: computation time against the precision, one curve per PR / PPR.
		- convergence_iterations.png: number of iterations against the precision, one curve per PR / PPR.
	"""
	if graph is None:
		graph = load_graph(input_file)
		print("Loaded input from: " + input_file)

	name = Path(input_file).stem

	print()
	print(
		f"Analyzing pagerank and personalized pagerank convergence "
		f"({name}, teleportation probability {tp_probability})..."
	)

	output_path = Path(output_folder) / CONVERGENCE_SUBFOLDER
	output_path.mkdir(parents=True, exist_ok=True)

	precisions = precisions_up_to(finest_precision)

	# Degree as in the degree distribution: in + out if directed
	if degrees is None:
		degrees = compute_degrees(graph, is_directed(graph))
	T = transition_matrix_from_CSR(graph)

	# Curve label -> start vertex (None: PageRank)
	curves: dict[str, int | None] = {"PageRank": None}
	# Curve label -> its color
	colors: dict[str, str] = {"PageRank": CURVE_COLORS["PageRank"]}
	for position_name, vertex in _start_vertices_by_degree(degrees).items():
		label = f"PPR from vertex having degree {degrees[vertex]} ({position_name})"
		curves[label] = vertex
		colors[label] = CURVE_COLORS[position_name]

	# Curve label -> its mean time / number of iterations for each precision, for the plots
	times: dict[str, list[float]] = {}
	iterations_counts: dict[str, list[int]] = {}

	csv_rows: list[dict[str, str | int | float]] = []
	for label, vertex in curves.items():
		start = time.perf_counter()
		print(f"  {label}:")

		times[label] = []
		iterations_counts[label] = []
		for precision in precisions:
			mean_time, iterations = measure_pagerank_time(T, tp_probability, precision, n_runs_per_measure, vertex)
			times[label].append(mean_time)
			iterations_counts[label].append(iterations)
			csv_rows.append(
				{
					"graph": name,
					"curve": label,
					"start_vertex": "" if vertex is None else vertex,
					"degree": "" if vertex is None else int(degrees[vertex]),
					"tp_probability": tp_probability,
					"precision": precision,
					"iterations": iterations,
					"mean_time_s": mean_time,
				}
			)
			print(f"    precision {precision:.0e}: {iterations} iterations, {mean_time:.4f}s (mean)")

		print(f"  {label}: done ({time.perf_counter() - start:.2f}s)")

	convergence_filepath = output_path / CONVERGENCE_FILENAME
	with convergence_filepath.open("w", newline="") as file:
		writer = csv.DictWriter(
			file,
			fieldnames=[
				"graph",
				"curve",
				"start_vertex",
				"degree",
				"tp_probability",
				"precision",
				"iterations",
				"mean_time_s",
			],
		)
		writer.writeheader()
		writer.writerows(csv_rows)
	print("Saved convergence measures in: " + str(convergence_filepath))

	title_end = f"({name}, teleportation probability {tp_probability})"

	time_filepath = output_path / CONVERGENCE_TIME_FILENAME
	plot_against_precision(
		precisions,
		times,
		colors,
		f"PR and PPR computation time {title_end}",
		"Computation time (s)",
		log_y=True,
		filepath=time_filepath,
	)

	iterations_filepath = output_path / CONVERGENCE_ITERATIONS_FILENAME
	plot_against_precision(
		precisions,
		iterations_counts,
		colors,
		f"PR and PPR number of iterations {title_end}",
		"Number of iterations",
		log_y=False,
		filepath=iterations_filepath,
	)

	print("Saved convergence computation time plot in: " + str(time_filepath))
	print("Saved convergence number of iterations plot in: " + str(iterations_filepath))

	print()
	return


PUSH_CONVERGENCE_SUBFOLDER = "push_convergence"
PPR_CONVERGENCE_FILENAME = "push_convergence.csv"
PPR_TIME_FILENAME = "push_time.png"
PPR_ITERATIONS_FILENAME = "push_iterations.png"


def analyze_personalized_pagerank_convergence_push(
	input_file: str,
	output_folder: str,
	n_runs_per_measure: int = DEFAULT_PUSH_N_RUNS,
	tp_probability: float = DEFAULT_TP_PROBABILITY,
	finest_precision: float = DEFAULT_PUSH_FINEST_PRECISION,
	graph: csr_array | None = None,
	degrees: npt.NDArray[np.int64] | None = None,
	start_vertices: list[int] | None = None,
):
	"""Analyze the convergence of the approximate Personalized PageRank (push, undirected graph only) against the
	precision (powers of 10 down to finest_precision): mean over random start vertices, and from 4 start vertices (max,
	3rd quartile, median and 1st quartile degree, as in analyze_convergence).

	Creates in output_folder/push_convergence:
		- push_convergence.csv: mean iterations and mean time per (curve, precision).
		- push_time.png: computation time against the precision, one curve per mean / start vertex.
		- push_iterations.png: number of iterations (pushes) against the precision, one curve per mean / start vertex.
	"""
	if graph is None:
		graph = load_graph(input_file)
		print("Loaded input from: " + input_file)

	if is_directed(graph):
		raise ValueError("the approximate personalized pagerank (push) requires an undirected graph")

	if degrees is None:
		degrees = compute_degrees(graph, False)

	if start_vertices is None:
		start_vertices = sample_start_vertices(graph, N_START_VERTICES, START_VERTICES_SEED)

	name = Path(input_file).stem

	print()
	print(f"Analyzing personalized pagerank convergence ({name}, teleportation probability {tp_probability})...")

	output_path = Path(output_folder) / PUSH_CONVERGENCE_SUBFOLDER
	output_path.mkdir(parents=True, exist_ok=True)

	precisions = precisions_up_to(finest_precision)

	start = time.perf_counter()

	# Curve label -> its start vertices and number of runs per start vertex
	mean_label = f"Mean over {len(start_vertices)} random start vertices"
	curves: dict[str, tuple[list[int], int]] = {mean_label: (start_vertices, 1)}
	# Curve label -> its color
	colors: dict[str, str] = {mean_label: CURVE_COLORS["random start vertices"]}
	for position, vertex in _start_vertices_by_degree(degrees).items():
		label = f"PPR from vertex having degree {degrees[vertex]} ({position})"
		curves[label] = ([vertex], n_runs_per_measure)
		colors[label] = CURVE_COLORS[position]

	# Curve label -> its mean time / number of iterations for each precision, for the plots
	times: dict[str, list[float]] = {}
	iterations_counts: dict[str, list[float]] = {}

	csv_rows: list[dict[str, str | int | float]] = []
	for label, (starts, n_runs) in curves.items():
		print(f"  {label}:")
		times[label] = []
		iterations_counts[label] = []
		for precision in precisions:
			mean_time, mean_iterations = measure_approximate_ppr(graph, starts, precision, tp_probability, n_runs)
			times[label].append(mean_time)
			iterations_counts[label].append(mean_iterations)
			single_start = len(starts) == 1
			csv_rows.append(
				{
					"graph": name,
					"curve": label,
					"start_vertex": starts[0] if single_start else "",
					"degree": int(degrees[starts[0]]) if single_start else "",
					"tp_probability": tp_probability,
					"precision": precision,
					"mean_iterations": mean_iterations,
					"mean_time_s": mean_time,
				}
			)
			print(f"    precision {precision:g}: {mean_iterations:.1f} iterations, {mean_time:.6f}s (mean)")

	print(f"  done ({time.perf_counter() - start:.2f}s)")

	convergence_filepath = output_path / PPR_CONVERGENCE_FILENAME
	with convergence_filepath.open("w", newline="") as file:
		writer = csv.DictWriter(file, fieldnames=list(csv_rows[0]))
		writer.writeheader()
		writer.writerows(csv_rows)
	print("Saved personalized pagerank convergence measures in: " + str(convergence_filepath))

	title_end = f"({name}, teleportation probability {tp_probability})"

	time_filepath = output_path / PPR_TIME_FILENAME
	plot_against_precision(
		precisions,
		times,
		colors,
		f"Approximate PPR computation time {title_end}",
		"Computation time (s)",
		log_y=True,
		filepath=time_filepath,
	)

	iterations_filepath = output_path / PPR_ITERATIONS_FILENAME
	plot_against_precision(
		precisions,
		iterations_counts,
		colors,
		f"Approximate PPR number of iterations {title_end}",
		"Number of iterations (pushes)",
		log_y=True,
		filepath=iterations_filepath,
	)

	print("Saved personalized pagerank computation time plot in: " + str(time_filepath))
	print("Saved personalized pagerank number of iterations plot in: " + str(iterations_filepath))

	print()
	return


LOCAL_COMMUNITIES_SUBFOLDER = "local_communities"
LOCAL_COMMUNITIES_FILENAME = "local_communities.csv"
LOCAL_COMMUNITIES_SIZES_FILENAME = "local_communities_sizes.png"
LOCAL_COMMUNITIES_DISTANCE_FILENAME = "local_communities_distance.png"
LOCAL_COMMUNITIES_COMMUNITY_FILENAME = "local_communities_community-{position}.png"


def analyze_local_communities(
	input_file: str,
	output_folder: str,
	tp_probability: float = DEFAULT_TP_PROBABILITY,
	finest_precision: float = DEFAULT_LOCAL_COMMUNITIES_FINEST_PRECISION,
	graph: csr_array | None = None,
	degrees: npt.NDArray[np.int64] | None = None,
):
	"""Analyze the local community defined around 4 start vertices (max, 3rd quartile, median and 1st quartile degree)
	by the approximate Personalized PageRank (push, undirected graph only) and the sweepcut, against the precision
	(powers of 10 down to finest_precision).

	Creates in output_folder/local_communities:
		- local_communities.csv: pushes, support, residual mass, community size and conductance per (vertex, precision).
		- local_communities_sizes.png: community size (solid) and support size (dashed) against the precision.
		- local_communities_distance.png: one subplot per start vertex: PPR mass at each distance from it, in and
			outside its community, at the finest precision.
		- local_communities_community-<position>.png: for each start vertex, drawing of its community and its
			neighbors, next to its subplot of local_communities_distance.png (skipped if the community is empty, or
			if there are more than MAX_DRAWN_VERTICES vertices to draw).
	"""
	if graph is None:
		graph = load_graph(input_file)
		print("Loaded input from: " + input_file)

	if is_directed(graph):
		raise ValueError("the approximate personalized pagerank (push) requires an undirected graph")

	if degrees is None:
		degrees = compute_degrees(graph, False)

	name = Path(input_file).stem

	print()
	print(f"Analyzing local communities ({name}, teleportation probability {tp_probability})...")

	output_path = Path(output_folder) / LOCAL_COMMUNITIES_SUBFOLDER
	output_path.mkdir(parents=True, exist_ok=True)

	precisions = precisions_up_to(finest_precision)

	start = time.perf_counter()

	# Start vertex label -> its support / community size for each precision
	support_sizes: dict[str, list[int]] = {}
	community_sizes: dict[str, list[int]] = {}
	# Start vertex position -> its local community at the finest precision
	local_communities: dict[str, LocalCommunity] = {}

	csv_rows: list[dict[str, str | int | float]] = []
	for position, vertex in _start_vertices_by_degree(degrees).items():
		label = f"Vertex having degree {degrees[vertex]} ({position})"
		print(f"  {label}:")

		support_sizes[label] = []
		community_sizes[label] = []
		for precision in precisions:
			ranks, residuals, pushes = personalized_pagerank_push(graph, degrees, vertex, precision, tp_probability)
			support = ranks > 0
			# Empty support (start vertex never pushed: 1 < precision * its degree): no sweep set, undefined conductance
			community, conductance = sweepcut(graph, degrees, ranks) if support.any() else ([], float("nan"))

			support_sizes[label].append(int(support.sum()))
			community_sizes[label].append(len(community))
			csv_rows.append(
				{
					"graph": name,
					"start_vertex": vertex,
					"degree": int(degrees[vertex]),
					"tp_probability": tp_probability,
					"precision": precision,
					"pushes": pushes,
					"support_size": int(support.sum()),
					"residual_mass": float(residuals.sum()),
					"community_size": len(community),
					"conductance": conductance,
				}
			)
			print(
				f"    precision {precision}: support {support.sum()} vertices, "
				f"community {len(community)} vertices, conductance {conductance:.3f}"
			)

			# Local community at the finest precision only, for the figures
			if precision == finest_precision:
				mass_in_community, mass_outside_community = mass_by_distance(graph, ranks, vertex, community)
				local_communities[position] = LocalCommunity(
					label=label,
					color=CURVE_COLORS[position],
					start=vertex,
					ranks=ranks,
					residual_mass=float(residuals.sum()),
					community=list(community),
					conductance=conductance,
					mass_in_community=mass_in_community,
					mass_outside_community=mass_outside_community,
				)

	csv_filepath = output_path / LOCAL_COMMUNITIES_FILENAME
	with csv_filepath.open("w", newline="") as file:
		writer = csv.DictWriter(file, fieldnames=list(csv_rows[0]))
		writer.writeheader()
		writer.writerows(csv_rows)
	print("Saved local communities measures in: " + str(csv_filepath))

	finest_precision_text = f"{precisions[-1]:g}"  # e.g. "0.0001", "1e-06"
	parameters = f"{name}, teleportation probability {tp_probability:g}"

	sizes_filepath = output_path / LOCAL_COMMUNITIES_SIZES_FILENAME
	plot_sizes_against_precision(
		precisions,
		support_sizes,
		community_sizes,
		{local_community.label: local_community.color for local_community in local_communities.values()},
		f"Local community and PPR support sizes ({parameters})",
		sizes_filepath,
	)
	print("Saved local communities sizes plot in: " + str(sizes_filepath))

	distance_filepath = output_path / LOCAL_COMMUNITIES_DISTANCE_FILENAME
	plot_distance_panels(
		list(local_communities.values()),
		f"PPR mass at each distance from the start vertex, in and outside the community S\n"
		f"({parameters}, precision {finest_precision_text})",
		distance_filepath,
	)
	print("Saved PPR mass against distance plot in: " + str(distance_filepath))

	# Drawing of the community of every start vertex, if possible
	for position, local_community in local_communities.items():
		community_filepath = output_path / LOCAL_COMMUNITIES_COMMUNITY_FILENAME.format(
			position=position.replace(" ", "_")
		)
		plotted = plot_community(
			graph,
			local_community,
			f"Local community of the {position} vertex ({parameters}, precision {finest_precision_text})",
			community_filepath,
		)
		if plotted:
			print("Saved community plot in: " + str(community_filepath))
		else:
			print(f"Skipped community plot of the {position} vertex: empty or too large community to draw")

	print(f"  done ({time.perf_counter() - start:.2f}s)")
	print()
	return


if __name__ == "__main__":
	# analyze_degrees("data/dblp-undirected.txt", "results")
	# analyze_convergence("data/dblp-undirected.txt", "results", 10, 0.1)
	# analyze_personalized_pagerank_convergence_push("data/dblp-undirected.txt", "results", 100, 0.1)
	# analyze_local_communities("data/dblp-undirected.txt", "results", 0.1)

	run_all_experiments("data/dblp-undirected.txt", "results", 10, 10, 0.1)
