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
	plot_community_drawing,
	plot_distance_panels,
)
from src.experiments_utils.pagerank_convergence import (
	measure_approximate_ppr,
	measure_pagerank_time,
	plot_against_precision,
)
from src.experiments_utils.plot_style import CURVE_COLORS
from src.experiments_utils.support_sizes import plot_support_sizes, read_support_sizes
from src.load import load_graph
from src.personalized_pagerank import personalized_pagerank_push
from src.sweepcut import sweepcut

# Default number of runs averaged for each time measure from a single start vertex
DEFAULT_POWER_ITERATION_N_RUNS = 1
DEFAULT_PUSH_M_RUNS = 30

# Default teleportation probability of every experiment
DEFAULT_TP_PROBABILITY = 0.1

# Default finest precision of each experiment
DEFAULT_POWER_ITERATION_FINEST_PRECISION = 1e-10
DEFAULT_PUSH_FINEST_PRECISION = 1e-6
DEFAULT_LOCAL_COMMUNITIES_FINEST_PRECISION = 1e-6


def run_all_experiments(
	input_file: str,
	output_folder: str,
	power_iteration_n_runs: int = DEFAULT_POWER_ITERATION_N_RUNS,
	push_m_runs: int = DEFAULT_PUSH_M_RUNS,
	tp_probability: float = DEFAULT_TP_PROBABILITY,
	power_iteration_finest_precision: float = DEFAULT_POWER_ITERATION_FINEST_PRECISION,
	push_finest_precision: float = DEFAULT_PUSH_FINEST_PRECISION,
	local_communities_finest_precision: float = DEFAULT_LOCAL_COMMUNITIES_FINEST_PRECISION,
):
	"""Run every experiment on the graph of input_file, the push ones only if the graph is undirected, each up to its
	finest precision (see precisions_up_to).

	Each time measure is averaged over power_iteration_n_runs runs for the PR / PPR (power iteration) convergence, and
	over push_m_runs runs for the approximate PPR (push) convergence from a single start vertex."""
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
		power_iteration_finest_precision,
		graph=graph,
		degrees=degrees,
	)

	if directed:
		print(
			"Skipped approximate PPR (push), support sizes and local communities analysis: requires an undirected graph"
		)
		print()
	else:
		analyze_personalized_pagerank_convergence_push(
			input_file,
			output_folder,
			push_m_runs,
			tp_probability,
			push_finest_precision,
			graph=graph,
			degrees=degrees,
		)

		analyze_support_sizes(output_folder)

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
	finest_precision: float = DEFAULT_POWER_ITERATION_FINEST_PRECISION,
	graph: csr_array | None = None,
	degrees: npt.NDArray[np.int64] | None = None,
):
	"""Analyze the convergence against the precision (powers of 10 down to finest_precision) of the PageRank and of the
	Personalized PageRank from 4 start vertices (max, 3rd quartile, median and 1st quartile degree), both by power
	iteration.

	Creates in output_folder/convergence:
		- convergence.csv: iterations, mean time and support size per (curve, precision).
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
			mean_time, iterations, support_size = measure_pagerank_time(
				T, tp_probability, precision, n_runs_per_measure, vertex
			)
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
					"support_size": support_size,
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
				"support_size",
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
	m_runs_per_measure: int = DEFAULT_PUSH_M_RUNS,
	tp_probability: float = DEFAULT_TP_PROBABILITY,
	finest_precision: float = DEFAULT_PUSH_FINEST_PRECISION,
	graph: csr_array | None = None,
	degrees: npt.NDArray[np.int64] | None = None,
):
	"""Analyze the convergence of the approximate Personalized PageRank (push, undirected graph only) against the
	precision (powers of 10 down to finest_precision), from 4 start vertices (max, 3rd quartile, median and 1st quartile
	degree, as in analyze_convergence). Each time is the mean of m_runs_per_measure identical runs.

	Creates in output_folder/push_convergence:
		- push_convergence.csv: iterations, mean time and support size per (start vertex, precision).
		- push_time.png: computation time against the precision, one curve per start vertex.
		- push_iterations.png: number of iterations (pushes) against the precision, one curve per start vertex.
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
	print(f"Analyzing personalized pagerank convergence ({name}, teleportation probability {tp_probability})...")

	output_path = Path(output_folder) / PUSH_CONVERGENCE_SUBFOLDER
	output_path.mkdir(parents=True, exist_ok=True)

	precisions = precisions_up_to(finest_precision)

	start = time.perf_counter()

	# Curve label -> its start vertex
	curves: dict[str, int] = {}
	# Curve label -> its color
	colors: dict[str, str] = {}
	for position, vertex in _start_vertices_by_degree(degrees).items():
		label = f"PPR from vertex having degree {degrees[vertex]} ({position})"
		curves[label] = vertex
		colors[label] = CURVE_COLORS[position]

	# Curve label -> its mean time / number of iterations for each precision, for the plots
	times: dict[str, list[float]] = {}
	iterations_counts: dict[str, list[int]] = {}

	csv_rows: list[dict[str, str | int | float]] = []
	for label, vertex in curves.items():
		print(f"  {label}:")
		times[label] = []
		iterations_counts[label] = []
		for precision in precisions:
			mean_time, iterations, support_size = measure_approximate_ppr(
				graph, degrees, vertex, precision, tp_probability, m_runs_per_measure
			)
			times[label].append(mean_time)
			iterations_counts[label].append(iterations)
			csv_rows.append(
				{
					"graph": name,
					"curve": label,
					"start_vertex": vertex,
					"degree": int(degrees[vertex]),
					"tp_probability": tp_probability,
					"precision": precision,
					"iterations": iterations,
					"mean_time_s": mean_time,
					"support_size": support_size,
				}
			)
			print(f"    precision {precision:g}: {iterations} iterations, {mean_time:.6f}s (mean)")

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


SUPPORT_SIZES_SUBFOLDER = "support_sizes"
SUPPORT_SIZES_FILENAME = "support_sizes.png"


def analyze_support_sizes(output_folder: str):
	"""Compare the support size (vertices of non-null rank) of the Personalized PageRank by power iteration and by push,
	from the 4 start vertices, against the precision. Only reads the measures of analyze_convergence and
	analyze_personalized_pagerank_convergence_push (to run before, on the same output_folder), on their common
	precisions.

	Creates in output_folder/support_sizes:
		- support_sizes.png: support size against the precision, by power iteration (dotted) and by push (dashed).
	"""
	print()
	print("Analyzing PPR support sizes (power iteration vs push)...")

	power_iteration_sizes, colors, _, _ = read_support_sizes(
		Path(output_folder) / CONVERGENCE_SUBFOLDER / CONVERGENCE_FILENAME
	)
	push_sizes, _, name, tp_probability = read_support_sizes(
		Path(output_folder) / PUSH_CONVERGENCE_SUBFOLDER / PPR_CONVERGENCE_FILENAME
	)

	# Precisions measured by both, from the coarsest (e.g. 1e-1) to the finest
	labels = list(push_sizes)
	common_precisions = set.intersection(
		*(set(sizes[label]) for sizes in (power_iteration_sizes, push_sizes) for label in labels)
	)
	precisions = sorted(common_precisions, reverse=True)

	output_path = Path(output_folder) / SUPPORT_SIZES_SUBFOLDER
	output_path.mkdir(parents=True, exist_ok=True)

	support_filepath = output_path / SUPPORT_SIZES_FILENAME
	plot_support_sizes(
		precisions,
		{label: [power_iteration_sizes[label][precision] for precision in precisions] for label in labels},
		{label: [push_sizes[label][precision] for precision in precisions] for label in labels},
		colors,
		f"PPR support sizes: power iteration vs push\n({name}, teleportation probability {tp_probability:g})",
		support_filepath,
	)
	print("Saved PPR support sizes plot in: " + str(support_filepath))
	print()
	return


LOCAL_COMMUNITIES_SUBFOLDER = "local_communities"
LOCAL_COMMUNITIES_FILENAME = "local_communities.csv"
LOCAL_COMMUNITIES_SIZES_FILENAME = "local_communities_sizes.png"
LOCAL_COMMUNITIES_DISTANCE_FILENAME = "local_communities_distance.png"
LOCAL_COMMUNITIES_COMMUNITY_FILENAME = "local_communities_community-{position}.png"
LOCAL_COMMUNITIES_DRAWING_FILENAME = "local_communities_drawing-{position}.png"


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
		- local_communities_sizes.png: community size against the precision.
		- local_communities_distance.png: one subplot per start vertex: PPR mass at each distance from it, in and
			outside its community, at the finest precision.
		- local_communities_community-<position>.png: for each start vertex, drawing of its community and its
			neighbors, next to its subplot of local_communities_distance.png (skipped if the community is empty, or
			if there are more than MAX_DRAWN_VERTICES vertices to draw).
		- local_communities_drawing-<position>.png: the same drawing of the community alone, without the subplot
			(skipped in the same cases).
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

	# Start vertex label -> its community size for each precision
	community_sizes: dict[str, list[int]] = {}
	# Start vertex position -> its local community at the finest precision
	local_communities: dict[str, LocalCommunity] = {}

	csv_rows: list[dict[str, str | int | float]] = []
	for position, vertex in _start_vertices_by_degree(degrees).items():
		label = f"Vertex having degree {degrees[vertex]} ({position})"
		print(f"  {label}:")

		community_sizes[label] = []
		for precision in precisions:
			ranks, residuals, pushes = personalized_pagerank_push(graph, degrees, vertex, precision, tp_probability)
			support = ranks > 0
			# Empty support (start vertex never pushed: 1 < precision * its degree): no sweep set, undefined conductance
			community, conductance = sweepcut(graph, degrees, ranks) if support.any() else ([], float("nan"))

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
	plot_against_precision(
		precisions,
		community_sizes,
		{local_community.label: local_community.color for local_community in local_communities.values()},
		f"Sweepcut community size |S| ({parameters})",
		"Number of vertices",
		log_y=True,
		filepath=sizes_filepath,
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

	# Drawing of the community of every start vertex, if possible: next to its subplot, and alone
	for position, local_community in local_communities.items():
		file_position = position.replace(" ", "_")
		title_start = f"Local community of the {position} vertex"
		title_end = f"({parameters}, precision {finest_precision_text})"
		community_filepath = output_path / LOCAL_COMMUNITIES_COMMUNITY_FILENAME.format(position=file_position)
		drawing_filepath = output_path / LOCAL_COMMUNITIES_DRAWING_FILENAME.format(position=file_position)
		plotted = plot_community(graph, local_community, f"{title_start} {title_end}", community_filepath)
		# Narrower figure: title on two lines
		plot_community_drawing(graph, local_community, f"{title_start}\n{title_end}", drawing_filepath)
		if plotted:
			print("Saved community plots in: " + str(community_filepath) + ", " + str(drawing_filepath))
		else:
			print(f"Skipped community plots of the {position} vertex: empty or too large community to draw")

	print(f"  done ({time.perf_counter() - start:.2f}s)")
	print()
	return


if __name__ == "__main__":
	# analyze_degrees("data/dblp-undirected.txt", "results")
	# analyze_convergence("data/dblp-undirected.txt", "results", 10, 0.1)
	# analyze_personalized_pagerank_convergence_push("data/dblp-undirected.txt", "results", 30, 0.1)
	analyze_local_communities("data/dblp-undirected.txt", "results", 0.1)
	# analyze_support_sizes("results")

	# run_all_experiments("data/dblp-undirected.txt", "results", 10, 30, 0.1)
