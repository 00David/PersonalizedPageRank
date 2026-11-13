import argparse

from src.experiments import (
	DEFAULT_LOCAL_COMMUNITIES_FINEST_PRECISION,
	DEFAULT_POWER_ITERATION_FINEST_PRECISION,
	DEFAULT_POWER_ITERATION_N_RUNS,
	DEFAULT_PUSH_FINEST_PRECISION,
	DEFAULT_PUSH_M_RUNS,
	DEFAULT_TP_PROBABILITY,
	precisions_up_to,
	run_all_experiments,
)


def finest_precision(value: str) -> float:
	"""Argument type of a finest precision: a power of 10, at most 0.1."""
	try:
		precision = float(value)
		precisions_up_to(precision)
	except ValueError as error:
		raise argparse.ArgumentTypeError(
			f"invalid finest precision {value!r}: a power of 10 at most 0.1 is expected"
		) from error
	return precision


def parse_arguments() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Run every experiment on a graph (SNAP '.txt' file). "
		"Approximate PPR (push) convergence and local communities analysis are skipped if the graph is directed.",
		formatter_class=argparse.ArgumentDefaultsHelpFormatter,
	)
	parser.add_argument("input_file", help="graph file, one edge 'u v' per line (directed or undirected)")
	parser.add_argument("-o", "--output-folder", default="results", help="folder of the results")
	parser.add_argument(
		"-n",
		"--power-iteration-n-runs",
		type=int,
		default=DEFAULT_POWER_ITERATION_N_RUNS,
		help="runs averaged for each time measure of the PR / PPR (power iteration) convergence",
	)
	parser.add_argument(
		"-m",
		"--push-m-runs",
		type=int,
		default=DEFAULT_PUSH_M_RUNS,
		help="runs averaged for each time measure of the approximate PPR (push) from a single start vertex",
	)
	parser.add_argument(
		"-t",
		"--tp-probability",
		type=float,
		default=DEFAULT_TP_PROBABILITY,
		help="teleportation probability, in ]0, 1]",
	)
	parser.add_argument(
		"-i",
		"--power-iteration-finest-precision",
		type=finest_precision,
		default=DEFAULT_POWER_ITERATION_FINEST_PRECISION,
		help="finest precision of the PR / PPR (power iteration) convergence: a power of 10",
	)
	parser.add_argument(
		"-p",
		"--push-finest-precision",
		type=finest_precision,
		default=DEFAULT_PUSH_FINEST_PRECISION,
		help="finest precision of the approximate PPR (push) convergence: a power of 10",
	)
	parser.add_argument(
		"-l",
		"--local-communities-finest-precision",
		type=finest_precision,
		default=DEFAULT_LOCAL_COMMUNITIES_FINEST_PRECISION,
		help="finest precision of the local communities analysis: a power of 10",
	)
	return parser.parse_args()


def main():
	arguments = parse_arguments()
	run_all_experiments(
		arguments.input_file,
		arguments.output_folder,
		arguments.power_iteration_n_runs,
		arguments.push_m_runs,
		arguments.tp_probability,
		arguments.power_iteration_finest_precision,
		arguments.push_finest_precision,
		arguments.local_communities_finest_precision,
	)


if __name__ == "__main__":
	main()
