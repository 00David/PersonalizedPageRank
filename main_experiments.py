"""Run every experiment on the graphs of a folder.

Example: uv run main_experiments.py data --tp-probabilities 0.01 0.15 --sigmas 10 100 1000
"""

import argparse

from src.experiments import run_all_experiments


def parse_arguments() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Run every experiment on the graphs (SNAP '.txt' files) of a folder.",
		formatter_class=argparse.ArgumentDefaultsHelpFormatter,
	)
	parser.add_argument("input_folder", help="folder containing the graph files")
	parser.add_argument("--output-folder", default="results", help="folder of the results")
	parser.add_argument("--n-runs-per-measure", type=int, default=1, help="runs averaged for each time measure")
	parser.add_argument("--tp-probabilities", type=float, nargs="+", default=[0.15], help="each in ]0, 1]")
	parser.add_argument("--sigmas", type=int, nargs="+", default=[100], help="desired cluster sizes, each >= 1")
	return parser.parse_args()


def main():
	arguments = parse_arguments()
	run_all_experiments(
		arguments.input_folder,
		arguments.output_folder,
		arguments.n_runs_per_measure,
		arguments.tp_probabilities,
		arguments.sigmas,
	)


if __name__ == "__main__":
	main()
