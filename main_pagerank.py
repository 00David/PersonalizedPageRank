"""Compute the global PageRank of a graph, and print its best ranked vertices.

Example: uv run main_pagerank.py data/dblp-undirected.txt --tp-probability 0.15
"""

import argparse
import time

import numpy as np

from src.common import PageRankResult, csr_size
from src.core_pagerank import transition_matrix_from_CSR
from src.load import load_graph
from src.pagerank import DEFAULT_PR_PRECISION, DEFAULT_PR_TP_PROBABILITY, pagerank


def parse_arguments() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Compute the global PageRank of a graph (SNAP '.txt' file).",
		formatter_class=argparse.ArgumentDefaultsHelpFormatter,
	)
	parser.add_argument("graph_file", help="graph file, one edge 'u v' per line")
	parser.add_argument("--tp-probability", type=float, default=DEFAULT_PR_TP_PROBABILITY, help="in ]0, 1]")
	parser.add_argument("--epsilon", type=float, default=DEFAULT_PR_PRECISION, help="precision (L1 distance)")
	parser.add_argument("--max-iterations", type=int, default=None, help="None: until convergence")
	parser.add_argument("--top", type=int, default=10, help="number of best ranked vertices printed")
	return parser.parse_args()


def print_top_vertices(ranks: PageRankResult, top: int):
	"""Print the 'top' best ranked vertices: their index in the loaded graph (renumbered in [0, n[) and rank."""
	print(f"Top {top} vertices:")
	for vertex in np.argsort(ranks)[::-1][:top]:
		print(f"  {vertex}: {ranks[vertex]:.6e}")


def main():
	arguments = parse_arguments()

	graph = load_graph(arguments.graph_file)
	print(f"Loaded {arguments.graph_file}: {csr_size(graph)} vertices")

	T = transition_matrix_from_CSR(graph)
	start_time = time.perf_counter()
	ranks, iterations = pagerank(T, arguments.tp_probability, arguments.epsilon, arguments.max_iterations)
	print(f"PageRank: {iterations} iterations, {time.perf_counter() - start_time:.3f}s")

	print_top_vertices(ranks, arguments.top)


if __name__ == "__main__":
	main()
