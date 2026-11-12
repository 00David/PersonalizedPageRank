"""Compute the approximate Personalized PageRank of a start vertex, then its community by sweepcut.

Example: uv run main_personalized_pagerank.py data/dblp-undirected.txt 42 --sigma 100
"""

import argparse
import time

import numpy as np

from src.common import PageRankResult
from src.load import load_graph
from src.personalized_pagerank import (
	DEFAULT_PPR_CLUSTER_SIZE,
	DEFAULT_PPR_TP_PROBABILITY,
	approximate_personalized_pagerank,
	undirected_degrees,
)
from src.sweepcut import sweepcut


def parse_arguments() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Compute the approximate Personalized PageRank of a start vertex in an undirected graph "
		"(SNAP '.txt' file), then its community by sweepcut.",
		formatter_class=argparse.ArgumentDefaultsHelpFormatter,
	)
	parser.add_argument("graph_file", help="undirected graph file, one edge 'u v' per line")
	parser.add_argument("start", type=int, help="start vertex: its index in the loaded graph (renumbered in [0, n[)")
	parser.add_argument("--sigma", type=int, default=DEFAULT_PPR_CLUSTER_SIZE, help="desired cluster size, >= 1")
	parser.add_argument("--tp-probability", type=float, default=DEFAULT_PPR_TP_PROBABILITY, help="in ]0, 1]")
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
	degrees = undirected_degrees(graph)
	print(f"Loaded {arguments.graph_file}: {len(degrees)} vertices")

	# 1. Approximate personalized pagerank, from the start vertex
	start_time = time.perf_counter()
	ranks, residuals, iterations = approximate_personalized_pagerank(
		graph, degrees, arguments.start, arguments.sigma, arguments.tp_probability, arguments.max_iterations
	)
	print(f"Approximate personalized pagerank: {iterations} pushes, {time.perf_counter() - start_time:.3f}s")
	print(f"  {np.count_nonzero(ranks)} vertices reached, residual mass {residuals.sum():.2e}")
	print_top_vertices(ranks, arguments.top)

	# 2. Sweepcut over its ranks: the community of the start vertex
	start_time = time.perf_counter()
	community, conductance = sweepcut(graph, degrees, ranks)
	print(f"Sweepcut: {time.perf_counter() - start_time:.3f}s")
	print(f"  community of {len(community)} vertices, conductance {conductance:.4e}")


if __name__ == "__main__":
	main()
