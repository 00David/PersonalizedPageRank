from abc import ABC, abstractmethod
from typing import Self, override

import numpy as np
import numpy.typing as npt

type Vertex = int
"""A graph vertex corresponds to a unique integer (in the graph)"""

type AdjacencyMatrix = npt.NDArray[np.int64]
"""A graph corresponds to an adjacency matrix of shape (n, n).
Considering G an AdjacencyMatrix:
For a given vertex i and its G[i] vector, for each index j in this vector,
if a G[i][j] == 1, then j is a neighbor of i. The relation is symmetrical.
."""

type PageRankResult = npt.NDArray[np.float64]
"""A page rank result corresponds to a vector of 'n' probabilities:
for an input graph containing 'n' vertices, the page rank algorithm should return
a result having their respective ranking, as probabilities."""


class PageRankInitializer(ABC):
	"""Abstract initializer for the PageRank vector at iteration 0."""

	@abstractmethod
	def initialize(self: Self) -> PageRankResult:
		"""Build the initial PageRank vector, before the first iteration.

		Returns
		-------
		PageRankResult
			Initial rank vector of shape (n,), whose entries sum to 1.
		"""
		...


class PageRankUniformInitializer(PageRankInitializer):
	"""Initializer assigning the same rank to every vertex."""

	n: int
	"""Number of vertices in the graph."""

	def __init__(self: Self, n: int):
		"""
		Parameters
		----------
		n : int
			Number of vertices in the graph. Must be positive.
		"""
		self.n = n

	@override
	def initialize(self: Self) -> PageRankResult:
		"""Build a uniform initial vector, where every vertex has rank 1/n.

		Returns
		-------
		PageRankResult
			Rank vector of shape (n,), with every entry equal to 1/n.
		"""
		uniform_proba = 1 / self.n
		return np.full(self.n, uniform_proba)
