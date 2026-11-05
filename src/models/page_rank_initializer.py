from abc import ABC, abstractmethod
from typing import Self, override

import numpy as np

from src.models.common import PageRankResult


class PageRankInitializer(ABC):
	"""Abstract initializer for the PageRank vector at iteration 0."""

	@abstractmethod
	def initialize(self: Self) -> PageRankResult:
		"""Build the initial PageRank vector, before the first iteration.

		Returns
		-------
		PageRankResult
			Initial rank vector of length n, whose entries sum to 1.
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
			Number of vertices in the graph. Must be strictly positive.
		"""
		self.n = n

	@override
	def initialize(self: Self) -> PageRankResult:
		"""Build a uniform initial vector, where every vertex has rank 1/n.

		Returns
		-------
		PageRankResult
			Rank vector of length n, with every entry equal to 1/n.
		"""
		uniform_proba = 1 / self.n
		return np.full(self.n, uniform_proba)
