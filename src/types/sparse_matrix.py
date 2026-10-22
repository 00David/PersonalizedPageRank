from typing import Self

import numpy as np
import numpy.typing as npt


class SparseMatrix:
	"""Sparse matrix in CSR format (Compressed Sparse Row).

	Only non-zero values are stored, row after row.
	For each k such that row_index[y] <= k < row_index[y + 1], the matrix has:
		- the value 'values[k]' at row y
		- the value's column 'column_index[k]'
	If row_index[y] == row_index[y + 1], row y only contains zeros.
	"""

	values: npt.NDArray[np.float64]
	"""Non-zero values, row after row (length m)."""
	column_index: npt.NDArray[np.int64]
	"""Column of each value (length m)."""
	row_index: npt.NDArray[np.int64]
	"""Position in 'values' where each row starts (length n + 1).
	For a row 'y', starting at row_index[y] in values, it will end at row_index[y + 1] in values (exclusive)."""

	def __init__(self: Self, values: npt.ArrayLike, column_index: npt.ArrayLike, row_index: npt.ArrayLike):
		"""
		Parameters
		----------
		values, column_index, row_index : npt.ArrayLike
			The three CSR arrays (see attributes), converted to numpy arrays.

		Raises
		------
		ValueError
			If any value given is a zero.
		"""
		self.values = np.array(values)
		if np.any(self.values == 0.0):
			raise ValueError("SparseMatrix cannot contain zero values")
		self.column_index = np.array(column_index)
		self.row_index = np.array(row_index)

	def __len__(self: Self) -> int:
		"""Return the number of rows (n)."""
		return max(len(self.row_index) - 1, 0)  # max : not going below 0

	def initialized(self: Self) -> bool:
		"""Tell whether the matrix is correctly initialized."""
		empty_lists = len(self.values) == 0 or len(self.column_index) == 0 or len(self.row_index) == 0
		incoherent_length = len(self.values) != len(self.column_index)
		return not (empty_lists or incoherent_length)

	def nb_values(self: Self) -> int:
		"""Return the number of values (m)."""
		return len(self.values)

	def get(self: Self, y: int, x: int) -> np.float64:
		"""Return the value at row y, column x (0 if not stored).

		Raises
		------
		IndexError
			If (y, x) is outside of the matrix, of shape (n, n).
		"""
		if not (0 <= y < len(self) and 0 <= x < len(self)):
			raise IndexError(f"({y}, {x}) is outside of the matrix of shape ({len(self)}, {len(self)})")

		start_row = self.row_index[y]
		end_row = self.row_index[y + 1]

		# look into the sub-array: self.values[start_row:end_row]
		# <=> look at values at row 'y' of the sparse matrix
		for k in range(start_row, end_row):
			value = self.values[k]
			column = self.column_index[k]
			if column == x:
				return value

		# (y, x) is in the matrix but not stored -> zero value
		return np.float64(0.0)
