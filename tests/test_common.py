import numpy as np
import pytest
from scipy.sparse import csr_array

from src.common import csr_size


@pytest.mark.parametrize(
	"matrix, expected_size",
	[
		(csr_array(np.array([[1]])), 1),
		(csr_array(np.array([[0, 1], [1, 0]])), 2),
		# Rows without any non-zero value are still counted
		(csr_array(np.array([[0, 1, 1], [0, 0, 0], [0, 0, 0]])), 3),
	],
)
def test_csr_size(matrix: csr_array, expected_size: int):
	assert csr_size(matrix) == expected_size
