import shutil
from pathlib import Path

import numpy as np
import pytest

from src.load import _is_undirected_graph_file, load_graph, load_graphs

TEST_DATA_FOLDER = Path("tests/data")

# same graph as the one slide 105 in the 3rd course (ids shifted by 1 in the file)
expected_course3_edges = {
	(0, 1),
	(0, 2),
	(0, 3),
	(1, 2),
	(1, 4),
	(2, 6),
	(2, 7),
	(3, 2),
	(3, 5),
	(4, 0),
	(5, 0),
	(6, 0),
	(7, 0),
}

# square 1 -> 2 -> 3 -> 4 -> 1, plus the diagonal 1 -> 3 (ids shifted by 1 in the file)
expected_square_edges = {(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)}


@pytest.mark.parametrize(
	"filename, expected_is_undirected",
	[
		("course3-directed.txt", False),  # "# Directed graph" header
		("course3-undirected.txt", True),  # "# Undirected graph" header
		("square_no_header_graph.txt", False),  # no header: directed by default
	],
)
def test_is_undirected_graph_file(filename: str, expected_is_undirected: bool):
	assert _is_undirected_graph_file(TEST_DATA_FOLDER / filename) == expected_is_undirected


def test_load_graph():
	graph = load_graph("tests/data/course3-directed.txt")
	assert graph.shape == (8, 8)
	coo = graph.tocoo()
	assert set(zip(coo.row.tolist(), coo.col.tolist(), strict=True)) == expected_course3_edges
	assert np.all(graph.data == 1)


def test_load_graph_undirected():
	graph = load_graph("tests/data/course3-undirected.txt")
	coo = graph.tocoo()
	edges = set(zip(coo.row.tolist(), coo.col.tolist(), strict=True))
	# "2 1" duplicates "1 2" in the file: deduplicated
	assert edges == expected_course3_edges | {(v, u) for u, v in expected_course3_edges}
	assert np.all(graph.data == 1)
	# Symmetric matrix; toarray() converts to a dense array, fine for such a small test graph
	assert np.array_equal(graph.toarray(), graph.T.toarray())


def test_load_graph_no_header():
	graph = load_graph("tests/data/square_no_header_graph.txt")
	coo = graph.tocoo()
	# Read as directed: no edge added in the opposite direction
	assert set(zip(coo.row.tolist(), coo.col.tolist(), strict=True)) == expected_square_edges


@pytest.mark.parametrize(
	"filenames",
	[
		["course3-directed.txt", "square_graph-directed.txt"],
		["course3-directed.txt"],
		[],
	],
)
def test_load_graphs(tmp_path: Path, filenames: list[str]):
	# tmp_path: empty temporary folder created by pytest, we copy into it only the wanted graph files
	for filename in filenames:
		shutil.copy(TEST_DATA_FOLDER / filename, tmp_path)

	graphs = load_graphs(tmp_path)

	# Graph names: file names without '.txt', ordered by name (filenames are already sorted)
	assert list(graphs) == [Path(filename).stem for filename in filenames]
	for filename in filenames:
		graph = graphs[Path(filename).stem]
		expected_graph = load_graph(TEST_DATA_FOLDER / filename)
		assert graph.shape == expected_graph.shape
		assert np.array_equal(graph.toarray(), expected_graph.toarray())
