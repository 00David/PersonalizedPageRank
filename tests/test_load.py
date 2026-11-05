import numpy as np

from src.load import load_graph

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


def test_load_graph():
	graph = load_graph("tests/data/course3_graph.txt")
	assert graph.shape == (8, 8)
	coo = graph.tocoo()
	assert set(zip(coo.row.tolist(), coo.col.tolist(), strict=True)) == expected_course3_edges
	assert np.all(graph.data == 1)


def test_load_graph_undirected():
	graph = load_graph("tests/data/course3_graph.txt", undirected=True)
	coo = graph.tocoo()
	edges = set(zip(coo.row.tolist(), coo.col.tolist(), strict=True))
	# (0, 4) and (4, 0) both exist in the file: deduplicated
	assert edges == expected_course3_edges | {(v, u) for u, v in expected_course3_edges}
	assert np.all(graph.data == 1)
	assert (graph != graph.T).nnz == 0  # nnz : number of non-zeros
