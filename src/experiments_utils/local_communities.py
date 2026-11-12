from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
from scipy.sparse import csr_array
from scipy.sparse.csgraph import shortest_path

from src.common import PageRankResult, Vertex
from src.experiments_utils.plot_style import (
	SURFACE_COLOR,
	TEXT_PRIMARY_COLOR,
	TEXT_SECONDARY_COLOR,
	create_figure,
	style_axes,
)

# Vertices outside the PPR support (null rank): gray, whatever the start vertex
OUTSIDE_SUPPORT_COLOR: str = "#b0afaa"
# Weight of the start vertex color in its light version (vertices of the support outside the community)
LIGHT_COLOR_WEIGHT: float = 0.3


def format_percent(share: float) -> str:
	"""Format a share in [0, 1] as a percentage, rounded to the unit, or to 0.01 below 1%, and "< 0.01%" below 0.01%.

	E.g. 0.44 -> "44%", 0.0027 -> "0.27%", 0.00002 -> "< 0.01%", 0 -> "0%".
	"""
	percent = 100 * share
	if percent == 0:
		return "0%"
	if percent < 0.01:
		return "< 0.01%"
	return f"{percent:.2f}%" if percent < 1 else f"{percent:.0f}%"


def light_color(color: str) -> tuple[float, float, float]:
	"""Light version of a color: blended with the chart surface color."""
	red, green, blue = (
		LIGHT_COLOR_WEIGHT * channel + (1 - LIGHT_COLOR_WEIGHT) * surface_channel
		for channel, surface_channel in zip(to_rgb(color), to_rgb(SURFACE_COLOR), strict=True)
	)
	return red, green, blue


def mass_by_distance(
	graph: csr_array, ranks: PageRankResult, start: Vertex, community: list[Vertex]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
	"""Compute the Personalized PageRank mass at each distance from the start vertex, in and outside the community.

	Parameters
	----------
	graph : csr_array
		Adjacency matrix of shape (n, n) of an undirected graph; CSR format.
	ranks : PageRankResult
		Personalized PageRank vector from 'start' (e.g. computed by personalized_pagerank_push).
	start : Vertex
		Start vertex of the Personalized PageRank.
	community : list[Vertex]
		Vertices of the community found around 'start' (e.g. by sweepcut).

	Returns
	-------
	tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]
		Returns the pair made of, for each distance k (number of edges) from 'start':
			- The sum of the ranks of the vertices of 'community' at distance k.
			- The sum of the ranks of the vertices outside 'community' at distance k.
		Both have length 1 + the largest distance of a vertex of non-null rank (0 if every rank is null).
	"""
	# Distance (number of edges) from the start vertex to every vertex of the graph, by breadth-first search.
	# Returned as floats, with infinity for the vertices not connected to the start vertex.
	distances = shortest_path(graph, unweighted=True, indices=start)

	# Only the vertices reached by the Personalized PageRank (non-null rank) carry some mass.
	# Their distance is finite (the mass only moves along the edges), so it can be converted to an integer.
	reached_vertices = np.flatnonzero(ranks > 0)
	reached_distances = distances[reached_vertices].astype(np.int64)

	# mass_in_community[k] (resp. mass_outside_community[k]): sum of the ranks of the reached vertices
	# in (resp. outside) the community, at distance k from the start vertex
	n_distances = reached_distances.max() + 1 if len(reached_vertices) > 0 else 0
	mass_in_community = np.zeros(n_distances)
	mass_outside_community = np.zeros(n_distances)
	in_community = set(community)
	for vertex, distance in zip(reached_vertices, reached_distances, strict=True):
		if vertex in in_community:
			mass_in_community[distance] += ranks[vertex]
		else:
			mass_outside_community[distance] += ranks[vertex]

	return mass_in_community, mass_outside_community


@dataclass
class LocalCommunity:
	"""Local community found around a start vertex, and the Personalized PageRank it comes from."""

	label: str
	"""Name of the start vertex in the figures, e.g. "Vertex having degree 7 (3rd quartile degree)"."""
	color: str
	"""Color of the start vertex in the figures, e.g. "C1"."""
	start: Vertex
	ranks: PageRankResult
	"""Approximate Personalized PageRank vector from 'start'."""
	residual_mass: float
	"""Mass not distributed by the push (sum of its residuals)."""
	community: list[Vertex]
	conductance: float
	mass_in_community: npt.NDArray[np.float64]
	"""PPR mass of the community vertices at each distance from 'start' (see mass_by_distance)."""
	mass_outside_community: npt.NDArray[np.float64]
	"""PPR mass of the vertices outside the community at each distance from 'start' (see mass_by_distance)."""

	def description(self) -> str:
		"""Two lines describing the start vertex and its community, e.g. for the title of a subplot."""
		conductance = "undefined" if np.isnan(self.conductance) else f"{self.conductance:.3f}"
		return (
			f"{self.label}\n|support| = {np.count_nonzero(self.ranks)}, |S| = {len(self.community)}, "
			f"φ(S) = {conductance}, residual mass: {format_percent(self.residual_mass)}"
		)


def _draw_distance_panel(axes: Axes, local_community: LocalCommunity, n_distances: int, xlabel: str, ylabel: str):
	"""Draw the PPR mass at each distance from the start vertex: in the community (dark) and outside (light), with the
	given axis labels (e.g. empty for the inner subplots of a figure)."""
	mass_in = local_community.mass_in_community
	mass_outside = local_community.mass_outside_community
	distances = np.arange(len(mass_in))

	axes.bar(distances, mass_in, width=0.7, color=local_community.color, zorder=2)
	axes.bar(distances, mass_outside, bottom=mass_in, width=0.7, color=light_color(local_community.color), zorder=2)

	# Total of each bar written above it
	for distance, total in zip(distances, mass_in + mass_outside, strict=True):
		axes.annotate(
			format_percent(total),
			(distance, total),
			xytext=(0, 2),
			textcoords="offset points",
			ha="center",
			fontsize=7,
			color=TEXT_SECONDARY_COLOR,
		)

	axes.set_xticks(np.arange(n_distances))
	# Y ticks every 1, 2, 5 or 10 % (whole percentages, written without decimals), and room above the highest bar for
	# its value (with shared Y axes, the highest bar of every subplot)
	axes.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
	axes.yaxis.set_major_formatter(FuncFormatter(lambda share, _: f"{100 * share:.0f}%"))
	axes.set_ylim(0, max(axes.get_ylim()[1], 1.12 * (mass_in + mass_outside).max(initial=0)))
	style_axes(axes, local_community.description(), xlabel, ylabel, title_fontsize=10, grid_axis="y")


def _distance_legend_handles(color: str) -> list[Patch]:
	"""Legend of the distance panels: dark (in the community) and light (outside) parts of the bars, in the given
	color (e.g. the one of the first subplot)."""
	return [
		Patch(color=color, label="Mass in the community S"),
		Patch(color=light_color(color), label="Mass outside S (PPR support)"),
	]


DISTANCE_XLABEL: str = "Distance from the start vertex (number of edges)"
DISTANCE_YLABEL: str = "Share of the initial PPR mass"


def plot_distance_panels(local_communities: list[LocalCommunity], title: str, filepath: str | Path):
	"""Plot, for each start vertex in its own subplot (2 per row), the PPR mass at each distance from the start
	vertex, in and outside the community, and save it as an image.

	Parameters
	----------
	local_communities : list[LocalCommunity]
		Start vertices and their local communities, one subplot each.
	title : str
		Title of the figure.
	filepath : str or Path
		Image file to create, e.g. "local_communities_distance.png".
	"""
	n_rows = (len(local_communities) + 1) // 2
	figure = Figure(figsize=(11, 4 * n_rows), dpi=150, facecolor=SURFACE_COLOR, layout="constrained")
	axes_grid = figure.subplots(n_rows, 2, sharex=True, sharey=True, squeeze=False)

	n_distances = max(len(local_community.mass_in_community) for local_community in local_communities)
	for index, (axes, local_community) in enumerate(zip(axes_grid.flat, local_communities, strict=False)):
		# Axis labels only on the outer subplots: X on the last row, Y on the first column
		row, column = divmod(index, 2)
		xlabel = DISTANCE_XLABEL if row == n_rows - 1 else ""
		ylabel = DISTANCE_YLABEL if column == 0 else ""
		_draw_distance_panel(axes, local_community, n_distances, xlabel, ylabel)
	for axes in axes_grid.flat[len(local_communities) :]:
		axes.set_visible(False)  # odd number of start vertices: empty last subplot

	figure.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT_PRIMARY_COLOR)
	figure.legend(
		handles=_distance_legend_handles(local_communities[0].color),
		loc="outside lower center",
		ncols=2,
		frameon=False,
		labelcolor=TEXT_PRIMARY_COLOR,
	)
	figure.savefig(filepath)


# Size of the drawn vertices (points²): from the lowest to the highest rank of the support, outside the support
VERTEX_SIZE_MIN: float = 20
VERTEX_SIZE_MAX: float = 400
VERTEX_SIZE_OUTSIDE_SUPPORT: float = 12
# Community vertices: numbered (white text, this font size), and at least this size so that their number fits inside
VERTEX_NUMBER_FONT_SIZE: float = 8
VERTEX_SIZE_NUMBERED_MIN: float = 200


# Drawing of a community: at most this number of vertices (community and its neighbors), to stay readable and fast
MAX_DRAWN_VERTICES: int = 500


def _drawn_vertices(graph: csr_array, community: list[Vertex]) -> npt.NDArray[np.int64]:
	"""Vertices drawn with a community: the community and its neighbors (outside the community), sorted."""
	community_array = np.asarray(community, dtype=np.int64)
	neighbors = np.setdiff1d(np.unique(graph[community_array].indices), community_array)
	return np.sort(np.concatenate([community_array, neighbors]))


def _draw_community(axes: Axes, graph: csr_array, local_community: LocalCommunity):
	"""Draw the community and its neighbors: vertex size growing with its rank, community vertices in the start vertex
	color (numbered from 1 by decreasing rank), other vertices of the PPR support in its light color, vertices outside
	the support in gray."""
	ranks = local_community.ranks
	vertices = _drawn_vertices(graph, local_community.community)
	in_community = np.isin(vertices, local_community.community)
	in_support = ranks[vertices] > 0

	# Subgraph induced by the drawn vertices; its vertex i is the vertex vertices[i] of the graph
	G = nx.from_scipy_sparse_array(graph[vertices][:, vertices])
	positions = nx.kamada_kawai_layout(G)  # deterministic layout

	# Edges inside the community, leaving it (counted in its conductance), and between its neighbors
	internal_edges = [(u, v) for u, v in G.edges if in_community[u] and in_community[v]]
	cut_edges = [(u, v) for u, v in G.edges if in_community[u] != in_community[v]]
	external_edges = [(u, v) for u, v in G.edges if not in_community[u] and not in_community[v]]
	edge_style = {"ax": axes, "pos": positions, "edge_color": TEXT_SECONDARY_COLOR}
	nx.draw_networkx_edges(G, edgelist=external_edges, alpha=0.12, width=0.8, **edge_style)
	nx.draw_networkx_edges(G, edgelist=internal_edges, alpha=0.5, width=1, **edge_style)
	nx.draw_networkx_edges(G, edgelist=cut_edges, alpha=0.8, width=1, style="dashed", **edge_style)

	# Vertex size: growing with the rank, on a log scale (ranks span several orders of magnitude)
	sizes = np.full(len(vertices), VERTEX_SIZE_OUTSIDE_SUPPORT)
	if in_support.any():
		log_ranks = np.log10(ranks[vertices[in_support]])
		log_range = max(log_ranks.max() - log_ranks.min(), 1e-12)
		sizes[in_support] = (
			VERTEX_SIZE_MIN + (VERTEX_SIZE_MAX - VERTEX_SIZE_MIN) * (log_ranks - log_ranks.min()) / log_range
		)
	sizes[in_community] = np.maximum(sizes[in_community], VERTEX_SIZE_NUMBERED_MIN)

	colors = np.where(in_community, 0, np.where(in_support, 1, 2))  # 0: community, 1: support, 2: outside support
	palette = [to_rgb(local_community.color), light_color(local_community.color), to_rgb(OUTSIDE_SUPPORT_COLOR)]
	# Largest vertices drawn last: small ones are not hidden behind them
	order = np.argsort(sizes).tolist()
	axes.scatter(
		[positions[i][0] for i in order],
		[positions[i][1] for i in order],
		s=sizes[order],
		c=[palette[colors[i]] for i in order],
		edgecolors=SURFACE_COLOR,
		linewidths=1,
		zorder=3,
	)

	# Community vertices numbered 1, 2, ... by decreasing rank (ties: in the order of 'vertices'), inside the vertex
	community_indices = np.flatnonzero(in_community)
	by_decreasing_rank = community_indices[np.argsort(-ranks[vertices[community_indices]], kind="stable")]
	numbers = {int(i): str(number) for number, i in enumerate(by_decreasing_rank, start=1)}
	nx.draw_networkx_labels(
		G, positions, labels=numbers, ax=axes, font_size=VERTEX_NUMBER_FONT_SIZE, font_color="white"
	)

	# Start vertex circled (if drawn: a community not built around it may not contain nor touch it)
	source_indices = np.flatnonzero(vertices == local_community.start)
	if len(source_indices) > 0:
		source = int(source_indices[0])
		axes.scatter(
			*positions[source], s=sizes[source] + 250, facecolors="none", edgecolors=TEXT_PRIMARY_COLOR, zorder=4
		)

	axes.set_axis_off()
	axes.set_title(
		"Community S and its neighbors (vertex size: growing with its rank)",
		loc="left",
		fontsize=10,
		color=TEXT_PRIMARY_COLOR,
	)
	axes.legend(
		handles=[
			Line2D(
				[],
				[],
				marker="o",
				linestyle="",
				markersize=8,
				color=local_community.color,
				label=f"Community S ({int(in_community.sum())}), numbered by decreasing rank",
			),
			Line2D(
				[],
				[],
				marker="o",
				linestyle="",
				markersize=8,
				color=light_color(local_community.color),
				label=f"Neighbors of S in the PPR support ({int((~in_community & in_support).sum())})",
			),
			Line2D(
				[],
				[],
				marker="o",
				linestyle="",
				markersize=8,
				color=OUTSIDE_SUPPORT_COLOR,
				label=f"Neighbors of S outside the support ({int((~in_support).sum())})",
			),
			Line2D(
				[],
				[],
				marker="o",
				linestyle="",
				markersize=12,
				markerfacecolor="none",
				markeredgecolor=TEXT_PRIMARY_COLOR,
				label="Start vertex",
			),
			Line2D([], [], color=TEXT_SECONDARY_COLOR, alpha=0.5, label=f"Edges inside S ({len(internal_edges)})"),
			Line2D(
				[],
				[],
				color=TEXT_SECONDARY_COLOR,
				alpha=0.8,
				linestyle="--",
				label=f"Edges leaving S ({len(cut_edges)})",
			),
		],
		loc="upper center",
		bbox_to_anchor=(0.5, 0),
		ncols=2,
		frameon=False,
		labelcolor=TEXT_PRIMARY_COLOR,
		fontsize=8,
	)


def plot_community(graph: csr_array, local_community: LocalCommunity, title: str, filepath: str | Path) -> bool:
	"""Plot, side by side, the drawing of the community of a start vertex and its PPR mass at each distance (as in
	plot_distance_panels), and save it as an image.

	Parameters
	----------
	graph : csr_array
		Adjacency matrix of shape (n, n) of an undirected graph; CSR format.
	local_community : LocalCommunity
		Start vertex and its local community.
	title : str
		Title of the figure.
	filepath : str or Path
		Image file to create, e.g. "local_communities_community-median_degree.png".

	Returns
	-------
	bool
		False if not plotted (no image created): empty community, or more than MAX_DRAWN_VERTICES vertices to draw.
	"""
	n_drawn = len(_drawn_vertices(graph, local_community.community))
	if n_drawn == 0 or n_drawn > MAX_DRAWN_VERTICES:
		return False

	figure = Figure(figsize=(14, 7), dpi=150, facecolor=SURFACE_COLOR, layout="constrained")
	community_axes, distance_axes = figure.subplots(1, 2, width_ratios=[1.4, 1])

	_draw_community(community_axes, graph, local_community)

	_draw_distance_panel(
		distance_axes, local_community, len(local_community.mass_in_community), DISTANCE_XLABEL, DISTANCE_YLABEL
	)
	distance_axes.legend(
		handles=_distance_legend_handles(local_community.color),
		frameon=False,
		labelcolor=TEXT_PRIMARY_COLOR,
		fontsize=8,
	)

	figure.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT_PRIMARY_COLOR)
	figure.savefig(filepath)
	return True


def plot_sizes_against_precision(
	precisions: list[float],
	support_sizes: dict[str, list[int]],
	community_sizes: dict[str, list[int]],
	colors: dict[str, str],
	title: str,
	filepath: str | Path,
):
	"""Plot, for each start vertex, the community size (solid, filled markers) and the support size (dashed, hollow
	markers) against the precision (log-log scales), and save it as an image.

	Parameters
	----------
	precisions : list[float]
		Precisions (X axis), e.g. [1e-1, 1e-2, ...].
	support_sizes : dict[str, list[int]]
		Start vertex label -> number of vertices of non-null rank, for each precision (same order as 'precisions').
	community_sizes : dict[str, list[int]]
		Start vertex label -> number of vertices of the sweepcut community, for each precision. Same labels as
		'support_sizes'.
	colors : dict[str, str]
		Start vertex label -> its color (see CURVE_COLORS). Same labels as 'support_sizes'.
	title : str
		Title of the plot.
	filepath : str or Path
		Image file to create, e.g. "local_communities_sizes.png".
	"""
	figure, axes = create_figure()

	# Same color for the two curves of a start vertex: its support (dashed, large hollow markers) drawn first, then its
	# community (solid, small filled markers) on top. When both sizes are equal (community = whole support), the filled
	# marker stays visible inside the hollow one.
	# Null sizes (e.g. empty support: start vertex never pushed) cannot be shown on a log scale: not drawn (NaN)
	support_marker = {"marker": "o", "markersize": 10, "markerfacecolor": "none", "markeredgewidth": 1.5}
	community_marker = {"marker": "o", "markersize": 5}
	for label in support_sizes:
		color = colors[label]
		community = np.where(np.asarray(community_sizes[label]) > 0, community_sizes[label], np.nan)
		support = np.where(np.asarray(support_sizes[label]) > 0, support_sizes[label], np.nan)
		axes.plot(precisions, support, color=color, linewidth=1.5, linestyle="--", **support_marker)
		axes.plot(precisions, community, color=color, linewidth=2, label=label, **community_marker)

	# Legend entries for the two curve styles (empty plots: only shown in the legend)
	axes.plot([], [], color=TEXT_SECONDARY_COLOR, linewidth=2, label="Sweepcut community S", **community_marker)
	axes.plot(
		[],
		[],
		color=TEXT_SECONDARY_COLOR,
		linewidth=1.5,
		linestyle="--",
		label="PPR support (rank > 0)",
		**support_marker,
	)

	axes.set_xscale("log")
	axes.set_yscale("log")

	style_axes(axes, title, "Precision", "Number of vertices")
	figure.savefig(filepath)
