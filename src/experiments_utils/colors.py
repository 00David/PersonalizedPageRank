import colorsys
from collections.abc import Iterable

import numpy as np
from matplotlib.colors import to_hex


def generate_colors(graph_names: Iterable[str]) -> dict[str, str]:
	"""Generate a random color for each graph, to identify it in every plot.

	Parameters
	----------
	graph_names : Iterable[str]
		Names of the graphs, e.g. the keys of the dictionary returned by load_graphs.

	Returns
	-------
	dict[str, str]
		Graph name -> color, as a hexadecimal string, e.g. "#2a78d6".
	"""
	rng = np.random.default_rng()
	colors = {}
	for name in graph_names:
		# Random hue; saturation and value not too low, so that the color stays visible on a light background
		hue = rng.uniform(0, 1)
		saturation = rng.uniform(0.55, 0.9)
		value = rng.uniform(0.55, 0.85)
		colors[name] = to_hex(colorsys.hsv_to_rgb(hue, saturation, value))
	return colors
