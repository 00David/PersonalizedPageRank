from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from src.experiments_utils.plot_style import SURFACE_COLOR, TEXT_PRIMARY_COLOR, TEXT_SECONDARY_COLOR, style_axes


def lazy_equivalent_tp_probability(tp_probability: float) -> float:
	"""Teleportation probability of the standard random walk equivalent to the lazy one of the push.

	The push (Andersen, Chung, Lang 2006) computes the PPR of the lazy walk W = (I + D^-1 A) / 2, which stays in place
	with probability 1/2 at each step. Its PPR with teleportation probability a is the PPR of the standard walk (power
	iteration) with teleportation probability 2a / (1 + a) (Andersen, Chung, Lang 2006, appendix).
	"""
	if not 0 < tp_probability <= 1:
		raise ValueError("tp_probability must be in ]0, 1]")
	return 2 * tp_probability / (1 + tp_probability)


def best_sweep_set(
	conductances: npt.NDArray[np.float64], volumes: npt.NDArray[np.int64], max_volume: float = np.inf
) -> int:
	"""Index j of the sweep set of smallest conductance among those of volume at most max_volume (the first one if
	several): the sweep set is made of the first j + 1 vertices of the sweep order.

	Parameters
	----------
	conductances : npt.NDArray[np.float64]
		Conductance of every sweep set (see sweep_profile), np.inf when undefined.
	volumes : npt.NDArray[np.int64]
		Volume of every sweep set, of the same length.
	max_volume : float, default np.inf
		Largest volume allowed, e.g. vol(V) / 2 to keep only the sets on the smaller side of their cut.

	Raises
	------
	ValueError
		If no sweep set of volume at most max_volume has a defined conductance.
	"""
	allowed = np.where(volumes <= max_volume, conductances, np.inf)
	if not np.any(np.isfinite(allowed)):
		raise ValueError("no sweep set of volume at most max_volume with a defined conductance")
	return int(np.argmin(allowed))


@dataclass
class ConductanceProfile:
	"""Conductance profiles of a start vertex: of its PPR by push, and of its PPR by power iteration."""

	label: str
	color: str
	push_conductances: npt.NDArray[np.float64]
	power_iteration_conductances: npt.NDArray[np.float64]
	# Index of the best sweep set of each profile (see best_sweep_set). The power iteration profile may be truncated,
	# e.g. to the sweep sets of volume at most vol(V) / 2
	push_best: int
	power_iteration_best: int


def plot_conductance_profiles(profiles: list[ConductanceProfile], title: str, filepath: Path):
	"""Plot the conductance of every sweep set against its size, for each start vertex: PPR by push (solid line, dot on
	its best sweep set, whose size and conductance are in the legend) and PPR by power iteration (dashed line, cross on
	its best sweep set).

	Log X axis: sizes from 1 to the support size. Nearly square figure with its legend below the plot, to sit beside
	another figure in a report page.
	"""
	figure = Figure(figsize=(6.4, 5.6), dpi=200, facecolor=SURFACE_COLOR, layout="constrained")
	axes = figure.subplots()

	for profile in profiles:
		# Power iteration first: drawn under the push curve, which it follows at the beginning
		sizes = np.arange(1, len(profile.power_iteration_conductances) + 1)
		axes.plot(
			sizes, profile.power_iteration_conductances, color=profile.color, linestyle="--", linewidth=1, alpha=0.6
		)
		axes.plot(
			profile.power_iteration_best + 1,
			profile.power_iteration_conductances[profile.power_iteration_best],
			marker="x",
			markersize=7,
			markeredgewidth=1.5,
			color=profile.color,
			linestyle="none",
		)

		sizes = np.arange(1, len(profile.push_conductances) + 1)
		best_size = profile.push_best + 1
		best_conductance = profile.push_conductances[profile.push_best]
		label = f"{profile.label}: |S| = {best_size}, φ(S) = {best_conductance:.3f}"
		axes.plot(sizes, profile.push_conductances, color=profile.color, linewidth=1.6, label=label)
		axes.plot(
			best_size,
			best_conductance,
			marker="o",
			markersize=7,
			color=profile.color,
			markeredgecolor=SURFACE_COLOR,
			markeredgewidth=1.5,
			linestyle="none",
			zorder=5,
		)

	axes.set_xscale("log")
	axes.set_ylim(0, 1.02)
	style_axes(axes, title, "Sweep set size j (number of vertices)", "Conductance φ(S$_j$)", title_fontsize=10)

	# Legend: the start vertices (colors), then the PPR methods and the best sweep sets (black marks)
	handles, labels = axes.get_legend_handles_labels()
	handles += [
		Line2D([], [], color=TEXT_SECONDARY_COLOR, linewidth=1.6),
		Line2D([], [], color=TEXT_SECONDARY_COLOR, linewidth=1, linestyle="--", alpha=0.6),
		Line2D([], [], color=TEXT_SECONDARY_COLOR, marker="o", markersize=6, linestyle="none"),
		Line2D([], [], color=TEXT_SECONDARY_COLOR, marker="x", markersize=6, markeredgewidth=1.5, linestyle="none"),
	]
	labels += [
		"PPR by push",
		"PPR by power iteration",
		"Community S (push minimum)",
		"Power iteration minimum (vol ≤ vol(V)/2)",
	]
	# One legend, below the plot (not the one of style_axes, inside the plot)
	axes.get_legend().remove()
	figure.legend(
		handles,
		labels,
		loc="outside lower center",
		ncols=2,
		frameon=False,
		labelcolor=TEXT_PRIMARY_COLOR,
		fontsize=8,
	)

	figure.savefig(filepath)
