# Personalized PageRank and local communities

PageRank (power iteration), approximate Personalized PageRank (push, Andersen–Chung–Lang) and sweepcut,
with experiments on SNAP graphs.

## Installation

Requires Python >= 3.14, possibly using [uv](https://docs.astral.sh/uv/).

```bash
# With uv
uv sync

# Without uv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Without uv, the commands below expect this virtual environment to be activated (`source .venv/bin/activate`).
`run_experiments.sh` does the whole setup by itself.

## Commands

Run from the project root. Every command has a `--help`, which shows the default values.

### Every experiment, with the environment set up

```bash
./run_experiments.sh [input_folder] [options of main_experiments.py]
```

Sets up the virtual environment, then runs `main_experiments.py` (see below) with the given arguments; with no
argument, on the `data` folder with the default options.

- With uv installed: `uv sync`, then `uv run`.
- Otherwise: creates `.venv` with `venv` (needs Python >= 3.14 as `python3.14`, `python3` or `python`) and installs
  `requirements.txt` with pip.

Example:

```bash
./run_experiments.sh data --tp-probabilities 0.15 0.85 --sigmas 10 100
```

### Every experiment on a folder of graphs

```bash
# With uv
uv run main_experiments.py <input_folder> [--output-folder results] [--n-runs-per-measure 1]
	[--tp-probabilities 0.15 ...] [--sigmas 100 ...]

# Without uv
python main_experiments.py <input_folder> [--output-folder results] [--n-runs-per-measure 1]
	[--tp-probabilities 0.15 ...] [--sigmas 100 ...]
```

| Option | Default | Meaning |
|---|---|---|
| `input_folder` | (required) | Folder of the graph files; every `.txt` file is a graph |
| `--output-folder` | `results` | Folder of the outputs |
| `--n-runs-per-measure` | `1` | Runs averaged for each time measure |
| `--tp-probabilities` | `0.15` | Teleportation probabilities, each in ]0, 1] |
| `--sigmas` | `100` | Desired cluster sizes of the Personalized PageRank, each >= 1 |

Example:

```bash
# With uv
uv run main_experiments.py data --tp-probabilities 0.15 0.85 --sigmas 10 100

# Without uv
python main_experiments.py data --tp-probabilities 0.15 0.85 --sigmas 10 100
```

Creates in the output folder:

- `degrees_distribution/`: degree distribution of each graph, and of all graphs together.
- `pagerank_convergence.csv`, `pagerank_time-tp_<p>.png`, `pagerank_iterations-tp_<p>.png`: PageRank time and
  iterations against the precision.
- `personalized_pagerank_convergence.csv`, `personalized_pagerank_time-tp_<p>.png`,
  `personalized_pagerank_iterations-tp_<p>.png`: approximate Personalized PageRank time and pushes against sigma,
  averaged over 1000 random start vertices.
- `sweepcut_communities.csv`, `sweepcut_communities/<graph>-sigma_<sigma>.png`: conductance against size of the
  communities found by sweepcut from the same start vertices (teleportation probability 0.01).

### Global PageRank of a graph

```bash
# With uv
uv run main_pagerank.py <graph_file> [--tp-probability 0.15] [--epsilon 1e-10] [--max-iterations N] [--top 10]

# Without uv
python main_pagerank.py <graph_file> [--tp-probability 0.15] [--epsilon 1e-10] [--max-iterations N] [--top 10]
```

Prints the number of iterations, the computation time and the `--top` best ranked vertices.

Example:

```bash
# With uv
uv run main_pagerank.py data/dblp-undirected.txt --tp-probability 0.15 --top 5

# Without uv
python main_pagerank.py data/dblp-undirected.txt --tp-probability 0.15 --top 5
```

### Personalized PageRank and community of a vertex

```bash
# With uv
uv run main_personalized_pagerank.py <graph_file> <start> [--sigma 100] [--tp-probability 0.15]
	[--max-iterations N] [--top 10]

# Without uv
python main_personalized_pagerank.py <graph_file> <start> [--sigma 100] [--tp-probability 0.15]
	[--max-iterations N] [--top 10]
```

Computes the approximate Personalized PageRank from the vertex `start` (index in `[0, n[`, with at least one
neighbor), then the community of `start` by sweepcut over its ranks. Prints the number of pushes, the best ranked
vertices, and the size and conductance of the community.

Example:

```bash
# With uv
uv run main_personalized_pagerank.py data/dblp-undirected.txt 42 --sigma 100

# Without uv
python main_personalized_pagerank.py data/dblp-undirected.txt 42 --sigma 100
```

## Graph files

SNAP edge lists (`.txt`): one edge `u v` per line, lines starting with `#` are ignored.

- A file whose first line is `# Undirected graph ...` is loaded as undirected (each edge added in both directions).
  Otherwise, it is loaded as directed.
- Vertices are renumbered in `[0, n[` at loading: the vertices given to and printed by the commands are these
  indices, not the SNAP ids.

The approximate Personalized PageRank, its experiments and the sweepcut expect undirected graphs.

## Development

```bash
# With uv
uv run pytest                                                  # tests
uv run ruff format . && uv run ruff check .                    # formatting and lint
uvx pyright --pythonpath .venv/bin/python src tests main_*.py  # type checking

# Without uv (ruff and pyright are not in requirements.txt: pip install ruff pyright)
python -m pytest                                               # tests
ruff format . && ruff check .                                  # formatting and lint
pyright --pythonpath .venv/bin/python src tests main_*.py      # type checking
```
