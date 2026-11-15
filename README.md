# Projet AAGA : Personalized PageRank et communautés locales

**Abdullah AL MAMUN**  
**Yahya MUDALLAL**  
**David VADIMON**

- [Rapport](Rapport_projet_PPR.pdf)
- [Énoncé du projet](projet_PPR.pdf)
- Références littéraires dans `references/`

## Installation

Nécessite Python >= 3.14, éventuellement avec [uv](https://docs.astral.sh/uv/).

```bash
# Avec uv
uv sync

# Sans uv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Lancer les expériences

Les commandes se lancent depuis la racine du projet. `python main.py --help` affiche les options et leurs
valeurs par défaut.

### Avec le script, environnement compris

```bash
./run_experiments.sh [input_file] [options de main.py]
```

Installe l'environnement virtuel, puis lance `main.py` (voir ci-dessous) avec les arguments donnés.  
Si pas d'arguments, lance sur `data/dblp-undirected.txt` avec les options par défaut.

Exemples :

```bash
./run_experiments.sh
```

```bash
./run_experiments.sh data/dblp-undirected.txt -n 5 -m 10 -t 0.1
```

Pour obtenir les mêmes mesures que dans notre rapport (résultats mis par défaut dans le répertoire `results`):
```bash
./run_experiments.sh data/dblp-undirected.txt \
	--power-iteration-n-runs 10 \
	--push-m-runs 30 \
	--tp-probability 0.1 \
	--power-iteration-finest-precision 1e-10 \
	--push-finest-precision 1e-6 \
	--local-communities-finest-precision 1e-6
```

### Directement avec `main.py`

```bash
# Avec uv
uv run main.py <input_file> [-o results] [-n 1] [-m 30] [-t 0.1] [-i 1e-10] [-p 1e-6] [-l 1e-6]

# Sans uv
python main.py <input_file> [-o results] [-n 1] [-m 30] [-t 0.1] [-i 1e-10] [-p 1e-6] [-l 1e-6]
```

| Option | Défaut | Signification |
|---|---|---|
| `input_file` | (obligatoire) | Fichier du graphe, dirigé ou non dirigé (voir Fichiers de graphes) |
| `-o`, `--output-folder` | `results` | Dossier des résultats |
| `-n`, `--power-iteration-n-runs` | `1` | Nombre d'exécutions moyennées pour chaque mesure de temps de l'étude de convergence du PageRank et du Personalized PageRank par itération |
| `-m`, `--push-m-runs` | `30` | Nombre d'exécutions moyennées pour chaque mesure de temps du Personalized PageRank par push depuis une seule source |
| `-t`, `--tp-probability` | `0.1` | Probabilité de téléportation, dans ]0, 1] |
| `-i`, `--power-iteration-finest-precision` | `1e-10` | Précision la plus fine de l'étude de convergence du PageRank et du Personalized PageRank par itération : une puissance de 10, au plus 0,1 |
| `-p`, `--push-finest-precision` | `1e-6` | Précision la plus fine de l'étude de convergence du Personalized PageRank par push : une puissance de 10, au plus 0,1 |
| `-l`, `--local-communities-finest-precision` | `1e-6` | Précision la plus fine de l'étude des communautés locales : une puissance de 10, au plus 0,1 |

Chaque étude utilise les précisions 1e-1, 1e-2, ... jusqu'à sa précision la plus fine.

Exemple :

```bash
# Avec uv
uv run main.py data/dblp-undirected.txt -t 0.1 -n 5 -i 1e-8

# Sans uv
python main.py data/dblp-undirected.txt -t 0.1 -n 5 -i 1e-8
```

### Résultats produits

Dans le dossier des résultats, un sous-dossier par étude :

- `degrees/degree_distribution.png` : distribution des degrés du graphe.
- `convergence/` (`convergence.csv`, `convergence_time.png`, `convergence_iterations.png`) : temps de calcul,
  nombre d'itérations (et taille du support dans le CSV) en fonction de la précision, pour le PageRank et pour le Personalized PageRank (power iteration) depuis 4 sources : les sommets de degré maximal, du 3e quartile, médian et du 1er quartile.
- `push_convergence/` (`push_convergence.csv`, `push_time.png`, `push_iterations.png`) : temps de calcul, nombre
  de pushes (et taille du support dans le CSV) du Personalized PageRank par push en fonction de la précision,
  depuis les 4 mêmes sources.
- `support_sizes/support_sizes.png` : taille du support (sommets de rang non nul) du Personalized PageRank par
  itération et par push en fonction de la précision, depuis les 4 mêmes sources. Construit uniquement à partir de
  `convergence.csv` et `push_convergence.csv`, sur leurs précisions communes.
- `local_communities/` : communauté locale trouvée par sweepcut sur le Personalized PageRank par push, depuis les 4
  mêmes sources :
  - `local_communities.csv` : nombre de pushes, taille du support, masse résiduelle, taille et conductance de la
    communauté, pour chaque (source, précision) ;
  - `local_communities_sizes.png` : taille de la communauté en fonction de la précision ;
  - `local_communities_distance.png` : un sous-graphique par source, masse du PPR à chaque distance de la source,
    dans et hors de la communauté, à la précision la plus fine ;
  - `local_communities_community-<position>.png` : pour chaque source, dessin de la communauté et de ses voisins, à côté de son sous-graphique de `local_communities_distance.png`. Non produit si la communauté est vide ou s'il y a plus de 500 sommets à dessiner.
  - `local_communities_drawing-<position>.png` : le même dessin de la communauté seul, sans le sous-graphique. Non produit dans les mêmes cas.
- `conductance_profiles/` : profils de conductance du sweepcut (conductance de chaque ensemble balayé S_j en fonction de
  sa taille), depuis les 4 mêmes sources, pour le Personalized PageRank par push et par itération. Le push calcule le
  PPR de la marche paresseuse : l'itération utilise la probabilité de téléportation équivalente 2α / (1 + α).
  - `conductance_profiles.csv` : par source, communauté du push (taille, conductance), meilleur ensemble balayé du PPR
    par itération (global, et parmi les volumes ≤ vol(V)/2), sommets communs aux deux ordres de balayage ;
  - `conductance_profiles.png` : les profils (itération : ensembles de volume ≤ vol(V)/2 seulement).

**Les études de la convergence du PPR par push, des tailles de support, des communautés locales et des profils de conductance nécessitent un graphe non dirigé** : elles sont sautées si le graphe est dirigé.

Les textes des figures sont en anglais.

## Fichiers de graphes

Listes d'arêtes SNAP (`.txt`) : une arête `u v` par ligne, les lignes commençant par `#` sont ignorées.

- Un fichier dont la première ligne est `# Undirected graph ...` est chargé comme non dirigé (chaque arête est ajoutée
  dans les deux sens). Sinon, il est chargé comme dirigé.
- Les sommets sont renumérotés dans `[0, n[` au chargement : les numéros de sommets des résultats sont ces indices,
  pas les identifiants SNAP.

Graphes fournis dans `data/` :

| Fichier | Graphe |
|---|---|
| `dblp-undirected.txt` | DBLP, co-auteurs (non dirigé) : graphe par défaut des expériences |
| `amazon-undirected.txt` | Amazon, co-achats de produits (non dirigé) |
| `gowalla-undirected.txt` | Gowalla, amitiés d'un réseau social de géolocalisation (non dirigé) |
| `wiki_vote-directed.txt` | Wikipédia, votes pour l'élection des administrateurs (dirigé) |

`data_stats.csv` donne les statistiques SNAP de ces graphes (nombres de sommets et d'arêtes, composantes connexes,
coefficient de clustering, diamètre, etc.).

## Organisation du code

- `main.py` : programme lançant toutes les expériences.
- `src/` : chargement des graphes (`load.py`), PageRank (`core_pagerank.py`, `pagerank.py`), Personalized PageRank
  par itération et par push (`personalized_pagerank.py`), sweepcut (`sweepcut.py`), fonctions communes
  (`common.py`).
- `src/experiments.py` : les études (distribution des degrés, convergence, push, communautés locales).
- `src/experiments_utils/` : mesures et figures des études.
- `tests/` : tests unitaires.
