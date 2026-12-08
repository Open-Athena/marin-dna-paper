"""Draw the cohort time tree entirely from plot_data/dataset_timetree.csv.

plot.py dataset_timetree renders the figure in the shared paper style. Refresh
the table with process_data.py dataset_timetree. Tree parsing and collapse
helpers below are shared with preparation and chronology checks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import pandas as pd

# Purple for annotation-derived and green for alignment-projected genomes: the
# darkest tab20c shade of each family in plot.REGION_COLORS.
_TAB20C = [matplotlib.colors.to_hex(color) for color in matplotlib.color_sequences['tab20c']]
ANNOTATION, PROJECTION = _TAB20C[12], _TAB20C[8]
# The mammal row of the animal panel, where the projected genomes sit.
PROJECTION_TINT = '#e6f4ea'

# Display names only; topology and dates come from the TimeTree exports.
ANIMAL_LABELS = {'Porifera': 'Sponges',
 'Ctenophora': 'Comb jellies',
 'Placozoa': 'Placozoans',
 'Cnidaria': 'Corals, anemones & jellyfish',
 'Xenacoelomorpha': 'Xenacoelomorph worms',
 'Mollusca': 'Molluscs',
 'Annelida': 'Segmented worms',
 'Nemertea': 'Ribbon worms',
 'Platyhelminthes': 'Flatworms',
 'Brachiopoda': 'Lamp shells',
 'Bryozoa': 'Bryozoans',
 'Priapulida': 'Priapulid worms',
 'Nematoda': 'Roundworms',
 'Tardigrada': 'Water bears',
 'Arthropoda': 'Arthropods (including insects)',
 'Echinodermata': 'Sea stars, urchins & relatives',
 'Hemichordata': 'Acorn worms & relatives',
 'Leptocardii': 'Lancelets',
 'Ascidiacea': 'Tunicates',
 'Myxini': 'Hagfish',
 'Hyperoartia': 'Lampreys',
 'Chondrichthyes': 'Sharks, rays & chimaeras',
 'ray_finned': 'Ray-finned fishes',
 'Coelacanthiformes': 'Coelacanths',
 'Amphibia': 'Amphibians',
 'Mammalia': 'Mammals → panel B',
 'Lepidosauria': 'Lizards, snakes & tuatara',
 'Testudines': 'Turtles',
 'Crocodylia': 'Crocodilians',
 'Aves': 'Birds'}

MAMMAL_LABELS = {'Monotremata': 'Platypus & echidnas',
 'Didelphimorphia': 'Opossums',
 'Dasyuromorphia': 'Quolls, devils & relatives',
 'Diprotodontia': 'Kangaroos, koalas & relatives',
 'Microbiotheria': 'Monito del monte',
 'Peramelemorphia': 'Bandicoots & bilbies',
 'Afrosoricida': 'Tenrecs & golden moles',
 'Macroscelidea': 'Elephant shrews',
 'Tubulidentata': 'Aardvarks',
 'Hyracoidea': 'Hyraxes',
 'Proboscidea': 'Elephants',
 'Sirenia': 'Manatees & dugongs',
 'Cingulata': 'Armadillos',
 'Pilosa': 'Sloths & anteaters',
 'Rodentia': 'Rodents',
 'Lagomorpha': 'Rabbits, hares & pikas',
 'Scandentia': 'Tree shrews',
 'Dermoptera': 'Colugos',
 'Primates': 'Primates',
 'Eulipotyphla': 'Shrews, moles & hedgehogs',
 'Chiroptera': 'Bats',
 'Carnivora': 'Carnivorans',
 'Pholidota': 'Pangolins',
 'Perissodactyla': 'Horses, rhinos & tapirs',
 'Artiodactyla': 'Even-toed ungulates & whales'}

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'plot_data/remote/https/www.timetree.org/cohort_figure'

@dataclass(eq=False)
class DatedNode:
    name: str = ''
    children: list[DatedNode] = field(default_factory=list)
    length: float = 0.0
    age: float = 0.0
    key: str = ''
    y: float = 0.0


def leaves(node: DatedNode) -> list[DatedNode]:
    return [node] if not node.children else [t for c in node.children for t in leaves(c)]


def parse_newick(text: str) -> DatedNode:
    """Parse quoted/unquoted labels and lengths; validate an ultrametric tree."""
    tokens = re.findall(r"'(?:[^']|'')*'|\[[^\]]*\]|[^\s(),:;]+|[(),:;]", text)
    tokens = [t for t in tokens if not t.startswith('[')]
    i = 0
    def read() -> DatedNode:
        nonlocal i
        n = DatedNode()
        if tokens[i] == '(':
            i += 1
            while True:
                n.children.append(read())
                if tokens[i] == ')':
                    i += 1
                    break
                assert tokens[i] == ','
                i += 1
        if tokens[i] not in ',():;':
            n.name = tokens[i].strip("'").replace("''", "'")
            i += 1
        if tokens[i] == ':':
            i += 1
            n.length = float(tokens[i])
            assert n.length >= -1e-7, 'Negative source branch length'
            i += 1
        if n.children:
            ages = [c.age + c.length for c in n.children]
            assert max(ages) - min(ages) < .001, ('Non-ultrametric source', ages)
            n.age = max(ages)  # tolerate export rounding without negative zero-length edges
        return n
    tree = read()
    assert tokens[i:] == [';']
    names = [n.name for n in leaves(tree)]
    assert len(names) == len(set(names)), 'Duplicate source tip labels'
    return tree


def mrca(tree: DatedNode, names: set[str]) -> DatedNode:
    assert names, 'Empty clade selection'
    def find(n: DatedNode) -> tuple[int, DatedNode | None]:
        if not n.children:
            return int(n.name in names), n if len(names) == 1 and n.name in names else None
        hits = 0
        for c in n.children:
            count, result = find(c)
            if result is not None:
                return len(names), result
            hits += count
        return hits, n if hits == len(names) else None
    count, result = find(tree)
    assert count == len(names) and result is not None, ('Unmatched source taxa', names)
    return result


def collapse(tree: DatedNode, selections: dict[str, set[str]], labels: dict[str, str]) -> DatedNode:
    chosen = {mrca(tree, names): key for key, names in selections.items()}
    assert len(chosen) == len(selections), 'Overlapping clade roots'
    # Clades must not nest; a collapsed group must never swallow another group.
    def keys_below(n: DatedNode) -> set[str]:
        keys = {chosen[n]} if n in chosen else set()
        for c in n.children:
            keys |= keys_below(c)
        if n in chosen:
            assert len(keys) == 1, ('Non-disjoint clade collapse', keys)
        return keys
    keys_below(tree)
    def prune(n: DatedNode) -> DatedNode | None:
        if n in chosen:
            k = chosen[n]
            return DatedNode(name=labels[k], key=k)  # group represented at present
        cs = [p for c in n.children if (p := prune(c)) is not None]
        if not cs:
            return None
        if len(cs) == 1:
            return cs[0]  # retain absolute ages, not the old edge lengths
        return DatedNode(name=n.name, children=cs, age=n.age)
    result = prune(tree)
    assert result is not None
    assert {n.key for n in leaves(result)} == set(selections)
    return result


# These are source-tree taxon labels, not substitute species. All displayed
# counts still come from the complete cohort manifests.
ANIMAL_GROUPS = {
    'Porifera': ['Calcarea', 'Homoscleromorpha', 'Demospongiae', 'Hexactinellida'],
    'Ctenophora': ['Tentaculata'], 'Placozoa': ['Uniplacotomia'],
    'Cnidaria': ['Anthozoa', 'Scyphozoa', 'Cubozoa', 'Hydrozoa', 'Myxozoa'],
    'Xenacoelomorpha': ['Xenoturbellidae (no class)', 'Acoela (no class)'],
    'Mollusca': ['Cephalopoda', 'Monoplacophora', 'Scaphopoda', 'Gastropoda',
                'Bivalvia', 'Caudofoveata', 'Solenogastres', 'Polyplacophora'],
    'Annelida': ['Hrabeiella (no class)', 'Sipuncula', 'Polychaeta', 'Clitellata'],
    'Nemertea': ['Palaeonemertea', 'Enopla', 'Pilidiophora'],
    'Platyhelminthes': ['Monogenea', 'Trematoda', 'Cestoda', 'Rhabdocoela', 'Rhabditophora'],
    'Brachiopoda': ['Rhynchonellata', 'Lingulata', 'Craniata'],
    'Bryozoa': ['Phylactolaemata', 'Gymnolaemata', 'Stenolaemata'],
    'Priapulida': ['Priapulimorpha'], 'Nematoda': ['Enoplea', 'Chromadorea'],
    'Tardigrada': ['Eutardigrada', 'Heterotardigrada'],
    'Arthropoda': ['Pycnogonida', 'Arachnida', 'Merostomata', 'Chilopoda', 'Diplopoda',
                  'Symphyla', 'Pauropoda', 'Ostracoda', 'Mystacocarida', 'Ichthyostraca',
                  'Branchiopoda', 'Remipedia', 'Cephalocarida', 'Hexanauplia',
                  'Malacostraca', 'Thecostraca', 'Diplura (no class)', 'Collembola', 'Protura', 'Insecta'],
    'Echinodermata': ['Asteroidea', 'Ophiuroidea', 'Echinoidea', 'Holothuroidea', 'Crinoidea'],
    'Hemichordata': ['Enteropneusta'], 'Leptocardii': ['Leptocardii'],
    'Ascidiacea': ['Ascidiacea'], 'Myxini': ['Myxini'], 'Hyperoartia': ['Hyperoartia'],
    'Chondrichthyes': ['Chondrichthyes'], 'ray_finned': ['Actinopteri', 'Cladistia'],
    'Coelacanthiformes': ['Coelacanthiformes (no class)'], 'Amphibia': ['Amphibia'],
    'Mammalia': ['Mammalia'], 'Lepidosauria': ['Lepidosauria'],
    'Testudines': ['Testudinata (no class)'], 'Crocodylia': ['Crocodylia (no class)'], 'Aves': ['Aves'],
}


def normalize(name: str) -> str:
    return name.replace('_', ' ').strip()


def counts() -> tuple[dict, dict]:
    p = ROOT / 'data/dataset_provenance'
    a = pd.read_csv(p / 'annotation_genomes.tsv', sep='\t')
    b = pd.read_csv(p / 'projection_species.tsv', sep='\t')
    def key(r) -> str:
        if r.phylum != 'Chordata':
            return r.phylum
        if r['class'] in ['Actinopteri', 'Cladistia']:
            return 'ray_finned'
        return r['class'] if pd.notna(r['class']) else r.order
    animal = a.apply(key, axis=1).value_counts().to_dict()
    ac = {k: (v, len(b) if k == 'Mammalia' else 0) for k, v in animal.items()}
    ma = a[a['class'] == 'Mammalia'].groupby('order').size().to_dict()
    mb = b.groupby('order').size().to_dict()
    mc = {k: (ma.get(k, 0), mb.get(k, 0)) for k in ma.keys() | mb.keys()}
    assert tuple(map(sum, zip(*ac.values()))) == (499, 108)
    assert tuple(map(sum, zip(*mc.values()))) == (81, 108)
    return ac, mc


# One text column wide, in inches, so that fonts print at their nominal size.
WIDTH = 3.28
ROW_HEIGHT = .122
# Left to right: dated tree, group name, count bars, the two count columns.
# The tree starts far enough in for the first tick label to clear the edge.
TREE_LEFT, TREE_RIGHT = .1, 1.19
NAME_LEFT = 1.235
BAR_LEFT, BAR_WIDTH, BAR_MAXIMUM = 2.58, .21, 125
ANNOTATION_RIGHT, PROJECTION_RIGHT = 3.04, 3.27
# Top to bottom: the colour key, then for each panel its title, rows and time axis.
KEY_HEIGHT, TITLE_HEIGHT, AXIS_HEIGHT, PANEL_GAP = .6, .22, .32, .08
TREE_COLOR = '0.45'
NOTE_COLOR = '#4f4f4f'
STRIPE_COLOR = '#f2f2f0'
GRID_COLOR = '#dcdcd8'


def draw(ax, top: float, tree: DatedNode, data: dict, title: str, maximum: int, step: int) -> float:
    """Draw one panel with its title at ``top`` inches and return its lower edge."""
    ts = leaves(tree)
    first = top + TITLE_HEIGHT
    for i, n in enumerate(ts):
        n.y = first + (i + .5) * ROW_HEIGHT
    def locate(n: DatedNode) -> None:
        if n.children:
            for c in n.children:
                locate(c)
                assert n.age >= c.age, 'Non-monotonic displayed ages'
            n.y = (n.children[0].y + n.children[-1].y) / 2
    locate(tree)
    last = first + len(ts) * ROW_HEIGHT
    x = lambda age: TREE_LEFT + (TREE_RIGHT - TREE_LEFT) * (1 - age / maximum)
    heading = ax.text(0, top + .125, title, fontsize=8.5, weight='bold')
    # The axes are in inches, so the title's extent gives where the note starts.
    ax.text(heading.get_window_extent().x1 / ax.figure.dpi + .07, top + .125, f'Root {tree.age:.0f} Ma',
            fontsize=7, color=NOTE_COLOR)
    for right, label, color in ((ANNOTATION_RIGHT, 'Ann.', ANNOTATION), (PROJECTION_RIGHT, 'Proj.', PROJECTION)):
        ax.text(right, first - .025, label, ha='right', va='bottom', fontsize=6.5, color=color, weight='bold')
    for tick in range(0, maximum + 1, step):
        ax.plot([x(tick)] * 2, [first, last], color=GRID_COLOR, lw=.4, zorder=0)
        ax.text(x(tick), last + .03, str(tick), ha='center', va='top', fontsize=7)
    ax.text((TREE_LEFT + TREE_RIGHT) / 2, last + .16, 'Millions of years ago', ha='center', va='top',
            fontsize=7.5)
    for i, n in enumerate(ts):
        a, b = data[n.key]
        mammals = n.key == 'Mammalia'
        if mammals or i % 2 == 0:
            ax.add_patch(Rectangle((0, n.y - ROW_HEIGHT / 2), WIDTH, ROW_HEIGHT, zorder=-1, edgecolor='none',
                                   facecolor=PROJECTION_TINT if mammals else STRIPE_COLOR))
        ax.text(NAME_LEFT, n.y, n.name, fontsize=7, va='center_baseline', weight='bold' if mammals else 'normal')
        for count, color, offset, right in ((a, ANNOTATION, -.022, ANNOTATION_RIGHT),
                                            (b, PROJECTION, .022, PROJECTION_RIGHT)):
            ax.barh(n.y + offset, count / BAR_MAXIMUM * BAR_WIDTH, left=BAR_LEFT, height=.036, color=color,
                    zorder=3)
            ax.text(right, n.y, str(count) if count else '–', color=color, ha='right', va='center_baseline',
                    fontsize=7, weight='bold')
    def branch(n: DatedNode) -> None:
        if not n.children:
            return
        ax.plot([x(n.age)] * 2, [n.children[0].y, n.children[-1].y], color=TREE_COLOR, lw=.6)
        for c in n.children:
            ax.plot([x(n.age), x(c.age)], [c.y, c.y], color=TREE_COLOR, lw=.6)
            branch(c)
    branch(tree)
    return last + AXIS_HEIGHT


def load_plot_data(path=ROOT / 'plot_data/dataset_timetree.csv'):
    """Reconstruct the ordered dated trees from the checked-in node table."""
    frame = pd.read_csv(path,
                        float_precision='round_trip', keep_default_na=False)
    panels = []
    for panel in ('animals', 'mammals'):
        rows = frame[frame.panel == panel]
        nodes = {int(row.node_id): DatedNode(name=row.name, age=row.age_ma, key=row.key)
                 for row in rows.itertuples(index=False)}
        roots = []
        counts_by_key = {}
        for row in rows.itertuples(index=False):
            node = nodes[int(row.node_id)]
            if int(row.parent_id) == -1:
                roots.append(node)
            else:
                parent = nodes[int(row.parent_id)]
                assert parent.age >= node.age
                parent.children.append(node)
            if row.key:
                counts_by_key[row.key] = (int(row.annotation), int(row.projection))
        assert len(roots) == 1
        assert {node.key for node in leaves(roots[0])} == set(counts_by_key)
        panels.append((roots[0], counts_by_key))
    return panels


def plot(source: Path = ROOT / 'plot_data/dataset_timetree.csv'):
    """Stack the animal and mammal panels in a figure one text column wide."""
    (broad, ac), (mammal, mc) = load_plot_data(source)
    rows = len(leaves(broad)) + len(leaves(mammal))
    height = KEY_HEIGHT + 2 * (TITLE_HEIGHT + AXIS_HEIGHT) + rows * ROW_HEIGHT + PANEL_GAP
    fig = plt.figure(figsize=(WIDTH, height))
    # One axes over the whole canvas, in inches from the top-left corner.
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, WIDTH), ylim=(height, 0))
    ax.axis('off')
    key = (('499 annotation-derived genomes · 18 animal phyla', 'CDS · upstream · downstream', ANNOTATION),
           ('108 alignment-projected genomes · placental mammals', 'ncRNA · enhancer regions', PROJECTION))
    for i, (genomes, regions, color) in enumerate(key):
        ax.text(0, .03 + .27 * i, genomes, va='top', fontsize=7.5, color=color, weight='bold')
        ax.text(0, .155 + .27 * i, regions, va='top', fontsize=7, color=NOTE_COLOR)
    bottom = draw(ax, KEY_HEIGHT, broad, ac, 'A  Across animals', 800, 200)
    draw(ax, bottom + PANEL_GAP, mammal, mc, 'B  Mammalian orders', 200, 50)
    return fig
