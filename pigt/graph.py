"""Physics graph of PI-GT: 19 nodes of five types and 43 undirected edges (Section III-C, Table I of the paper).

Node order (index: name)
   0-6   harmonic nodes h = 1, 3, 5, 7, 9, 11, 13
   7     rotor node (broken-bar sidebands (1 -/+ 2ks) f1)
   8     mechanical node (eccentricity lines |f1 -/+ k fr|)
   9-12  bearing nodes FTF, 2BSF, BPFO, BPFI (lines |f1 -/+ k fv|)
   13-18 residual-spectrum bands 2-50, 50-100, 100-200, 200-350, 350-500, 500-650 Hz

Edges (fixed by physics, never learned from labels):
  consecutive harmonics; the fundamental with the rotor, mechanical and bearing nodes; rotor with mechanical;
  all bearing nodes with each other; neighbouring bands; each harmonic with the band that contains it;
  the bearing nodes with the three lowest bands; the mechanical node with the lowest band.
"""
import numpy as np

F1_NOMINAL = 50.0                             # supply frequency used to link each harmonic node to its band
HARMONICS = [1, 3, 5, 7, 9, 11, 13]
BANDS_HZ = [(2, 50), (50, 100), (100, 200), (200, 350), (350, 500), (500, 650)]
BEARING_LINES = ['FTF', '2BSF', 'BPFO', 'BPFI']

NODE_NAMES = ([f'harmonic_{h}' for h in HARMONICS] + ['rotor', 'mechanical'] + [f'bearing_{b}' for b in BEARING_LINES]
              + [f'band_{lo}_{hi}Hz' for lo, hi in BANDS_HZ])
TYPE_NAMES = ['harmonic', 'rotor', 'mechanical', 'bearing', 'band']
NODE_TYPES = np.array([0] * 7 + [1, 2] + [3] * 4 + [4] * 6)
N_NODES = len(NODE_NAMES)                     # 19


def build_edges(f1_nominal=F1_NOMINAL):
    """Directed edge list (both directions of every undirected edge), sorted, shape (2, 86)."""
    E = set()
    for i in range(6):                                                    # harmonic chain
        E |= {(i, i + 1), (i + 1, i)}
    for j in [7, 8] + list(range(9, 13)):                                 # fundamental - rotor, mechanical, bearings
        E |= {(0, j), (j, 0)}
    E |= {(7, 8), (8, 7)}                                                 # rotor - mechanical
    for a in range(9, 13):                                                # bearing nodes fully connected
        for b in range(9, 13):
            if a != b:
                E.add((a, b))
    for i in range(13, 18):                                               # band chain
        E |= {(i, i + 1), (i + 1, i)}
    for h, hf in enumerate(HARMONICS):                                    # each harmonic with its band
        for bi, (lo, hi) in enumerate(BANDS_HZ):
            if lo <= hf * f1_nominal < hi or (hf * f1_nominal == f1_nominal and bi == 1):
                E |= {(h, 13 + bi), (13 + bi, h)}
    for a in range(9, 13):                                                # bearing lines lie below 200 Hz
        for bi in (0, 1, 2):
            E |= {(a, 13 + bi), (13 + bi, a)}
    E |= {(8, 13), (13, 8)}                                               # mechanical - lowest band
    return np.array(sorted(E)).T


EDGES = build_edges()
N_EDGES = EDGES.shape[1] // 2                 # 43 undirected edges
ADJ = np.zeros((N_NODES, N_NODES), np.float32)
ADJ[EDGES[0], EDGES[1]] = 1.0                 # W of the attention score, Eq. (18): W_ij = 1 for (i, j) in E
MASK = np.eye(N_NODES, dtype=bool)
MASK[EDGES[0], EDGES[1]] = True               # admissible pairs of the masked attention, Eq. (17): N(i) and i itself

assert N_EDGES == 43 and (ADJ == ADJ.T).all()
