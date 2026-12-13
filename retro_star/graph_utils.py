"""
Molecular Graph Featurization and Pure-PyTorch Batch Collation for GINE.

Converts SMILES strings into graph dictionaries containing:
  - x:          FloatTensor [num_nodes, ATOM_FEAT_DIM]
  - edge_index: LongTensor  [2, num_edges] (directed edges; both directions included)
  - edge_attr:  FloatTensor [num_edges, BOND_FEAT_DIM]
  - num_nodes:  int

Includes a fast LRU cache for single-molecule inference during Retro* search.
"""

from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

# Allowed vocabularies for one-hot encodings
ATOM_SYMBOLS = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg",
    "Na", "Ca", "Fe", "As", "Al", "I", "B", "V", "K", "Tl",
    "Yb", "Sb", "Sn", "Ag", "Pd", "Co", "Se", "Ti", "Zn", "H",
    "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn", "Zr", "Cr",
    "Pt", "Hg", "Pb", "UNK",
]
# Compact atom vocabulary (24 bins) + degree (7) + formal charge (5) + hybridization (6) + aromatic (1) + in_ring (1) = 44
COMPACT_ATOM_SYMBOLS = [
    "C", "N", "O", "S", "F", "P", "Cl", "Br", "I", "B",
    "Si", "Se", "Mg", "Li", "Na", "K", "Ca", "Zn", "Cu", "Fe",
    "Pd", "Sn", "Al", "UNK",
]  # 24

DEGREES = [0, 1, 2, 3, 4, 5, "UNK"]  # 7
FORMAL_CHARGES = [-2, -1, 0, 1, 2]  # 5 (clamped)
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
    "UNK",
]  # 6

BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
    "UNK",
]  # 5

BOND_STEREO = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    "UNK",
]  # 5

ATOM_FEAT_DIM = 24 + 7 + 5 + 6 + 1 + 1  # 44
BOND_FEAT_DIM = 5 + 1 + 1 + 5           # 12


def _one_hot(value, choices: list) -> List[float]:
    vec = [0.0] * len(choices)
    if value in choices:
        vec[choices.index(value)] = 1.0
    else:
        vec[-1] = 1.0
    return vec


def atom_features(atom: Chem.Atom) -> List[float]:
    """Compute a 44-dimensional atom feature vector."""
    symbol = atom.GetSymbol()
    if symbol not in COMPACT_ATOM_SYMBOLS[:-1]:
        symbol = "UNK"
    feat_symbol = _one_hot(symbol, COMPACT_ATOM_SYMBOLS)

    deg = atom.GetTotalDegree()
    feat_deg = _one_hot(deg if deg <= 5 else "UNK", DEGREES)

    charge = max(-2, min(2, atom.GetFormalCharge()))
    feat_charge = _one_hot(charge, FORMAL_CHARGES)

    hyb = atom.GetHybridization()
    feat_hyb = _one_hot(hyb, HYBRIDIZATIONS)

    feat_arom = [1.0 if atom.GetIsAromatic() else 0.0]
    feat_ring = [1.0 if atom.IsInRing() else 0.0]

    return feat_symbol + feat_deg + feat_charge + feat_hyb + feat_arom + feat_ring


def bond_features(bond: Chem.Bond) -> List[float]:
    """Compute a 12-dimensional bond feature vector."""
    btype = bond.GetBondType()
    feat_type = _one_hot(btype, BOND_TYPES)
    feat_conj = [1.0 if bond.GetIsConjugated() else 0.0]
    feat_ring = [1.0 if bond.IsInRing() else 0.0]
    stereo = bond.GetStereo()
    feat_stereo = _one_hot(stereo, BOND_STEREO)
    return feat_type + feat_conj + feat_ring + feat_stereo


def smiles_to_graph(smiles: str) -> Optional[Dict[str, torch.Tensor]]:
    """
    Convert a SMILES string into a molecular graph dictionary.

    Returns None only if SMILES cannot be parsed at all by RDKit.
    Handles single-atom molecules (0 bonds) safely with empty edge tensors.
    """
    if not smiles or not isinstance(smiles, str):
        return None

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # Fallback: attempt parsing without strict sanitization
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return None
        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol)
        except Exception:
            pass

    num_atoms = mol.GetNumAtoms()
    if num_atoms == 0:
        return None

    # Strip atom map numbers so reaction-mapped SMILES match canonical graphs
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)

    x_list = [atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(x_list, dtype=torch.float32)  # [N, 44]

    src_list: List[int] = []
    dst_list: List[int] = []
    edge_attr_list: List[List[float]] = []

    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        bf = bond_features(bond)

        # Undirected molecular bond represented as two directed edges
        src_list.extend([u, v])
        dst_list.extend([v, u])
        edge_attr_list.extend([bf, bf])

    if len(src_list) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, BOND_FEAT_DIM), dtype=torch.float32)
    else:
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_attr = torch.tensor(edge_attr_list, dtype=torch.float32)

    return {
        "x": x,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "num_nodes": num_atoms,
    }


def make_dummy_graph() -> Dict[str, torch.Tensor]:
    """Create a valid 1-node zero-feature dummy graph for masked/padding slots."""
    return {
        "x": torch.zeros((1, ATOM_FEAT_DIM), dtype=torch.float32),
        "edge_index": torch.zeros((2, 0), dtype=torch.long),
        "edge_attr": torch.zeros((0, BOND_FEAT_DIM), dtype=torch.float32),
        "num_nodes": 1,
    }


@lru_cache(maxsize=65536)
def cached_smiles_to_graph(smiles: str) -> Optional[Dict[str, torch.Tensor]]:
    """Cached graph construction for fast online inference during Retro* search."""
    return smiles_to_graph(smiles)


def batch_graphs(graphs: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Collate a list of graph dictionaries into a single disjoint-union batched graph.

    Returns:
      - x:          [total_nodes, ATOM_FEAT_DIM]
      - edge_index: [2, total_edges]
      - edge_attr:  [total_edges, BOND_FEAT_DIM]
      - batch:      [total_nodes] graph index for each node in [0, B-1]
      - batch_size: int
    """
    if len(graphs) == 0:
        raise ValueError("Cannot batch an empty list of graphs.")

    xs = []
    edge_indices = []
    edge_attrs = []
    batches = []

    node_offset = 0
    for graph_idx, g in enumerate(graphs):
        n = int(g["num_nodes"])
        xs.append(g["x"])
        batches.append(torch.full((n,), graph_idx, dtype=torch.long))

        ei = g["edge_index"]
        if ei.numel() > 0:
            edge_indices.append(ei + node_offset)
            edge_attrs.append(g["edge_attr"])

        node_offset += n

    x_batched = torch.cat(xs, dim=0)
    batch_vec = torch.cat(batches, dim=0)

    if len(edge_indices) > 0:
        edge_index_batched = torch.cat(edge_indices, dim=1)
        edge_attr_batched = torch.cat(edge_attrs, dim=0)
    else:
        edge_index_batched = torch.zeros((2, 0), dtype=torch.long)
        edge_attr_batched = torch.zeros((0, BOND_FEAT_DIM), dtype=torch.float32)

    return {
        "x": x_batched,
        "edge_index": edge_index_batched,
        "edge_attr": edge_attr_batched,
        "batch": batch_vec,
        "batch_size": len(graphs),
    }