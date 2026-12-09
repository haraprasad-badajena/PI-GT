"""PI-GT: physics-informed graph transformer for multi-fault diagnosis of induction motors from one stator current.

pigt.features and pigt.graph need only NumPy/SciPy; the model and training (pigt.model, pigt.train) need PyTorch:

    from pigt.features import MotorConfig, record_features
    from pigt.train import fit_predict
"""
from .graph import ADJ, EDGES, MASK, NODE_NAMES, NODE_TYPES, N_NODES, TYPE_NAMES
from .features import MotorConfig, DATASET_A, analyse_view, global_descriptors, record_features

__all__ = ['ADJ', 'EDGES', 'MASK', 'NODE_NAMES', 'NODE_TYPES', 'N_NODES', 'TYPE_NAMES', 'MotorConfig', 'DATASET_A',
           'analyse_view', 'global_descriptors', 'record_features']
__version__ = '1.0.0'
