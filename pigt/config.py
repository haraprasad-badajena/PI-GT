"""YAML configuration files (configs/) for runs and motors."""
import yaml

from .features import MotorConfig


def load_yaml(path):
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def motor_config(path_or_dict=None):
    """MotorConfig from a YAML file (keys as in configs/motor_dataset_a.yaml); None gives Dataset A."""
    if path_or_dict is None:
        return MotorConfig()
    c = load_yaml(path_or_dict) if isinstance(path_or_dict, str) else dict(path_or_dict)
    c = c.get('motor', c)
    for k in ('f1_range', 'fr_grid'):
        if k in c:
            c[k] = tuple(c[k])
    return MotorConfig(**c)


def run_defaults(path):
    """Flatten a run configuration (configs/pigt_*.yaml) into argument defaults of scripts/run_pigt.py."""
    c = load_yaml(path)
    out = {}
    out.update({k: v for k, v in c.get('data', {}).items()})
    p = c.get('protocol', {})
    if 'split' in p:
        out['split'] = p['split']
    if 'seeds' in p:
        out['seeds'] = ','.join(map(str, p['seeds'])) if isinstance(p['seeds'], list) else str(p['seeds'])
    m = c.get('model', {})
    for k in ('d', 'heads', 'layers', 'dropout'):
        if k in m:
            out[k] = m[k]
    if 'residual' in m:
        out['no_residual'] = not m['residual']
    if 'group_first' in m:
        out['no_group'] = not m['group_first']
    if 'feature_branch' in m:
        out['no_feature_branch'] = not m['feature_branch']
    t = c.get('training', {})
    for k in ('members', 'epochs', 'batch', 'lr', 'weight_decay', 'input_noise', 'lambda_group', 'temperature',
              'mlp_width', 'mlp_dropout', 'label_smoothing', 'threads'):
        if k in t:
            out[k] = t[k]
    if 'lambda_contrast' in t:
        out['lambda_contrast'] = t['lambda_contrast']
    n = c.get('noise', {})
    if n.get('test_sets'):
        out['noisy'] = ','.join(f'{k}={v}' for k, v in n['test_sets'].items())
    if 'noise_aware' in n:
        out['noise_aware'] = bool(n['noise_aware'])
    d = c.get('digital_twin', {})
    if d.get('features'):
        out['dt'], out['dt_meta'] = d['features'], d['meta']
    if 'tag' in c:
        out['tag'] = c['tag']
    return out
