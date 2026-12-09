"""Fault-signature frequencies of motor current signature analysis (Section II-E of the paper, Eqs. (10)-(12)).

These are the physics behind the graph: every node of pigt.graph reads the residual spectrum at the lines listed
here, placed from the estimated supply frequency f1, slip s and rotor frequency fr of each view.

  broken rotor bar / end ring   f = (1 -/+ 2 k s) f1                                   Eq. (10)
  mixed eccentricity            f = | nu f1 -/+ k fr |,  nu = 1, 3                    Eq. (11)
  bearing defect                f = | f1 -/+ m f_v |,   f_v = factor x fr               Eq. (12)

The bearing factors are the defect frequencies divided by fr. For Dataset A (bearings 6309/6310) they are
FTF 0.3805, 2 x BSF 3.936, BPFO 3.042 and BPFI 4.9575.
"""
from dataclasses import dataclass


DATASET_A_BEARING = {'FTF': 0.3805, '2BSF': 3.936, 'BPFO': 3.042, 'BPFI': 4.9575}


@dataclass
class OperatingPoint:
    f1: float          # supply frequency, Hz
    s: float           # slip (per unit)
    pole_pairs: int = 2

    @property
    def fr(self):      # mechanical rotor frequency, Hz
        return self.f1 * (1 - self.s) / self.pole_pairs


def slip_from_speed(speed_rpm, f1, pole_pairs=2):
    """Slip from shaft speed: s = 1 - p n / (60 f1)."""
    return 1 - pole_pairs * speed_rpm / (60.0 * f1)


def rotor_bar_lines(op, k_max=2):
    """Eq. (10): broken-bar and end-ring sidebands (1 -/+ 2ks) f1."""
    return {f'(1{sg}{2 * k}s)f1': (1 + (2 * k * op.s if sg == '+' else -2 * k * op.s)) * op.f1
            for k in range(1, k_max + 1) for sg in '-+'}


def eccentricity_lines(op, harmonics=(1, 3), k_max=2):
    """Eq. (11): mixed-eccentricity lines |nu f1 -/+ k fr|."""
    return {f'|{nu}f1{sg}{k}fr|': abs(nu * op.f1 + (k if sg == '+' else -k) * op.fr)
            for nu in harmonics for k in range(1, k_max + 1) for sg in '-+'}


def bearing_defect_frequencies(op, factors=None):
    """Defect frequencies f_v = factor x fr (Hz) of the bearing lines."""
    factors = DATASET_A_BEARING if factors is None else factors
    return {name: c * op.fr for name, c in factors.items()}


def bearing_lines(op, factors=None, m_max=2):
    """Eq. (12): bearing lines |f1 -/+ m f_v| for every defect frequency f_v."""
    out = {}
    for name, fv in bearing_defect_frequencies(op, factors).items():
        for m in range(1, m_max + 1):
            for sg in '-+':
                out[f'|f1{sg}{m}*{name}|'] = abs(op.f1 + (m if sg == '+' else -m) * fv)
    return out


def signature_table(op, factors=None):
    """All signature lines of one operating point, as (family, label, frequency in Hz) rows."""
    rows = [('rotor', k, v) for k, v in rotor_bar_lines(op).items()]
    rows += [('eccentricity', k, v) for k, v in eccentricity_lines(op).items()]
    rows += [('bearing', k, v) for k, v in bearing_lines(op, factors).items()]
    return rows


def resolvable(op, T=2.46):
    """Whether the broken-bar sidebands are separated from f1 by at least the bin width 1/T of a view of T s."""
    return 2 * op.s * op.f1 >= 1.0 / T


if __name__ == '__main__':
    op = OperatingPoint(f1=50.0, s=0.0267)          # Dataset A at rated load (1460 r/min)
    for fam, lab, f in signature_table(op):
        print(f'{fam:13s} {lab:16s} {f:8.2f} Hz')
    print('sidebands resolvable in one 2.46-s view:', resolvable(op))
