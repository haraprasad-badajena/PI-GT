"""Print the fault-signature frequencies (Eqs. (10)-(12) of the paper) for an operating point.

  python scripts/signature_table.py --f1 50 --speed 1460            # Dataset A at rated load
  python scripts/signature_table.py --f1 50 --slip 0.012 --poles 4
  python scripts/signature_table.py --f1 60 --speed 1750 --bearing FTF=0.40,2BSF=4.70,BPFO=3.58,BPFI=5.42
"""
import argparse, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pigt.signatures import OperatingPoint, slip_from_speed, signature_table, bearing_defect_frequencies, resolvable  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--f1', type=float, default=50.0, help='supply frequency, Hz')
    ap.add_argument('--speed', type=float, help='shaft speed, r/min (or give --slip)')
    ap.add_argument('--slip', type=float, help='slip, per unit')
    ap.add_argument('--poles', type=int, default=4)
    ap.add_argument('--bearing', default='', help='defect-frequency factors NAME=value,... (default: 6309/6310 of Dataset A)')
    ap.add_argument('--view', type=float, default=2.46, help='view length in s, for the resolvability check')
    a = ap.parse_args()
    p = a.poles // 2
    s = a.slip if a.slip is not None else slip_from_speed(a.speed if a.speed is not None else 1460, a.f1, p)
    factors = {k: float(v) for k, v in (x.split('=') for x in a.bearing.split(',') if x)} or None
    op = OperatingPoint(a.f1, s, p)
    print(f'f1 = {op.f1:g} Hz, slip = {100 * s:.2f} %, fr = {op.fr:.3f} Hz')
    print('bearing defect frequencies: ' + ', '.join(f'{k} {v:.2f} Hz' for k, v in bearing_defect_frequencies(op, factors).items()))
    for fam, lab, f in signature_table(op, factors):
        print(f'  {fam:13s} {lab:18s} {f:8.2f} Hz')
    print(f'broken-bar sidebands resolved in a {a.view:g}-s view (2 s f1 >= 1/T): {resolvable(op, a.view)}')


if __name__ == '__main__':
    main()
