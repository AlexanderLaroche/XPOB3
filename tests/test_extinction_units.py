"""The extinction curve file is in magnitudes per unit E (Zhang, Green & Rix 2023); the
loaders return optical depth per unit E (x ln10/2.5).

    python tests/test_extinction_units.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xpob import io as xio                     # noqa: E402
from xpob.bands import band_extinctions        # noqa: E402


def main():
    for rel in xio.RELEASES:
        path = xio.product("extinction_curve", rel)
        lam, A = np.loadtxt(path, skiprows=1).T
        a551 = float(np.interp(551.0, lam, A))
        assert abs(a551 - 2.669) < 0.01, f"{rel}: A(551) = {a551} (file not in mag per unit E?)"
        tau = xio.load_extinction_curve(path)
        mag = np.interp(xio.SAMPLING, lam, A)
        assert np.allclose(tau, mag * np.log(10) / 2.5, rtol=1e-12), rel
        # a star dimmed by A_V mag at 551 nm through exp(-E tau): E = A_V / a551
        E = 1.3
        tau551 = float(np.interp(551.0, xio.SAMPLING, tau))
        dmag = -2.5 * np.log10(np.exp(-E * tau551))
        assert abs(dmag - E * a551) < 0.02, (rel, dmag, E * a551)   # 0.02: XP pixel interpolation
        # flat-F_lam A_G: the broad G band weights the red, so A_G / (E a551) = 0.722 with the curve as an
        # optical depth (reading the magnitudes as optical depths would give 8.6% more, 0.784)
        b = band_extinctions(np.array([E]), path)["A_G"][0]
        assert 0.70 < b / (E * a551) < 0.75, (rel, b / (E * a551))
        print(f"PASS {rel}: A(551) = {a551:.4f} mag/E; tau(551) = {tau551:.4f}; "
              f"E = {E}: {dmag:.3f} mag at 551 nm; A_G {b:.3f}")
    print("all extinction-unit tests passed")


if __name__ == "__main__":
    main()
