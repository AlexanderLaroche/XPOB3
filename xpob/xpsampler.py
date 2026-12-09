"""
Sample Gaia DR3 XP continuous spectra onto a wavelength grid, with the full
pixel covariance. Equivalent to gaiaxpy.calibrate (flux and per-pixel errors
agree to machine precision) but also returns the covariance.

GaiaXPy builds each band's coefficient covariance with the formal errors
divided by `standard_deviation` and multiplies the propagated pixel error back
by it (gaiaxpy.spectrum.sampled_spectrum._sample_error). Skipping that
multiplication would leave the BP/RP covariances too small by
standard_deviation^2 (median ~1.08, >1.44 for ~6-10% of stars), so each band's
covariance is scaled back here.

Added calibration floors (unchanged from the previous sampler):
    BP, RP zero-point:   0.1%  fully correlated within each band
    global zero-point:   0.5%  fully correlated across the spectrum
    diagonal:            0.5%  per pixel
These are built from the measured flux. The global term is degenerate with a
free amplitude; its Peelle bias is 1/(1 + 0.005^2 (N-1)) ~ 0.9985.
"""

from typing import Optional, Tuple

import numpy as np


class XPSampler:
    def __init__(self, wavelengths: np.ndarray, flux_scale: float = 1.0):
        """flux_scale: output flux unit in W m^-2 nm^-1 (1e-18 for the pipeline)."""
        import gaiaxpy as gy
        self.wavelengths = np.array(wavelengths, dtype=float)
        dm, merge = gy.calibrator.calibrator._generate_xp_matrices_and_merge(
            "calibrator", self.wavelengths, "v375wi", "v142r")
        self._dm = {b: dm[b]._get_design_matrix() / flux_scale for b in ("bp", "rp")}
        self._merge = {b: merge[b].astype(float) for b in ("bp", "rp")}

    def _band(self, band, coefs, n_par, errors, correlations, std):
        """Flux and pixel covariance of one band (n_par leading coefficients)."""
        import gaiaxpy as gy
        corr = gy.core.generic_functions.array_to_symmetric_matrix(correlations, n_par)
        cov = gy.spectrum.utils._correlation_to_covariance_dr3int5(corr, errors, std)
        cov = cov[:n_par, :n_par] * std ** 2          # the fix: undo GaiaXPy's 1/std
        dm = self._dm[band][:n_par, :]
        return coefs[:n_par] @ dm, dm.T @ cov @ dm

    def sample(self, bp_coefficients, rp_coefficients, bp_n_parameters, rp_n_parameters,
               bp_coefficient_errors, rp_coefficient_errors,
               bp_coefficient_correlations, rp_coefficient_correlations,
               bp_standard_deviation, rp_standard_deviation,
               bp_zp_errfrac: Optional[float] = 0.001, rp_zp_errfrac: Optional[float] = 0.001,
               zp_errfrac: Optional[float] = 0.005, diag_errfrac: Optional[float] = 0.005,
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (flux, flux_error, covariance) on self.wavelengths."""
        f_bp, c_bp = self._band("bp", bp_coefficients, bp_n_parameters, bp_coefficient_errors,
                                bp_coefficient_correlations, bp_standard_deviation)
        f_rp, c_rp = self._band("rp", rp_coefficients, rp_n_parameters, rp_coefficient_errors,
                                rp_coefficient_correlations, rp_standard_deviation)
        c_bp = c_bp + bp_zp_errfrac ** 2 * np.outer(f_bp, f_bp)
        c_rp = c_rp + rp_zp_errfrac ** 2 * np.outer(f_rp, f_rp)

        w_bp, w_rp = self._merge["bp"], self._merge["rp"]
        flux = w_bp * f_bp + w_rp * f_rp
        cov = np.outer(w_bp, w_bp) * c_bp + np.outer(w_rp, w_rp) * c_rp
        cov += zp_errfrac ** 2 * np.outer(flux, flux)
        cov[np.diag_indices_from(cov)] += (diag_errfrac * flux) ** 2
        cov = 0.5 * (cov + cov.T)
        return flux, np.sqrt(np.diag(cov)), cov
