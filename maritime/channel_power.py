"""Coherent path power integrated across a rectangular experimental channel."""
import numpy as np

POWER_METRIC = "coherent power averaged over a 180 kHz rectangular band"


def band_power(coefficient, delay_s, bandwidth_hz=180e3):
    """Exact integral of |sum c_p exp(-j 2 pi f tau_p)|² / bandwidth.

    Coefficients include carrier phase. Path amplitudes/materials are held at the
    channel's traced carrier; all delay-induced phase variation is integrated.
    This assumes a flat transmit power spectrum and a rectangular receiver band.
    """
    c = np.asarray(coefficient, dtype=np.complex128)
    tau = np.asarray(delay_s, dtype=np.float64)
    if c.ndim != 1 or tau.shape != c.shape or bandwidth_hz <= 0:
        raise ValueError("Expected matching path vectors and positive bandwidth")
    if not np.isfinite(c).all() or not np.isfinite(tau).all():
        raise ValueError("Nonfinite path coefficient or delay")
    q = np.sinc(bandwidth_hz * (tau[:, None] - tau[None, :]))
    value = float(np.sum(c[:, None] * c.conj()[None, :] * q).real)
    # Only roundoff can make this positive-semidefinite quadratic form negative.
    if value < -1e-12 * float(np.abs(c).sum() ** 2):
        raise ArithmeticError("Negative integrated channel power")
    return max(0., value)


def exported_band_power(paths, bandwidth_hz=180e3):
    """Viewer paths [frequency,cell,UE,path] to band powers [frequency,cell,UE]."""
    return np.asarray([[[band_power(
        [complex(p["coefficient_real"], p["coefficient_imag"]) for p in pp],
        [p["delay_s"] for p in pp], bandwidth_hz)
        for pp in row] for row in frequency] for frequency in paths])
