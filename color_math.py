"""Vectorized color-space math: hex -> sRGB -> CIELAB, and CIEDE2000 distance.

Pure numpy, no external color libraries. All functions operate on arrays and
broadcast, so the full dataset x palette distance matrix is computed in one pass.

References:
- sRGB -> XYZ (D65): IEC 61966-2-1, matrix from Lindbloom
  http://www.brucelindbloom.com/index.html?Eqn_RGB_XYZ_Matrix.html
- CIEDE2000: G. Sharma, W. Wu, E. N. Dalal, "The CIEDE2000 Color-Difference
  Formula: Implementation Notes, Supplementary Test Data, and Mathematical
  Observations", Color Res. Appl. 30(1), 2005.
  http://www2.ece.rochester.edu/~gsharma/ciede2000/
"""

from __future__ import annotations

import numpy as np

# sRGB -> XYZ matrix, D65 reference white
_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
_D65_WHITE = np.array([0.95047, 1.0, 1.08883])


def hex_to_rgb(hex_codes: np.ndarray) -> np.ndarray:
    """Parse an array of '#RRGGBB' strings into an (N, 3) uint8 array."""
    hex_codes = np.asarray(hex_codes, dtype="U7")
    # View the flat character buffer and decode hex digits arithmetically:
    # far faster than a Python-level int(x, 16) loop.
    chars = hex_codes.view("U1").reshape(len(hex_codes), 7)[:, 1:]  # drop '#'
    digits = chars.view(np.uint32).astype(np.int64)
    values = np.where(digits >= ord("A"), digits - ord("A") + 10, digits - ord("0"))
    return (values[:, 0::2] * 16 + values[:, 1::2]).astype(np.uint8)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert (..., 3) sRGB uint8 values to (..., 3) CIELAB (D65)."""
    srgb = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        ((srgb + 0.055) / 1.055) ** 2.4,
    )
    xyz = linear @ _SRGB_TO_XYZ.T / _D65_WHITE

    eps = (6 / 29) ** 3
    f = np.where(xyz > eps, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)

    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
    lab = np.empty_like(f)
    lab[..., 0] = 116.0 * fy - 16.0
    lab[..., 1] = 500.0 * (fx - fy)
    lab[..., 2] = 200.0 * (fy - fz)
    return lab


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 color difference between two broadcastable (..., 3) Lab arrays.

    Pass lab1 as (N, 1, 3) and lab2 as (1, M, 3) to get the full (N, M)
    distance matrix in a single vectorized evaluation.
    """
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = (C1 + C2) / 2.0

    c7 = C_bar**7
    G = 0.5 * (1.0 - np.sqrt(c7 / (c7 + 25.0**7)))
    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2

    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dLp = L2 - L1
    dCp = C2p - C1p

    zero_chroma = (C1p * C2p) == 0.0
    dhp = h2p - h1p
    dhp = np.where(dhp > 180.0, dhp - 360.0, dhp)
    dhp = np.where(dhp < -180.0, dhp + 360.0, dhp)
    dhp = np.where(zero_chroma, 0.0, dhp)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp) / 2.0)

    L_bar_p = (L1 + L2) / 2.0
    C_bar_p = (C1p + C2p) / 2.0

    h_sum = h1p + h2p
    h_diff_abs = np.abs(h1p - h2p)
    h_bar_p = np.where(
        h_diff_abs <= 180.0,
        h_sum / 2.0,
        np.where(h_sum < 360.0, (h_sum + 360.0) / 2.0, (h_sum - 360.0) / 2.0),
    )
    h_bar_p = np.where(zero_chroma, h_sum, h_bar_p)

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )

    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    c7p = C_bar_p**7
    R_C = 2.0 * np.sqrt(c7p / (c7p + 25.0**7))
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    L_shift = (L_bar_p - 50.0) ** 2
    S_L = 1.0 + 0.015 * L_shift / np.sqrt(20.0 + L_shift)
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T

    term_L = dLp / S_L
    term_C = dCp / S_C
    term_H = dHp / S_H
    return np.sqrt(term_L**2 + term_C**2 + term_H**2 + R_T * term_C * term_H)


if __name__ == "__main__":
    # Self-test against Sharma et al. (2005) supplementary test data.
    sharma_pairs = [
        # (Lab1, Lab2, expected dE00)
        ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
        ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
        ((50.0, 2.8361, -74.0200), (50.0, 0.0, -82.7485), 3.4412),
        ((50.0, 2.5000, 0.0000), (73.0, 25.0, -18.0), 27.1492),
        ((50.0, 2.5000, 0.0000), (61.0, -5.0, 29.0), 22.8977),
    ]
    lab1 = np.array([p[0] for p in sharma_pairs])
    lab2 = np.array([p[1] for p in sharma_pairs])
    expected = np.array([p[2] for p in sharma_pairs])
    got = ciede2000(lab1, lab2)
    assert np.allclose(got, expected, atol=1e-4), f"CIEDE2000 mismatch: {got}"
    assert np.allclose(ciede2000(lab1, lab1), 0.0), "identity must be 0"

    # Round-trip sanity: pure white and red reference Lab values.
    lab = rgb_to_lab(hex_to_rgb(np.array(["#FFFFFF", "#FF0000", "#000000"])))
    assert np.allclose(lab[0], [100.0, 0.0, 0.0], atol=0.01), lab[0]
    assert np.allclose(lab[1], [53.24, 80.09, 67.20], atol=0.01), lab[1]
    assert np.allclose(lab[2], [0.0, 0.0, 0.0], atol=0.01), lab[2]
    print("color_math self-test OK")
