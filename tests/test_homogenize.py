import numpy as np
from shore.homogenize import modulus_z, effective_stiffness

M, NU = [3500.0, 26.0], [0.36, 0.48]

def test_pure_phase_recovers_its_modulus():
    for p in (0, 1):
        cell = np.full((4, 4, 4), p)
        assert abs(modulus_z(cell, M, NU) - M[p]) / M[p] < 1e-6

def test_columns_match_voigt_and_layers_match_reuss():
    n = 6
    col = np.ones((n, n, n), int); col[:3, :3, :] = 0          # 25% rigid z-columns
    lay = np.ones((n, n, n), int); lay[:, :, :1] = 0          # 1/6 rigid xy-plates
    ec, el = modulus_z(col, M, NU), modulus_z(lay, M, NU)
    voigt = 0.25 * M[0] + 0.75 * M[1]
    reuss = 1 / ((1 / 6) / M[0] + (5 / 6) / M[1])
    assert abs(ec - voigt) / voigt < 0.03
    # bonded rigid plates confine near-incompressible TPU, so layers sit above Reuss but far below columns
    assert reuss < el < 0.3 * ec

def test_stiffness_is_symmetric():
    rng = np.random.default_rng(1)
    c = effective_stiffness(rng.integers(0, 2, (5, 5, 5)), M, NU)
    assert np.allclose(c, c.T, rtol=1e-6, atol=1e-6 * abs(c).max())
