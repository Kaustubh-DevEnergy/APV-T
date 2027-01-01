"""
Checks the row geometry against an independent ray simulation and energy balances.
Run with: pytest
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from irradiance_model import ViewFactorCalculator

CASES = [(2.814, 4.0, 2.0), (2.814, 10.0, 2.0), (2.0, 6.0, 1.5)]


def trace_rays(h, d, hub, n=1_000_000):
    """Shares of sky, next row and ground seen from a vertical face."""
    rng = np.random.default_rng(1)
    bottom, top = hub - h / 2, hub + h / 2
    z = bottom + h * rng.random(n)
    sin = 2 * rng.random(n) - 1
    at_next_row = z + d * sin / np.sqrt(1 - sin**2)
    row = ((at_next_row >= bottom) & (at_next_row <= top)).mean()
    return (at_next_row > top).mean(), row, (at_next_row < bottom).mean()


@pytest.mark.parametrize("h,d,hub", CASES)
def test_view_factors_match_ray_tracing(h, d, hub):
    vf = ViewFactorCalculator(h, d, hub)
    sky, row, ground = trace_rays(h, d, hub)
    assert vf.vf_sky_to_surface() == pytest.approx(sky, abs=0.003)
    assert vf.vf_next_row() == pytest.approx(row, abs=0.003)
    assert vf.vf_ground_to_surface() == pytest.approx(ground, abs=0.003)


@pytest.mark.parametrize("h,d,hub", CASES)
def test_direct_light_is_neither_lost_nor_created(h, d, hub):
    """Direct light on rows plus ground equals the light entering the array."""
    vf = ViewFactorCalculator(h, d, hub)
    for elevation in (3, 10, 25, 45, 70):
        for azimuth in (90, 120, 170, 200, 270):
            el = np.radians(elevation)
            on_rows = sum(
                h * np.cos(el) * max(np.cos(np.radians(azimuth - face)), 0)
                * (1 - float(vf.beam_shading_fraction(90 - elevation, azimuth, face)))
                for face in (90, 270))
            on_ground = d * np.sin(el) * (1 - float(vf.ground_shading_fraction(90 - elevation, azimuth, 90)))
            assert on_rows + on_ground == pytest.approx(d * np.sin(el), rel=1e-6)


def test_low_sun_shades_more_than_high_sun():
    vf = ViewFactorCalculator(2.814, 4.0, 2.0)
    shade = vf.beam_shading_fraction([85, 70, 45], [90, 90, 90], 90)
    assert shade[0] > shade[1] > shade[2] == 0


def test_east_and_west_faces_are_symmetric():
    vf = ViewFactorCalculator(2.814, 4.0, 2.0)
    for elevation in (10, 30, 60):
        east = vf.sunlit_ground_view(90 - elevation, 90, 90)
        west = vf.sunlit_ground_view(90 - elevation, 270, 270)
        assert east == pytest.approx(west)
        assert 0 <= east[0] <= vf.vf_ground_to_surface() + 1e-9
