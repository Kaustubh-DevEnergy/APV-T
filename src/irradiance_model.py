"""
Irradiance model: view-factor based bifacial irradiance
for vertical collector rows in agrivoltaic arrays.

Decomposes irradiance on front and rear faces into:
  - Direct beam (with inter-row shading)
  - Sky diffuse (Perez anisotropic model, with sky obstruction)
  - Ground-reflected (shading-weighted, with view factors)

View factors use the crossed-strings method for endless parallel rows.
Light reflected from one row to the next is not included.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

import pvlib
from pvlib import solarposition, irradiance, atmosphere

try:
    from config import SiteConfig, APVConfig, IGFPCConfig  # noqa: F401
except ImportError:  # pragma: no cover
    SiteConfig = APVConfig = IGFPCConfig = object


# ============================================================================= #
# 1. SOLAR POSITION
# ============================================================================= #

class SolarPositionCalculator:
    """Wrapper around pvlib solar position utilities."""

    @staticmethod
    def calculate(
        weather_df: pd.DataFrame,
        latitude: float,
        longitude: float,
        altitude: float = 0.0,
        timezone: str = "UTC",
    ) -> pd.DataFrame:
        """Compute solar position for every timestamp in weather_df."""
        df = weather_df.copy()
        times = df.index
        if times.tz is None:
            times = times.tz_localize(timezone)
        else:
            times = times.tz_convert(timezone)

        solpos = solarposition.get_solarposition(
            time=times,
            latitude=latitude,
            longitude=longitude,
            altitude=altitude,
            temperature=df["temp_air"].values if "temp_air" in df.columns else 12.0,
        )
        solpos.index = df.index

        for col in (
            "apparent_zenith", "zenith", "apparent_elevation",
            "elevation", "azimuth", "equation_of_time",
        ):
            df[col] = solpos[col].values

        return df

    @staticmethod
    def get_extraterrestrial(times: pd.DatetimeIndex) -> pd.Series:
        return irradiance.get_extra_radiation(times)


# ============================================================================= #
# 2. VIEW FACTOR GEOMETRY
# ============================================================================= #

class ViewFactorCalculator:
    """
    Geometry of endless, parallel, vertical collector rows (2-D).

    H: collector height, D: distance between rows, h_hub: height of the
    collector centre above ground. Front and rear see the same geometry.

    - Row, sky and ground view factors use Hottel's crossed-strings method.
    - The ground is divided into strips, because shaded and sunlit strips
      contribute differently. It includes ground seen below the next row.
    """

    def __init__(
        self,
        module_height: float,
        row_spacing: float,
        hub_height: float,
        n_ground_segments: int = 100,
    ):
        if row_spacing <= 0:
            raise ValueError("row_spacing (D) must be > 0.")
        if module_height <= 0:
            raise ValueError("module_height (H) must be > 0.")

        self.H = float(module_height)
        self.D = float(row_spacing)
        self.h_hub = float(hub_height)
        self.n_ground_segments = int(n_ground_segments)
        self.h_bottom = self.h_hub - self.H / 2.0
        self.h_top = self.h_hub + self.H / 2.0
        if self.h_bottom < 0:
            warnings.warn("h_bottom < 0: collector intersects the ground.", stacklevel=2)
            self.h_bottom = 0.0
            self.h_top = self.H

        # Strip centres within one row distance, measured from the collector face
        self.ground_x = (np.arange(self.n_ground_segments) + 0.5) * self.D / self.n_ground_segments
        self.ground_vf = self._ground_strip_view_factors()

    # ------------------------------------------------------------------ #
    def vf_next_row(self) -> float:
        """Share of a face's view taken up by the opposite row."""
        return float((np.hypot(self.H, self.D) - self.D) / self.H)

    def vf_sky_to_surface(self, surface_side: str = "front") -> float:
        """Share of a face's view that is sky."""
        return 0.5 * (1.0 - self.vf_next_row())

    def vf_ground_to_surface(self, surface_side: str = "front") -> float:
        """Share of a face's view that is ground."""
        return float(self.ground_vf.sum())

    def vf_ground_to_sky(self) -> float:
        """Mean share of the sky that the ground between the rows can see."""
        return float(1.0 - 2.0 * self.H * self.vf_ground_to_surface() / self.D)

    def _ground_strip_view_factors(self, n_height: int = 60, n_rows: int = 200) -> np.ndarray:
        """View factor from a face to each ground strip, summed over all row gaps."""
        n = self.n_ground_segments
        z = self.h_bottom + (np.arange(n_height) + 0.5) * self.H / n_height
        edges = np.arange(n * n_rows + 1) * self.D / n
        vf = np.zeros(n * n_rows)
        for zi in z:
            f = 0.5 * (1.0 - zi / np.hypot(edges, zi))        # cumulative from x = 0
            strip = np.diff(f)
            x = 0.5 * (edges[:-1] + edges[1:])
            height_at_next_row = zi * (1.0 - self.D / x)      # height of the line of sight at x = D
            strip[(x > self.D) & (height_at_next_row > self.h_bottom)] = 0.0
            vf += strip / n_height
        vf = vf.reshape(n_rows, n).sum(axis=0)
        # Distant ground is cut off after n_rows; scale to the exact total
        return vf * (0.5 * (1.0 - self.vf_next_row())) / vf.sum()

    # ------------------------------------------------------------------ #
    def _profile(self, solar_zenith, solar_azimuth, face_azimuth):
        """tan(elevation) and the sun's component along the face normal."""
        elevation = np.radians(90.0 - np.asarray(solar_zenith, dtype=float))
        cos_proj = np.cos(np.radians(np.asarray(solar_azimuth, dtype=float) - face_azimuth))
        return np.tan(elevation), cos_proj

    def beam_shading_fraction(self, solar_zenith, solar_azimuth, face_azimuth) -> np.ndarray:
        """Share of a face shaded by the row in front of it (1 when the sun is down)."""
        tan_el, cos_proj = self._profile(solar_zenith, solar_azimuth, face_azimuth)
        with np.errstate(divide="ignore", invalid="ignore"):
            shaded = 1.0 - self.D * tan_el / (self.H * cos_proj)
        shaded = np.where(cos_proj > 1e-9, np.clip(shaded, 0.0, 1.0), 0.0)
        return np.where(tan_el > 0, shaded, 1.0)

    def ground_shading_fraction(self, solar_zenith, solar_azimuth, face_azimuth) -> np.ndarray:
        """Share of the ground shaded by the rows (1 when the sun is down)."""
        tan_el, cos_proj = self._profile(solar_zenith, solar_azimuth, face_azimuth)
        with np.errstate(divide="ignore", invalid="ignore"):
            width = self.H * np.abs(cos_proj) / tan_el
        return np.where(tan_el > 0, np.clip(width / self.D, 0.0, 1.0), 1.0)

    def sunlit_ground_view(self, solar_zenith, solar_azimuth, face_azimuth) -> np.ndarray:
        """View factor from a face to the sunlit ground only."""
        tan_el, cos_proj = self._profile(solar_zenith, solar_azimuth, face_azimuth)
        tan_el, cos_proj = np.atleast_1d(tan_el), np.atleast_1d(cos_proj)
        up = tan_el > 1e-6
        out = np.zeros(len(tan_el))
        # Shadows fall away from the sun: negative x when the sun is in front of the face
        reach = -cos_proj[up] / tan_el[up]
        a, b = reach * self.h_bottom, reach * self.h_top
        start, width = np.minimum(a, b), np.abs(b - a)
        shaded = ((self.ground_x[None, :] - start[:, None]) % self.D) < width[:, None]
        out[up] = (~shaded) @ self.ground_vf
        return out


# ============================================================================= #
# 3. PEREZ TRANSPOSITION
# ============================================================================= #

class PerezTranspositionModel:
    """Perez (1990) anisotropic sky diffuse transposition, NaN-safe."""

    @staticmethod
    def transpose(
        DHI: pd.Series,
        DNI: pd.Series,
        GHI: pd.Series,
        solar_zenith: pd.Series,
        solar_azimuth: pd.Series,
        surface_tilt: float,
        surface_azimuth: float,
        airmass_absolute: pd.Series,
        extraterrestrial_radiation: pd.Series,
    ) -> pd.Series:
        poa_sky_diffuse = irradiance.perez(
            surface_tilt=surface_tilt,
            surface_azimuth=surface_azimuth,
            dhi=DHI,
            dni=DNI,
            dni_extra=extraterrestrial_radiation,
            solar_zenith=solar_zenith,
            solar_azimuth=solar_azimuth,
            airmass=airmass_absolute,
            model="allsitescomposite1990",
        )
        poa_sky_diffuse = pd.Series(poa_sky_diffuse, index=DHI.index)
        return poa_sky_diffuse.fillna(0.0).clip(lower=0.0)


# ============================================================================= #
# 4. MAIN SIMULATION CLASS
# ============================================================================= #

class BifacialVerticalIrradiance:
    """
    End-to-end bifacial irradiance simulator for vertical collector rows.

    Combines solar position, analytic view factors, ground self-shading,
    and Perez sky-diffuse transposition.
    """

    def __init__(
        self,
        site_config,
        apv_config,
        collector_config,
        monthly_albedo: Optional[Dict[int, float]] = None,
    ):
        self.site_config = site_config
        self.apv_config = apv_config
        self.collector_config = collector_config
        self.monthly_albedo = monthly_albedo

        self.solar_position_calc = SolarPositionCalculator()
        self.perez_model = PerezTranspositionModel()

        n_seg = getattr(collector_config, "n_ground_segments", 100)
        self.vf_calc = ViewFactorCalculator(
            module_height=collector_config.module_height,
            row_spacing=collector_config.row_spacing,
            hub_height=collector_config.hub_height,
            n_ground_segments=n_seg,
        )

        if getattr(apv_config, "array_mode", "infinite_array") != "infinite_array":
            raise NotImplementedError("Only array_mode='infinite_array' is supported.")
        self.vf_sky_front = self.vf_calc.vf_sky_to_surface("front")
        self.vf_sky_rear = self.vf_calc.vf_sky_to_surface("rear")
        self.vf_ground_front = self.vf_calc.vf_ground_to_surface("front")
        self.vf_ground_rear = self.vf_calc.vf_ground_to_surface("rear")
        self.vf_ground_to_sky = self.vf_calc.vf_ground_to_sky()

    # ------------------------------------------------------------------ #
    def _albedo_for_month(self, month: int) -> float:
        if self.monthly_albedo:
            return float(self.monthly_albedo.get(month, self.apv_config.albedo))
        return float(self.apv_config.albedo)

    # ------------------------------------------------------------------ #
    def simulate(self, weather_df: pd.DataFrame) -> pd.DataFrame:
        """Run full bifacial vertical irradiance simulation."""
        required_cols = {"ghi", "dni", "dhi"}
        missing = required_cols - set(c.lower() for c in weather_df.columns)
        if missing:
            raise ValueError(f"weather_df missing columns: {missing}")

        cols = {c.lower(): c for c in weather_df.columns}
        ghi = weather_df[cols["ghi"]].astype(float)
        dni = weather_df[cols["dni"]].astype(float)
        dhi = weather_df[cols["dhi"]].astype(float)

        # Solar position
        df_sp = self.solar_position_calc.calculate(
            weather_df,
            latitude=self.site_config.latitude,
            longitude=self.site_config.longitude,
            altitude=getattr(self.site_config, "altitude", 0.0),
            timezone=getattr(self.site_config, "timezone", "UTC"),
        )
        solar_zenith = df_sp["apparent_zenith"]
        solar_azimuth = df_sp["azimuth"]
        solar_elevation = df_sp["apparent_elevation"]

        # Airmass
        airmass_rel = atmosphere.get_relative_airmass(solar_zenith)
        pressure = atmosphere.alt2pres(getattr(self.site_config, "altitude", 0.0))
        airmass_abs = atmosphere.get_absolute_airmass(airmass_rel, pressure)

        # Extraterrestrial radiation
        dni_extra = self.solar_position_calc.get_extraterrestrial(weather_df.index)

        # Monthly albedo
        months = weather_df.index.month
        albedo_used = pd.Series([self._albedo_for_month(m) for m in months], index=weather_df.index)

        surface_azimuth = float(self.apv_config.surface_azimuth)
        raw_tilt = getattr(self.apv_config, "surface_tilt", 90.0)
        surface_tilt = 90.0 if raw_tilt == 0.0 else float(raw_tilt)

        tilt_front = surface_tilt
        az_front = surface_azimuth % 360.0
        tilt_rear = (180.0 - surface_tilt) if surface_tilt != 90.0 else 90.0
        az_rear = (surface_azimuth + 180.0) % 360.0

        # Beam (AOI-based)
        AOI_front = irradiance.aoi(tilt_front, az_front, solar_zenith, solar_azimuth)
        AOI_rear = irradiance.aoi(tilt_rear, az_rear, solar_zenith, solar_azimuth)

        cos_aoi_front = np.cos(np.radians(AOI_front))
        cos_aoi_rear = np.cos(np.radians(AOI_rear))

        G_beam_front_raw = np.where(AOI_front < 90.0, dni.values * cos_aoi_front, 0.0)
        G_beam_rear_raw = np.where(AOI_rear < 90.0, dni.values * cos_aoi_rear, 0.0)

        # Row and ground shading
        zen_vals = solar_zenith.values
        az_vals = solar_azimuth.values
        row_shade_front = self.vf_calc.beam_shading_fraction(zen_vals, az_vals, az_front)
        row_shade_rear = self.vf_calc.beam_shading_fraction(zen_vals, az_vals, az_rear)
        ground_shade_frac = self.vf_calc.ground_shading_fraction(zen_vals, az_vals, az_front)

        G_beam_front = G_beam_front_raw * (1.0 - row_shade_front)
        G_beam_rear = G_beam_rear_raw * (1.0 - row_shade_rear)

        # Sky diffuse via Perez
        vf_unobstructed_front = (1.0 + np.cos(np.radians(tilt_front))) / 2.0
        vf_unobstructed_rear = (1.0 + np.cos(np.radians(tilt_rear))) / 2.0

        G_diff_front_perez = self.perez_model.transpose(
            DHI=dhi, DNI=dni, GHI=ghi,
            solar_zenith=solar_zenith, solar_azimuth=solar_azimuth,
            surface_tilt=tilt_front, surface_azimuth=az_front,
            airmass_absolute=airmass_abs, extraterrestrial_radiation=dni_extra,
        )
        G_diff_front = G_diff_front_perez * (self.vf_sky_front / max(vf_unobstructed_front, 0.01))

        G_diff_rear_perez = self.perez_model.transpose(
            DHI=dhi, DNI=dni, GHI=ghi,
            solar_zenith=solar_zenith, solar_azimuth=solar_azimuth,
            surface_tilt=tilt_rear, surface_azimuth=az_rear,
            airmass_absolute=airmass_abs, extraterrestrial_radiation=dni_extra,
        )
        G_diff_rear = G_diff_rear_perez * (self.vf_sky_rear / max(vf_unobstructed_rear, 0.01))

        # Ground-reflected: diffuse light reaches all ground, direct light only the sunlit strips
        ghi_vals = ghi.values
        dhi_vals = dhi.values
        albedo_vals = albedo_used.values
        beam_horizontal = np.clip(ghi_vals - dhi_vals, 0.0, None)
        ground_diffuse = dhi_vals * self.vf_ground_to_sky
        G_gnd_front = albedo_vals * (
            ground_diffuse * self.vf_ground_front
            + beam_horizontal * self.vf_calc.sunlit_ground_view(zen_vals, az_vals, az_front))
        G_gnd_rear = albedo_vals * (
            ground_diffuse * self.vf_ground_rear
            + beam_horizontal * self.vf_calc.sunlit_ground_view(zen_vals, az_vals, az_rear))

        # Totals
        G_front = np.clip(G_beam_front + G_diff_front.values + G_gnd_front, 0.0, None)
        G_rear = np.clip(G_beam_rear + G_diff_rear.values + G_gnd_rear, 0.0, None)
        G_total = G_front + G_rear

        with np.errstate(divide="ignore", invalid="ignore"):
            bifacial_gain = np.where(G_front > 1e-6, G_rear / G_front, 0.0)
            bifacial_gain = np.nan_to_num(bifacial_gain, nan=0.0, posinf=0.0, neginf=0.0)

        return pd.DataFrame(
            {
                "solar_zenith": solar_zenith.values,
                "solar_azimuth": solar_azimuth.values,
                "solar_elevation": solar_elevation.values,
                "AOI_front": AOI_front.values,
                "AOI_rear": AOI_rear.values,
                "G_beam_front": G_beam_front,
                "G_diff_front": G_diff_front.values,
                "G_gnd_front": G_gnd_front,
                "G_front": G_front,
                "G_beam_rear": G_beam_rear,
                "G_diff_rear": G_diff_rear.values,
                "G_gnd_rear": G_gnd_rear,
                "G_rear": G_rear,
                "G_total": G_total,
                "bifacial_gain": bifacial_gain,
                "albedo_used": albedo_vals,
                "ground_shading_fraction": ground_shade_frac,
            },
            index=weather_df.index,
        )

    def simulate_reference_tilted(self, weather_df: pd.DataFrame, tilt: float = 35.0) -> pd.DataFrame:
        """Fixed-tilt south-facing reference surface for LER denominator."""
        cols = {c.lower(): c for c in weather_df.columns}
        ghi = weather_df[cols["ghi"]].astype(float)
        dni = weather_df[cols["dni"]].astype(float)
        dhi = weather_df[cols["dhi"]].astype(float)

        df_sp = self.solar_position_calc.calculate(
            weather_df,
            latitude=self.site_config.latitude,
            longitude=self.site_config.longitude,
            altitude=getattr(self.site_config, "altitude", 0.0),
            timezone=getattr(self.site_config, "timezone", "UTC"),
        )
        solar_zenith = df_sp["apparent_zenith"]
        solar_azimuth = df_sp["azimuth"]
        dni_extra = self.solar_position_calc.get_extraterrestrial(weather_df.index)
        airmass_rel = atmosphere.get_relative_airmass(solar_zenith)
        pressure = atmosphere.alt2pres(getattr(self.site_config, "altitude", 0.0))
        airmass_abs = atmosphere.get_absolute_airmass(airmass_rel, pressure)

        surface_azimuth = getattr(self.apv_config, "reference_surface_azimuth", 180.0)
        albedo = self.apv_config.albedo

        total = irradiance.get_total_irradiance(
            surface_tilt=tilt,
            surface_azimuth=surface_azimuth,
            solar_zenith=solar_zenith,
            solar_azimuth=solar_azimuth,
            dni=dni,
            ghi=ghi,
            dhi=dhi,
            dni_extra=dni_extra,
            airmass=airmass_abs,
            albedo=albedo,
            model="perez",
        )

        result = pd.DataFrame(index=weather_df.index)
        result["G_poa"] = total["poa_global"].clip(lower=0.0)
        result["poa_direct"] = total["poa_direct"].clip(lower=0.0)
        result["poa_diffuse"] = total["poa_diffuse"].clip(lower=0.0)
        result["poa_ground_diffuse"] = total["poa_ground_diffuse"].clip(lower=0.0)
        result["poa_sky_diffuse"] = total["poa_sky_diffuse"].clip(lower=0.0)
        result["solar_zenith"] = solar_zenith.values
        result["solar_azimuth"] = solar_azimuth.values
        return result


# ============================================================================= #
# DEMO / SELF-TEST
# ============================================================================= #
if __name__ == "__main__":
    from dataclasses import dataclass

    @dataclass
    class _DemoSiteConfig:
        latitude: float = 48.7665
        longitude: float = 11.4257
        altitude: float = 365.0
        timezone: str = "Europe/Berlin"

    @dataclass
    class _DemoAPVConfig:
        albedo: float = 0.20
        surface_azimuth: float = 90.0
        reference_surface_azimuth: float = 180.0

    @dataclass
    class _DemoIGFPCConfig:
        module_height: float = 2.0
        row_spacing: float = 6.0
        hub_height: float = 1.5
        n_ground_segments: int = 100

    site = _DemoSiteConfig()
    times = pd.date_range("2026-06-21 00:00", "2026-06-21 23:00", freq="1h", tz=site.timezone)
    solpos_demo = solarposition.get_solarposition(times, site.latitude, site.longitude, altitude=site.altitude)
    clearsky = pvlib.location.Location(
        site.latitude, site.longitude, tz=site.timezone, altitude=site.altitude
    ).get_clearsky(times, model="ineichen")

    weather = pd.DataFrame(
        {"ghi": clearsky["ghi"], "dni": clearsky["dni"], "dhi": clearsky["dhi"], "temp_air": 20.0},
        index=times,
    )

    model = BifacialVerticalIrradiance(
        site_config=site, apv_config=_DemoAPVConfig(), collector_config=_DemoIGFPCConfig()
    )

    print("Static geometric view factors:")
    print(f"  F_sky,front  = {model.vf_sky_front:.4f}")
    print(f"  F_sky,rear   = {model.vf_sky_rear:.4f}")
    print(f"  F_ground,front = {model.vf_ground_front:.4f}")
    print(f"  F_ground,rear  = {model.vf_ground_rear:.4f}")

    results = model.simulate(weather)
    daily_totals = results[["G_front", "G_rear", "G_total"]].sum()
    print("\nDaily insolation totals [Wh/m^2]:")
    print(daily_totals)
    print(f"\nMean daytime bifacial gain: {results.loc[results['G_front'] > 1, 'bifacial_gain'].mean():.3f}")

    ref = model.simulate_reference_tilted(weather, tilt=35.0)
    print(f"Reference tilted (35 deg) daily insolation: {ref['G_poa'].sum():.1f} Wh/m^2")
