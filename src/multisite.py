"""
Runs the same system at several European sites and compares the results.

This is a comparison between model runs, not a validation against measurements.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

PathLike = Union[str, Path]


# ============================================================================= #
# MULTI-SITE COMPARISON
# ============================================================================= #

def plot_multisite_comparison(
    multisite_df: pd.DataFrame,
    save_path: Optional[PathLike] = None,
) -> Figure:
    """Publication-quality comparison figure across European sites."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)

    x = np.arange(len(multisite_df))
    width = 0.25
    sites = multisite_df["site_name"].tolist()

    ax1.bar(x - width, multisite_df["annual_ghi_kWh_m2"], width, label="Annual GHI", color="#757575")
    ax1.bar(x, multisite_df["annual_front_irr_kWh_m2"], width, label="Front POA", color="#1976D2")
    ax1.bar(x + width, multisite_df["annual_rear_irr_kWh_m2"], width, label="Rear POA", color="#FF8F00")
    ax1.set_xticks(x)
    ax1.set_xticklabels(sites, rotation=10)
    ax1.set_ylabel("Annual Irradiance [kWh/m²]")
    ax1.set_title("Annual Irradiance across European Climates")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.bar(x - width/2, multisite_df["annual_bifacial_thermal_kWh_m2"], width, label="Bifacial Thermal Yield [kWh/m²]", color="#2E7D32")
    ax2.bar(x + width/2, multisite_df["annual_monofacial_thermal_kWh_m2"], width, label="Monofacial Thermal Yield [kWh/m²]", color="#9E9E9E")
    ax2.set_xticks(x)
    ax2.set_xticklabels(sites, rotation=10)
    ax2.set_ylabel("Thermal Yield [kWh/m²]")
    ax2.set_title("Thermal Yield and Bifacial Gain across Sites")

    ax2_r = ax2.twinx()
    ax2_r.plot(x, multisite_df["LER"], color="#D32F2F", marker="o", linewidth=2.0, markersize=8, label="LER [-]")
    ax2_r.set_ylabel("Land Equivalent Ratio, LER [-]", color="#D32F2F")
    ax2_r.tick_params(axis="y", labelcolor="#D32F2F")
    ax2_r.set_ylim(0.8, 1.6)

    handles1, labels1 = ax2.get_legend_handles_labels()
    handles2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(handles1 + handles2, labels1 + labels2, loc="upper left")
    ax2.grid(alpha=0.3)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def run_multisite_comparison(
    sites: Optional[Sequence[Any]] = None,
    output_dir: PathLike = "results/multisite",
) -> pd.DataFrame:
    """Run full APV-T simulation across European climatic zones."""
    from utils import load_pvgis_tmy
    from config import INGOLSTADT, BELGIUM, SWEDEN, IGFPCConfig, APVConfig, ThermalOperatingConfig, CropConfig, MONTHLY_ALBEDO_INGOLSTADT, MONTHLY_ALBEDO_SWEDEN
    from simulation import APVTSimulation
    from economic_model import calculate_lcoe, EconomicConfig

    if sites is None:
        sites = [INGOLSTADT, BELGIUM, SWEDEN]

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    econ_config = EconomicConfig()

    rows = []
    print("\n" + "=" * 70)
    print("MULTI-SITE COMPARISON")
    print("=" * 70)

    for site in sites:
        if not site.tmy_file.exists():
            print(f"  ⚠️ TMY file missing for {site.name}: {site.tmy_file}")
            continue

        print(f"  Simulating {site.name} ({site.latitude:.2f}°N, {site.longitude:.2f}°E)...")
        weather = load_pvgis_tmy(str(site.tmy_file))

        monthly_alb = MONTHLY_ALBEDO_SWEDEN if "Sweden" in site.name else MONTHLY_ALBEDO_INGOLSTADT

        sim = APVTSimulation(
            site_config=site,
            apv_config=APVConfig(surface_azimuth=90.0),
            collector_config=IGFPCConfig(),
            thermal_config=ThermalOperatingConfig(),
            crop_config=CropConfig(),
            monthly_albedo=monthly_alb,
        )
        res = sim.run(weather)
        kpis = res.to_dict()

        bifi_yield = kpis.get("annual_thermal_yield_bifacial_kWh_per_m2", 0.0)
        lcoe_val = calculate_lcoe(bifi_yield, econ_config)

        rows.append({
            "site_name": site.name,
            "latitude_deg": site.latitude,
            "longitude_deg": site.longitude,
            "annual_ghi_kWh_m2": kpis.get("annual_ghi_kWh_per_m2", 0.0),
            "annual_front_irr_kWh_m2": kpis.get("annual_front_irradiance_kWh_per_m2", 0.0),
            "annual_rear_irr_kWh_m2": kpis.get("annual_rear_irradiance_kWh_per_m2", 0.0),
            "bifacial_irr_gain_pct": kpis.get("bifacial_irradiance_gain_pct", 0.0),
            "annual_bifacial_thermal_kWh_m2": bifi_yield,
            "annual_monofacial_thermal_kWh_m2": kpis.get("annual_thermal_yield_monofacial_kWh_per_m2", 0.0),
            "bifacial_thermal_gain_pct": kpis.get("bifacial_thermal_gain_pct", 0.0),
            "reference_tilted_thermal_kWh_m2": kpis.get("reference_thermal_yield_kWh_per_m2", 0.0),
            "estimated_crop_yield_t_ha": kpis.get("estimated_crop_yield_t_per_ha", 0.0),
            "LER": kpis.get("LER", 0.0),
            "lcoe_eur_kWh": lcoe_val,
        })

    if not rows:
        print("  No weather files found, so no sites were compared.")
        return pd.DataFrame()

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_dir / "multisite_summary.csv", index=False)

    fig = plot_multisite_comparison(summary_df, save_path=out_dir / "multisite_comparison.png")
    plt.close(fig)

    print("\n" + "=" * 70)
    print("MULTI-SITE SUMMARY TABLE")
    print("=" * 70)
    disp_cols = ["site_name", "annual_ghi_kWh_m2", "annual_front_irr_kWh_m2", "annual_rear_irr_kWh_m2", "bifacial_irr_gain_pct", "annual_bifacial_thermal_kWh_m2", "bifacial_thermal_gain_pct", "LER", "lcoe_eur_kWh"]
    print(summary_df[disp_cols].round(2).to_string(index=False))

    return summary_df
