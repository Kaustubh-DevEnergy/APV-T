"""
Integration test: runs every part of the model once.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from pathlib import Path
import time

print("=" * 70)
print("APV-T INTEGRATION TEST")
print("=" * 70)

# Test 1: Imports
print("\n[1/5] Testing imports...")
try:
    from utils import load_pvgis_tmy
    from config import INGOLSTADT, IGFPCConfig, APVConfig, ThermalOperatingConfig, CropConfig, MONTHLY_ALBEDO_INGOLSTADT
    from simulation import APVTSimulation, summarize_design_window, print_design_window
    from parametric_study import ParametricAnalysis
    from thermal_model import IGFPCThermalModel
    from economic_model import calculate_lcoe, calculate_npv
    import multisite
    import plotting
    print("  ✅ All imports successful")
except ImportError as e:
    print(f"  ❌ Import failed: {e}")
    sys.exit(1)

# Test 2: Load weather
print("\n[2/5] Loading weather data...")
weather = load_pvgis_tmy(INGOLSTADT.tmy_file)
print(f"  ✅ Loaded {len(weather)} records")

# Test 3: Run simulation
print("\n[3/5] Running base simulation...")
t0 = time.time()
sim = APVTSimulation(
    site_config=INGOLSTADT,
    apv_config=APVConfig(surface_azimuth=90.0),
    collector_config=IGFPCConfig(),
    thermal_config=ThermalOperatingConfig(),
    crop_config=CropConfig(),
    monthly_albedo=MONTHLY_ALBEDO_INGOLSTADT,
)
result = sim.run(weather)
print(f"  ✅ Simulation complete ({time.time()-t0:.1f}s)")
print(f"     LER: {result.LER:.3f}")

# Test 4: Parametric study (subset)
print("\n[4/5] Testing parametric sweeps...")
t0 = time.time()
analysis = ParametricAnalysis(
    site_config=INGOLSTADT,
    base_collector_config=IGFPCConfig(),
    base_apv_config=APVConfig(surface_azimuth=90.0),
    base_thermal_config=ThermalOperatingConfig(),
    base_crop_config=CropConfig(),
    weather_df=weather,
    monthly_albedo=MONTHLY_ALBEDO_INGOLSTADT,
)
param_results = analysis.full_study()
print(f"  ✅ Parametric study complete ({time.time()-t0:.1f}s)")

# Test 5: Design window
print("\n[5/5] Testing design window summary...")
design_window = summarize_design_window(
    param_results,
    ler_min=1.1,
    crop_yield_min=4.0,
    thermal_yield_min=200.0,
)
print(f"  ✅ Design window generated")
print(f"     Viable: {design_window['viable_configurations']}/{design_window['total_configurations_tested']}")

# Final summary
print("\n" + "=" * 70)
print("TEST SUMMARY")
print("=" * 70)
print("✅ All parts of the model ran.")
print("   Run 'python src/main.py' for full analysis.")
