from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import pandas as pd

OUT = Path(__file__).with_name("dataset.csv")
rng = np.random.default_rng(20261228)
rows: list[dict] = []

# This is an illustrative synthetic dataset for UI/model prototyping only.
# It is NOT experimental data and must never be presented as measured Ecoflux performance.
start_date = pd.Timestamp("2026-12-08 08:00:00")
materials = ["Zéolite 13X", "Charbon actif"]

for i in range(20):
    material = materials[i % 2]
    mass_g = float(rng.uniform(82, 118))
    inlet_pct = float(rng.uniform(8.0, 14.0))
    flow = float(rng.uniform(2.8, 6.2))
    temp_base = float(rng.uniform(22.0, 36.0))
    humidity = float(rng.uniform(15.0, 68.0))
    pressure = float(rng.uniform(100.0, 124.0))

    base_breakthrough = 92.0 if material == "Zéolite 13X" else 67.0
    humidity_sensitivity = 0.0105 if material == "Zéolite 13X" else 0.0045
    tb = (
        base_breakthrough
        * (mass_g / 100.0) ** 0.85
        * (4.5 / flow) ** 0.58
        * (12.0 / inlet_pct) ** 0.48
        * math.exp(-0.008 * (temp_base - 25.0))
        * math.exp(-humidity_sensitivity * (humidity - 25.0))
        * (pressure / 101.3) ** 0.32
        * float(rng.uniform(0.94, 1.06))
    )
    tb = float(np.clip(tb, 28.0, 150.0))
    recovery_efficiency = float(rng.uniform(0.68, 0.86) if material == "Zéolite 13X" else rng.uniform(0.62, 0.82))
    regen_energy_wh = float((33.0 if material == "Zéolite 13X" else 27.0) * (mass_g / 100.0) * rng.uniform(0.9, 1.15))

    # Observe the complete rise through the breakthrough region.
    duration = int(math.ceil(tb + 34.0))
    times = np.arange(0, duration + 1, 2, dtype=float)
    dt_min = 2.0
    cumulative_captured_g = 0.0
    slope = float(rng.uniform(0.105, 0.145))
    # At t = tb, the normalized outlet concentration is close to 10% of inlet.
    logistic_center = tb + 2.197224577 / slope

    experiment_id = f"EXP-{i + 1:03d}"
    cycle_start = start_date + pd.Timedelta(days=i)

    for step, elapsed in enumerate(times):
        sigmoid = 1.0 / (1.0 + math.exp(-slope * (elapsed - logistic_center)))
        ratio = 0.008 + 0.992 * sigmoid
        ratio += float(rng.normal(0.0, 0.0035))
        ratio = float(np.clip(ratio, 0.003, 0.995))

        cin = inlet_pct + float(rng.normal(0.0, 0.035))
        cout = max(0.0, cin * ratio + float(rng.normal(0.0, 0.008)))
        cout = min(cout, cin)
        ratio_measured = cout / max(cin, 0.001)
        capture_eff = (cin - cout) / max(cin, 0.001) * 100.0

        temp = temp_base + 1.7 * (1.0 - math.exp(-elapsed / 30.0)) + float(rng.normal(0.0, 0.12))
        rh = float(np.clip(humidity + rng.normal(0.0, 0.45), 5, 90))
        flow_measured = max(0.1, flow + float(rng.normal(0.0, flow * 0.006)))
        pressure_measured = pressure + float(rng.normal(0.0, 0.16))
        delta_p = 0.055 + 0.032 * (flow_measured / 4.5) ** 1.55 + 0.00035 * elapsed + float(rng.normal(0.0, 0.0025))
        delta_p = max(0.01, delta_p)

        # Approximate CO2 mass captured using ideal-gas molar volume at room conditions.
        molar_volume_l_per_mol = 24.45
        mass_captured_g_min = (
            flow_measured
            * (cin - cout) / 100.0
            / molar_volume_l_per_mol
            * 44.01
        )
        if step > 0:
            cumulative_captured_g += mass_captured_g_min * dt_min

        ts = cycle_start + pd.Timedelta(minutes=float(elapsed))
        rows.append(
            {
                "timestamp": ts.isoformat(sep=" "),
                "experiment_id": experiment_id,
                "adsorbent": material,
                "elapsed_min": round(float(elapsed), 2),
                "inlet_co2_pct": round(float(cin), 4),
                "outlet_co2_pct": round(float(cout), 4),
                "breakthrough_ratio": round(float(ratio_measured), 5),
                "capture_efficiency_pct": round(float(capture_eff), 3),
                "temperature_c": round(float(temp), 3),
                "relative_humidity_pct": round(float(rh), 3),
                "pressure_kpa": round(float(pressure_measured), 3),
                "delta_pressure_kpa": round(float(delta_p), 4),
                "flow_l_min": round(float(flow_measured), 4),
                "adsorbent_mass_g": round(mass_g, 3),
                "breakthrough_time_min": round(tb, 3),
                "remaining_time_min": round(max(tb - elapsed, 0.0), 3),
                "breakthrough_flag": int(ratio_measured >= 0.10),
                "co2_captured_g_cumulative": round(float(cumulative_captured_g), 5),
                "recovery_efficiency_pct": round(recovery_efficiency * 100.0, 3),
                "regeneration_energy_wh_cycle": round(regen_energy_wh, 3),
                "data_origin": "SIMULATED",
            }
        )

frame = pd.DataFrame(rows)
frame.to_csv(OUT, index=False, encoding="utf-8")
print(f"Created {OUT} with {len(frame)} rows and {frame['experiment_id'].nunique()} experiments.")
