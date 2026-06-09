"""
CMIP6 scenario presets for SAVAR forcing.

Each preset populates the `forcing_dict` that SAVAR consumes with values chosen
to qualitatively reproduce a CMIP6 scenario's CO2 and aerosol trajectory. Time
keys are stored as fractions of `time_len` (unit-independent) and converted to
absolute steps at expansion time.

Amplitudes are anchored so the SSP5-8.5 2100 endpoint equals 1.0, using ppm
ratios (preindustrial 280 ppm -> SSP5-8.5 2100 ~1135 ppm). Historical end-of-2014
is ~0.14. The user-facing ``scenario_amplitude_scale`` multiplier rescales all
amplitudes uniformly so users can match pre-existing amplitude conventions.

What is approximated:
- Relative scenario ordering (ssp585 > ssp370 > ssp245 > ssp126 > ssp119).
- Historical 1850-2014 rise (shared across all SSPs).
- Mid-century peak and slow decline for low-mitigation SSPs (1.9, 2.6).
- Aerosol peak timing (~1980 globally) with scenario-specific decline rates.

What is NOT approximated:
- CH4, N2O, halocarbons (~25% of well-mixed GHG forcing).
- Land-use change, ozone, solar variability, volcanic aerosols.
- Scenario-specific regional aerosol pattern shifts (templates stay fixed).
"""

from copy import deepcopy
from typing import Optional

from climatem.utils import get_logger

logger = get_logger(__name__)


# Fractions on a 1850-2100 axis: 2014 ~ 0.656, 1900 ~ 0.20, 1980 ~ 0.52, 2050 ~ 0.80, 2060 ~ 0.84.
# Amplitudes anchored so SSP5-8.5 2100 endpoint = 1.0.
CMIP_SCENARIOS = {
    "piControl": {
        "meta": {"calendar": {"start_year": 1850, "end_year": 2100}, "notes": "Preindustrial control; no forcing."},
        "co2": {
            "f_1": 0.0,
            "f_time_1_frac": 0.0,
            "f_2": 0.0,
            "f_time_2_frac": 1.0,
            "ramp_type": "linear",
        },
        "aerosol": {
            "aerosol_scale": 0.0,
            "aerosol_spatial_contrast": 1.05,
            "aerosol_ramp_up_time_frac": 0.0,
            "aerosol_peak_time_frac": 0.5,
            "aerosol_decline_time_frac": 1.0,
            "aerosol_timing_stagger": 0.3,
        },
    },
    "historical": {
        "meta": {"calendar": {"start_year": 1850, "end_year": 2014}, "notes": "CMIP6 historical."},
        "co2": {
            "f_1": 0.0,
            "f_time_1_frac": 0.0,
            "f_2": 0.14,
            "f_time_2_frac": 1.0,
            "ramp_type": "exponential",
        },
        "aerosol": {
            "aerosol_scale": 1.0,
            "aerosol_spatial_contrast": 1.05,
            "aerosol_ramp_up_time_frac": 0.30,  # ~1900
            "aerosol_peak_time_frac": 0.79,  # ~1980 on 1850-2014 axis
            "aerosol_decline_time_frac": 1.0,
            "aerosol_timing_stagger": 0.3,
        },
    },
    "ssp119": {
        "meta": {"calendar": {"start_year": 1850, "end_year": 2100}, "notes": "SSP1-1.9: peak-and-decline."},
        "co2": {
            "f_1": 0.0,
            "f_time_1_frac": 0.0,
            "f_2": 0.19,  # peak ~2040-2050
            "f_time_2_frac": 0.80,
            "f_3": 0.13,  # 2100 back below historical end
            "f_time_3_frac": 1.0,
            "ramp_type": "exponential",
            "decline_ramp_type": "exponential",
        },
        "aerosol": {
            "aerosol_scale": 1.0,
            "aerosol_spatial_contrast": 1.05,
            "aerosol_ramp_up_time_frac": 0.20,
            "aerosol_peak_time_frac": 0.52,
            "aerosol_decline_time_frac": 0.80,  # fast decline (clean air)
            "aerosol_timing_stagger": 0.3,
        },
    },
    "ssp126": {
        "meta": {"calendar": {"start_year": 1850, "end_year": 2100}, "notes": "SSP1-2.6: peak mid-century."},
        "co2": {
            "f_1": 0.0,
            "f_time_1_frac": 0.0,
            "f_2": 0.21,  # peak ~2060
            "f_time_2_frac": 0.84,
            "f_3": 0.19,  # slight decline to 2100
            "f_time_3_frac": 1.0,
            "ramp_type": "exponential",
            "decline_ramp_type": "exponential",
        },
        "aerosol": {
            "aerosol_scale": 1.0,
            "aerosol_spatial_contrast": 1.05,
            "aerosol_ramp_up_time_frac": 0.20,
            "aerosol_peak_time_frac": 0.52,
            "aerosol_decline_time_frac": 0.85,
            "aerosol_timing_stagger": 0.3,
        },
    },
    "ssp245": {
        "meta": {"calendar": {"start_year": 1850, "end_year": 2100}, "notes": "SSP2-4.5: middle of the road."},
        "co2": {
            "f_1": 0.0,
            "f_time_1_frac": 0.0,
            "f_2": 0.14,  # historical end 2014
            "f_time_2_frac": 0.656,
            "f_3": 0.38,  # 2100 ~603 ppm
            "f_time_3_frac": 1.0,
            "ramp_type": "exponential",
            "decline_ramp_type": "linear",
        },
        "aerosol": {
            "aerosol_scale": 1.0,
            "aerosol_spatial_contrast": 1.05,
            "aerosol_ramp_up_time_frac": 0.20,
            "aerosol_peak_time_frac": 0.52,
            "aerosol_decline_time_frac": 0.88,
            "aerosol_timing_stagger": 0.3,
        },
    },
    "ssp370": {
        "meta": {
            "calendar": {"start_year": 1850, "end_year": 2100},
            "notes": "SSP3-7.0: high emissions, weaker air policy.",
        },
        "co2": {
            "f_1": 0.0,
            "f_time_1_frac": 0.0,
            "f_2": 0.14,
            "f_time_2_frac": 0.656,
            "f_3": 0.69,  # 2100 ~867 ppm
            "f_time_3_frac": 1.0,
            "ramp_type": "exponential",
            "decline_ramp_type": "quadratic",
        },
        "aerosol": {
            "aerosol_scale": 1.2,  # weaker air-quality policy -> higher aerosols
            "aerosol_spatial_contrast": 1.05,
            "aerosol_ramp_up_time_frac": 0.20,
            "aerosol_peak_time_frac": 0.52,
            "aerosol_decline_time_frac": 1.0,  # slow decline through 2100
            "aerosol_timing_stagger": 0.3,
        },
    },
    "ssp585": {
        "meta": {"calendar": {"start_year": 1850, "end_year": 2100}, "notes": "SSP5-8.5: very high fossil-fuel."},
        "co2": {
            "f_1": 0.0,
            "f_time_1_frac": 0.0,
            "f_2": 0.14,
            "f_time_2_frac": 0.656,
            "f_3": 1.0,  # 2100 ~1135 ppm (reference anchor)
            "f_time_3_frac": 1.0,
            "ramp_type": "exponential",
            "decline_ramp_type": "exponential",
        },
        "aerosol": {
            "aerosol_scale": 1.0,
            "aerosol_spatial_contrast": 1.05,
            "aerosol_ramp_up_time_frac": 0.20,
            "aerosol_peak_time_frac": 0.52,
            "aerosol_decline_time_frac": 0.92,
            "aerosol_timing_stagger": 0.3,
        },
    },
}


_CO2_AMPLITUDE_KEYS = ("f_1", "f_2", "f_3")
_CO2_TIME_FRAC_KEYS = ("f_time_1_frac", "f_time_2_frac", "f_time_3_frac")
_AEROSOL_TIME_FRAC_KEYS = ("aerosol_ramp_up_time_frac", "aerosol_peak_time_frac", "aerosol_decline_time_frac")


def available_scenarios() -> list:
    return sorted(CMIP_SCENARIOS.keys())


def expand_scenario_preset(
    scenario: str,
    time_len: int,
    amplitude_scale: float = 1.0,
    overrides: Optional[dict] = None,
) -> dict:
    """
    Expand a scenario preset into a flat ``forcing_dict``-ready dict.

    Fractional time keys (``*_frac``) are converted to absolute step indices via
    ``round(frac * time_len)``. CO2 amplitudes (``f_1``, ``f_2``, ``f_3``) and
    ``aerosol_scale`` are multiplied by ``amplitude_scale``. Preset keys that are
    absent (e.g. ``f_3`` for ``historical`` / ``piControl``) stay absent in the
    output so SAVAR's 2-waypoint path is used.

    ``overrides`` (if provided) shallow-replaces keys on the expanded dict with
    raw absolute values; they are NOT re-multiplied by ``amplitude_scale``.

    Raises
    ------
    ValueError
        If ``scenario`` is unknown, or if resulting time ordering is invalid.
    """
    if scenario not in CMIP_SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Available: {available_scenarios()}")
    if time_len <= 0:
        raise ValueError(f"time_len must be positive, got {time_len}")

    preset = deepcopy(CMIP_SCENARIOS[scenario])
    out: dict = {}

    co2 = preset["co2"]
    for key in _CO2_AMPLITUDE_KEYS:
        if key in co2:
            out[key] = float(co2[key]) * float(amplitude_scale)
    for frac_key in _CO2_TIME_FRAC_KEYS:
        if frac_key in co2:
            abs_key = frac_key[: -len("_frac")]
            out[abs_key] = int(round(float(co2[frac_key]) * time_len))
    if "ramp_type" in co2:
        out["ramp_type"] = co2["ramp_type"]
    if "decline_ramp_type" in co2:
        out["decline_ramp_type"] = co2["decline_ramp_type"]

    aer = preset["aerosol"]
    if "aerosol_scale" in aer:
        out["aerosol_scale"] = float(aer["aerosol_scale"]) * float(amplitude_scale)
    if "aerosol_spatial_contrast" in aer:
        out["aerosol_spatial_contrast"] = float(aer["aerosol_spatial_contrast"])
    for frac_key in _AEROSOL_TIME_FRAC_KEYS:
        if frac_key in aer:
            abs_key = frac_key[: -len("_frac")]
            out[abs_key] = int(round(float(aer[frac_key]) * time_len))
    if "aerosol_timing_stagger" in aer:
        out["aerosol_timing_stagger"] = float(aer["aerosol_timing_stagger"])

    if overrides:
        out.update(overrides)

    _validate_forcing_dict(out, time_len, scenario)
    logger.info(
        f"Scenario '{scenario}' expanded for time_len={time_len}, amplitude_scale={amplitude_scale}: "
        f"f_1={out.get('f_1')}, f_2={out.get('f_2')}, f_3={out.get('f_3')}, "
        f"f_time_1={out.get('f_time_1')}, f_time_2={out.get('f_time_2')}, f_time_3={out.get('f_time_3')}, "
        f"aerosol_scale={out.get('aerosol_scale')}"
    )
    return out


def _validate_forcing_dict(d: dict, time_len: int, scenario: str) -> None:
    t1 = d.get("f_time_1")
    t2 = d.get("f_time_2")
    t3 = d.get("f_time_3")
    if t1 is not None and t2 is not None and not (0 <= t1 <= t2 <= time_len):
        raise ValueError(
            f"Scenario '{scenario}': invalid CO2 waypoint ordering "
            f"f_time_1={t1}, f_time_2={t2}, time_len={time_len}"
        )
    if t3 is not None and not (t2 <= t3 <= time_len):
        raise ValueError(
            f"Scenario '{scenario}': invalid CO2 waypoint ordering "
            f"f_time_2={t2}, f_time_3={t3}, time_len={time_len}"
        )
