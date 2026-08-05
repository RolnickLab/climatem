# Here we try to modify the climate_data_loader so that we can use data from multiple ensemble members of a climate model, and indeed across climate models.

import os
from typing import Optional

import numpy as np
import torch

from climatem.constants import AVAILABLE_MODELS_FIRETYPE, OPENBURNING_MODEL_MAPPING

# import relevant data loading modules
from climatem.data_loader.climate_datamodule import ClimateDataModule
from climatem.data_loader.cmip6_dataset import CMIP6Dataset
from climatem.data_loader.era5_dataset import ERA5Dataset
from climatem.data_loader.input4mip_dataset import Input4MipsDataset
from climatem.data_loader.savar_dataset import SavarDataset


class CausalDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        x,
        y,
        co2_forcing=None,
        aerosol_forcing=None,
        gt_co2_latent=None,
        gt_aerosol_latent=None,
        gt_precip=None,
        # v2: Temperature inputs (dual-channel encoder + Temp decoder supervision)
        gt_temp_x=None,  # (n_samples, tau, lat*lon) — encoder-input window for Temp
        gt_temp_y=None,  # (n_samples, future, lat*lon) — decoder target sequence
        gt_temp_target=None,  # (n_samples, lat*lon) — target-timestep only (scalar per sample)
    ):
        self.x = x
        self.y = y
        self.co2_forcing = co2_forcing
        self.aerosol_forcing = aerosol_forcing
        self.gt_co2_latent = gt_co2_latent
        self.gt_aerosol_latent = gt_aerosol_latent
        # Phase 3: per-sample pr ground truth at the target timestep (lag=0).
        self.gt_precip = gt_precip
        # v2: temperature ground truth
        self.gt_temp_x = gt_temp_x
        self.gt_temp_y = gt_temp_y
        self.gt_temp_target = gt_temp_target

    def __getitem__(self, index: int):
        """
        Return batch as dictionary if forcings are available, otherwise as tuple.

        Returns:
            dict: {'x': x, 'y': y, 'co2_forcing': co2, 'aerosol_forcing': aerosol,
                   'gt_co2_latent': gt_co2, 'gt_aerosol_latent': gt_aerosol,
                   'gt_precip': pr at target time,
                   'gt_temp_x': encoder-input Temp window,
                   'gt_temp_y': decoder-target Temp sequence,
                   'gt_temp_target': Temp at target time} if forcings present
            tuple: (x, y) if forcings not present
        """
        # Return dict when ANY optional GT field is populated — not just when
        # forcings are on. Otherwise SAVAR runs with is_forced=False silently
        # drop gt_precip / gt_temp_target and the model never sees them (which
        # manifests as precip_recons=0.0 in training and "tuple batch has no
        # gt_temp" in the plotters).
        has_any_extra = any(
            arr is not None
            for arr in (
                self.co2_forcing,
                self.aerosol_forcing,
                self.gt_co2_latent,
                self.gt_aerosol_latent,
                self.gt_precip,
                self.gt_temp_x,
                self.gt_temp_y,
                self.gt_temp_target,
            )
        )
        if not has_any_extra:
            return self.x[index], self.y[index]

        result = {"x": self.x[index], "y": self.y[index]}
        if self.co2_forcing is not None:
            result["co2_forcing"] = self.co2_forcing[index]
        if self.aerosol_forcing is not None:
            result["aerosol_forcing"] = self.aerosol_forcing[index]
        if self.gt_co2_latent is not None:
            result["gt_co2_latent"] = self.gt_co2_latent[index]
        if self.gt_aerosol_latent is not None:
            result["gt_aerosol_latent"] = self.gt_aerosol_latent[index]
        if self.gt_precip is not None:
            result["gt_precip"] = self.gt_precip[index]
        if self.gt_temp_x is not None:
            result["gt_temp_x"] = self.gt_temp_x[index]
        if self.gt_temp_y is not None:
            result["gt_temp_y"] = self.gt_temp_y[index]
        if self.gt_temp_target is not None:
            result["gt_temp_target"] = self.gt_temp_target[index]
        return result

    def __len__(self):
        return len(self.x)


class CausalClimateDataModule(ClimateDataModule):
    """
    This class inherits from the ClimateDataModule class and uses the same initialization parameters.

    The setup method is overwritten and performs data preprocessing for causal discovery models.
    """

    def __init__(self, tau=5, future_timesteps=1, num_months_aggregated=1, train_val_interval_length=100, **kwargs):
        super().__init__(**kwargs)

        # kwargs are initialized as self.hparams by the Lightning module
        # WHat is this line? We cannot have different test vs train models
        # self.hparams.test_models = None if self.hparams.test_models else self.hparams.train_models
        self.hparams.test_models = self.hparams.train_models
        self.tau = tau
        self.future_timesteps = future_timesteps
        self.num_months_aggregated = num_months_aggregated
        self.train_val_interval_length = train_val_interval_length
        self.shuffle_train = False  # need to keep order for causal train / val splits
        self.savar_name = None

    @staticmethod
    def years_to_list(years_str):
        """Convert years input to list of years."""
        if years_str is None:
            return []
        elif isinstance(years_str, int):
            return [years_str]
        elif isinstance(years_str, str):
            print(years_str)
            if len(years_str) != 9:
                raise ValueError("Years string must be in the format xxxx-yyyy (eg. 2015-2100).")

            years = years_str.split("-")
            min_year, max_year = int(years[0]), int(years[1])
            return np.arange(min_year, max_year + 1)
        else:
            raise ValueError(f"years_str must be int, str, or None, not {type(years_str)}")

    def setup(self, stage: Optional[str] = None):
        if stage in ["fit", "validate", None]:
            openburning_specs = (
                OPENBURNING_MODEL_MAPPING[self.hparams.train_models]
                if self.hparams.train_models in AVAILABLE_MODELS_FIRETYPE
                else OPENBURNING_MODEL_MAPPING["other"]
            )

            train_years = self.years_to_list(self.hparams.train_years)
            train_historical_years = self.years_to_list(self.hparams.train_historical_years)

            os.makedirs(self.hparams.output_save_dir, exist_ok=True)
            # Here add an option for SAVAR dataset
            # TODO: propagate "reload argument here"
            # TODO: make sure all arguments are propagated i.e. seasonality_removal, output_save_dir
            if "savar" in self.hparams.in_var_ids:
                train_val_input4mips = SavarDataset(
                    # Make sure these arguments are propagated
                    output_save_dir=self.hparams.output_save_dir,
                    lat=self.hparams.lat,
                    lon=self.hparams.lon,
                    tau=self.tau,
                    global_normalization=self.hparams.global_normalization,
                    seasonality_removal=self.hparams.seasonality_removal,
                    reload_climate_set_data=self.hparams.reload_climate_set_data,
                    time_len=self.hparams.time_len,
                    comp_size=self.hparams.comp_size,
                    noise_val=self.hparams.noise_val,
                    n_per_col=self.hparams.n_per_col,
                    difficulty=self.hparams.difficulty,
                    seasonality=self.hparams.seasonality,
                    periods=self.hparams.periods,
                    amplitudes=self.hparams.amplitudes,
                    phases=self.hparams.phases,
                    yearly_jitter_amp=self.hparams.yearly_jitter_amp,
                    yearly_jitter_phase=self.hparams.yearly_jitter_phase,
                    overlap=self.hparams.overlap,
                    is_forced=self.hparams.is_forced,
                    f_1=self.hparams.f_1,
                    f_2=self.hparams.f_2,
                    f_time_1=self.hparams.f_time_1,
                    f_time_2=self.hparams.f_time_2,
                    ramp_type=self.hparams.ramp_type,
                    linearity=self.hparams.linearity,
                    poly_degrees=self.hparams.poly_degrees,
                    plot_original_data=self.hparams.plot_original_data,
                    use_separate_forcings=self.hparams.use_separate_forcings,
                    forcing_amplification=self.hparams.forcing_amplification,
                    forcing_conditioning=self.hparams.forcing_conditioning,
                    aerosol_scale=self.hparams.aerosol_scale,
                    aerosol_spatial_contrast=self.hparams.aerosol_spatial_contrast,
                    aerosol_ramp_up_time=self.hparams.aerosol_ramp_up_time,
                    aerosol_peak_time=self.hparams.aerosol_peak_time,
                    aerosol_decline_time=self.hparams.aerosol_decline_time,
                    n_co2_latents=self.hparams.n_co2_latents,
                    n_aerosol_latents=self.hparams.n_aerosol_latents,
                    co2_effect_strength=self.hparams.co2_effect_strength,
                    aerosol_effect_strength=self.hparams.aerosol_effect_strength,
                    noise_ar1=self.hparams.noise_ar1,
                    noise_ar1_rho=self.hparams.noise_ar1_rho,
                    scenario=self.hparams.scenario,
                    scenario_overrides=self.hparams.scenario_overrides,
                    scenario_amplitude_scale=self.hparams.scenario_amplitude_scale,
                    aerosol_timing_stagger=self.hparams.aerosol_timing_stagger,
                    enable_precip=self.hparams.enable_precip,
                    # v2: read via getattr so older hparam bundles without these keys still work
                    enable_temp=getattr(self.hparams, "enable_temp", False),
                    n_temp_latents=getattr(self.hparams, "n_temp_latents", 3),
                    temp_slp_lag=getattr(self.hparams, "temp_slp_lag", 0),
                    temp_mode_offset_frac=getattr(self.hparams, "temp_mode_offset_frac", 0.5),
                    temp_slp_kernel_sigma=getattr(self.hparams, "temp_slp_kernel_sigma", 0.20),
                    temp_link_signed=getattr(self.hparams, "temp_link_signed", True),
                    temp_teleconnection_prob=getattr(self.hparams, "temp_teleconnection_prob", 0.10),
                    temp_mode_jitter_frac=getattr(self.hparams, "temp_mode_jitter_frac", 0.15),
                    temp_link_magnitude_range=getattr(self.hparams, "temp_link_magnitude_range", (0.25, 0.40)),
                    temp_grid_multiplier=getattr(self.hparams, "temp_grid_multiplier", 1),
                    slp_self_loop_lag=getattr(self.hparams, "slp_self_loop_lag", 1),
                    slp_persistence_range=getattr(self.hparams, "slp_persistence_range", (0.20, 0.60)),
                    precip_kernel_sigma=getattr(self.hparams, "precip_kernel_sigma", 0.18),
                    dual_channel=getattr(self.hparams, "dual_channel_encoder", False),
                    temp_ar_diag_range=getattr(self.hparams, "temp_ar_diag_range", (0.5, 0.8)),
                    temp_slp_effect_strength=getattr(self.hparams, "temp_slp_effect_strength", 0.4),
                    temp_co2_effect_strength=getattr(self.hparams, "temp_co2_effect_strength", 0.5),
                    temp_aerosol_effect_strength=getattr(self.hparams, "temp_aerosol_effect_strength", 0.3),
                    gamma_k_min=getattr(self.hparams, "gamma_k_min", 0.5),
                    gamma_shape_kernel_scale=getattr(self.hparams, "gamma_shape_kernel_scale", 5.0),
                    enable_slow_dynamics=getattr(self.hparams, "enable_slow_dynamics", False),
                    slow_drift_correlation_time=getattr(self.hparams, "slow_drift_correlation_time", 2000),
                    slow_drift_amplitude=getattr(self.hparams, "slow_drift_amplitude", 0.15),
                    slow_variance_amplitude=getattr(self.hparams, "slow_variance_amplitude", 0.3),
                )
                self.savar_name = train_val_input4mips.savar_name

            elif (
                "tas" in self.hparams.in_var_ids
                or "pr" in self.hparams.in_var_ids
                or "psl" in self.hparams.in_var_ids
                or "ts" in self.hparams.in_var_ids
            ):

                print(
                    f"Causal datamodule self.hparams.icosahedral_coordinates_path {self.hparams.icosahedral_coordinates_path}"
                )
                train_val_input4mips = CMIP6Dataset(
                    years=train_years,
                    historical_years=train_historical_years,
                    data_dir=self.hparams.data_dir,
                    climate_model=self.hparams.train_models,
                    num_ensembles=self.hparams.num_ensembles,
                    variables=self.hparams.in_var_ids,
                    scenarios=self.hparams.train_scenarios,
                    channels_last=self.hparams.channels_last,
                    openburning_specs=openburning_specs,
                    mode="train+val",
                    output_save_dir=self.hparams.output_save_dir,
                    lon=self.hparams.lon,
                    lat=self.hparams.lat,
                    icosahedral_coordinates_path=self.hparams.icosahedral_coordinates_path,
                    global_normalization=self.hparams.global_normalization,
                    seasonality_removal=self.hparams.seasonality_removal,
                    reload_climate_set_data=self.hparams.reload_climate_set_data,
                )
            elif "t2m" in self.hparams.in_var_ids:
                train_val_input4mips = ERA5Dataset(
                    years=train_years,
                    historical_years=train_historical_years,
                    data_dir=self.hparams.data_dir,
                    climate_model=self.hparams.train_models,
                    num_ensembles=self.hparams.num_ensembles,
                    variables=self.hparams.in_var_ids,
                    scenarios=self.hparams.train_scenarios,
                    channels_last=self.hparams.channels_last,
                    openburning_specs=openburning_specs,
                    mode="train+val",
                    output_save_dir=self.hparams.output_save_dir,
                    lon=self.hparams.lon,
                    lat=self.hparams.lat,
                    icosahedral_coordinates_path=self.hparams.icosahedral_coordinates_path,
                    global_normalization=self.hparams.global_normalization,
                    seasonality_removal=self.hparams.seasonality_removal,
                    reload_climate_set_data=self.hparams.reload_climate_set_data,
                )
            else:
                train_val_input4mips = Input4MipsDataset(
                    years=train_years,
                    historical_years=train_historical_years,
                    data_dir=self.hparams.data_dir,
                    variables=self.hparams.in_var_ids,
                    scenarios=self.hparams.train_scenarios,
                    channels_last=self.hparams.channels_last,
                    openburning_specs=openburning_specs,
                    mode="train+val",
                    output_save_dir=self.hparams.output_save_dir,
                    lon=self.hparams.lon,
                    lat=self.hparams.lat,
                    icosahedral_coordinates_path=self.hparams.icosahedral_coordinates_path,
                    global_normalization=self.hparams.global_normalization,
                    seasonality_removal=self.hparams.seasonality_removal,
                    reload_climate_set_data=self.hparams.reload_climate_set_data,
                )

            ratio_train = 1 - self.hparams.val_split

            train, val = train_val_input4mips.get_causal_data(
                tau=self.tau,
                future_timesteps=self.future_timesteps,
                channels_last=self.hparams.channels_last,
                num_vars=len(self.hparams.in_var_ids),
                num_scenarios=len(self.hparams.train_scenarios),
                num_ensembles=self.hparams.num_ensembles,
                num_years=len(train_years),
                ratio_train=ratio_train,
                num_months_aggregated=self.num_months_aggregated,
                interval_length=self.train_val_interval_length,
                mode="train+val",
            )
            if "savar" in self.hparams.in_var_ids:
                self.savar_gt_modes = train_val_input4mips.gt_modes
                self.savar_gt_noise = train_val_input4mips.gt_noise
                self.savar_gt_adj = train_val_input4mips.gt_adj
                self.forcing_indices = getattr(train_val_input4mips, "forcing_indices", None)
                # Store reference to SAVAR instance for later plotting
                self.savar = train_val_input4mips

            train_x, train_y = train
            train_x = train_x.reshape((train_x.shape[0], train_x.shape[1], train_x.shape[2], -1))
            # y must keep the variable axis separate from the spatial one — for d>1
            # the old (s0, s1, s2, -1) reshape merged (d, lat, lon) into one flat
            # axis, silently corrupting the target. This form is identical for d=1.
            train_y = train_y.reshape((train_y.shape[0], -1, train_x.shape[2], train_x.shape[3]))

            # Get forcing data if available (only for SAVAR with dual exogenous forcings)
            # For other datasets, getattr returns None and CausalDataset falls back to tuple mode
            co2_forcing_train = getattr(train_val_input4mips, "co2_forcing_train", None)
            aerosol_forcing_train = getattr(train_val_input4mips, "aerosol_forcing_train", None)
            co2_forcing_valid = getattr(train_val_input4mips, "co2_forcing_valid", None)
            aerosol_forcing_valid = getattr(train_val_input4mips, "aerosol_forcing_valid", None)

            # Get ground truth forcing latents if available (for SAVAR with forcing latent supervision)
            gt_co2_latent_train = getattr(train_val_input4mips, "gt_co2_latent_train", None)
            gt_aerosol_latent_train = getattr(train_val_input4mips, "gt_aerosol_latent_train", None)
            gt_co2_latent_valid = getattr(train_val_input4mips, "gt_co2_latent_valid", None)
            gt_aerosol_latent_valid = getattr(train_val_input4mips, "gt_aerosol_latent_valid", None)

            # Phase 3: precipitation targets + fixed W_P / GT link coeffs.
            gt_precip_train = getattr(train_val_input4mips, "gt_precip_train", None)
            gt_precip_valid = getattr(train_val_input4mips, "gt_precip_valid", None)
            self.precip_w = getattr(train_val_input4mips, "precip_w", None)
            self.gt_precip_link_coeffs = getattr(train_val_input4mips, "gt_precip_link_coeffs", None)

            # v2: temperature encoder-input + decoder-target sequences
            gt_temp_x_train = getattr(train_val_input4mips, "gt_temp_x_train", None)
            gt_temp_y_train = getattr(train_val_input4mips, "gt_temp_y_train", None)
            gt_temp_target_train = getattr(train_val_input4mips, "gt_temp_target_train", None)
            gt_temp_x_valid = getattr(train_val_input4mips, "gt_temp_x_valid", None)
            gt_temp_y_valid = getattr(train_val_input4mips, "gt_temp_y_valid", None)
            gt_temp_target_valid = getattr(train_val_input4mips, "gt_temp_target_valid", None)
            self.temp_w = getattr(train_val_input4mips, "temp_w", None)
            self.gt_temp_link_coeffs = getattr(train_val_input4mips, "gt_temp_link_coeffs", None)
            self.gt_gamma_shape_projector = getattr(train_val_input4mips, "gt_gamma_shape_projector", None)
            self.gt_temp_latent = getattr(train_val_input4mips, "gt_temp_latent", None)

            def _flatten_temp(arr):
                """Reshape (n, tau_or_future, lat, lon) → (n, tau_or_future, lat*lon) to match SLP x/y."""
                if arr is None:
                    return None
                if arr.ndim == 4:
                    return arr.reshape(arr.shape[0], arr.shape[1], -1)
                if arr.ndim == 3:
                    return arr.reshape(arr.shape[0], -1)
                return arr

            gt_temp_x_train_flat = _flatten_temp(gt_temp_x_train)
            gt_temp_y_train_flat = _flatten_temp(gt_temp_y_train)
            gt_temp_target_train_flat = _flatten_temp(gt_temp_target_train)
            gt_temp_x_valid_flat = _flatten_temp(gt_temp_x_valid)
            gt_temp_y_valid_flat = _flatten_temp(gt_temp_y_valid)
            gt_temp_target_valid_flat = _flatten_temp(gt_temp_target_valid)

            self.d = train_x.shape[2]
            self._data_train = CausalDataset(
                train_x,
                train_y,
                co2_forcing=co2_forcing_train,
                aerosol_forcing=aerosol_forcing_train,
                gt_co2_latent=gt_co2_latent_train,
                gt_aerosol_latent=gt_aerosol_latent_train,
                gt_precip=gt_precip_train,
                gt_temp_x=gt_temp_x_train_flat,
                gt_temp_y=gt_temp_y_train_flat,
                gt_temp_target=gt_temp_target_train_flat,
            )
            self.n_train = train_x.shape[0]

            if val is not None:
                val_x, val_y = val
                val_x = val_x.reshape((val_x.shape[0], val_x.shape[1], val_x.shape[2], -1))
                val_y = val_y.reshape((val_y.shape[0], -1, val_x.shape[2], val_x.shape[3]))
                self._data_val = CausalDataset(
                    val_x,
                    val_y,
                    co2_forcing=co2_forcing_valid,
                    aerosol_forcing=aerosol_forcing_valid,
                    gt_co2_latent=gt_co2_latent_valid,
                    gt_aerosol_latent=gt_aerosol_latent_valid,
                    gt_precip=gt_precip_valid,
                    gt_temp_x=gt_temp_x_valid_flat,
                    gt_temp_y=gt_temp_y_valid_flat,
                    gt_temp_target=gt_temp_target_valid_flat,
                )

            self.coordinates = train_val_input4mips.coordinates

        if stage in ["test", None]:
            openburning_specs = {
                test_model: (
                    OPENBURNING_MODEL_MAPPING[test_model]
                    if test_model in AVAILABLE_MODELS_FIRETYPE
                    else OPENBURNING_MODEL_MAPPING["other"]
                )
                for test_model in self.hparams.test_models
            }
