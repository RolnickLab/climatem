from typing import List, Optional, Union

import torch
from pytorch_lightning import LightningDataModule
from pytorch_lightning.utilities.types import EVAL_DATALOADERS
from torch.utils.data import DataLoader

from climatem.data_loader.climate_dataset import ClimateDataset
from climatem.utils import get_logger, random_split

log = get_logger()


class ClimateDataModule(LightningDataModule):
    """
    ----------------------------------------------------------------------------------------------------------
    A DataModule implements 5 key methods:
        - prepare_data (things to do on 1 GPU/TPU, not on every GPU/TPU in distributed mode)
        - setup (things to do on every accelerator in distributed mode)
        - train_dataloader (the training dataloader)
        - val_dataloader (the validation dataloader(s))
        - test_dataloader (the test dataloader(s))

    This allows you to share a full dataset without explaining how to download,
    split, transform and process the data

    Read the docs:
        https://pytorch-lightning.readthedocs.io/en/latest/extensions/datamodules.html
    """

    def __init__(
        self,
        in_var_ids: Union[List[str], str] = ["BC_sum", "CO2_sum", "CH4_sum", "SO2_sum"],
        out_var_ids: Union[List[str], str] = ["pr", "tas"],
        train_years: Union[int, str] = "2000-2090",
        train_historical_years: Union[int, str] = "1850-1900",
        test_years: Union[int, str] = "2090-2100",  # do we want to implement keeping only certain years for testing?
        val_split: float = 0.1,  # fraction of testing to split for valdation
        seq_to_seq: bool = True,  # if true maps from T->T else from T->1
        channels_last: bool = False,  # wheather variables come last our after sequence lenght
        train_scenarios: List[str] = ["historical", "ssp126"],
        test_scenarios: List[str] = ["ssp370", "ssp126"],
        train_models: List[str] = ["NorESM2-LM"],
        test_models: Union[List[str], None] = None,
        temp_res: str = "mon",
        batch_size: int = 16,
        eval_batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
        load_train_into_mem: bool = True,
        load_test_into_mem: bool = True,
        verbose: bool = True,
        seed: int = 11,
        seq_len: int = 12,
        data_dir: Optional[str] = "Climateset_DATA",  # Change this
        output_save_dir: Optional[str] = "Climateset_DATA",
        reload_climate_set_data=True,
        seasonality_removal=True,
        global_normalization: bool = True,
        num_ensembles: int = 1,  # 1 for first ensemble, -1 for all
        lon: int = 125,
        lat: int = 125,
        icosahedral_coordinates_path: str = "../../mappings/vertex_lonlat_mapping.npy",
        num_levels: int = 1,
        # input_transform: Optional[AbstractTransform] = None,
        # normalizer: Optional[Normalizer] = None,
        # Below SAVAR data arguments
        time_len: int = 10_000,
        comp_size: int = 10,
        noise_val: float = 0.2,
        n_per_col: int = 2,
        difficulty: str = "easy",
        seasonality: bool = False,
        periods: List[float] = [365, 182.5, 60],
        amplitudes: List[float] = [0.06, 0.02, 0.01],
        phases: List[float] = [0.0, 0.7853981634, 1.5707963268],
        yearly_jitter_amp: float = 0.05,
        yearly_jitter_phase: float = 0.10,
        overlap: bool = False,
        is_forced: bool = False,
        f_1: float = 0.0,
        f_2: float = 1.0,
        f_time_1: int = 4000,
        f_time_2: int = 8000,
        ramp_type: str = "linear",
        linearity: str = "linear",
        poly_degrees: List[int] = [2],
        plot_original_data: bool = True,
        use_separate_forcings: bool = False,
        forcing_amplification: float = 1.2,
        forcing_conditioning: str = "raw",
        aerosol_scale: float = 0.02,
        aerosol_spatial_contrast: float = 1.05,
        aerosol_ramp_up_time: int = 2000,
        aerosol_peak_time: int = 5000,
        aerosol_decline_time: int = 8000,
        n_co2_latents: int = 1,
        n_aerosol_latents: int = 2,
        co2_effect_strength: float = 0.25,
        aerosol_effect_strength: float = 0.20,
        noise_ar1: bool = True,
        noise_ar1_rho: float = 0.95,
        # CMIP6 scenario presets for SAVAR forcing
        scenario: Optional[str] = None,
        scenario_overrides: Optional[dict] = None,
        scenario_amplitude_scale: float = 1.0,
        aerosol_timing_stagger: float = 0.3,
        # Multi-variable SAVAR (precipitation)
        enable_precip: bool = False,
        # Multi-variable SAVAR v2: Temperature intermediate + Gamma precip + slow dynamics.
        # These MUST be declared here so Lightning's save_hyperparameters() picks them up
        # into self.hparams — otherwise the CausalClimateDataModule falls back to defaults
        # (all False) and the SAVAR cache-key + generation both silently skip v2.
        enable_temp: bool = False,
        n_temp_latents: int = 3,
        temp_slp_lag: int = 0,
        temp_mode_offset_frac: float = 0.5,
        # L_TW realism knobs — must be declared here (not just forwarded) so
        # save_hyperparameters() captures them; CausalClimateDataModule reads them off
        # self.hparams to build the SAVAR cache key and drive generation.
        temp_slp_kernel_sigma: float = 0.20,
        temp_link_signed: bool = True,
        temp_teleconnection_prob: float = 0.10,
        temp_mode_jitter_frac: float = 0.15,
        temp_link_magnitude_range: tuple = (0.25, 0.40),
        temp_grid_multiplier: int = 1,
        slp_self_loop_lag: int = 1,
        slp_persistence_range: tuple = (0.20, 0.60),
        precip_kernel_sigma: float = 0.18,
        dual_channel_encoder: bool = False,
        temp_ar_diag_range: tuple = (0.5, 0.8),
        temp_slp_effect_strength: float = 0.4,
        temp_co2_effect_strength: float = 0.5,
        temp_aerosol_effect_strength: float = 0.3,
        gamma_k_min: float = 0.5,
        gamma_shape_kernel_scale: float = 5.0,
        enable_slow_dynamics: bool = False,
        slow_drift_correlation_time: int = 2000,
        slow_drift_amplitude: float = 0.15,
        slow_variance_amplitude: float = 0.3,
    ):
        """
        Args:
            batch_size (int): Batch size for the training dataloader
            eval_batch_size (int): Batch size for the test and validation dataloader's
            num_workers (int): Dataloader arg for higher efficiency
            pin_memory (bool): Dataloader arg for higher efficiency
            seed (int): Used to seed the validation-test set split, such that the split will always be the same.
        """
        super().__init__()

        if test_models is None:
            self.test_models = train_models
        else:
            self.test_models = test_models
        print("Test models:", test_models)
        # The following makes all args available as, e.g., self.hparams.batch_size
        self.save_hyperparameters(ignore=["input_transform", "normalizer"])
        # self.input_transform = input_transform  # self.hparams.input_transform
        # self.normalizer = normalizer

        self._data_train: Optional[ClimateDataset] = None
        self._data_val: Optional[ClimateDataset] = None
        self._data_test: Optional[List[ClimateDataset]] = None
        self._data_predict: Optional[List[ClimateDataset]] = None
        self.test_set_names: Optional[List[str]] = [
            f"{scenario}_{model}" for scenario in test_scenarios for model in self.test_models
        ]
        print("TEST SET NAMES", self.test_set_names)

        self._data_train = None
        self._data_val = None
        self._data_test = None
        self._data_predict = None
        self.log_text = get_logger()

        self.shuffle_train = True

    def prepare_data(self):
        """
        Download data if needed.

        This method is called only from a single GPU. Do not use it to assign state (self.x = y).
        """
        pass

    def setup(self, stage: Optional[str] = None):
        """
        Load data.

        Set internal variables: self._data_train, self._data_val, self._data_test.
        """

        # shared for all
        dataset_kwargs = dict(
            output_save_dir=self.hparams.output_save_dir,
            reload_climate_set_data=self.hparams.reload_climate_set_data,
            num_ensembles=self.hparams.num_ensembles,
            out_variables=self.hparams.out_var_ids,
            in_variables=self.hparams.in_var_ids,
            channels_last=self.hparams.channels_last,
            seq_to_seq=self.hparams.seq_to_seq,
            icosahedral_coordinates_path=self.hparams.icosahedral_coordinates_path,
            seq_len=self.hparams.seq_len,
            lat=self.hparams.lat,
            lon=self.hparams.lon,
            global_normalization=self.hparams.global_normalization,
            seasonality_removal=self.hparams.seasonality_removal,
            temp_res=self.hparams.temp_res,
        )
        # create datasets
        # assign to vars

        # create one with testign scenarios

        # Training set:
        # if stage == "fit" or stage is None:
        #    self._data_train = train_ds
        # Validation set
        if stage in ["fit", "validate", None]:

            if len(self.hparams.train_models) > 1:
                log.info("Not yet supported for multiple models in training. Only loading first model.")

            train_model = self.hparams.train_models[0]
            # create one big training dataset with all training scenarios
            #  then split it to assighn data train and data val
            full_ds = ClimateDataset(
                years=self.hparams.train_years,
                historical_years=self.hparams.train_historical_years,
                mode="train+val",
                scenarios=self.hparams.train_scenarios,
                climate_model=train_model,
                load_data_into_mem=self.hparams.load_train_into_mem,
                **dataset_kwargs,
            )

            fractions = [1 - +self.hparams.val_split, self.hparams.val_split]
            ds_list = random_split(full_ds, lengths=fractions)
            train_ds, val_ds = ds_list
            self._data_train = train_ds
            self._data_val = val_ds
        # Test sets:
        if stage == "test" or stage is None:
            self._data_test = [
                ClimateDataset(
                    years=self.hparams.test_years,
                    mode="test",
                    scenarios=test_scenario,
                    climate_model=test_model,
                    load_data_into_mem=self.hparams.load_test_into_mem,
                    **dataset_kwargs,
                )
                for test_scenario in self.hparams.test_scenarios
                for test_model in self.test_models
            ]
            print("length data test", len(self._data_test))
        # Prediction set:
        if stage == "predict":
            # just choosing at random here
            self._data_predict = self._data_test

    def on_before_batch_transfer(self, batch, dataloader_idx):
        return batch

    def on_after_batch_transfer(self, batch, dataloader_idx):
        return batch

    def _shared_dataloader_kwargs(self) -> dict:
        shared_kwargs = dict(num_workers=int(self.hparams.num_workers), pin_memory=self.hparams.pin_memory)
        return shared_kwargs

    def _shared_eval_dataloader_kwargs(self) -> dict:
        return dict(**self._shared_dataloader_kwargs(), batch_size=self.hparams.eval_batch_size, shuffle=False)

    # Probably we also just want a list of Train Dataloaders not just a single one so we can swith sets in our memory
    # resulting tensors sizes:
    # x: (batch_size, sequence_length, lon, lat, in_vars) if channels_last else (batch_size, sequence_lenght, in_vars, lon, lat)
    # y: (batch_size, sequence_length, lon, lat, out_vars) if channels_last else (batch_size, sequence_lenght, out_vars, lon, lat)

    # Below can have a single function (only the dataset changes)
    def train_dataloader(self, accelerator):

        # train_sampler = None
        # if multi_gpu:
        #     # setup_ddp()
        #     train_sampler = DistributedSampler(dataset=self._data_train, shuffle=True)

        return DataLoader(
            dataset=self._data_train,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            generator=torch.Generator(device=accelerator.device),
            drop_last=True,
            **self._shared_dataloader_kwargs(),
        )

    def val_dataloader(self):

        # valid_sampler = None
        # if multi_gpu:
        #     # setup_ddp()
        #     valid_sampler = DistributedSampler(dataset=self._data_val, shuffle=False)

        return (
            DataLoader(dataset=self._data_val, drop_last=True, **self._shared_eval_dataloader_kwargs())
            if self._data_val is not None
            else None
        )

    def test_dataloader(self) -> List[DataLoader]:

        # test_sampler = None
        # if multi_gpu:
        #     # setup_ddp()
        #     test_sampler = DistributedSampler(dataset=self._data_test, shuffle=False)

        return [DataLoader(dataset=ds_test, **self._shared_eval_dataloader_kwargs()) for ds_test in self._data_test]

    def predict_dataloader(self) -> EVAL_DATALOADERS:

        # valid_sampler = None
        # if multi_gpu:
        #     # setup_ddp()
        #     valid_sampler = DistributedSampler(dataset=self._data_val, shuffle=False)

        return [
            (
                DataLoader(dataset=self._data_val, **self._shared_eval_dataloader_kwargs())
                if self._data_val is not None
                else None
            )
        ]
