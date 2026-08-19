"""Main training entry point for the ClimatEM causal discovery model.

This script parses a JSON configuration file (via ``--config-path``), builds
the data module, model, and trainer objects, then launches training through
HuggingFace Accelerate.  It is typically invoked with::

    accelerate launch scripts/main_picabu.py --config-path <config>.json

Workflow
--------
1. Parse CLI arguments and load the JSON config.
2. Instantiate all parameter dataclasses (``expParams``, ``dataParams``, etc.).
3. Build a ``CausalClimateDataModule`` for temporal-causal sequences.
4. Construct the ``LatentTSDCD`` model.
5. Hand both to ``TrainingLatent`` which runs the ALM optimisation loop.
6. Compute and save final metrics (SHD, precision, recall, MCC).
"""

import json
import logging
import datetime
import os
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs

# Ensure INFO logs are emitted to console even when no handlers are pre-configured.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)

from climatem.config import *
from climatem.data_loader.causal_datamodule import CausalClimateDataModule
from climatem.model.metrics import edge_errors, mcc_latent, precision_recall, shd, w_mae
from climatem.model.train_model import TrainingLatent
from climatem.model.tsdcd_latent import LatentTSDCD
from climatem.utils import parse_args, update_config_withparse

from climatem.synthetic_data.utils import permute_matrices

torch.set_warn_always(False)

kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
accelerator = Accelerator(kwargs_handlers=[kwargs], log_with="wandb")


class Bunch:
    """A class that has one variable for each entry of a dictionary."""

    def __init__(self, **kwargs):
        self.__dict__ = kwargs

    def to_dict(self):
        return self.__dict__


def main(experiment_params, data_params, train_params, model_params, optim_params, plot_params, savar_params):
    """Build the datamodule, model, and trainer, then run the full training loop.

    Parameters
    ----------
    experiment_params : expParams
        Experiment-level settings (paths, GPU flag, random seed, latent dims).
    data_params : dataParams
        Data loading settings (paths, scenarios, variables, batch size).
    gt_params : gtParams
        Ground-truth debugging flags (whether to use GT graph/latents/weights).
    train_params : trainParams
        Training hyper-parameters (learning rate, iterations, patience).
    model_params : modelParams
        Model architecture settings (layers, hidden dims, dynamics type).
    optim_params : optimParams
        Optimisation settings (loss coefficients, ALM penalties).
    plot_params : plotParams
        Plotting frequency and options.
    savar_params : savarParams
        Synthetic SAVAR data generation parameters.
    """
    t0 = time.time()

    # Control as much randomness as possible
    torch.manual_seed(experiment_params.random_seed)
    np.random.seed(experiment_params.random_seed)

    if experiment_params.gpu:
        torch.set_default_tensor_type("torch.cuda.FloatTensor")
    else:
        torch.set_default_tensor_type("torch.FloatTensor")

    # Create folder
    # args.exp_path = os.path.join(args.exp_path, f"exp{args.exp_id}")
    # if not os.path.exists(args.exp_path):
    #     os.makedirs(args.exp_path)

    # generate data and split train/test
    device = torch.device("cuda" if (torch.cuda.is_available() and experiment_params.gpu) else "cpu")

    if data_params.data_format == "hdf5":
        logger.info("IS HDF5")
        return
    else:
        if model_params.instantaneous and experiment_params.tau == 0:
            logger.info("Using instantaneous connections")
            tau = experiment_params.tau + 1
        else:
            tau = experiment_params.tau

        datamodule = CausalClimateDataModule(
            tau=tau,
            future_timesteps=experiment_params.future_timesteps,
            num_months_aggregated=data_params.num_months_aggregated,
            train_val_interval_length=data_params.train_val_interval_length,
            in_var_ids=data_params.in_var_ids,
            out_var_ids=data_params.out_var_ids,
            train_years=data_params.train_years,
            train_historical_years=data_params.train_historical_years,
            test_years=data_params.test_years,  # do we want to implement keeping only certain years for testing?
            val_split=1 - train_params.ratio_train,  # fraction of testing to split for valdation
            seq_to_seq=data_params.seq_to_seq,  # if true maps from T->T else from T->1
            channels_last=data_params.channels_last,  # wheather variables come last our after sequence lenght
            train_scenarios=data_params.train_scenarios,
            test_scenarios=data_params.test_scenarios,
            train_models=data_params.train_models,
            temp_res=data_params.temp_res,
            # test_models = data_params.test_models,
            batch_size=data_params.batch_size,
            eval_batch_size=data_params.eval_batch_size,
            num_workers=experiment_params.num_workers,
            pin_memory=experiment_params.pin_memory,
            load_train_into_mem=data_params.load_train_into_mem,
            load_test_into_mem=data_params.load_test_into_mem,
            verbose=experiment_params.verbose,
            seed=experiment_params.random_seed,
            seq_len=data_params.seq_len,
            data_dir=data_params.climateset_data,
            output_save_dir=data_params.data_dir,
            num_ensembles=data_params.num_ensembles,  # 1 for first ensemble, -1 for all
            lon=experiment_params.lon,
            lat=experiment_params.lat,
            num_levels=data_params.num_levels,
            global_normalization=data_params.global_normalization,
            seasonality_removal=data_params.seasonality_removal,
            reload_climate_set_data=data_params.reload_climate_set_data,
            icosahedral_coordinates_path=data_params.icosahedral_coordinates_path,
            forcing_conditioning=data_params.forcing_conditioning,
            # Below SAVAR data arguments
            time_len=savar_params.time_len,
            comp_size=savar_params.comp_size,
            noise_val=savar_params.noise_val,
            n_per_col=savar_params.n_per_col,
            difficulty=savar_params.difficulty,
            seasonality=savar_params.seasonality,
            periods=savar_params.periods,
            amplitudes=savar_params.amplitudes,
            phases=savar_params.phases,
            yearly_jitter_amp=savar_params.yearly_jitter_amp,
            yearly_jitter_phase=savar_params.yearly_jitter_phase,
            overlap=savar_params.overlap,
            is_forced=savar_params.is_forced,
            f_1=savar_params.f_1,
            f_2=savar_params.f_2,
            f_time_1=savar_params.f_time_1,
            f_time_2=savar_params.f_time_2,
            ramp_type=savar_params.ramp_type,
            linearity=savar_params.linearity,
            poly_degrees=savar_params.poly_degrees,
            plot_original_data=savar_params.plot_original_data,
            use_separate_forcings=savar_params.use_separate_forcings,
            forcing_amplification=savar_params.forcing_amplification,
            aerosol_scale=savar_params.aerosol_scale,
            aerosol_spatial_contrast=savar_params.aerosol_spatial_contrast,
            aerosol_ramp_up_time=savar_params.aerosol_ramp_up_time,
            aerosol_peak_time=savar_params.aerosol_peak_time,
            aerosol_decline_time=savar_params.aerosol_decline_time,
            # Forcing causal structure parameters
            n_co2_latents=savar_params.n_co2_latents,
            n_aerosol_latents=savar_params.n_aerosol_latents,
            co2_effect_strength=savar_params.co2_effect_strength,
            aerosol_effect_strength=savar_params.aerosol_effect_strength,
            # CMIP6 scenario presets
            scenario=savar_params.scenario,
            scenario_overrides=savar_params.scenario_overrides,
            scenario_amplitude_scale=savar_params.scenario_amplitude_scale,
            aerosol_timing_stagger=savar_params.aerosol_timing_stagger,
            enable_precip=savar_params.enable_precip,
            # v2: forward Temperature + Gamma + slow-dynamics knobs so the
            # datamodule's hparams pick them up, the SAVAR cache-key gets its
            # _temp3_slow2000 suffix, and generation actually produces temp.npy.
            enable_temp=savar_params.enable_temp,
            n_temp_latents=savar_params.n_temp_latents,
            temp_slp_lag=savar_params.temp_slp_lag,
            temp_mode_offset_frac=savar_params.temp_mode_offset_frac,
            temp_slp_kernel_sigma=savar_params.temp_slp_kernel_sigma,
            temp_link_signed=savar_params.temp_link_signed,
            temp_teleconnection_prob=savar_params.temp_teleconnection_prob,
            temp_mode_jitter_frac=savar_params.temp_mode_jitter_frac,
            temp_link_magnitude_range=savar_params.temp_link_magnitude_range,
            temp_grid_multiplier=savar_params.temp_grid_multiplier,
            slp_self_loop_lag=savar_params.slp_self_loop_lag,
            slp_persistence_range=savar_params.slp_persistence_range,
            precip_kernel_sigma=savar_params.precip_kernel_sigma,
            dual_channel_encoder=model_params.dual_channel_encoder,
            temp_ar_diag_range=savar_params.temp_ar_diag_range,
            temp_slp_effect_strength=savar_params.temp_slp_effect_strength,
            temp_co2_effect_strength=savar_params.temp_co2_effect_strength,
            temp_aerosol_effect_strength=savar_params.temp_aerosol_effect_strength,
            gamma_k_min=savar_params.gamma_k_min,
            gamma_shape_kernel_scale=savar_params.gamma_shape_kernel_scale,
            enable_slow_dynamics=savar_params.enable_slow_dynamics,
            slow_drift_correlation_time=savar_params.slow_drift_correlation_time,
            slow_drift_amplitude=savar_params.slow_drift_amplitude,
            slow_variance_amplitude=savar_params.slow_variance_amplitude,
        )
        datamodule.setup()

    # train_dataloader = iter(datamodule.train_dataloader())
    # val_dataloader = iter(datamodule.val_dataloader())

    # WE SHOULD REMOVE THIS, and initialize with params
    d = len(data_params.in_var_ids)
    if getattr(model_params, "dual_channel_encoder", False) and "savar" in data_params.in_var_ids:
        # Goal architecture: Temp is stacked as encoder variable 2 by the SAVAR
        # loader, so the model runs with d=2 even though in_var_ids=["savar"].
        d = 2
    logger.info(f"Using {d} variables")
    # num_input = (number of variables) * (time lags) * (spatial neighbourhood width).
    # With instantaneous connections we include the current time step (tau + 1);
    # the neighbourhood spans tau_neigh steps on each side plus the centre (2*tau_neigh + 1).
    if model_params.instantaneous:
        num_input = d * (experiment_params.tau + 1)
    else:
        num_input = d * (experiment_params.tau)

        # set the model
        model = LatentTSDCD(
            num_layers=model_params.num_layers,
            num_hidden=model_params.num_hidden,
            num_input=num_input,
            num_output=2,  # 2 outputs per latent: mean and variance of a Gaussian distribution
            num_layers_mixing=model_params.num_layers_mixing,
            num_hidden_mixing=model_params.num_hidden_mixing,
            position_embedding_dim=model_params.position_embedding_dim,
            reduce_encoding_pos_dim=model_params.reduce_encoding_pos_dim,
            transition_param_sharing=model_params.transition_param_sharing,
            position_embedding_transition=model_params.position_embedding_transition,
            coeff_kl=optim_params.coeff_kl,
            d=d,
            # Here, everything hardcoded to gaussian because GEV leads to Nan... TBD
            distr_z0="gaussian",
            distr_encoder="gaussian",
            distr_transition="gaussian",
            distr_decoder="gaussian",
            d_x=experiment_params.d_x,
            d_z=experiment_params.d_z,
            tau=experiment_params.tau,
            instantaneous=model_params.instantaneous,
            nonlinear_dynamics=model_params.nonlinear_dynamics,
            nonlinear_mixing=model_params.nonlinear_mixing,
            # no_gt=gt_params.no_gt,
            # debug_gt_graph=gt_params.debug_gt_graph,
            # debug_gt_z=gt_params.debug_gt_z,
            # debug_gt_w=gt_params.debug_gt_w,
            # gt_w=data_loader.gt_w,
            # gt_graph=data_loader.gt_graph,
            tied_w=model_params.tied_w,
            nonneg_decoder=model_params.nonneg_decoder,
            # also
            fixed=model_params.fixed,
            fixed_output_fraction=model_params.fixed_output_fraction,
            use_exogenous=model_params.use_exogenous,
            d_y_co2=model_params.d_y_co2,
            d_y_aerosol=model_params.d_y_aerosol,
            use_forced_latents=model_params.use_forced_latents,
            n_forced_latents_co2=model_params.n_forced_latents_co2,
            n_forced_latents_aerosol=model_params.n_forced_latents_aerosol,
            forcing_arch=model_params.forcing_arch,
            # Phase 3: pass W_P / n_precip_latents only when both are available.
            n_precip_latents=model_params.n_precip_latents,
            # Supplies W_P's SHAPE only when learn_precip_w is True (the default); its GT
            # values are then never read, so no ground truth reaches the model.
            precip_w_init=getattr(datamodule, "precip_w", None),
            learn_precip_w=getattr(model_params, "learn_precip_w", True),
            per_variable_decoder_logvar=getattr(model_params, "per_variable_decoder_logvar", False),
            # v2: Temp head + Gamma-shape channel. Values default to None/0 in the
            # model constructor, so old configs behave identically.
            n_temp_latents=getattr(model_params, "n_temp_latents", 0),
            # GT initialisation of learnable head params is DEBUG ONLY — it leaks
            # ground truth into the model and doesn't exist on real data. Benchmark
            # runs learn W_k / W_T from random init; GT stays evaluation-only.
            temp_w_init=(
                getattr(datamodule, "temp_w", None) if getattr(model_params, "init_heads_from_gt", False) else None
            ),
            gamma_shape_projector_init=(
                getattr(datamodule, "gt_gamma_shape_projector", None)
                if getattr(model_params, "init_heads_from_gt", False)
                else None
            ),
            gamma_k_min=getattr(savar_params, "gamma_k_min", 0.5),
            dual_channel=model_params.dual_channel_encoder,
            # Per-variable causal latent counts: SLP (var 0) keeps the full d_z
            # climate latents; Temp (vars >=1) gets n_temp_latents (< d_z), so the
            # spare padded Temp latent is fixed out of the causal graph. None for
            # non-dual / d=1 runs → uniform [d_z]*d, identical to prior behaviour.
            d_z_per_var=(
                [experiment_params.d_z] + [model_params.n_temp_latents] * (d - 1)
                if (model_params.dual_channel_encoder and model_params.n_temp_latents > 0)
                else None
            ),
        )

    # Make folder to save run results
    exp_path = Path(experiment_params.exp_path)
    os.makedirs(exp_path, exist_ok=True)
    data_var_ids_str = (
        str(data_params.in_var_ids)[1:-1]
        .translate({ord("'"): None})
        .translate({ord(","): None})
        .translate({ord(" "): None})
    )

    start_name = "VALID" if optim_params.udpate_ALM_using_valid else "FALSE"
    second_name_name = "NLL" if optim_params.udpate_ALM_using_nll else "AUG"

    if data_params.in_var_ids[0] == "savar":
        name = f"savar_{savar_params.linearity}_{savar_params.is_forced}_{savar_params.difficulty}_{savar_params.n_per_col**2}_nlinmix_{model_params.nonlinear_mixing}_nlindyn_{model_params.nonlinear_dynamics}_tau_{experiment_params.tau}_z_{experiment_params.d_z}_futt_{experiment_params.future_timesteps}_ldec_{optim_params.loss_decay_future_timesteps}_lr_{train_params.lr}_bs_{data_params.batch_size}_ormuin_{optim_params.ortho_mu_init}_spmuin_{optim_params.sparsity_mu_init}_spth_{optim_params.sparsity_upper_threshold}_nummix_hid_{model_params.num_hidden_mixing}_{model_params.num_layers_mixing}_{model_params.num_hidden}_{model_params.num_layers}_embdim_{model_params.position_embedding_dim}_trparamsh_{model_params.transition_param_sharing}_posembdimtr_{model_params.position_embedding_transition}"
    else:
        name = f"{start_name}_{second_name_name}_{train_params.valid_freq}_var_{data_var_ids_str}_nlinmix_{model_params.nonlinear_mixing}_nlindyn_{model_params.nonlinear_dynamics}_tau_{experiment_params.tau}_z_{experiment_params.d_z}_lr_{train_params.lr}_bs_{data_params.batch_size}_ormuin_{optim_params.ortho_mu_init}_spmuin_{optim_params.sparsity_mu_init}_spth_{optim_params.sparsity_upper_threshold}_crpscoef_{optim_params.crps_coeff}_sspcoef_{optim_params.spectral_coeff}_tspcoef_{optim_params.temporal_spectral_coeff}_frachiwn_{optim_params.fraction_highest_wavenumbers}_nummix_hid_{model_params.num_hidden_mixing}_{model_params.num_layers_mixing}_{model_params.num_hidden}_{model_params.num_layers}_embdim_{model_params.position_embedding_dim}_trparamsh_{model_params.transition_param_sharing}_posembdimtr_{model_params.position_embedding_transition}"
    # Timestamp the run directory. The name above is derived purely from the config, so
    # re-running the same config silently OVERWROTE the previous results — which made
    # before/after comparisons impossible and, worse, quietly invalid: a folder could hold
    # plots from one code version and graphs.npy from another. Appending the launch time
    # keeps every run intact. rollout_bf.py resolves the newest match for a base name, so
    # existing untimestamped directories still work.
    run_stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    exp_path = exp_path / f"{run_stamp}__{name}"
    os.makedirs(exp_path, exist_ok=True)
    logger.info("[run dir] %s", exp_path)

    # create path to exp and save hyperparameters
    save_path = exp_path / "training_results"
    os.makedirs(save_path, exist_ok=True)
    plots_path = exp_path / "plots"
    os.makedirs(plots_path, exist_ok=True)
    # Here could maybe implement a "save()" function inside each class
    hp = {}
    hp["exp_params"] = experiment_params.__dict__
    hp["data_params"] = data_params.__dict__
    # hp["gt_params"] = gt_params.__dict__
    hp["train_params"] = train_params.__dict__
    hp["model_params"] = model_params.__dict__
    hp["optim_params"] = optim_params.__dict__
    # savar_params was missing, so a finished run recorded nothing about WHICH dataset it
    # trained on — overlap, difficulty, noise, temp settings. Working that out afterwards
    # meant matching the learned decoder against candidate ground-truth files, and a run
    # launched without an intended --hp override looked identical to one launched with it.
    hp["savar_params"] = savar_params.__dict__
    hp["plot_params"] = plot_params.__dict__
    with open(exp_path / "params.json", "w") as file:
        json.dump(hp, file, indent=4, default=str)

    # # load the best metrics
    # with open(os.path.join(hp.data_path, "best_metrics.json"), 'r') as f:
    #     best_metrics = json.load(f)
    best_metrics = {"recons": 0, "kl": 0, "mcc": 0, "elbo": 0}

    # train, always with the latent version
    trainer = TrainingLatent(
        model,
        datamodule,
        data_params,
        experiment_params,
        # gt_params,
        model_params,
        train_params,
        optim_params,
        plot_params,
        savar_params,
        save_path,
        plots_path,
        best_metrics,
        d,
        accelerator,
        wandbname=name,
        profiler=False,
        profiler_path="./log",
    )

    # where is the model at this point?
    logger.info("Where is my model? %s", next(trainer.model.parameters()).device)

    valid_loss = trainer.train_with_QPM()

    if data_params.in_var_ids[0] == "savar":

        # save final results, (MSE)
        metrics = {}

        adj = trainer.model.get_adj().cpu().detach().numpy()
        modes_inferred = trainer.model.autoencoder.get_w_decoder().cpu().detach().numpy()
        adj_gt = datamodule.savar_gt_adj

        modes_gt = np.load(f"{data_params.data_dir}/{datamodule.savar_name}/mode_weights.npy")

        # permute_matrices assumes a 1:1 match between inferred latents and GT modes.
        # With use_forced_latents, the model has extra CO2/aerosol latents beyond the
        # climate modes in modes_gt, so the Hungarian permutation can't index the full adj.
        # Skip the climate-graph block but still compute precip metrics + write JSON.
        skip_climate_graph = modes_inferred.shape[0] != modes_gt.shape[0]
        if skip_climate_graph:
            logger.warning(
                "Skipping climate graph-recovery metrics: %d inferred latents vs %d GT modes "
                "(forcing latents present). Precipitation metrics and plots are unaffected.",
                modes_inferred.shape[0],
                modes_gt.shape[0],
            )
        else:
            adj_permuted = permute_matrices(
                experiment_params.lat,
                experiment_params.lon,
                modes_inferred,
                modes_gt,
                adj,
                tau,
            )

            metrics["shd"] = str(shd(adj_permuted, adj_gt))
            precision, recall = precision_recall(adj_permuted, adj_gt)
            metrics["precision"], metrics["recall"] = str(precision), str(recall)
            errors = edge_errors(adj_permuted, adj_gt)
            metrics["tp"] = str(errors["tp"])
            metrics["fp"] = str(errors["fp"])
            metrics["tn"] = str(errors["tn"])
            metrics["fn"] = str(errors["fn"])
            metrics["f1_score"] = str((2 * precision * recall) / (precision + recall))
            metrics["n_edge_adj_gt"] = str(np.sum(adj_gt))
            metrics["n_edge_adj_permuted"] = str(np.sum(adj_permuted))

        metrics["execution_time"] = str(time.time() - t0)

        for key, val in valid_loss.items():
            metrics[key] = str(val)

        # Phase 3 — save raw precip artefacts. Permutation/sign alignment is only
        # done inside the plotter (visualisation), not here. Permutation-driven
        # metrics (SHD/precision/recall/row_corrs against L_gt) silently fail when
        # the cosine match is weak, so we don't compute them: trust the visual diff
        # in precip_L_matrices.png instead.
        precip_head = getattr(trainer.model, "precip_head", None)
        gt_L = getattr(datamodule, "gt_precip_link_coeffs", None)
        if precip_head is not None and gt_L is not None:
            L_learned = precip_head.L.detach().cpu().numpy()
            np.save(exp_path / "precip_L_learned.npy", L_learned)
            np.save(exp_path / "precip_L_gt.npy", gt_L)

            # Plotter computes its own permutation internally and skips it when
            # the cosine quality gate fails.
            try:
                trainer.plotter.plot_precip_L_matrices(L_learned, gt_L, exp_path, trainer=trainer)
                # The honest score once W_P is learned: L on its own is only meaningful
                # while W_P is frozen to the true patterns, because then L is the only
                # place structure can live. This compares the COMPOSED rainfall map.
                trainer.plotter.plot_precip_effective_patterns(
                    trainer, exp_path, iteration=trainer.iteration, plot_through_time=False
                )
                trainer.plotter.plot_precip_reconstruction(
                    trainer, datamodule, experiment_params.lat, experiment_params.lon, exp_path
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("[PrecipHead] precip plotting failed: %s", e)

        # v2: save learned TempHead artefacts + fire the v2 plot suite explicitly
        # (in addition to what SavarPlotter.plot_sparsity runs at end of training).
        # Duplicative on paths where plot_sparsity already ran, but harmless — each
        # plot function is idempotent and guarded on artefact presence.
        temp_head = getattr(trainer.model, "temp_head", None)
        if temp_head is not None:
            np.save(exp_path / "temp_L_TW_learned.npy", temp_head.L_TW.detach().cpu().numpy())
            np.save(exp_path / "temp_W_T_learned.npy", temp_head.W_T.detach().cpu().numpy())
            if precip_head is not None and getattr(precip_head, "W_k", None) is not None:
                np.save(exp_path / "precip_W_k_learned.npy", precip_head.W_k.detach().cpu().numpy())
            try:
                if getattr(trainer, "gt_temp_field", None) is not None:
                    trainer.plotter.plot_temp_L_matrices(trainer, exp_path)
                    trainer.plotter.plot_temp_reconstruction(
                        trainer, datamodule, experiment_params.lat, experiment_params.lon, exp_path,
                    )
                    trainer.plotter.plot_temp_mode_strength_recovered(trainer, exp_path)
                    trainer.plotter.plot_gamma_shape(trainer, datamodule, exp_path)
                    trainer.plotter.plot_precip_predictive_distribution(trainer, datamodule, exp_path)
                    trainer.plotter.plot_temp_latent_forcing_response(trainer, exp_path)
                if getattr(trainer, "gt_slow_drift", None) is not None:
                    trainer.plotter.plot_slow_drift(trainer, exp_path)
                    trainer.plotter.plot_slow_variance_env(trainer, exp_path)
                    trainer.plotter.plot_psd_by_variable(trainer, exp_path)
            except Exception as e:  # noqa: BLE001
                logger.warning("[v2 plots] end-of-training plotting failed: %s", e)

        with open(exp_path / "result_metrics.json", "w") as file:
            json.dump(metrics, file, indent=4)

    # if we have the GT, also compute (SHD, Pr, Re, MCC)
    # if not gt_params.no_gt:
    #     # Here can remove this ---
    #     if model_params.instantaneous:
    #         gt_graph = trainer.gt_dag
    #     else:
    #         gt_graph = trainer.gt_dag[:-1]  # remove the graph G_t

    #     learned_graph = trainer.model.get_adj().detach().numpy().reshape(gt_graph.shape[0], gt_graph.shape[1], -1)

    #     score, cc_program_perm, assignments, z, z_hat, _ = mcc_latent(trainer.model, trainer.data)
    #     permutation = np.zeros((gt_graph.shape[1], gt_graph.shape[1]))
    #     permutation[np.arange(gt_graph.shape[1]), assignments[1]] = 1
    #     gt_graph = permutation.T @ gt_graph @ permutation

    #     metrics["mcc"] = score
    #     metrics["w_mse"] = w_mae(
    #         trainer.model.autoencoder.get_w_decoder().detach().numpy()[:, :, assignments[1]], datamodule.gt_w
    #     )
    #     metrics["shd"] = shd(learned_graph, gt_graph)
    #     metrics["precision"], metrics["recall"] = precision_recall(learned_graph, gt_graph)
    #     errors = edge_errors(learned_graph, gt_graph)
    #     metrics["tp"] = errors["tp"]
    #     metrics["fp"] = errors["fp"]
    #     metrics["tn"] = errors["tn"]
    #     metrics["fn"] = errors["fn"]
    #     metrics["n_edge_gt_graph"] = np.sum(gt_graph)
    #     metrics["n_edge_learned_graph"] = np.sum(learned_graph)
    #     metrics["execution_time"] = time.time() - t0

    # for key, val in valid_loss.items():
    #     metrics[key] = val

    # assert that trainer.model is in eval mode
    if trainer.model.training:
        logger.info("Model is in train mode")
    else:
        logger.info("Model is in eval mode")

    # NOTE: just dummies here for now
    # train_mse, train_smape, val_mse, val_smape = 10.0, 10.0, 10.0, 10.0

    # # save the metrics
    # metrics["train_mse"] = train_mse
    # metrics["train_smape"] = train_smape
    # metrics["val_mse"] = val_mse
    # metrics["val_smape"] = val_smape

    # save the metrics
    # with open(os.path.join(experiment_params.exp_path, "result_metrics.json"), "w") as file:
    #     json.dump(metrics, file, indent=4)

    # finally, save the model
    torch.save(trainer.model.state_dict(), exp_path / "model.pth")


def assert_args(
    experiment_params,
    data_params,
    # gt_params,
    optim_params,
):
    """Raise errors or warnings if some args should not take some combination of values."""
    # raise errors if some args should not take some combination of values
    # if gt_params.no_gt and (gt_params.debug_gt_graph or gt_params.debug_gt_z or gt_params.debug_gt_w):
    #     raise ValueError("Since no_gt==True, all other args should not use ground-truth values")

    if experiment_params.latent and (
        experiment_params.d_z is None
        or experiment_params.d_x is None
        or experiment_params.d_z <= 0
        or experiment_params.d_x <= 0
    ):
        raise ValueError("When using latent model, you need to define d_z and d_x with integer values greater than 0")

    # string input with limited possible values
    supported_dataformat = ["numpy", "hdf5"]
    if data_params.data_format not in supported_dataformat:
        raise ValueError(
            f"This file format ({data_params.data_format}) is not \
                         supported. Supported types are: {supported_dataformat}"
        )
    supported_optimizer = ["sgd", "rmsprop"]
    if optim_params.optimizer not in supported_optimizer:
        raise ValueError(
            f"This optimizer type ({optim_params.optimizer}) is not \
                         supported. Supported types are: {supported_optimizer}"
        )

    # warnings, strange choice of args combination
    if experiment_params.latent and (experiment_params.d_z > experiment_params.d_x):
        warnings.warn("Are you sure you want to have a higher dimension for d_z than d_x")

    return


if __name__ == "__main__":

    args = parse_args()

    cwd = Path.cwd()
    root_path = cwd.parent
    config_path = root_path / f"configs"
    json_path = config_path / args.config_path

    with open(json_path, "r") as f:
        params = json.load(f)
    config_obj_list = update_config_withparse(params, args)

    # get user's scratch directory:
    scratch_path = os.getenv("SCRATCH")
    params["data_params"]["data_dir"] = params["data_params"]["data_dir"].replace("$SCRATCH", scratch_path)
    logger.info("new data path: %s", params["data_params"]["data_dir"])

    params["exp_params"]["exp_path"] = params["exp_params"]["exp_path"].replace("$SCRATCH", scratch_path)
    logger.info("new exp path: %s", params["exp_params"]["exp_path"])

    # get directory of project via current file (aka .../climatem/scripts/main_picabu.py)
    params["data_params"]["icosahedral_coordinates_path"] = params["data_params"][
        "icosahedral_coordinates_path"
    ].replace("$CLIMATEMDIR", root_path.absolute().as_posix())
    logger.info("new icosahedron path: %s", params["data_params"]["icosahedral_coordinates_path"])

    experiment_params = expParams(**params["exp_params"])
    data_params = dataParams(**params["data_params"])
    # gt_params = gtParams(**params["gt_params"])
    train_params = trainParams(**params["train_params"])
    model_params = modelParams(**params["model_params"])
    optim_params = optimParams(**params["optim_params"])
    plot_params = plotParams(**params["plot_params"])
    savar_params = savarParams(**params["savar_params"])

    # Overwrite arguments if using savar
    if "savar" in data_params.in_var_ids:
        experiment_params.lat = int(savar_params.comp_size * savar_params.n_per_col)
        experiment_params.lon = int(savar_params.comp_size * savar_params.n_per_col)
        experiment_params.d_x = int(experiment_params.lat * experiment_params.lon)
        plot_params.savar = True

        # Resolve a spacing-relative SLP->Temp kernel width into the absolute value that
        # everything downstream already consumes (sparsity budget, SAVAR cache key, and
        # generation), so no other call site needs to know about the relative form.
        # Mode spacing is 1/n_per_col, so an ABSOLUTE sigma does not hold its meaning as
        # the grid grows: 0.20 gives ~3.6 SLP drivers per Temp mode at n_per_col=3 but
        # ~31 at n_per_col=10, recreating the non-local L_TW this benchmark removed.
        if getattr(savar_params, "temp_slp_kernel_sigma_rel", None) is not None:
            resolved = float(savar_params.temp_slp_kernel_sigma_rel) / float(savar_params.n_per_col)
            logger.info(
                "[L_TW kernel] spacing-relative sigma %.3f / n_per_col %d -> absolute sigma %.4f "
                "(was %.4f)",
                savar_params.temp_slp_kernel_sigma_rel,
                savar_params.n_per_col,
                resolved,
                savar_params.temp_slp_kernel_sigma,
            )
            savar_params.temp_slp_kernel_sigma = resolved

        # Below is coherent with savar data generation
        if savar_params.use_correct_hyperparams:
            n_climate_latents = int(savar_params.n_per_col**2) + int(savar_params.n_extra_climate_latents)
            if model_params.use_forced_latents:
                experiment_params.d_z = (
                    n_climate_latents + model_params.n_forced_latents_co2 + model_params.n_forced_latents_aerosol
                )
            else:
                experiment_params.d_z = n_climate_latents
            if not savar_params.is_forced:
                model_params.use_exogenous = False
            # Sparsity budget: threshold is a FRACTION of the (N^2 * tau) possible
            # links, where N is the TRUE total latent count (the constraint normalises
            # by n_valid^2 * tau, n_valid = sum of per-variable counts).
            #
            # The budget is an EXPECTED-EDGE-COUNT derived from the GENERATOR'S OWN
            # DESIGN PARAMETERS (difficulty -> prob_edge, off-diagonal probability,
            # cross-coupling density). It is NOT read off the realised GT adjacency —
            # that would hand the model the answer's size. It is the density prior a
            # practitioner sets from how the experiment was configured.
            #
            # Why per-block: the old flat "3 per latent" heuristic was calibrated on
            # SLP-only runs, where every edge is SLP->SLP AR structure. Dual-channel
            # adds a DENSE SLP->Temp block (kernel-decayed L_TW, ~80% occupied), so the
            # true density is ~5.4 edges/latent at [9,5], not 3. The flat rule gave a
            # budget of 42 against ~76 real edges — the model could not represent even
            # half the graph, and spent its allowance on the strongest (SLP->Temp)
            # links while being forced to drop SLP->SLP AR structure at t-2..t-5.
            # Deriving per block makes the budget scale with the shape automatically
            # (same class of size-dependence bug as the ortho threshold).
            n_slp = n_climate_latents
            # SLP->SLP: each mode gets 1 self-loop + Bernoulli(prob_edge) over the
            # other N-1 (see create_links_coeffs / the difficulty->prob mapping in
            # generate_savar_datasets.py). Mirrors the generator exactly.
            prob_edge = {
                "easy": 0.0,
                "med_easy": 1.0 / max(n_slp - 1, 1),
                "med_hard": 2.0 / max(n_slp - 1, 1),
                "hard": 0.5,
            }.get(savar_params.difficulty, 2.0 / max(n_slp - 1, 1))
            expected_edges = n_slp * (1 + prob_edge * (n_slp - 1))
            if model_params.dual_channel_encoder:
                n_temp = model_params.n_temp_latents
                n_latents_total = n_slp + n_temp
                # Temp->Temp (L_TT): diagonal AR + Bernoulli(off_diag_prob) off-diagonals.
                temp_off_diag_prob = 0.25  # DEFAULT_TEMP_OFF_DIAG_PROB in synthetic_data/temperature.py
                expected_edges += n_temp * (1 + temp_off_diag_prob * (n_temp - 1))
                # SLP->Temp (L_TW): Gaussian-kernel weights over mode-centre distance,
                # pruned below link_threshold. Density is GEOMETRY-determined, so we
                # recompute it with the generator's own kernel and grid-slot centres
                # rather than hardcoding a fraction (a constant fitted to one shape
                # would reintroduce the size-dependence this fix removes). Temp centres
                # are the grid slots displaced by temp_mode_offset_frac, matching
                # build_temp_modes. Uses only design parameters — never the realised graph.
                from climatem.synthetic_data.temperature import (
                    DEFAULT_KERNEL_SIGMA_SLP_TO_TEMP,
                    DEFAULT_LINK_THRESHOLD,
                    _gaussian_kernel,
                    _grid_slot_centre,
                )

                npc = int(savar_params.n_per_col)
                slp_centres = np.asarray([_grid_slot_centre(i, npc) for i in range(n_slp)])
                # Temp modes live on their own (possibly finer) grid — see
                # savar_params.temp_grid_multiplier — and are displaced by a fraction of
                # a TEMP tile, matching build_temp_modes. Using the SLP grid here would
                # mis-estimate L_TW density whenever the multiplier is not 1.
                npc_t = npc * int(getattr(savar_params, "temp_grid_multiplier", 1))
                shift = float(savar_params.temp_mode_offset_frac) / npc_t
                temp_centres = np.asarray(
                    [
                        [(c[0] + shift) % 1.0, (c[1] + shift) % 1.0]
                        for c in (_grid_slot_centre(i, npc_t) for i in range(n_temp))
                    ]
                )
                n_ltw = 0
                for t in range(n_temp):
                    dists = np.linalg.norm(slp_centres - temp_centres[t], axis=1)
                    # Use the CONFIGURED kernel width, not the module default — otherwise
                    # the budget silently ignores savar_params.temp_slp_kernel_sigma and
                    # every kernel width gets the same budget, defeating the whole point
                    # of deriving it from the generator's geometry.
                    w = _gaussian_kernel(dists, float(savar_params.temp_slp_kernel_sigma)) * float(
                        savar_params.temp_slp_effect_strength
                    )
                    n_ltw += int((w >= DEFAULT_LINK_THRESHOLD).sum())
                expected_edges += n_ltw
            else:
                n_latents_total = experiment_params.d_z
            # Scalar knob on the derived budget, for mapping the precision/recall frontier
            # without touching the derivation. sparsity_upper_threshold cannot be set from
            # the config or --hp directly because it is OVERWRITTEN here, so the multiplier
            # is the only way to sweep the budget. 1.0 == the derived value == unchanged.
            budget_mult = float(getattr(optim_params, "sparsity_budget_multiplier", 1.0) or 1.0)
            expected_edges *= budget_mult
            optim_params.sparsity_upper_threshold = float(expected_edges) / (
                n_latents_total**2 * experiment_params.tau
            )
            logger.info(
                "[SparsityBudget] multiplier=%.2f expected_edges=%.1f over N=%d, tau=%d -> threshold=%.6f "
                "(permits %.0f of %d possible links)",
                budget_mult,
                expected_edges,
                n_latents_total,
                experiment_params.tau,
                optim_params.sparsity_upper_threshold,
                expected_edges,
                n_latents_total**2 * experiment_params.tau,
            )

    else:
        plot_params.savar = False

    assert_args(
        experiment_params,
        data_params,
        # gt_params,
        optim_params,
    )

    main(experiment_params, data_params, train_params, model_params, optim_params, plot_params, savar_params)
