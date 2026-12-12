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
from datetime import datetime
import json
import logging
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
from climatem.data_loader.causal_datamodule import CausalClimateDataModule, CausalClimateDataMultiScenarioModule, CausalClimateDataMultiScaleScenarioModule
from climatem.data_loader.causal_datamodule import RESPONSE_INTERVALS
from climatem.model.metrics import edge_errors, mcc_latent, precision_recall, shd, w_mae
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


def main(
    experiment_params, data_params, train_params, model_params, optim_params, plot_params, savar_params,rollout_params
):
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

        common_data_args = dict(
            tau=tau,
            future_timesteps=experiment_params.future_timesteps,
            num_months_aggregated=data_params.num_months_aggregated,
            train_val_interval_length=data_params.train_val_interval_length,
            in_var_ids=data_params.in_var_ids,
            out_var_ids=data_params.out_var_ids,
            train_years=data_params.train_years,
            train_historical_years=data_params.train_historical_years,
            test_years=data_params.test_years,
            val_split=1 - train_params.ratio_train,
            seq_to_seq=data_params.seq_to_seq,
            channels_last=data_params.channels_last,
            train_scenarios=data_params.train_scenarios,
            test_scenarios=data_params.test_scenarios,
            train_models=data_params.train_models,
            temp_res=data_params.temp_res,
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
            num_ensembles=data_params.num_ensembles,
            lon=experiment_params.lon,
            lat=experiment_params.lat,
            num_levels=data_params.num_levels,
            global_normalization=data_params.global_normalization,
            seasonality_removal=data_params.seasonality_removal,
            reload_climate_set_data=data_params.reload_climate_set_data,
            icosahedral_coordinates_path=data_params.icosahedral_coordinates_path,
            global_lag = data_params.global_lag, # New: global lag
            global_memory_years=getattr(data_params, "global_memory_years", None),  # thesis opt-in: memory channels
            global_forcing_log=getattr(data_params, "global_forcing_log", None),  # thesis opt-in: log of co2mass etc.
            global_forcing_ebm=getattr(data_params, "global_forcing_ebm", None),  # thesis opt-in: ocean response
            spatial_forcing_ebm=getattr(data_params, "spatial_forcing_ebm", False),  # thesis opt-in: aerosol response
            spatial_forcing_zero=getattr(data_params, "spatial_forcing_zero", False),  # thesis opt-in: no aerosol maps
        )
        savar_data_args=dict(            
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
            aerosol_scale = savar_params.aerosol_scale,
            aerosol_spatial_contrast = savar_params.aerosol_spatial_contrast,
            aerosol_ramp_up_time = savar_params.aerosol_ramp_up_time,
            aerosol_peak_time = savar_params.aerosol_peak_time,
            aerosol_decline_time = savar_params.aerosol_decline_time,
            # Forcing causal structure parameters
            n_co2_latents=savar_params.n_co2_latents,
            n_aerosol_latents=savar_params.n_aerosol_latents,
            co2_effect_strength=savar_params.co2_effect_strength,
            aerosol_effect_strength=savar_params.aerosol_effect_strength,
            # Background state parameters
            enable_background=savar_params.enable_background,
            background_strength=savar_params.background_strength,
            background_strength_mode=savar_params.background_strength_mode,
            background_smoothness=savar_params.background_smoothness,
            background_timescale_rho=savar_params.background_timescale_rho,
            background_n_modes=savar_params.background_n_modes
            )
        # ["ssp126", "ssp245", "historical"]
        # ["ts", "co2mass", "mmrbc", "so2", "ch4global"]
        global_lag = getattr(data_params, "global_lag", 0)
        DATA_REGISTRY = {
            "single": {
                "cls": CausalClimateDataModule,
                "args": {**common_data_args, **savar_data_args},
            },
            "multi": { # the multiscenario dataset doesn't support savar input yet.
                # thesis (opt-in): abrupt-4xCO2 test block source; defaults = Shan's NorESM2-MM under climateset_data.
                # Only the multiscenario modules accept these (the single module's base class takes no extra kwargs).
                "cls": ( # if global_lag > 0, use multiscale data module
                    CausalClimateDataMultiScaleScenarioModule if global_lag > 0 else CausalClimateDataMultiScenarioModule), 
                "args": {
                    **common_data_args,
                    "x4_model": getattr(data_params, "x4_model", "NorESM2-MM"),
                    "x4_data_dir": getattr(data_params, "x4_data_dir", None),
                    # thesis (opt-in): extra training runs (single-forcing experiments); None = as before
                    "extra_train_runs": getattr(data_params, "extra_train_runs", None),
                    "extra_train_data_dir": getattr(data_params, "extra_train_data_dir", None),
                },
            },
        }

        data_module_type = (
            "multi"
            if len(data_params.train_scenarios) > 1
            else "single"
        )

        cfg = DATA_REGISTRY[data_module_type]
        datamodule = cfg["cls"](**cfg["args"])
        datamodule.setup()

    # train_dataloader = iter(datamodule.train_dataloader())
    # val_dataloader = iter(datamodule.val_dataloader())

    # WE SHOULD REMOVE THIS, and initialize with params
    d = len(data_params.out_var_ids)
    logger.info(f"Using {d} variables")
    # num_input = (number of variables) * (time lags) * (spatial neighbourhood width).
    # With instantaneous connections we include the current time step (tau + 1);
    # the neighbourhood spans tau_neigh steps on each side plus the centre (2*tau_neigh + 1).
    if model_params.instantaneous:
        num_input = d * (experiment_params.tau + 1) 
    else:
        num_input = d * (experiment_params.tau) 

    # set the model
    common_model_kwargs = dict(
        num_layers=model_params.num_layers,
        num_hidden=model_params.num_hidden,
        num_input=num_input,
        num_output=2,
        num_layers_mixing=model_params.num_layers_mixing,
        num_hidden_mixing=model_params.num_hidden_mixing,
        position_embedding_dim=model_params.position_embedding_dim,
        reduce_encoding_pos_dim=model_params.reduce_encoding_pos_dim,
        transition_param_sharing=model_params.transition_param_sharing,
        position_embedding_transition=model_params.position_embedding_transition,
        coeff_kl=optim_params.coeff_kl,
        d=d,
        distr_z0="gaussian",
        distr_encoder="gaussian",
        distr_transition="gaussian",
        distr_decoder="gaussian",
        d_x=experiment_params.d_x,
        d_z=experiment_params.d_z,
        tau=experiment_params.tau,
        instantaneous=model_params.instantaneous,
        instantaneous_forcing=model_params.instantaneous_forcing,
        nonlinear_dynamics=model_params.nonlinear_dynamics,
        nonlinear_mixing=model_params.nonlinear_mixing,
        tied_w=model_params.tied_w,
        fixed=model_params.fixed,
        fixed_output_fraction=model_params.fixed_output_fraction,
        use_exogenous=model_params.use_exogenous,
        d_y_co2=model_params.d_y_co2,
        d_y_aerosol=model_params.d_y_aerosol,
        use_forced_latents=model_params.use_forced_latents,
        n_forced_latents_co2=model_params.n_forced_latents_co2,
        n_forced_latents_aerosol=model_params.n_forced_latents_aerosol,
        forcing_arch=model_params.forcing_arch,
        d_y_ch4=model_params.d_y_ch4,
        d_y_so2=model_params.d_y_so2,
        n_forced_latents_ch4=model_params.n_forced_latents_ch4,
        n_forced_latents_so2=model_params.n_forced_latents_so2,
        map_aerosol_to_climate = model_params.map_aerosol_to_climate,
        forcing_mse = model_params.forcing_mse,
    )

    match experiment_params.d_z_global:
        case 0:
            logger.info("Instantiate LatentTSDCD!")
            model = LatentTSDCD(**common_model_kwargs)
        case _:
            if model_params.use_forced_latents:
                from climatem.model.tsdcd_latent_hierarchy import HierarchicalLatentTSDCD
                logger.info("Instantiate Hierarchical LatentTSDCD! Forcings in latent space")
                model = HierarchicalLatentTSDCD(
                    **common_model_kwargs,
                    d_z_global=experiment_params.d_z_global,
                    nonlinear_global_dynamics=model_params.nonlinear_global_dynamics,
                )
                
            else:
                from climatem.model.tsdcd_latent_hierarchy_raw import HierarchicalLatentTSDCD
                logger.info("Instantiate Hierarchical LatentTSDCD! Forcings as condition")
                memory_years = list(getattr(data_params, "global_memory_years", None) or [])
                extra_labels = [f"mem{y:g}y" for y in memory_years] + (
                    ["ebm"] if getattr(data_params, "global_forcing_ebm", None) else []
                ) + (
                    ["aer"] if getattr(data_params, "spatial_forcing_ebm", False) else []
                )  # thesis opt-in: channels after the 6 lag values
                assert model_params.use_exogenous, "use_exogenous must be enabled to use raw forcings"
                model = HierarchicalLatentTSDCD(
                    **common_model_kwargs,
                    d_z_global=experiment_params.d_z_global,
                    nonlinear_global_dynamics=model_params.nonlinear_global_dynamics,
                    # thesis opt-in (defaults reproduce Shan's model)
                    global_transition=model_params.global_transition,
                    attention_dim=model_params.attention_dim,
                    attention_gate=model_params.attention_gate,
                    attention_gate_init=model_params.attention_gate_init,
                    attention_gate_coeff=model_params.attention_gate_coeff,
                    attention_gate_anchor=model_params.attention_gate_anchor,
                    # thesis opt-in: forcing-memory channels appended to the 6 lag values (None = Shan's tau + 1)
                    n_forcing_lags=(len(RESPONSE_INTERVALS) + len(extra_labels)) if extra_labels else None,
                    forcing_memory_labels=extra_labels,
                    global_to_map=model_params.global_to_map,  # thesis opt-in: direct z2 -> map route
                    forcing_response=getattr(model_params, "forcing_response", "free"),  # thesis: fixed forcing shape
                    aerosol_response_target=getattr(model_params, "aerosol_response_target", "global"),
                    forcing_response_per_gas=getattr(model_params, "forcing_response_per_gas", False),
                    physics_co2=getattr(model_params, "physics_co2", None),
                    physics_ch4=getattr(model_params, "physics_ch4", None),
                )
        # case _:
        #     raise ValueError(
        #         f"Unsupported d_z_global={experiment_params.d_z_global}"
        #     )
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
        name = f"savar_{savar_params.linearity}_{savar_params.is_forced}_{savar_params.difficulty}_{savar_params.n_per_col**2}_nlinmix_{model_params.nonlinear_mixing}_nlindyn_{model_params.nonlinear_dynamics}"
        if experiment_params.d_z_global > 0:
            name += "_hvae"

    else:
        name = f"{start_name}_{second_name_name}_{train_params.valid_freq}_var_{data_var_ids_str}_nlinmix_{model_params.nonlinear_mixing}_nlindyn_{model_params.nonlinear_dynamics}_tau_{experiment_params.tau}_z_{experiment_params.d_z}_lr_{train_params.lr}_bs_{data_params.batch_size}"
    if len(data_params.in_var_ids) == 5:
        from climatem.model.train_model_multi import TrainingLatent
        logger.info("Multiple global and spatial forcings! Importing from train_model_multi")
    else:
        from climatem.model.train_model import TrainingLatent

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_path = exp_path / f"{name}_{timestamp}"

    os.makedirs(exp_path, exist_ok=False)
    print(f"The experiment name is {exp_path}")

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
    hp["plot_params"] = plot_params.__dict__
    hp["savar_params"] = savar_params.__dict__
    hp["rollout_params"] = rollout_params.__dict__
    with open(exp_path / "params.json", "w") as file:
        json.dump(hp, file, indent=4)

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
        
        adj_permuted = permute_matrices(
            experiment_params.lat,
            experiment_params.lon, 
            modes_inferred,
            modes_gt,
            adj,
            tau,
        )

        # adj_permuted = adj_permuted[::-1]

        metrics["shd"] = str(shd(adj_permuted, adj_gt))
        precision, recall = precision_recall(adj_permuted, adj_gt)
        metrics["precision"], metrics["recall"] = str(precision), str(recall)
        errors = edge_errors(adj_permuted, adj_gt)
        metrics["tp"] = str(errors["tp"])
        metrics["fp"] = str(errors["fp"])
        metrics["tn"] = str(errors["tn"])
        metrics["fn"] = str(errors["fn"])
        metrics["f1_score"] = str((2 * precision * recall)/(precision + recall))
        metrics["n_edge_adj_gt"] = str(np.sum(adj_gt))
        metrics["n_edge_adj_permuted"] = str(np.sum(adj_permuted))
        metrics["execution_time"] = str(time.time() - t0)

        for key, val in valid_loss.items():
            metrics[key] = str(val)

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
        or experiment_params.d_z_global < 0
    ):
        raise ValueError("When using latent model, you need to define d_z and d_x with integer values greater than 0; and d_z_global greater or equal to 0")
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
    if model_params.instantaneous and not model_params.instantaneous_forcing:
        raise ValueError(
            "If instantaneous effects among climate variables are enabled, instantaneous effects from forcing variables to climate variables must also be enabled."
        )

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
    if params["data_params"].get("x4_data_dir"):
        params["data_params"]["x4_data_dir"] = params["data_params"]["x4_data_dir"].replace("$SCRATCH", scratch_path)
    if params["data_params"].get("extra_train_data_dir"):
        params["data_params"]["extra_train_data_dir"] = params["data_params"]["extra_train_data_dir"].replace(
            "$SCRATCH", scratch_path
        )
    logger.info("new data path: %s", params["data_params"]["data_dir"])

    params["exp_params"]["exp_path"] = params["exp_params"]["exp_path"].replace("$SCRATCH", scratch_path)
    logger.info("new exp path: %s", params["exp_params"]["exp_path"])

    # get directory of project via current file (aka .../climatem/scripts/main_picabu.py)
    params["data_params"]["icosahedral_coordinates_path"] = params["data_params"]["icosahedral_coordinates_path"].replace("$CLIMATEMDIR", root_path.absolute().as_posix())
    logger.info("new icosahedron path: %s", params["data_params"]["icosahedral_coordinates_path"])

    experiment_params = expParams(**params["exp_params"])
    data_params = dataParams(**params["data_params"])
    # gt_params = gtParams(**params["gt_params"])
    train_params = trainParams(**params["train_params"])
    model_params = modelParams(**params["model_params"])
    optim_params = optimParams(**params["optim_params"])
    plot_params = plotParams(**params["plot_params"])
    savar_params = savarParams(**params["savar_params"])
    rollout_params = rolloutParams(**params["rollout_params"])





    #Overwrite arguments if using savar
    if "savar" in data_params.in_var_ids:
        experiment_params.lat = int(savar_params.comp_size * savar_params.n_per_col)
        experiment_params.lon = int(savar_params.comp_size * savar_params.n_per_col)
        experiment_params.d_x = int(experiment_params.lat * experiment_params.lon)
        plot_params.savar = True
        separate_impact_by_scales = False # leave logic for apply forcing on different levels
        #  SAVAR DATA has not yet integrate the ch4 and so2 forcings
        model_params.n_forced_latents_ch4 = 0
        model_params.d_y_ch4 = 0
        model_params.n_forced_latents_so2 = 0
        model_params.d_y_so2 = 0
        #Below is coherent with savar data generation 
        if savar_params.use_correct_hyperparams:
            n_climate_latents = int(savar_params.n_per_col**2) #+ 1 

            experiment_params.d_z = n_climate_latents
            # d_y_aerosol = n_forced_latents_aerosol**2

            if model_params.use_forced_latents:
                experiment_params.d_z = n_climate_latents + model_params.n_forced_latents_co2 + model_params.n_forced_latents_aerosol
                if experiment_params.d_z_global == 1 and separate_impact_by_scales:
                    # Hierarchical model: 
                        # aerosol -> local latent
                        # CO2 -> global latent
                        experiment_params.d_z = n_climate_latents + model_params.n_forced_latents_aerosol
                        experiment_params.d_z_global += model_params.n_forced_latents_co2


            print(f"using the correct parameters dz-{experiment_params.d_z} and dz_global{experiment_params.d_z_global}")        
            if not savar_params.is_forced:
                model_params.use_exogenous = False
            n_lag = experiment_params.tau #+ 1 
            if savar_params.difficulty == "easy":
                optim_params.sparsity_upper_threshold = 1/(experiment_params.d_z*n_lag) #expected N out of N^2*tau total links
            if savar_params.difficulty == "med_easy":
                optim_params.sparsity_upper_threshold = 2/(experiment_params.d_z*n_lag) #expected 2N out of N^2*tau total links
            if savar_params.difficulty == "med_hard":
                optim_params.sparsity_upper_threshold = 3/(experiment_params.d_z*n_lag) #expected 3N out of N^2*tau total links
            if savar_params.difficulty == "hard":
                optim_params.sparsity_upper_threshold = (experiment_params.d_z + 1) / (2*experiment_params.d_z*n_lag) #expected N((N+1)/2) out of N^2*tau total links (N + N*(N-1)/2)

    else:
        # Very important! Otherwise model params can be wrong
        print("data_params.in_var_ids")
        if "co2mass" not in data_params.in_var_ids:
            model_params.n_forced_latents_co2 = 0
            model_params.d_y_co2 = 0
            logger.info("co2mass is not found in the input variable list, set its latents to zero")

        if "ch4global" not in data_params.in_var_ids:
            model_params.n_forced_latents_ch4 = 0
            model_params.d_y_ch4 = 0
            logger.info("ch4global is not found in the input variable list, set its latents to zero")

        if "mmrbc" not in data_params.in_var_ids:
            model_params.n_forced_latents_aerosol = 0
            model_params.d_y_aerosol = 0
            logger.info("mmrbc is not found in the input variable list, set its latents to zero")

        if "so2" not in data_params.in_var_ids:
            model_params.n_forced_latents_so2 = 0
            model_params.d_y_so2 = 0
            logger.info("so2 is not found in the input variable list, set its latents to zero")
            
      
        plot_params.savar = False
        if model_params.use_forced_latents:
            n_climate_latents = experiment_params.d_z
            experiment_params.d_z = n_climate_latents + model_params.n_forced_latents_co2 + model_params.n_forced_latents_aerosol + model_params.n_forced_latents_ch4 + model_params.n_forced_latents_so2

    assert_args(
        experiment_params,
        data_params,
        # gt_params,
        optim_params,
    )

    main(experiment_params, data_params, train_params, model_params, optim_params, plot_params, savar_params,rollout_params)
