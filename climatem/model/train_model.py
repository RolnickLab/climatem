"""
Training loop for LatentTSDCD using the Augmented Lagrangian Method (ALM).

This module implements the full training pipeline for the LatentTSDCD causal discovery model, including multi-phase
training (encoder/decoder warmup followed by joint optimization with causal graph learning), ALM-based constrained
optimization (orthogonality, sparsity, and acyclicity constraints), loss computation (ELBO, CRPS, spectral losses,
forcing losses), validation, checkpoint saving, and integration with HuggingFace Accelerate for distributed training.
"""

import numpy as np
import torch
import torch.distributions as dist
from geopy import distance
from torch.profiler import ProfilerActivity

from climatem.model.dag_optim import compute_dag_constraint
from climatem.model.prox import monkey_patch_RMSprop
from climatem.model.utils import ALM
from climatem.plotting.plot_model_output import Plotter
from climatem.plotting.plot_savar_output import SavarPlotter
from climatem.utils import get_logger

logger = get_logger(__name__)

# Euler-Mascheroni constant, used in Gumbel distribution CDF for GEV loss computation (duplicated from tsdcd_latent.py)
euler_mascheroni = 0.57721566490153286060


class TrainingLatent:
    """
    Training wrapper for the LatentTSDCD causal discovery model.

    This class manages the complete training loop for causal discovery with
    latent variables, including data loading, loss computation, validation,
    plotting, and checkpoint saving.

    Training proceeds in two phases:

    - **Phase 1** (first ``patience`` iterations): Only the encoder and decoder
      are optimized, allowing the autoencoder to learn meaningful latent
      representations before introducing causal graph learning.
    - **Phase 2** (remaining iterations): Joint optimization of the encoder,
      decoder, and the learnable causal graph structure. ALM constraints
      (orthogonality on decoder weights, sparsity on the adjacency matrix,
      and optionally acyclicity for instantaneous connections) are gradually
      enforced via penalty terms and Lagrange multipliers with automatic
      mu (penalty weight) scaling.

    Once all ALM constraints converge, training continues without penalties
    until validation loss patience is exhausted, at which point the learned
    adjacency matrix is thresholded to a binary graph and training resumes
    briefly for fine-tuning.

    Parameters
    ----------
    model : LatentTSDCD
        The causal discovery model to train.
    datamodule : CausalClimateDataModule
        Provides train and validation dataloaders.
    data_params, exp_params, gt_params, model_params, train_params,
    optim_params, plot_params, savar_params : dataclass
        Configuration parameter objects (see ``climatem.config``).
    save_path : pathlib.Path
        Directory for model checkpoints and intermediate outputs.
    plots_path : pathlib.Path
        Directory for training visualizations.
    best_metrics : dict
        Dictionary to store best validation metrics.
    d : int
        Number of observed climate variables.
    accelerator : accelerate.Accelerator
        HuggingFace Accelerate instance for distributed training.
    wandbname : str, optional
        Name for the Weights & Biases run.
    profiler : bool, optional
        Whether to enable PyTorch profiling.
    profiler_path : str, optional
        Output path for profiler traces.
    """

    def __init__(
        self,
        model,
        datamodule,
        data_params,
        exp_params,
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
        wandbname="unspecified",
        profiler=False,
        profiler_path="./log",
    ):
        # TODO(dev): Consider whether profiler should be a constructor arg or a separate config option
        self.accelerator = accelerator
        self.model = model
        self.model.to(accelerator.device)
        self.datamodule = datamodule
        self.data_loader_train = iter(datamodule.train_dataloader(accelerator=accelerator))
        self.data_loader_val = iter(datamodule.val_dataloader())
        self.coordinates = datamodule.coordinates
        self.data_params = data_params
        self.exp_params = exp_params
        self.train_params = train_params
        self.optim_params = optim_params
        self.constraint_func = model_params.constraint_func

        if optim_params.scheduler_spectra is not None and optim_params.scheduler_spectra[0] != 0:
            optim_params.scheduler_spectra.insert(0, 0)
        self.coefs_scheduler_spectra = (
            None
            if optim_params.scheduler_spectra is None
            else np.linspace(0, 1, len(optim_params.scheduler_spectra), endpoint=True)
        )

        self.plot_params = plot_params
        self.savar_params = savar_params
        self.best_metrics = best_metrics
        self.save_path = save_path
        self.plots_path = plots_path
        self.wandbname = wandbname

        self.latent = exp_params.latent
        # self.no_gt = gt_params.no_gt
        # self.debug_gt_z = gt_params.debug_gt_z
        self.d_z = exp_params.d_z
        self.no_w_constraint = model_params.no_w_constraint

        self.d = d
        self.patience = train_params.patience
        self.best_valid_loss = np.inf

        self.batch_size = datamodule.hparams.batch_size
        self.tau = exp_params.tau
        self.future_timesteps = exp_params.future_timesteps
        self.d_x = exp_params.d_x
        self.lat = exp_params.lat
        self.lon = exp_params.lon
        self.instantaneous = model_params.instantaneous

        self.patience_freq = 50
        self.iteration = 1
        self.logging_iter = 0
        self.converged = False
        self.thresholded = False
        self.ended = False

        self.profiler = profiler
        self.profiler_path = profiler_path

        # collection of lists to store relevant metrics
        self.train_loss_list = []
        self.train_elbo_list = []
        self.train_recons_list = []
        self.train_kl_list = []
        self.train_sparsity_reg_list = []
        self.train_connect_reg_list = []
        self.train_ortho_cons_list = []
        self.train_ortho_vector_cons_list = []
        self.train_acyclic_cons_list = []
        self.mu_ortho_list = []
        self.gamma_ortho_list = []
        self.h_ortho_list = []

        # add the crps
        self.train_crps_loss_list = []

        # add the spectral loss
        self.train_spectral_loss_list = []

        # add the temporal spectral loss
        self.train_temporal_spectral_loss_list = []

        self.train_sparsity_cons_list = []
        self.train_transition_var_list = []
        self.mu_sparsity_list = []
        self.gamma_sparsity_list = []

        self.valid_loss_list = []
        self.valid_elbo_list = []
        self.valid_recons_list = []
        self.valid_kl_list = []
        self.valid_sparsity_reg_list = []
        self.valid_connect_reg_list = []
        self.valid_ortho_cons_list = []
        self.valid_ortho_vector_cons_list = []
        self.valid_acyclic_cons_list = []
        self.valid_sparsity_cons_list = []
        self.valid_transition_var_list = []

        self.best_spatial_spectra_score = None

        # Automatically use SavarPlotter for SAVAR synthetic data, otherwise use standard Plotter
        if plot_params.savar:
            self.plotter = SavarPlotter()
            logger.info("Using SavarPlotter for synthetic SAVAR data visualization")
        else:
            self.plotter = Plotter()
            logger.info("Using standard Plotter for climate data visualization")

        # I think this is just initialising a tensor of zeroes to store results in
        # if not self.no_gt:
        # self.adj_w_tt = torch.zeros(
        #     [int(self.train_params.max_iteration / self.train_params.valid_freq), self.d, self.d_x, self.d_z]
        # )
        # if self.instantaneous:
        #     self.adj_tt = torch.zeros(
        #         [
        #             int(self.train_params.max_iteration / self.train_params.valid_freq),
        #             self.tau + 1,
        #             self.d * self.d_z,
        #             self.d * self.d_z,
        #         ]
        #     )
        # else:
        #     self.adj_tt = torch.zeros(
        #         [
        #             int(self.train_params.max_iteration / self.train_params.valid_freq),
        #             self.tau,
        #             self.d * self.d_z,
        #             self.d * self.d_z,
        #         ]
        #     )
        # self.model.mask.fix(self.gt_dag)

        self.logvar_encoder_tt = []
        self.logvar_decoder_tt = []
        self.logvar_transition_tt = []

        # optimizer
        if self.optim_params.optimizer == "sgd":
            self.optimizer = torch.optim.SGD(model.parameters(), lr=self.train_params.lr)
        elif self.optim_params.optimizer == "rmsprop":
            monkey_patch_RMSprop(torch.optim.RMSprop)
            self.optimizer = torch.optim.RMSprop(model.parameters(), lr=self.train_params.lr)
        else:
            raise NotImplementedError(f"optimizer {self.optim_params.optimizer} is not implemented")
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(
            self.optimizer, milestones=self.train_params.lr_scheduler_epochs, gamma=self.train_params.lr_scheduler_gamma
        )

        # prepare the model, optimizer, data loader, and scheduler using Accerate for distributed training
        logger.info("Preparing all the models here!")
        self.data_loader_train, self.model, self.optimizer, self.scheduler = accelerator.prepare(
            self.data_loader_train, self.model, self.optimizer, self.scheduler
        )

        # compute constraint normalization
        with torch.no_grad():
            d = getattr(model, "n_total", model.d * model.d_z)
            full_adjacency = torch.ones((d, d)) - torch.eye(d)
            self.acyclic_constraint_normalization = compute_dag_constraint(full_adjacency).item()

            if self.latent:
                # Ortho normalization only applies to climate latents.
                # x model.d: with d>1 the summed per-variable ortho violations and the
                # (d*d_z)^2 adjacency both scale with d — keep h magnitudes comparable
                # to the d=1 case so ALM thresholds don't need retuning.
                n_climate = getattr(model, "n_climate_latents", self.d_z)
                self.ortho_normalization = self.d_x * n_climate  # per-block scale, matches d=1 tuning
                # Sparsity fraction is (active edges) / (possible edges among the
                # TRUE latents). With per-variable d_z, "spare" latents are fixed out
                # of the graph, so the denominator uses the valid-latent count, not
                # the padded d*d_z. For d=1 / uniform d_z, n_valid == d*d_z exactly,
                # so this is byte-identical to the previous behaviour.
                valid_flat = getattr(model, "latent_valid_flat", None)
                n_valid = int(valid_flat.sum().item()) if valid_flat is not None else model.d * self.d_z
                if self.instantaneous:
                    self.sparsity_normalization = (self.tau + 1) * n_valid**2
                else:
                    self.sparsity_normalization = self.tau * n_valid**2

    def train_with_QPM(self):  # noqa: C901
        """
        Optimize a problem under constraint using the Augmented Lagragian method (or QPM).

        We train in 3 phases: first with ALM, then until
        the likelihood remain stable, then continue after thresholding
        the adjacency matrix
        """

        self.accelerator.init_trackers(
            "gpu-code-wandb",
            init_kwargs={"wandb": {"name": self.wandbname}},
        )

        # initialize ALM/QPM for orthogonality and acyclicity constraints
        # Orthogonality constraint only applies to climate latents (not forcing latents)
        n_climate = getattr(self.model, "n_climate_latents", self.d_z)
        self.n_climate_latents = n_climate  # Store for later use
        # Ortho violation is a flat column of per-variable (n_climate_i x n_climate_i)
        # Gram-deviation entries concatenated over variables. For uniform d_z this is
        # d * n_climate^2 entries, matching the old (d*n_climate, n_climate) stack size.
        ncpv = getattr(self.model, "n_climate_per_var", [n_climate] * self.model.d)
        ortho_entries = int(sum(c * c for c in ncpv))

        self.ALM_ortho = ALM(
            self.optim_params.ortho_mu_init,
            self.optim_params.ortho_mu_mult_factor,
            self.optim_params.ortho_omega_gamma,
            self.optim_params.ortho_omega_mu,
            self.optim_params.ortho_h_threshold,
            self.optim_params.ortho_min_iter_convergence,
            dim_gamma=(ortho_entries, 1),  # flat per-variable ragged blocks
            valid_freq=self.train_params.valid_freq,
            mu_max=getattr(self.optim_params, "alm_mu_max", float("inf")),
        )

        self.ALM_sparsity = ALM(
            self.optim_params.sparsity_mu_init,
            self.optim_params.sparsity_mu_mult_factor,
            self.optim_params.sparsity_omega_gamma,
            self.optim_params.sparsity_omega_mu,
            self.optim_params.sparsity_h_threshold,
            self.optim_params.sparsity_min_iter_convergence,
            # dim_gamma=(1,),
            valid_freq=self.train_params.valid_freq,
            # Sparsity gets its OWN ceiling when configured: it and ortho need very
            # different ones (ortho converges at 1e5; sparsity annihilates the graph
            # there), so a single shared alm_mu_max cannot serve both. Unset == shared
            # value == historical behaviour.
            mu_max=(
                getattr(self.optim_params, "sparsity_mu_max", None)
                or getattr(self.optim_params, "alm_mu_max", float("inf"))
            ),
        )

        if self.instantaneous:
            # here we add the acyclicity constraint if the instantaneous connections are interesting
            self.QPM_acyclic = ALM(
                self.optim_params.acyclic_mu_init,
                self.optim_params.acyclic_mu_mult_factor,
                self.optim_params.acyclic_omega_gamma,
                self.optim_params.acyclic_omega_mu,
                self.optim_params.acyclic_h_threshold,
                self.optim_params.acyclic_min_iter_convergence,
                # dim_gamma=(1,),
                valid_freq=self.train_params.valid_freq,
                mu_max=getattr(self.optim_params, "alm_mu_max", float("inf")),
            )

        if self.profiler:

            # we should have this function elsewhere. It is rarely used.
            def trace_handler(p):
                logger.debug("Printing profiler key averages from trace handler!")
                output_cpu = p.key_averages().table(sort_by="cpu_time_total", row_limit=20)
                output_cuda = p.key_averages().table(sort_by="cuda_time_total", row_limit=20)
                logger.debug(output_cpu)
                logger.debug(output_cuda)

            prof = torch.profiler.profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                schedule=torch.profiler.schedule(wait=5, warmup=5, active=1, repeat=1),
                on_trace_ready=torch.profiler.tensorboard_trace_handler("./log/profiler_traces"),
                # using the torch tensorboard handler
                # on_trace_ready=torch.profiler.export_chrome_trace(self.profiler_path),
                # on_trace_ready=trace_handler,
                profile_memory=True,
                record_shapes=True,
                with_stack=True,
                use_cuda=True,
            )
            prof.start()
            # print out the output of the profiler

        while self.iteration < self.train_params.max_iteration and not self.ended:
            if self.plot_params.savar and self.iteration == 1 and hasattr(self.plotter, "prepare_savar_context"):
                logger.info("[SAVAR] GT diagnostics triggered at iteration 1")
                self.plotter.prepare_savar_context(self)

            # train and valid step
            self.train_step()
            self.scheduler.step()
            if self.profiler:
                prof.step()

            if self.iteration % self.train_params.valid_freq == 0:
                self.logging_iter += 1
                self.valid_step()
                self.log_losses()

                # if self.iteration % 2000:
                #     print("valid_loss_list last 10!!")
                #     print(self.valid_loss_list[-10:])

                # log these metrics to wandb every print_freq...
                #  multiple metrics here...
                if self.iteration % (self.plot_params.print_freq) == 0:
                    # altered to use the accelerator.log function
                    self.accelerator.log(
                        {
                            "kl_train": self.train_kl,
                            "loss_train": self.train_loss,
                            "recons_train": self.train_recons,
                            "kl_valid": self.valid_kl,
                            "loss_valid": self.valid_loss,
                            "recons_valid": self.valid_recons,
                            "nll_train": self.train_nll,
                            "nll_valid": self.valid_nll,
                            "mae_recons_train": self.train_mae_recons,
                            "mae_pred_train": self.train_mae_pred,
                            "mae_persistence_train": self.train_mae_persistence,
                            "mae_recons_valid": self.val_mae_recons,
                            "mae_pred_valid": self.val_mae_pred,
                            "mse_recons_train": self.train_mse_recons,
                            "forcing_loss_co2": self.train_forcing_co2_loss,
                            "forcing_loss_aerosol": self.train_forcing_aerosol_loss,
                            "forcing_latent_supervision": self.train_forcing_latent_loss,
                            "mse_pred_train": self.train_mse_pred,
                            "mse_recons_valid": self.val_mse_recons,
                            "mse_pred_valid": self.val_mse_pred,
                            "var_original_train": self.train_var_original,
                            "var_recons_train": self.train_var_recons,
                            "var_pred_train": self.train_var_pred,
                            "var_original_valid": self.val_var_original,
                            "var_recons_val": self.val_var_recons,
                            "var_pred_valid": self.val_var_pred,
                            "mae_recons_valid_1": self.val_mae_recons_1,
                            "mae_recons_valid_2": self.val_mae_recons_2,
                            "mae_recons_valid_3": self.val_mae_recons_3,
                            "mae_recons_valid_4": self.val_mae_recons_4,
                            "mae_pred_valid_1": self.val_mae_pred_1,
                            "mae_pred_valid_2": self.val_mae_pred_2,
                            "mae_pred_valid_3": self.val_mae_pred_3,
                            "mae_pred_valid_4": self.val_mae_pred_4,
                            "mae_recons_train_1": self.train_mae_recons_1,
                            "mae_recons_train_2": self.train_mae_recons_2,
                            "mae_recons_train_3": self.train_mae_recons_3,
                            "mae_recons_train_4": self.train_mae_recons_4,
                            "mae_pred_train_1": self.train_mae_pred_1,
                            "mae_pred_train_2": self.train_mae_pred_2,
                            "mae_pred_train_3": self.train_mae_pred_3,
                            "mae_pred_train_4": self.train_mae_pred_4,
                            "spectral_loss_train": self.train_spectral_loss,
                            "temporal_spectral_loss_train": self.train_temporal_spectral_loss,
                            "crps_loss_train": self.train_crps_loss,
                        }
                    )

                else:
                    self.accelerator.log(
                        {
                            "kl_train": self.train_kl,
                            "loss_train": self.train_loss,
                            "recons_train": self.train_recons,
                            "kl_valid": self.valid_kl,
                            "loss_valid": self.valid_loss,
                            "recons_valid": self.valid_recons,
                            "forcing_loss_co2": self.train_forcing_co2_loss,
                            "forcing_loss_aerosol": self.train_forcing_aerosol_loss,
                            "forcing_latent_supervision": self.train_forcing_latent_loss,
                        }
                    )

                # print and plot losses
                # TODO(dev): The plotting frequency is hard to control and unintuitive; update the code here
                if self.iteration % (self.plot_params.print_freq) == 0:
                    self.print_results()

            if self.logging_iter > 0 and self.iteration % (self.plot_params.plot_freq) == 0:
                logger.info(f"Plotting Iteration {self.iteration}")
                self.plotter.plot_sparsity(self)
                # TODO(dev): Propagate the path for saving coordinates and adjacency matrices
                if not self.plot_params.savar:
                    self.plotter.save_coordinates_and_adjacency_matrices(self)
                torch.save(self.model.state_dict(), self.save_path / f"model_{self.iteration}.pth")

                # try to use the accelerator.save function here
                self.accelerator.save_state(output_dir=self.save_path)

            if not self.converged:

                # train with penalty method
                # NOTE: here valid_freq is critical for updating the parameters of the ALM method!
                # this is easy to miss - perhaps we should implement another parameter for this.
                alm_update_loss_list = (
                    self.valid_loss_list if self.optim_params.udpate_ALM_using_valid else self.train_loss_list
                )

                if self.iteration % self.train_params.valid_freq == 0:
                    self.ALM_ortho.update(self.iteration, self.valid_ortho_vector_cons_list, alm_update_loss_list)
                    # updating ALM_sparsity here
                    self.ALM_sparsity.update(self.iteration, self.valid_sparsity_cons_list, alm_update_loss_list)

                    # This iteration value should be explored.
                    if self.iteration > 1000:
                        if not self.no_w_constraint:
                            ortho_converged = self.ALM_ortho.has_converged
                            sparsity_converged = self.ALM_sparsity.has_converged
                        else:
                            self.converged = True
                    else:
                        ortho_converged = False
                        sparsity_converged = False

                    # if has_increased_mu then reinitialize the optimizer?
                    if self.ALM_ortho.has_increased_mu:
                        if self.optim_params.optimizer == "sgd":
                            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.train_params.lr)
                        elif self.optim_params.optimizer == "rmsprop":
                            self.optimizer = torch.optim.RMSprop(self.model.parameters(), lr=self.train_params.lr)

                    # Repeat for sparsity constraint?
                    if self.ALM_sparsity.has_increased_mu:
                        if self.optim_params.optimizer == "sgd":
                            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.train_params.lr)
                        elif self.optim_params.optimizer == "rmsprop":
                            self.optimizer = torch.optim.RMSprop(self.model.parameters(), lr=self.train_params.lr)

                    if self.instantaneous:
                        self.QPM_acyclic.update(self.iteration, self.valid_acyclic_cons_list, alm_update_loss_list)
                        acyclic_converged = self.QPM_acyclic.has_converged
                        # TODO: add optimizer reinit
                        if self.QPM_acyclic.has_increased_mu:
                            if self.optim_params.optimizer == "sgd":
                                self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.train_params.lr)
                            elif self.optim_params.optimizer == "rmsprop":
                                self.optimizer = torch.optim.RMSprop(self.model.parameters(), lr=self.train_params.lr)
                        self.converged = ortho_converged & acyclic_converged
                    else:
                        # self.converged = ortho_converged
                        self.converged = ortho_converged & sparsity_converged
            else:
                # continue training without penalty method
                if not self.thresholded and self.iteration % self.patience_freq == 0:
                    if not self.has_patience(self.train_params.patience, self.valid_loss):
                        self.threshold()
                        self.patience = self.train_params.patience_post_thresh
                        self.best_valid_loss = np.inf
                # continue training after thresholding
                else:
                    if self.iteration % self.patience_freq == 0:
                        if not self.has_patience(self.train_params.patience_post_thresh, self.valid_loss):
                            self.ended = True

            self.iteration += 1

            # might want this for the profiler:
            # if self.profiler:
            #    prof.step()

        if self.iteration >= self.train_params.max_iteration:
            self.threshold()

        torch.save(self.model.state_dict(), self.save_path / "model_thresholded.pth")

        # Save the constraint trajectories. Without these, answering "did the sparsity
        # constraint converge, and when?" required pixel-extracting penalties_*.png —
        # the per-step lists live only in memory and result_metrics.json records a single
        # final value, which can even read worse than the value at convergence because the
        # ALM freezes permanently once converged.
        try:
            np.save(self.save_path / "valid_sparsity_cons_list.npy", np.asarray(self.valid_sparsity_cons_list))
            np.save(self.save_path / "valid_ortho_cons_list.npy", np.asarray(self.valid_ortho_cons_list))
            np.save(self.save_path / "mu_sparsity_list.npy", np.asarray(self.mu_sparsity_list))
        except Exception as exc:
            logger.warning("[trajectories] could not save constraint history: %s", exc)

        # final plotting and printing
        self.plotter.plot_sparsity(self, save=True)

        # Prediction skill of the FINAL, thresholded model. The periodic skill plots fire
        # on print_freq and so stop one plot_freq short of the end — the 4/4 sparsity run
        # was still predicting at iteration 15000 and had collapsed by 20000, with no
        # skill readout covering the collapse. threshold() also hard-binarises the graph
        # at >0.5, which can empty a diffuse adjacency outright, so the post-threshold
        # number is the one that describes the model actually being saved.
        if self.plot_params.savar and hasattr(self.plotter, "plot_prediction_skill"):
            try:
                *_, y_original, y_original_pred, y_original_recons, x_original = self.autoregress_prediction_original(
                    valid=True, timesteps=10
                )
                self.plotter.plot_prediction_skill(
                    self,
                    x_past=x_original[:, -1, :, :].cpu().detach().numpy(),
                    y_true=y_original.cpu().detach().numpy(),
                    y_recons=y_original_recons.cpu().detach().numpy(),
                    y_pred=y_original_pred.cpu().detach().numpy(),
                    path=self.plots_path,
                    iteration=self.iteration,
                    valid=True,
                    plot_through_time=self.plot_params.plot_through_time,
                )
                # The prediction MAPS have the same gap: the loop increments the counter at
                # the end of the body, so with plot_freq=5000 and max_iteration=20000 the
                # last multiple it ever sees is 15000. Iteration 20000 exists only here.
                self.plotter.plot_compare_predictions_savar(
                    x_past=x_original[:, -1, :, :].cpu().detach().numpy(),
                    y_true=y_original.cpu().detach().numpy(),
                    y_recons=y_original_recons.cpu().detach().numpy(),
                    y_hat=y_original_pred.cpu().detach().numpy(),
                    sample=self.plot_sample_index(),
                    lat=self.lat,
                    lon=self.lon,
                    path=self.plots_path,
                    iteration=self.iteration,
                    valid=True,
                    plot_through_time=self.plot_params.plot_through_time,
                    learner=self,
                )
            except Exception as exc:
                logger.warning("[pred skill @ final] failed: %s", exc, exc_info=True)

        self.print_results()

        # wandb.finish()
        self.accelerator.end_training()

        valid_loss = {
            "valid_loss": self.valid_loss,
            "best_valid_loss": self.best_valid_loss,
            "valid_loss1": -self.valid_loss_list[-1],
            "valid_loss2": -self.valid_loss_list[-2],
            "valid_loss3": -self.valid_loss_list[-3],
            "valid_loss4": -self.valid_loss_list[-4],
            "valid_loss5": -self.valid_loss_list[-5],
            "valid_neg_elbo": self.valid_nll,
            "valid_recons": self.valid_recons,
            "valid_kl": self.valid_kl,
            "valid_sparsity_reg": self.valid_sparsity_reg,
            "valid_ortho_cons": torch.sum(self.valid_ortho_cons).item(),
            "valid_sparsity_cons": self.valid_sparsity_cons,
            "valid_transition_var": self.valid_transition_var,
        }

        # I guess this is just making sure...
        if self.profiler:
            prof.stop()

        return valid_loss

    def train_step(self):  # noqa: C901

        self.model.train()

        # sample data

        # TODO: send data to gpu in the initialization and sample afterwards
        # x, y = next(self.data_loader_train) #.sample(self.batch_size, valid=False)

        try:
            batch = next(self.data_loader_train)
        except StopIteration:
            self.data_loader_train = iter(self.datamodule.train_dataloader(accelerator=self.accelerator))
            batch = next(self.data_loader_train)

        # Extract data from batch (handles both dict and tuple formats)
        if isinstance(batch, dict):
            # New format with forcings
            x = batch["x"]
            y = batch["y"]
            y_co2 = batch.get("co2_forcing", None)
            y_aerosol = batch.get("aerosol_forcing", None)
            # Extract ground truth forcing latents for supervision
            gt_co2_latent = batch.get("gt_co2_latent", None)
            gt_aerosol_latent = batch.get("gt_aerosol_latent", None)
            # Phase 3: precip GT at target timestep.
            gt_precip = batch.get("gt_precip", None)
            # v2: temp GT at target timestep (used by TempHead + Gamma-shape channel).
            gt_temp = batch.get("gt_temp_target", None)
        else:
            # Legacy format (tuple)
            x, y = batch
            y_co2, y_aerosol = None, None
            gt_co2_latent, gt_aerosol_latent = None, None
            gt_precip = None
            gt_temp = None

        x = torch.nan_to_num(x)
        y = torch.nan_to_num(y)
        if y_co2 is not None:
            y_co2 = torch.nan_to_num(y_co2)
        if y_aerosol is not None:
            y_aerosol = torch.nan_to_num(y_aerosol)
        if gt_co2_latent is not None:
            gt_co2_latent = torch.nan_to_num(gt_co2_latent)
        if gt_aerosol_latent is not None:
            gt_aerosol_latent = torch.nan_to_num(gt_aerosol_latent)
        if gt_precip is not None:
            gt_precip = torch.nan_to_num(gt_precip)
        if gt_temp is not None:
            gt_temp = torch.nan_to_num(gt_temp)

        # y = y[:, 0]
        z = None
        x_bis = torch.clone(x)
        y_pred_all = torch.clone(y)
        nll = 0
        recons = 0
        kl = 0
        forcing_loss_co2 = torch.tensor(0.0, device=self.accelerator.device)
        forcing_loss_aerosol = torch.tensor(0.0, device=self.accelerator.device)
        forcing_latent_loss = torch.tensor(0.0, device=self.accelerator.device)
        precip_recons_loss = torch.tensor(0.0, device=self.accelerator.device)
        temp_recons_loss = torch.tensor(0.0, device=self.accelerator.device)

        # also make the proper prediction, not the reconstruction as we do above
        # With multiple future timesteps we append the prediction to x and compute the nll of next timestep etc..
        # We add to the loss the sum multiplied by the decay in future timesteps
        # we have to take care here to make sure that we have the right tensors with requires_grad
        for k in range(self.future_timesteps):
            (
                nll_bis,
                recons_bis,
                kl_bis,
                y_pred_recons,
                forcing_co2_bis,
                forcing_aerosol_bis,
                forcing_latent_bis,
                precip_recons_bis,
                temp_recons_bis,
            ) = self.get_nll(
                x_bis,
                y[:, k],
                z,
                y_co2,
                y_aerosol,
                gt_co2_latent,
                gt_aerosol_latent,
                gt_precip=gt_precip,
                gt_temp=gt_temp,
            )
            nll += (self.optim_params.loss_decay_future_timesteps**k) * nll_bis
            recons += (self.optim_params.loss_decay_future_timesteps**k) * recons_bis
            kl += (self.optim_params.loss_decay_future_timesteps**k) * kl_bis
            forcing_loss_co2 += (self.optim_params.loss_decay_future_timesteps**k) * forcing_co2_bis
            forcing_loss_aerosol += (self.optim_params.loss_decay_future_timesteps**k) * forcing_aerosol_bis
            forcing_latent_loss += (self.optim_params.loss_decay_future_timesteps**k) * forcing_latent_bis
            precip_recons_loss += (self.optim_params.loss_decay_future_timesteps**k) * precip_recons_bis
            temp_recons_loss += (self.optim_params.loss_decay_future_timesteps**k) * temp_recons_bis
            # Shall we do this if instantaneous??
            if not self.instantaneous:
                y_pred, y_spare, z_spare, pz_mu, pz_std = self.model.predict(x_bis, y[:, k], y_co2, y_aerosol)
            else:
                y_pred = y_pred_recons
            y_pred_all[:, k] = y_pred
            x_bis = torch.cat((x_bis[:, 1:], y_pred.unsqueeze(1)), dim=1)

        del x_bis, y_pred, nll_bis, recons_bis, kl_bis, y_pred_recons

        assert y.shape == y_pred_all.shape

        # compute regularisations constraints/penalties (sparsity and connectivity)
        if self.optim_params.use_sparsity_constraint:
            h_sparsity = self.get_sparsity_violation(
                lower_threshold=0.05, upper_threshold=self.optim_params.sparsity_upper_threshold
            )
            sparsity_reg = self.ALM_sparsity.gamma * h_sparsity + 0.5 * self.ALM_sparsity.mu * h_sparsity**2
            if self.optim_params.binarize_transition and h_sparsity == 0:
                h_sparsity = self.adj_transition_variance()
                sparsity_reg = self.ALM_sparsity.gamma * h_sparsity + 0.5 * self.ALM_sparsity.mu * h_sparsity**2

        else:
            sparsity_reg = self.get_regularisation()
        connect_reg = torch.as_tensor([0.0])
        if self.exp_params.latent and self.optim_params.reg_coeff_connect > 0:
            # TODO: might be interesting to explore this
            connect_reg = self.connectivity_reg()

        # compute constraints (acyclicity and orthogonality)
        h_acyclic = torch.as_tensor([0.0])
        if self.instantaneous and not self.converged:
            h_acyclic = self.get_acyclicity_violation()
        h_ortho = self.get_ortho_violation(self.model.autoencoder.get_w_decoder())

        # Decoder utilization penalty — REACTIVATED for CLIMATE latents (v2 multivar).
        # The original commit disabled this because it targeted *forcing* latents and
        # those are no longer in the observation decoder. But dead *climate* latents
        # remain a real failure mode: with aggressive orthogonality (mu_ortho ≥ 1e5)
        # the model can leave one z_W latent's decoder column near-zero, so that
        # latent carries no signal — which downstream cripples the Temp head
        # (z_T = L_TW · z_W collapses in that direction) and the Precip Gamma head.
        # See docs/MULTIVAR_V2_GUIDE.md § 9.
        #
        # Formula: sum(relu(min_norm − ||W[:, k]||)²) — penalise each climate
        # decoder column whose L2 norm falls below `min_forcing_decoder_norm`
        # (name inherited; applies to climate here). Coefficient is
        # `decoder_utilization_coeff`. Only fires after ortho warmup finishes
        # (schedule_ortho) so the two constraints don't fight during init.
        decoder_utilization_penalty = torch.tensor(0.0, device=self.accelerator.device)
        if self.optim_params.decoder_utilization_coeff > 0 and self.iteration > self.optim_params.schedule_ortho:
            w_decoder = self.model.autoencoder.get_w_decoder()  # list of per-variable (d_x, d_z_i)
            ncpv = getattr(self.model, "n_climate_per_var", None)
            norms = []
            for i, wi in enumerate(w_decoder):
                nc = ncpv[i] if ncpv is not None else wi.shape[1]
                norms.append(torch.norm(wi[:, :nc], dim=0))  # (n_climate_i,)
            climate_decoder_norms = torch.cat(norms)  # all variables' climate columns
            min_norm_threshold = self.optim_params.min_forcing_decoder_norm
            norm_deficit = torch.relu(min_norm_threshold - climate_decoder_norms)
            decoder_utilization_penalty = self.optim_params.decoder_utilization_coeff * torch.sum(norm_deficit**2)

        # compute total loss - here we are removing the sparsity regularisation as we are usings the constraint here.
        loss = nll + connect_reg + sparsity_reg
        if not self.no_w_constraint:
            if self.constraint_func == "sum":
                loss = (
                    loss + torch.sum(self.ALM_ortho.gamma @ h_ortho) + 0.5 * self.ALM_ortho.mu * torch.sum(h_ortho**2)
                )
            elif self.constraint_func == "trace":
                loss = (
                    loss + torch.sum(self.ALM_ortho.gamma * h_ortho) + 0.5 * self.ALM_ortho.mu * torch.sum(h_ortho**2)
                )
        if self.instantaneous:
            loss = loss + 0.5 * self.QPM_acyclic.mu * h_acyclic**2

        # Remove this component if instantaneous and tau = 0?
        # need to be superbly careful here that we are really using predictions, not the reconstruction
        # I was hoping to do this with no_grad, but I do actually need it for the crps loss.
        crps = 0
        spectral_loss = torch.as_tensor([0.0])
        for k in range(self.future_timesteps):
            # This step (predict) could be removed - need to rewrite predict function, to speed things up
            px_mu, px_std = self.model.predict_pxmu_pxstd(
                torch.cat((x[:, k:], y_pred_all[:, :k]), dim=1), y[:, k], y_co2, y_aerosol
            )
            crps += (self.optim_params.loss_decay_future_timesteps**k) * self.get_crps_loss(y[:, k], px_mu, px_std)
            if self.optim_params.spectral_coeff > 0:
                spectral_loss += (self.optim_params.loss_decay_future_timesteps**k) * self.get_spatial_spectral_loss(
                    y[:, k],
                    y_pred_all[:, k],
                    take_log=self.optim_params.take_log_spectra,
                )

        # Remove this component if instantaneous and tau = 0 - actually have a minimum tau for this or set coeff to 0
        if self.tau > 1 and self.optim_params.temporal_spectral_coeff > 0:
            temporal_spectral_loss = self.get_temporal_spectral_loss(x, y, y_pred_all)
        else:
            temporal_spectral_loss = torch.as_tensor([0.0])
        # print(f"loss: {loss}, crps: {crps}, spectral: {spectral_loss}, temporal: {temporal_spectral_loss}")
        # add the spectral loss to the loss
        if self.optim_params.scheduler_spectra is None:
            loss = (
                loss
                + self.optim_params.crps_coeff * crps
                + self.optim_params.spectral_coeff * spectral_loss
                + self.optim_params.temporal_spectral_coeff * temporal_spectral_loss
                + self.optim_params.forcing_co2_coeff * forcing_loss_co2
                + self.optim_params.forcing_aerosol_coeff * forcing_loss_aerosol
                + self.optim_params.forcing_latent_supervision_coeff * forcing_latent_loss
                + self.optim_params.precip_recons_coeff * precip_recons_loss
                + self.optim_params.temp_recons_coeff * temp_recons_loss
                + decoder_utilization_penalty
            )
        else:
            coef = 0
            for new_coef, iter_schedule in zip(self.coefs_scheduler_spectra, self.optim_params.scheduler_spectra):
                if self.iteration >= iter_schedule:
                    coef = new_coef
                if self.iteration == iter_schedule:
                    logger.info(
                        f"Scheduling spectrum coefficient at iterations {self.optim_params.scheduler_spectra} at coefficients {self.coefs_scheduler_spectra}"
                    )
                    logger.info(f"Updating spectral coefficient to {coef} at iteration {self.iteration}!!")
            loss = (
                loss
                + self.optim_params.crps_coeff * crps
                + coef
                * (
                    self.optim_params.spectral_coeff * spectral_loss
                    + self.optim_params.temporal_spectral_coeff * temporal_spectral_loss
                )
                + self.optim_params.forcing_co2_coeff * forcing_loss_co2
                + self.optim_params.forcing_aerosol_coeff * forcing_loss_aerosol
                + self.optim_params.forcing_latent_supervision_coeff * forcing_latent_loss
                + self.optim_params.precip_recons_coeff * precip_recons_loss
                + self.optim_params.temp_recons_coeff * temp_recons_loss
                + decoder_utilization_penalty
            )
        # backprop
        # mask_prev = self.model.mask.param.clone()
        # as recommended by https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html#use-parameter-grad-none-instead-of-model-zero-grad-or-optimizer-zero-grad
        # self.optimizer.zero_grad()
        self.optimizer.zero_grad(set_to_none=True)
        # loss.backward()
        self.accelerator.backward(loss)
        # for name, param in self.model.named_parameters():
        #     if param.grad is not None and torch.isnan(param.grad).any():
        _, _ = (
            self.optimizer.step() if self.optim_params.optimizer == "rmsprop" else self.optimizer.step()
        ), self.train_params.lr
        # projection of the gradient for w
        if self.model.autoencoder.use_grad_project and not self.no_w_constraint:
            with torch.no_grad():
                # Project raw decoder weights to nonneg (CDSD projected gradient).
                # This now ALSO runs for nonneg_decoder: relu-at-decode was replaced by
                # projection because relu's zero gradient over the negative region made
                # all-negative columns permanently dead (recon/ortho/utilization all
                # blocked at relu' = 0 — the [9,5] dead-latent trap). Decode is linear
                # in w; the clamp keeps it feasible while gradients still reach columns
                # sitting at 0. Forcing columns (use_forced_latents) stay unconstrained,
                # matching the old relu-on-climate-columns-only semantics.
                nonneg = getattr(self.model.autoencoder, "nonneg_decoder", False)
                for wi in self.model.autoencoder.w:
                    if nonneg and getattr(self.model.autoencoder, "use_forced_latents", False):
                        # nonneg_decoder path only: forcing columns stay unconstrained,
                        # matching the relu-on-climate-columns-only semantics this
                        # replaced. When nonneg_decoder is False the legacy behaviour
                        # (clamp every column) is preserved EXACTLY — that flag is set
                        # only by the SAVAR config, so no other pipeline changes.
                        nc = self.model.autoencoder.n_climate_latents
                        wi[:, :nc].clamp_(min=0.0)
                    else:
                        wi.clamp_(min=0.0)

            # assert torch.min(self.model.autoencoder.get_w_decoder()) >= 0.0

        # Log gradient norms for diagnostic purposes (every 100 iterations)
        if self.iteration % 100 == 0:
            # Compute climate encoder gradient norm
            climate_encoder_grads = (
                [p.grad for p in self.model.autoencoder.encoder.parameters() if p.grad is not None]
                if hasattr(self.model.autoencoder, "encoder")
                else []
            )
            if climate_encoder_grads:
                climate_encoder_grad_norm = torch.norm(torch.stack([torch.norm(g) for g in climate_encoder_grads]))
            else:
                climate_encoder_grad_norm = torch.tensor(0.0)

            # Compute forcing encoder gradient norms if using forced latents
            if self.model.use_forced_latents:
                co2_encoder_grads = [
                    p.grad for p in self.model.autoencoder.co2_forcing_encoder_mu.parameters() if p.grad is not None
                ]
                if co2_encoder_grads:
                    co2_encoder_grad_norm = torch.norm(torch.stack([torch.norm(g) for g in co2_encoder_grads]))
                else:
                    co2_encoder_grad_norm = torch.tensor(0.0)

                aerosol_encoder_grads = [
                    p.grad for p in self.model.autoencoder.aerosol_forcing_encoder_mu.parameters() if p.grad is not None
                ]
                if aerosol_encoder_grads:
                    aerosol_encoder_grad_norm = torch.norm(torch.stack([torch.norm(g) for g in aerosol_encoder_grads]))
                else:
                    aerosol_encoder_grad_norm = torch.tensor(0.0)

                self.accelerator.log(
                    {
                        "grad_norm/climate_encoder": climate_encoder_grad_norm.item(),
                        "grad_norm/co2_encoder": co2_encoder_grad_norm.item(),
                        "grad_norm/aerosol_encoder": aerosol_encoder_grad_norm.item(),
                    },
                    step=self.iteration,
                )

        self.train_loss = loss.item()
        self.train_nll = nll.item()
        self.train_recons = recons.item()
        self.train_precip_recons = precip_recons_loss.item()
        self.train_kl = kl.item()
        self.train_sparsity_reg = sparsity_reg.item()
        self.train_connect_reg = connect_reg.item()
        self.train_ortho_cons = h_ortho.detach()  # .detach()
        self.train_acyclic_cons = h_acyclic.item()  # errors with .item() as it is a tensor

        # adding the sparsity constraint to the logs
        self.train_sparsity_cons = h_sparsity.item()  # .detach()
        self.train_transition_var = self.adj_transition_variance().item()

        # adding the crps loss to the logs
        self.train_crps_loss = crps.item()

        # adding the spectral loss to the logs
        self.train_spectral_loss = spectral_loss.item()

        # adding the temporal spectral loss to the logs
        if self.tau > 1 and self.optim_params.temporal_spectral_coeff > 0:
            self.train_temporal_spectral_loss = temporal_spectral_loss.item()
        else:
            self.train_temporal_spectral_loss = torch.as_tensor([0.0])

        # adding the forcing reconstruction losses to the logs
        self.train_forcing_co2_loss = forcing_loss_co2.item()
        self.train_forcing_aerosol_loss = forcing_loss_aerosol.item()
        self.train_forcing_latent_loss = forcing_latent_loss.item()

        if self.iteration % 1000 == 0:
            _inner = getattr(self.model, "module", self.model)
            _phead = getattr(_inner, "precip_head", None)
            if _phead is not None:
                with torch.no_grad():
                    l_param = _phead.L
                    l_grad = l_param.grad
                    grad_norm = float(l_grad.norm().item()) if l_grad is not None else float("nan")
                    logger.info(
                        "[DEBUG iter %d] precip_recons=%.6f L.norm=%.4f L.grad.norm=%.4e",
                        self.iteration,
                        precip_recons_loss.item(),
                        float(l_param.norm().item()),
                        grad_norm,
                    )

        # Debug logging for forcing latent supervision
        if self.iteration % 1000 == 0 and self.model.use_forced_latents:
            logger.debug(
                f"[DEBUG iter {self.iteration}] Forcing losses: "
                f"CO2={forcing_loss_co2.item():.6f}, "
                f"Aerosol={forcing_loss_aerosol.item():.6f}, "
                f"Supervision={forcing_latent_loss.item():.6f}"
            )
            if gt_co2_latent is not None:
                logger.debug(f"  GT latent ranges: CO2=[{gt_co2_latent.min():.3f}, {gt_co2_latent.max():.3f}]")
            else:
                logger.warning("  gt_co2_latent is None - supervision loss not computed!")
            if gt_aerosol_latent is not None:
                logger.debug(
                    f"  GT latent ranges: Aerosol=[{gt_aerosol_latent.min():.3f}, {gt_aerosol_latent.max():.3f}]"
                )
            else:
                logger.warning("  gt_aerosol_latent is None - supervision loss not computed!")
            logger.debug(f"  Decoder utilization penalty: {decoder_utilization_penalty.item():.6f}")

        # # NOTE: here we have the saving, prediction, and analysis of some metrics, which comes at every print_freq
        # # This can be cut if we want faster training...
        # print(f"[GPU] Peak allocated: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
        # print(f"[GPU] Currently allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

        if self.iteration % self.plot_params.print_freq == 0:
            # TODO integrate below in Plotter()

            np.save(self.save_path / "x_true_recons_train.npy", x.cpu().detach().numpy())
            np.save(self.save_path / "y_true_recons_train.npy", y.cpu().detach().numpy())
            np.save(self.save_path / "y_pred_recons_train.npy", y_pred_all.cpu().detach().numpy())

            # also carry out autoregressive predictions
            mse, smape, y_original, y_original_pred, y_original_recons, x_original = (
                self.autoregress_prediction_original(valid=False, timesteps=10)
            )

            # also try the particle filtering approach
            # final_particles = self.particle_filter(x_original, y_original, num_particles=100, timesteps=120)

            self.train_mae_recons = torch.mean(torch.abs(y_original_recons - y_original)).item()
            self.train_mae_pred = torch.mean(torch.abs(y_original_pred - y_original)).item()
            self.train_mae_persistence = torch.mean(torch.abs(y_original - x_original[:, -1, :, :])).item()

            self.train_mse_recons = torch.mean(torch.square(y_original_recons - y_original)).item()
            self.train_mse_pred = torch.mean(torch.square(y_original_pred - y_original)).item()
            self.train_mse_persistence = torch.mean(torch.square(y_original - x_original[:, -1, :, :])).item()

            # include the variance of the predictions
            self.train_var_original = torch.var(y_original).item()
            self.train_var_recons = torch.var(y_original_recons).item()
            self.train_var_pred = torch.var(y_original_pred).item()

            # including per variable metrics, for when we train in the 4 variable case.
            if self.d == 3:
                self.train_mae_recons_1 = torch.mean(torch.abs(y_original_recons[:, 0] - y_original[:, 0])).item()
                self.train_mae_recons_2 = torch.mean(torch.abs(y_original_recons[:, 1] - y_original[:, 1])).item()
                self.train_mae_recons_3 = torch.mean(torch.abs(y_original_recons[:, 2] - y_original[:, 2])).item()
                self.train_mae_recons_4 = 0

                self.train_mae_pred_1 = torch.mean(torch.abs(y_original_pred[:, 0] - y_original[:, 0])).item()
                self.train_mae_pred_2 = torch.mean(torch.abs(y_original_pred[:, 1] - y_original[:, 1])).item()
                self.train_mae_pred_3 = torch.mean(torch.abs(y_original_pred[:, 2] - y_original[:, 2])).item()
                self.train_mae_pred_4 = 0
            else:
                self.train_mae_recons_1 = 0
                self.train_mae_recons_2 = 0
                self.train_mae_recons_3 = 0
                self.train_mae_recons_4 = 0

                self.train_mae_pred_1 = 0
                self.train_mae_pred_2 = 0
                self.train_mae_pred_3 = 0
                self.train_mae_pred_4 = 0

            # choose a random integer in self.batch_size, setting a seed for this
            np.random.seed(0)

            # sample = np.random.randint(0, self.batch_size)

            # Plotting the predictions for three different samples, including the reconstructions and the true values
            # if the shape of the data is icosahedral, we can plot like this:
            if self.iteration % self.plot_params.plot_freq == 0:
                if self.plot_params.savar:
                    # ONE prediction figure per split, on the SAME sample index as the valid
                    # pass, so train and valid are directly comparable. Previously this fired
                    # three times per split with a different random sample each time — 18 SLP
                    # and 18 Temp files per run, which buried the informative plots.
                    self.plotter.plot_compare_predictions_savar(
                        x_past=x_original[:, -1, :, :].cpu().detach().numpy(),
                        y_true=y_original.cpu().detach().numpy(),
                        y_recons=y_original_recons.cpu().detach().numpy(),
                        y_hat=y_original_pred.cpu().detach().numpy(),
                        sample=self.plot_sample_index(),
                        lat=self.lat,
                        lon=self.lon,
                        path=self.plots_path,
                        iteration=self.iteration,
                        valid=False,
                        plot_through_time=self.plot_params.plot_through_time,
                        learner=self,
                    )

                    # Per-variable skill against the benchmark's own predictability
                    # ceiling. The single-sample maps above cannot say whether a shrunken
                    # forecast is the model underperforming or the data being unpredictable;
                    # this scores both variables over the whole batch and reports the gap.
                    try:
                        self.plotter.plot_prediction_skill(
                            self,
                            x_past=x_original[:, -1, :, :].cpu().detach().numpy(),
                            y_true=y_original.cpu().detach().numpy(),
                            y_recons=y_original_recons.cpu().detach().numpy(),
                            y_pred=y_original_pred.cpu().detach().numpy(),
                            path=self.plots_path,
                            iteration=self.iteration,
                            valid=False,
                            plot_through_time=self.plot_params.plot_through_time,
                        )
                    except Exception as exc:
                        logger.warning("[pred skill @ train] failed: %s", exc, exc_info=True)

                    # v2 diagnostic plots — lazy-load artefacts (idempotent, no-op
                    # once loaded), then fire only when Temp GT is on disk.
                    if hasattr(self.plotter, "_ensure_v2_artefacts_loaded"):
                        self.plotter._ensure_v2_artefacts_loaded(self)
                    if getattr(self, "gt_temp_field", None) is not None:
                        try:
                            self.plotter.plot_temp_reconstruction(
                                self,
                                self.datamodule,
                                self.lat,
                                self.lon,
                                self.plots_path,
                            )
                            self.plotter.plot_gamma_shape(self, self.datamodule, self.plots_path)
                            self.plotter.plot_temp_mode_strength_recovered(self, self.plots_path)
                            # L_TW recovery fires less often to keep disk usage small.
                            if self.iteration % (5 * self.plot_params.plot_freq) == 0:
                                self.plotter.plot_temp_L_matrices(self, self.plots_path)
                        except Exception as exc:
                            logger.warning("[v2 plots @ train] failed: %s", exc, exc_info=True)
                elif self.d == 1 or self.d == 2 or self.d == 3 or self.d == 4:
                    self.plotter.plot_compare_predictions_icosahedral(
                        x_past=x_original[:, -1, :, :].cpu().detach().numpy(),
                        y_true=y_original.cpu().detach().numpy(),
                        y_recons=y_original_recons.cpu().detach().numpy(),
                        y_hat=y_original_pred.cpu().detach().numpy(),
                        sample=np.random.randint(0, self.batch_size),
                        coordinates=self.coordinates,
                        path=self.plots_path,
                        iteration=self.iteration,
                        valid=False,
                        plot_through_time=True,
                    )

                    self.plotter.plot_compare_predictions_icosahedral(
                        x_past=x_original[:, -1, :, :].cpu().detach().numpy(),
                        y_true=y_original.cpu().detach().numpy(),
                        y_recons=y_original_recons.cpu().detach().numpy(),
                        y_hat=y_original_pred.cpu().detach().numpy(),
                        sample=np.random.randint(0, self.batch_size),
                        coordinates=self.coordinates,
                        path=self.plots_path,
                        iteration=self.iteration,
                        valid=False,
                        plot_through_time=True,
                    )

                    self.plotter.plot_compare_predictions_icosahedral(
                        x_past=x_original[:, -1, :, :].cpu().detach().numpy(),
                        y_true=y_original.cpu().detach().numpy(),
                        y_recons=y_original_recons.cpu().detach().numpy(),
                        y_hat=y_original_pred.cpu().detach().numpy(),
                        sample=np.random.randint(0, self.batch_size),
                        coordinates=self.coordinates,
                        path=self.plots_path,
                        iteration=self.iteration,
                        valid=False,
                        plot_through_time=True,
                    )
                else:
                    logger.debug("Not plotting predictions.")

        # note that this has been changed to y_pred_recons
        # return x, y, y_pred_all

    # Validation step here.
    def valid_step(self):  # noqa: C901  # noqa: C901
        self.model.eval()

        if len(self.data_loader_val) == 0:
            print("Validation dataloader is empty !!!!")

        with torch.no_grad():
            # sample data
            try:
                batch = next(self.data_loader_val)
            except StopIteration:
                self.data_loader_val = iter(self.datamodule.val_dataloader())
                batch = next(self.data_loader_val)

            # Extract data from batch (handles both dict and tuple formats)
            if isinstance(batch, dict):
                # New format with forcings
                x = batch["x"]
                y = batch["y"]
                y_co2 = batch.get("co2_forcing", None)
                y_aerosol = batch.get("aerosol_forcing", None)
                # Extract ground truth forcing latents for supervision
                gt_co2_latent = batch.get("gt_co2_latent", None)
                gt_aerosol_latent = batch.get("gt_aerosol_latent", None)
                gt_precip = batch.get("gt_precip", None)
                gt_temp = batch.get("gt_temp_target", None)
            else:
                # Legacy format (tuple)
                x, y = batch
                y_co2, y_aerosol = None, None
                gt_co2_latent, gt_aerosol_latent = None, None
                gt_precip = None
                gt_temp = None

            x = torch.nan_to_num(x)
            y = torch.nan_to_num(y)
            if y_co2 is not None:
                y_co2 = torch.nan_to_num(y_co2)
            if y_aerosol is not None:
                y_aerosol = torch.nan_to_num(y_aerosol)
            if gt_co2_latent is not None:
                gt_co2_latent = torch.nan_to_num(gt_co2_latent)
            if gt_aerosol_latent is not None:
                gt_aerosol_latent = torch.nan_to_num(gt_aerosol_latent)
            if gt_precip is not None:
                gt_precip = torch.nan_to_num(gt_precip)
            if gt_temp is not None:
                gt_temp = torch.nan_to_num(gt_temp)

            # x, y = next(self.data_loader_val) #.sample(self.data_loader_val.n_valid - self.data_loader_val.tau, valid=True) #Check they have these features

            # y = y[:, 0]
            # NOTE: sh, z here is if we have a ground truth
            z = None
            x_bis = torch.clone(x)
            y_pred_all = torch.clone(y)
            nll = 0
            recons = 0
            kl = 0
            forcing_loss_co2 = torch.tensor(0.0, device=self.accelerator.device)
            forcing_loss_aerosol = torch.tensor(0.0, device=self.accelerator.device)
            forcing_latent_loss = torch.tensor(0.0, device=self.accelerator.device)
            precip_recons_loss = torch.tensor(0.0, device=self.accelerator.device)
            temp_recons_loss = torch.tensor(0.0, device=self.accelerator.device)

            # also make the proper prediction, not the reconstruction as we do above
            # With multiple future timesteps we append the prediction to x and compute the nll of next timestep etc..
            # We add to the loss the sum multiplied by the decay in future timesteps
            # we have to take care here to make sure that we have the right tensors with requires_grad
            for k in range(self.future_timesteps):
                (
                    nll_bis,
                    recons_bis,
                    kl_bis,
                    y_pred_recons,
                    forcing_co2_bis,
                    forcing_aerosol_bis,
                    forcing_latent_bis,
                    precip_recons_bis,
                    temp_recons_bis,
                ) = self.get_nll(
                    x_bis,
                    y[:, k],
                    z,
                    y_co2,
                    y_aerosol,
                    gt_co2_latent,
                    gt_aerosol_latent,
                    gt_precip=gt_precip,
                    gt_temp=gt_temp,
                )
                nll += (self.optim_params.loss_decay_future_timesteps**k) * nll_bis
                recons += (self.optim_params.loss_decay_future_timesteps**k) * recons_bis
                kl += (self.optim_params.loss_decay_future_timesteps**k) * kl_bis
                forcing_loss_co2 += (self.optim_params.loss_decay_future_timesteps**k) * forcing_co2_bis
                forcing_loss_aerosol += (self.optim_params.loss_decay_future_timesteps**k) * forcing_aerosol_bis
                forcing_latent_loss += (self.optim_params.loss_decay_future_timesteps**k) * forcing_latent_bis
                precip_recons_loss += (self.optim_params.loss_decay_future_timesteps**k) * precip_recons_bis
                temp_recons_loss += (self.optim_params.loss_decay_future_timesteps**k) * temp_recons_bis
                y_pred, y_spare, z_spare, pz_mu, pz_std = self.model.predict(x_bis, y[:, k], y_co2, y_aerosol)
                y_pred_all[:, k] = y_pred
                x_bis = torch.cat((x_bis[:, 1:], y_pred.unsqueeze(1)), dim=1)
                # print(f"y_pred_recons shape {y_pred_recons.shape}")
            del x_bis, y_pred, nll_bis, recons_bis, kl_bis

            # compute regularisations constraints/penalties (sparsity and connectivity)
            h_transition_var = self.adj_transition_variance()
            if self.optim_params.use_sparsity_constraint:
                h_sparsity = self.get_sparsity_violation(
                    lower_threshold=0.05, upper_threshold=self.optim_params.sparsity_upper_threshold
                )
                sparsity_reg = self.ALM_sparsity.gamma * h_sparsity + 0.5 * self.ALM_sparsity.mu * h_sparsity**2
                if self.optim_params.binarize_transition and h_sparsity == 0:
                    h_sparsity = self.adj_transition_variance()
                    sparsity_reg = self.ALM_sparsity.gamma * h_sparsity + 0.5 * self.ALM_sparsity.mu * h_sparsity**2

            else:
                sparsity_reg = self.get_regularisation()
                h_transition_var = self.adj_transition_variance()

            connect_reg = torch.as_tensor([0.0])
            if self.exp_params.latent and self.optim_params.reg_coeff_connect > 0:
                # what is happening here between connectivity_reg and connectivity_reg_complete? See below.
                connect_reg = self.connectivity_reg()

            # compute constraints (acyclicity and orthogonality)
            h_acyclic = torch.as_tensor([0.0])
            # h_ortho = torch.tensor([0.])
            if self.instantaneous and not self.converged:
                h_acyclic = self.get_acyclicity_violation()
            h_ortho = self.get_ortho_violation(self.model.autoencoder.get_w_decoder())

            # compute total loss - here we are removing the sparsity regularisation as we are usings the constraint here.
            loss = nll + connect_reg + sparsity_reg
            if not self.no_w_constraint:
                if self.constraint_func == "sum":
                    loss = (
                        loss
                        + torch.sum(self.ALM_ortho.gamma @ h_ortho)
                        + 0.5 * self.ALM_ortho.mu * torch.sum(h_ortho**2)
                    )
                elif self.constraint_func == "trace":
                    loss = (
                        loss
                        + torch.sum(self.ALM_ortho.gamma * h_ortho)
                        + 0.5 * self.ALM_ortho.mu * torch.sum(h_ortho**2)
                    )
            if self.instantaneous:
                loss = loss + 0.5 * self.QPM_acyclic.mu * h_acyclic**2

            # Remove this component if instantaneous and tau = 0?
            # need to be superbly careful here that we are really using predictions, not the reconstruction
            # I was hoping to do this with no_grad, but I do actually need it for the crps loss.
            crps = 0
            spectral_loss = torch.as_tensor([0.0])
            for k in range(self.future_timesteps):
                # This step (predict) could be removed - need to rewrite predict function, to speed things up
                px_mu, px_std = self.model.predict_pxmu_pxstd(
                    torch.cat((x[:, k:], y_pred_all[:, :k]), dim=1), y[:, k], y_co2=y_co2, y_aerosol=y_aerosol
                )
                crps += (self.optim_params.loss_decay_future_timesteps**k) * self.get_crps_loss(y[:, k], px_mu, px_std)
                if self.optim_params.spectral_coeff > 0:
                    spectral_loss += (
                        self.optim_params.loss_decay_future_timesteps**k
                    ) * self.get_spatial_spectral_loss(
                        y[:, k],
                        y_pred_all[:, k],
                        take_log=self.optim_params.take_log_spectra,
                    )

            # Remove this component if instantaneous and tau = 0 - actually have a minimum tau for this or set coeff to 0
            if self.tau > 1 and self.optim_params.temporal_spectral_coeff > 0:
                temporal_spectral_loss = self.get_temporal_spectral_loss(x, y, y_pred_all)
            else:
                temporal_spectral_loss = torch.as_tensor([0.0])

            # print(f"loss: {loss}, crps: {crps}, spectral: {spectral_loss}, temporal: {temporal_spectral_loss}")
            # add the spectral loss to the loss
            if self.optim_params.scheduler_spectra is None:
                loss = (
                    loss
                    + self.optim_params.crps_coeff * crps
                    + self.optim_params.spectral_coeff * spectral_loss
                    + self.optim_params.temporal_spectral_coeff * temporal_spectral_loss
                )
            else:
                coef = 0
                for new_coef, iter_schedule in zip(self.coefs_scheduler_spectra, self.optim_params.scheduler_spectra):
                    if self.iteration >= iter_schedule:
                        coef = new_coef
                    if self.iteration == iter_schedule:
                        print(
                            f"Scheduling spectrum coefficient at iterations {self.optim_params.scheduler_spectra} at coefficients {self.coefs_scheduler_spectra}"
                        )
                        print(f"Updating spectral coefficient to {coef} at iteration {self.iteration}!!")
                loss = (
                    loss
                    + self.optim_params.crps_coeff * crps
                    + coef
                    * (
                        self.optim_params.spectral_coeff * spectral_loss
                        + self.optim_params.temporal_spectral_coeff * temporal_spectral_loss
                    )
                )

            # compute total loss
            # VALID LOSS SHOULD BE THE AUGMENTED LOSS
            # loss = nll + connect_reg  # + sparsity_reg - for now we are removing the sparsity regularisation

            # NOTE: ignore the constraints loss for saving the loss of the validation data. We are basically just interested in the nll.
            # loss = loss + self.ALM_ortho.gamma * h_ortho + \
            #     0.5 * self.ALM_ortho.mu * h_ortho ** 2

            # if self.instantaneous:
            #    loss = loss + 0.5 * self.QPM_acyclic.mu * h_acyclic ** 2

            self.valid_loss = nll.item() if self.optim_params.udpate_ALM_using_nll else loss.item()
            self.valid_nll = nll.item()
            self.valid_recons = recons.item()
            self.valid_precip_recons = precip_recons_loss.item()
            self.valid_kl = kl.item()
            self.valid_sparsity_reg = sparsity_reg.item()
            self.valid_ortho_cons = h_ortho.detach()  # .detach()
            self.valid_connect_reg = connect_reg.item()
            self.valid_acyclic_cons = h_acyclic.item()
            self.valid_forcing_co2_loss = forcing_loss_co2.item()
            self.valid_forcing_aerosol_loss = forcing_loss_aerosol.item()
            self.valid_forcing_latent_loss = forcing_latent_loss.item()

            # adding the sparsity constraint to the logs
            self.valid_sparsity_cons = h_sparsity.item()  # .detach()
            self.valid_transition_var = h_transition_var.item()

        # NOTE: here we have the saving, prediction, and analysis of some metrics, which comes at every print_freq
        # This can be cut if we want faster training...

        if self.iteration % self.plot_params.print_freq == 0:

            # Compact summary of the orthogonality violation (was the full vector, which
            # is long under the ragged flat layout). max|h| ~ 0 means orthonormal decoders.
            _ho = h_ortho.detach()
            print(
                f"Iteration {self.iteration}, Ortho constraint: "
                f"max|h|={_ho.abs().max().item():.2e} mean|h|={_ho.abs().mean().item():.2e}"
            )

            def _stack_ragged(mats):
                arrs = [m.detach().cpu().numpy() for m in mats]
                return np.stack(arrs) if len({a.shape for a in arrs}) == 1 else np.array(arrs, dtype=object)

            np.save(
                self.save_path / f"decoder_mat_{self.iteration}.npy",
                _stack_ragged(self.model.autoencoder.get_w_decoder()),
            )
            np.save(
                self.save_path / f"encoder_mat_{self.iteration}.npy",
                _stack_ragged(self.model.autoencoder.get_w_encoder()),
            )

            np.save(self.save_path / "x_true_recons_val.npy", x.cpu().detach().numpy())
            np.save(self.save_path / "y_true_recons_val.npy", y.cpu().detach().numpy())
            np.save(self.save_path / "y_pred_recons_val.npy", y_pred_all.cpu().detach().numpy())

            mse, smape, y_original, y_original_pred, y_original_recons, x_original = (
                self.autoregress_prediction_original(valid=True, timesteps=10)
            )

            # print all the shapes of these

            self.val_mae_recons = torch.mean(torch.abs(y_original_recons - y_original)).item()
            self.val_mae_pred = torch.mean(torch.abs(y_original_pred - y_original)).item()
            self.val_mae_persistence = torch.mean(torch.abs(y_original - x_original[:, -1, :, :])).item()

            self.val_mse_recons = torch.mean(torch.square(y_original_recons - y_original)).item()
            self.val_mse_pred = torch.mean(torch.square(y_original_pred - y_original)).item()
            self.val_mse_persistence = torch.mean(torch.square(y_original - x_original[:, -1, :, :])).item()

            # include the variance of the predictions
            self.val_var_original = torch.var(y_original)
            self.val_var_recons = torch.var(y_original_recons)
            self.val_var_pred = torch.var(y_original_pred)

            if self.d == 4:
                self.val_mae_recons_1 = torch.mean(torch.abs(y_original_recons[:, 0] - y_original[:, 0])).item()
                self.val_mae_recons_2 = torch.mean(torch.abs(y_original_recons[:, 1] - y_original[:, 1])).item()
                self.val_mae_recons_3 = torch.mean(torch.abs(y_original_recons[:, 2] - y_original[:, 2])).item()
                self.val_mae_recons_4 = torch.mean(torch.abs(y_original_recons[:, 3] - y_original[:, 3])).item()

                self.val_mae_pred_1 = torch.mean(torch.abs(y_original_pred[:, 0] - y_original[:, 0])).item()
                self.val_mae_pred_2 = torch.mean(torch.abs(y_original_pred[:, 1] - y_original[:, 1])).item()
                self.val_mae_pred_3 = torch.mean(torch.abs(y_original_pred[:, 2] - y_original[:, 2])).item()
                self.val_mae_pred_4 = torch.mean(torch.abs(y_original_pred[:, 3] - y_original[:, 3])).item()
            else:
                self.val_mae_recons_1 = 0
                self.val_mae_recons_2 = 0
                self.val_mae_recons_3 = 0
                self.val_mae_recons_4 = 0

                self.val_mae_pred_1 = 0
                self.val_mae_pred_2 = 0
                self.val_mae_pred_3 = 0
                self.val_mae_pred_4 = 0

            # also plot a comparison of the past true, true, reconstructed and the predicted values for the validation data
            # self.plotter.plot_compare_predictions_icosahedral(self, lots of arguments! save=True)
            if self.iteration % self.plot_params.plot_freq == 0:
                if self.plot_params.savar:
                    # ONE figure, same sample index as the train pass (see plot_sample_index).
                    self.plotter.plot_compare_predictions_savar(
                        x_past=x_original[:, -1, :, :].cpu().detach().numpy(),
                        y_true=y_original.cpu().detach().numpy(),
                        y_recons=y_original_recons.cpu().detach().numpy(),
                        y_hat=y_original_pred.cpu().detach().numpy(),
                        sample=self.plot_sample_index(),
                        lat=self.lat,
                        lon=self.lon,
                        path=self.plots_path,
                        iteration=self.iteration,
                        valid=True,
                        plot_through_time=self.plot_params.plot_through_time,
                        learner=self,
                    )

                    # Per-variable skill against the benchmark ceiling — see the train pass.
                    # The held-out numbers are the ones that matter for prediction quality.
                    try:
                        self.plotter.plot_prediction_skill(
                            self,
                            x_past=x_original[:, -1, :, :].cpu().detach().numpy(),
                            y_true=y_original.cpu().detach().numpy(),
                            y_recons=y_original_recons.cpu().detach().numpy(),
                            y_pred=y_original_pred.cpu().detach().numpy(),
                            path=self.plots_path,
                            iteration=self.iteration,
                            valid=True,
                            plot_through_time=self.plot_params.plot_through_time,
                        )
                    except Exception as exc:
                        logger.warning("[pred skill @ valid] failed: %s", exc, exc_info=True)

                    # v2 diagnostic plots on the valid pass — no-op on legacy runs.
                    if hasattr(self.plotter, "_ensure_v2_artefacts_loaded"):
                        self.plotter._ensure_v2_artefacts_loaded(self)
                    if getattr(self, "gt_temp_field", None) is not None:
                        try:
                            self.plotter.plot_temp_reconstruction(
                                self,
                                self.datamodule,
                                self.lat,
                                self.lon,
                                self.plots_path,
                            )
                            self.plotter.plot_gamma_shape(self, self.datamodule, self.plots_path)
                            self.plotter.plot_temp_mode_strength_recovered(self, self.plots_path)
                            if self.iteration % (5 * self.plot_params.plot_freq) == 0:
                                self.plotter.plot_temp_L_matrices(self, self.plots_path)
                        except Exception as exc:
                            logger.warning("[v2 plots @ valid] failed: %s", exc, exc_info=True)
                elif self.d == 1 or self.d == 2 or self.d == 3 or self.d == 4:
                    self.plotter.plot_compare_predictions_icosahedral(
                        x_past=x_original[:, -1, :, :].cpu().detach().numpy(),
                        y_true=y_original.cpu().detach().numpy(),
                        y_recons=y_original_recons.cpu().detach().numpy(),
                        y_hat=y_original_pred.cpu().detach().numpy(),
                        sample=np.random.randint(0, self.batch_size),
                        coordinates=self.coordinates,
                        path=self.plots_path,
                        iteration=self.iteration,
                        valid=True,
                        plot_through_time=True,
                    )

                    self.plotter.plot_compare_predictions_icosahedral(
                        x_past=x_original[:, -1, :, :].cpu().detach().numpy(),
                        y_true=y_original.cpu().detach().numpy(),
                        y_recons=y_original_recons.cpu().detach().numpy(),
                        y_hat=y_original_pred.cpu().detach().numpy(),
                        sample=np.random.randint(0, self.batch_size),
                        coordinates=self.coordinates,
                        path=self.plots_path,
                        iteration=self.iteration,
                        valid=True,
                        plot_through_time=True,
                    )

                    self.plotter.plot_compare_predictions_icosahedral(
                        x_past=x_original[:, -1, :, :].cpu().detach().numpy(),
                        y_true=y_original.cpu().detach().numpy(),
                        y_recons=y_original_recons.cpu().detach().numpy(),
                        y_hat=y_original_pred.cpu().detach().numpy(),
                        sample=np.random.randint(0, self.batch_size),
                        coordinates=self.coordinates,
                        path=self.plots_path,
                        iteration=self.iteration,
                        valid=True,
                        plot_through_time=True,
                    )

        # return x, y, y_pred_all

    def has_patience(self, patience_init, valid_loss):
        """Check if the validation loss has not improved for 'patience' steps."""
        if self.patience > 0:
            if valid_loss < self.best_valid_loss:
                self.best_valid_loss = valid_loss
                self.patience = patience_init
                logger.info(f"Best valid loss: {self.best_valid_loss}")
            else:
                self.patience -= 1
            return True
        else:
            return False

    def plot_sample_index(self) -> int:
        """
        Which batch element the prediction figures show.

        Derived from the iteration alone, so the train pass and the valid pass pick the SAME index and their figures can
        be read side by side. Drawing it from the global RNG made them different samples, and also consumed random
        numbers during training.
        """
        return int(np.random.RandomState(self.iteration).randint(0, max(int(self.batch_size), 1)))

    def threshold(self):
        """
        Consider that the graph has been found.

        Convert it to a binary graph and fix it.
        """
        with torch.no_grad():
            thresholded_adj = (self.model.get_adj() > 0.5).type(torch.Tensor)
            self.model.mask.fix(thresholded_adj)
        self.thresholded = True
        logger.info("Thresholding ================")

    def log_losses(self):
        """Append in lists values of the losses and more."""
        # train
        self.train_loss_list.append(-self.train_loss)
        self.train_recons_list.append(self.train_recons)
        self.train_kl_list.append(self.train_kl)

        # here note that train_ortho_cons_list is a torch.sum...
        self.train_sparsity_reg_list.append(self.train_sparsity_reg)
        self.train_connect_reg_list.append(self.train_connect_reg)
        self.train_ortho_cons_list.append(torch.sum(self.train_ortho_cons))
        self.train_ortho_vector_cons_list.append(self.train_ortho_cons)
        # make this torch.sum?
        self.train_acyclic_cons_list.append(self.train_acyclic_cons)

        # valid
        self.valid_loss_list.append(-self.valid_loss)
        self.valid_recons_list.append(self.valid_recons)
        self.valid_kl_list.append(self.valid_kl)

        # here note that valid_ortho_cons_list is a torch.sum...
        self.valid_sparsity_reg_list.append(self.valid_sparsity_reg)
        self.valid_connect_reg_list.append(self.valid_connect_reg)
        self.valid_ortho_cons_list.append(torch.sum(self.valid_ortho_cons))
        self.valid_ortho_vector_cons_list.append(self.valid_ortho_cons)

        self.valid_acyclic_cons_list.append(self.valid_acyclic_cons)

        self.mu_ortho_list.append(self.ALM_ortho.mu)
        self.gamma_ortho_list.append(self.ALM_ortho.gamma)

        self.train_sparsity_cons_list.append(self.train_sparsity_cons)
        self.train_transition_var_list.append(self.train_transition_var)
        self.valid_sparsity_cons_list.append(self.valid_sparsity_cons)
        self.valid_transition_var_list.append(self.valid_transition_var)

        # adding crps
        self.train_crps_loss_list.append(self.train_crps_loss)

        # adding spectral loss
        self.train_spectral_loss_list.append(self.train_spectral_loss)

        # adding temporal spectral loss
        self.train_temporal_spectral_loss_list.append(self.train_temporal_spectral_loss)

        self.mu_sparsity_list.append(self.ALM_sparsity.mu)
        self.gamma_sparsity_list.append(self.ALM_sparsity.gamma)

        # if not self.no_gt:
        # w = self.model.autoencoder.get_w_decoder()
        # self.adj_w_tt[int(self.iteration / self.train_params.valid_freq)] = w.item()
        # self.adj_tt[int(self.iteration / self.train_params.valid_freq)] = self.model.get_adj().item()

        # Plot a representative element of each logvar. encoder/transition logvars are
        # now per-variable ParameterLists, so index [variable 0][latent 0].
        # MEAN over the whole vector, not element [0]. logvar_decoder is per-GRID-CELL
        # (d_x,), and tracing one arbitrary cell made the curve look frozen for long
        # stretches whenever that cell happened to sit on a mode the model had not yet
        # claimed — which is exactly what "the decoder logvar never moves" was.
        _lv = self.model.autoencoder.logvar_decoder
        _lv = torch.stack([p.detach().mean() for p in _lv]) if isinstance(_lv, torch.nn.ParameterList) else _lv
        self.logvar_decoder_tt.append(float(_lv.detach().mean()))
        self.logvar_encoder_tt.append(self.model.autoencoder.logvar_encoder[0][0].item())
        self.logvar_transition_tt.append(self.model.transition_model.logvar[0][0].item())

    def print_results(self):
        """Print values of many variable: losses, constraint violation, etc.
        at the frequency self.plot_params.print_freq"""

        # print("****************************************************************************************")
        # print("What is the loss, the NLL, the reconstruction, the KL, the sparsity reg, the connect reg, the ortho cons, the acyclic cons, the sparsity cons?")
        # print("****************************************************************************************")
        # print("The loss is:", self.train_loss)
        # print("The NLL is:", self.train_nll)
        # print("The reconstruction is:", self.train_recons)
        # print("The KL is:", self.train_kl)

        # print("The torch.sum(self.ALM_ortho.gamma @ h_ortho) is:", torch.sum(self.ALM_ortho.gamma @ self.train_ortho_cons))
        # print("The 0.5 * self.ALM_ortho.mu * torch.sum(h_ortho ** 2) is:", 0.5 * self.ALM_ortho.mu * torch.sum(self.train_ortho_cons ** 2))

        # print("The self.ALM_sparsity.gamma * h_sparsity is:", self.ALM_sparsity.gamma * self.train_sparsity_cons)
        # print("The 0.5 * self.ALM_sparsity.mu * h_sparsity**2 is:", (0.5 * self.ALM_sparsity.mu * self.train_sparsity_cons**2))

        logger.info("****************************************************************************************")
        # print("What are the actual values of the constraints?")
        # print("The connect reg is:", self.train_connect_reg)
        # print("The sparsity reg is:", self.train_sparsity_reg)
        # print("The ortho cons is:", self.train_ortho_cons)
        # print("The acyclic cons is:", self.train_acyclic_cons)
        # print("The sparsity cons is:", self.train_sparsity_cons)
        # print("****************************************************************************************")

    def get_nll(
        self,
        x,
        y,
        z=None,
        y_co2=None,
        y_aerosol=None,
        gt_co2_latent=None,
        gt_aerosol_latent=None,
        gt_precip=None,
        gt_temp=None,
    ) -> torch.Tensor:
        """
        Compute negative ELBO (reconstruction + KL) and forcing reconstruction losses.

        Args:
            x: Historical observations, shape (batch, tau, d, d_x)
            y: Current observation, shape (batch, d, d_x) or (batch, 1, d, d_x)
            z: Ground truth latents (None for real data)
            y_co2: CO2 forcing, shape (batch, lat, lon) or (batch, 1) or None
            y_aerosol: Aerosol forcing, shape (batch, lat, lon) or (batch, d_x) or None
            gt_co2_latent: Ground truth CO2 latent, shape (batch, tau+1, 1) or None
            gt_aerosol_latent: Ground truth aerosol latents, shape (batch, tau+1, n_aerosol) or None

        Returns:
            Tuple of (-elbo, reconstruction_loss, kl_divergence, predictions,
                     forcing_co2_loss, forcing_aerosol_loss, forcing_latent_supervision_loss)
        """
        # Process exogenous forcings if model uses them (either as MLP conditioning or forced latents)
        if (self.model.use_exogenous or self.model.use_forced_latents) and y_co2 is not None and y_aerosol is not None:
            # Check if we have temporal forcings (shape: batch, tau+1, spatial_dim)
            # vs single-timestep forcings (shape: batch, spatial_dim)
            has_temporal_dim = len(y_co2.shape) == 3 and y_co2.shape[1] == self.tau + 1

            if not has_temporal_dim:
                # Legacy path: single-timestep forcings that need spatial processing
                # CO2: Keep spatial structure, flatten if needed (same as aerosol)
                if len(y_co2.shape) == 3:  # (batch, lat, lon)
                    y_co2 = y_co2.reshape(y_co2.shape[0], -1)  # -> (batch, lat*lon)
                # else: already (batch, spatial_dim) - keep as is

                # Aerosols: Flatten spatial structure to match d_x
                if len(y_aerosol.shape) == 3:  # (batch, lat, lon)
                    y_aerosol = y_aerosol.reshape(y_aerosol.shape[0], -1)  # -> (batch, lat*lon)
            # else: temporal forcings are already spatially processed by the dataset
            #       shapes are (batch, tau+1, d_x) for both CO2 and aerosols
        else:
            # Model doesn't use exogenous or forcings not provided
            y_co2, y_aerosol = None, None

        # Forward pass through LatentTSDCD model
        (
            elbo,
            recons,
            kl,
            preds,
            forcing_recons_loss_co2,
            forcing_recons_loss_aerosol,
            encoded_forcing_mu,
            precip_recons_loss,
            temp_recons_loss,
        ) = self.model(
            x,
            y,
            z,
            self.iteration,
            y_co2=y_co2,
            y_aerosol=y_aerosol,
            gt_precip=gt_precip,
            gt_temp=gt_temp,
        )

        # Compute forcing latent supervision loss if ground truth latents available
        forcing_latent_supervision_loss = torch.tensor(0.0, device=x.device)
        forcing_arch = getattr(self.model, "forcing_arch", "baseline")
        if (
            forcing_arch != "predefined"
            and encoded_forcing_mu is not None
            and gt_co2_latent is not None
            and gt_aerosol_latent is not None
        ):
            # Extract ground truth latents for the target timestep (last timestep, tau+1 index)
            # gt_co2_latent shape: (batch, tau+1, 1), we want [:, -1, :]
            # gt_aerosol_latent shape: (batch, tau+1, n_aerosol_latents), we want [:, -1, :]
            gt_co2_target = gt_co2_latent[:, -1, :]  # (batch, 1)
            gt_aerosol_target = gt_aerosol_latent[:, -1, :]  # (batch, n_aerosol_latents)

            # Concatenate ground truth forcing latents: [CO2, aerosol]
            gt_forcing_target = torch.cat([gt_co2_target, gt_aerosol_target], dim=1)  # (batch, n_forced_latents_total)

            # Compute MSE between encoded and ground truth forcing latents
            forcing_latent_supervision_loss = torch.mean((encoded_forcing_mu - gt_forcing_target) ** 2)
        elif forcing_arch == "predefined" and not hasattr(self, "_forcing_arch_supervision_logged"):
            logger.info("[ForcingArch] Skipping forcing latent supervision (predefined arch)")
            self._forcing_arch_supervision_logged = True

        return (
            -elbo,
            recons,
            kl,
            preds,
            forcing_recons_loss_co2,
            forcing_recons_loss_aerosol,
            forcing_latent_supervision_loss,
            precip_recons_loss,
            temp_recons_loss,
        )

    def get_regularisation(self) -> float:
        if self.iteration > self.optim_params.schedule_reg:
            adj = self.model.get_adj()
            reg = self.optim_params.reg_coeff * torch.norm(adj, p=1)
            # reg /= adj.numel()
        else:
            reg = torch.as_tensor([0.0])

        return reg

    def get_acyclicity_violation(self) -> torch.Tensor:
        if self.iteration > 0:
            n_tot = getattr(self.model, "n_total", self.d * self.d_z)
            adj = self.model.get_adj()[-1].view(n_tot, n_tot)
            h = compute_dag_constraint(adj) / self.acyclic_constraint_normalization
        else:
            h = torch.as_tensor([0.0])

        assert torch.is_tensor(h)

        return h

    def get_ortho_violation(self, w) -> float:
        # `w` is the decoder weights: a LIST of per-variable matrices (d_x, d_z_i)
        # (get_w_decoder returns per-variable blocks under the ragged model).

        if self.iteration > self.optim_params.schedule_ortho:
            # Orthogonalise each variable's CLIMATE decoder block independently
            # (W_i^T W_i = I). Blocks are ragged (n_climate_i can differ per variable),
            # so we flatten each block's (n_climate_i x n_climate_i) violation and
            # concatenate into one column vector — equivalent, for the elementwise
            # ("trace") constraint, to the old (d*k, k) stack when counts are uniform.
            # Stacking per-variable (rather than summing) prevents variables from
            # compensating by zeroing each other's columns (which the nonneg relu would
            # kill permanently). d=1 is numerically identical to the original.
            ncpv = getattr(self.model, "n_climate_per_var", None)
            entries = []
            for i, wi in enumerate(w):
                nc = ncpv[i] if ncpv is not None else wi.shape[1]
                wc = wi[:, :nc]
                blk = wc.T @ wc - torch.eye(nc, device=wc.device)
                entries.append(blk.reshape(-1))
            h = torch.cat(entries).unsqueeze(1) / self.ortho_normalization  # (sum_i n_climate_i^2, 1)
        else:
            h = torch.as_tensor([0.0])

        assert torch.is_tensor(h)

        return h

    # NOTE Adding the number of causal links as a constraint, rather than having it as a penalty as in CDSD originally
    # NOTE Previously we did model.get_adj() as an argument. I am changing this to just be self...
    # more like get_regularisation, which is what we want to copy closely.

    def adj_transition_variance(self) -> float:
        adj = self.model.get_adj()

        h = torch.norm(adj - torch.square(adj), p=1) / self.sparsity_normalization
        assert torch.is_tensor(h)

        return h

    def get_sparsity_violation(self, lower_threshold, upper_threshold) -> float:
        """
        Calculate the number of causal links in the adjacency matrix, and constrain this to be less than a certain
        number.

        Threshold is the fraction of causal links, e.g. 0.1, 0.3
        """
        if self.iteration > self.optim_params.schedule_sparsity:

            # first get the adj
            adj = self.model.get_adj()
            adj = self.model.get_adj()

            # Optional: down-weight forcing→climate edges so ALM doesn't prune them
            # first. Forcing latents typically have smaller norm than climate, so without
            # this their contribution to reconstruction is small and they get killed first.
            forcing_weight = getattr(self.optim_params, "sparsity_forcing_weight", 1.0)
            if forcing_weight != 1.0:
                inner = self.model.module if hasattr(self.model, "module") else self.model
                n_climate = getattr(inner, "n_climate_latents", inner.d_z)
                # d=1 only: with d>1 the adjacency is (tau, d*d_z, d*d_z) and the
                # column slice [n_climate:] would span variable-1's latents, not
                # forcing latents — mis-weighting cross-variable edges. Dual-channel
                # runs use use_forced_latents=False anyway, so skip the reweighting.
                if 0 < n_climate < inner.d_z and inner.d == 1:
                    adj = adj.clone()
                    adj[:, :n_climate, n_climate:] = adj[:, :n_climate, n_climate:] * forcing_weight

            sum_of_connections = torch.norm(adj, p=1) / self.sparsity_normalization

            # If the sum_of_connections is greater than the upper threshold, then we have a violation
            if sum_of_connections > upper_threshold:
                constraint = sum_of_connections - upper_threshold

            # If the constraint is less than the lower threshold, then we also have a violation
            elif sum_of_connections < lower_threshold:
                constraint = lower_threshold - sum_of_connections

            # Otherwise, there is no penalty due to the constraint:
            else:
                constraint = torch.as_tensor([0.0])

            # print('constraint value, after I subtract a threshold, or whatever:', constraint)

            h = torch.max(constraint, torch.as_tensor([0.0]))

        else:
            h = torch.as_tensor([0.0])

        assert torch.is_tensor(h)

        return h

    def _normpdf(self, x):
        """Probability density function of a univariate standard Gaussian distribution with zero mean and unit
        variance."""
        return (1.0 / torch.sqrt(torch.as_tensor(2.0 * torch.pi))) * torch.exp(-torch.square(x) / 2.0)

    def get_crps_loss(self, y, mu, sigma):
        """
        Calculate the CRPS loss between the true values and the predicted values. We need to extract the parameters of
        the Gaussian of the model. I am going to start by just taking the parameters of all the Gaussians for the
        observations first...

        I think better would actually be to produce an ensemble from the latent variable distributions, and then calculate the CRPS loss from this ensemble.

        I would quite like to do this on future timesteps too.

        Args:
            y: torch.Tensor, the true values
            mu: torch.Tensor, the mean of the Gaussians
            sigma: torch.Tensor, the standard deviation of the Gaussians
        """

        # gaussian_dist = torch.distributions.Normal(mu, sigma)

        if self.model.distr_decoder.__name__ == "GEVDistribution":
            xi = self.model.xi

            # Expand xi to match mu if needed
            if isinstance(xi, torch.Tensor) and xi.ndim < mu.ndim:
                xi = xi.expand_as(mu)

            eps = 1e-6  # small constant to avoid divide-by-zero or log(0)

            # Standardized residual
            t = (y - mu) / sigma

            # Identify Gumbel regime (xi ~ 0)
            near_zero = torch.abs(xi) < eps
            xi_safe = xi.clone()
            xi_safe[near_zero] = eps  # avoid divide-by-zero in GEV formula

            # Transformed variable z = 1 + xi * t (GEV support condition)
            z = 1 + xi_safe * t
            z = torch.clamp(z, min=eps)  # avoid negative/zero base in pow

            # z ** (-1/xi) term used in exp(-z ** -1/xi)
            inv_xi = -1 / xi_safe
            pow_z = z**inv_xi  # may return NaN if z < 0 or inf if large

            # Safety: avoid propagating NaNs from z**inv_xi
            pow_z = torch.nan_to_num(pow_z, nan=1e3, posinf=1e3, neginf=1e3)

            # CDF of GEV: F(y) = exp(-z ** (-1/xi))
            F_y = torch.exp(-pow_z)

            # Allocate output tensor
            crps = torch.zeros_like(y)

            # --- GEV branch (xi ≠ 0) ---
            if torch.any(~near_zero):
                idx = ~near_zero
                xi_nz = xi_safe[idx]
                mu_nz = mu[idx]
                sigma_nz = sigma[idx]
                y_nz = y[idx]
                F_nz = F_y[idx]

                # First term: (μ − y − σ/ξ)(1 − 2F(y))
                t1 = (mu_nz - y_nz - sigma_nz / xi_nz) * (1 - 2 * F_nz)

                # 2^xi * Gamma(1 - xi)
                gamma_term = 2**xi_nz * torch.exp(torch.lgamma(1 - xi_nz))

                # Lower incomplete gamma: gammainc * Gamma
                gammainc_val = torch.special.gammainc(1 - xi_nz, -torch.log(F_nz))
                lower_gamma = gammainc_val * torch.exp(torch.lgamma(1 - xi_nz))

                # Second term: -σ/ξ (gamma_term - 2 * lower_gamma)
                t2 = -sigma_nz / xi_nz * (gamma_term - 2 * lower_gamma)

                # Sum both terms for GEV CRPS
                crps[idx] = t1 + t2

            # --- Gumbel branch (xi ≈ 0) ---
            if torch.any(near_zero):
                idx = near_zero
                mu_z = mu[idx]
                sigma_z = sigma[idx]
                y_z = y[idx]
                F_z = F_y[idx].clamp(min=eps, max=1 - eps)  # avoid log(0)

                # log F(y) is always negative
                log_F_z = torch.log(F_z)

                # Clamp log F(y) to avoid large exponents in A, B
                log_F_z_clamped = log_F_z.clamp(min=-20.0, max=-1e-3)

                # -- Swamee & Ohija approximation for E₁(x) --

                # A = ln[ (0.56146 / x + 0.65) * (1 + x) ]
                A_numer = (0.56146 / log_F_z_clamped) + 0.65
                A_denom = 1 + log_F_z_clamped
                A_arg = A_numer * A_denom
                A_arg = A_arg.clamp(min=eps)  # avoid log(0)
                A = torch.log(A_arg)

                # B = x⁴ * exp(7.7 * x) * (2 + x)^3.7
                B = (
                    (log_F_z_clamped**4)
                    * torch.exp(7.7 * log_F_z_clamped)
                    * (2 + log_F_z_clamped).clamp(min=eps) ** 3.7
                )

                # E₁(x) ≈ (A^-7.7 + B)^-0.13
                expi_approx = (A**-7.7 + B).clamp(min=eps) ** -0.13

                # Final safety (guard against NaNs/infs)
                expi_approx = torch.nan_to_num(expi_approx, nan=0.0, posinf=1e3, neginf=0.0)

                # CRPS = μ − y + σ (γ − ln 2) − 2σ * E₁(x)
                t1 = (
                    mu_z
                    - y_z
                    + sigma_z * (euler_mascheroni - torch.log(torch.tensor(2.0, device=y.device, dtype=y.dtype)))
                )
                t2 = -2 * sigma_z * expi_approx
                crps[idx] = t1 + t2

            if torch.isnan(crps).any():
                logger.warning("[NaN] Final CRPS")

            # Clamp final CRPS to ensure numerical validity
            crps = torch.nan_to_num(crps, nan=0.0, posinf=1e3, neginf=0.0)
            crps = torch.clamp(crps, min=0.0)
            return torch.mean(crps)

        # --- Gaussian fallback ---
        else:
            y = y
            mu = mu
            sigma = sigma

            sy = (y - mu) / sigma
            forecast_dist = dist.Normal(0, 1)
            pdf = self._normpdf(sy)
            cdf = forecast_dist.cdf(sy)

            pi_inv = 1.0 / torch.sqrt(torch.as_tensor(torch.pi))

            # calculate the CRPS
            crps = sigma * (sy * (2.0 * cdf - 1.0) + 2.0 * pdf - pi_inv)

            # add together all the CRPS values and divide by the number of samples
            crps = torch.sum(crps) / y.size(0)

            return crps

    def get_spatial_spectral_loss(self, y_true, y_pred, take_log=True):
        """
        Calculate the spectral loss between the true values and the predicted values. We need to calculate the spectra
        of thhe true values and the predicted values, and then determine an appropriate metric to compare them.

        There are a lot of design choices here that may not make a lot of sense.
        Averaging across batches? Square of the difference? Absolute value of the difference?

        Separating out the contributions of the different variables? All unclear.

        I might actually want to log this, so that the loss is not just dominated by the very low frequency, high power components.

        I should be setting some kind of limit at which I do this here - I am still not sure if it is an upper or lower bound that is the right threshold on the power spectrum.

        I am going to add this to both the reconstruction and the prediction.

        Args:
            y: torch.Tensor, the true values
            y_pred: torch.Tensor, the predicted values
        """

        # assert that y_true has 3 dimensions

        assert y_true.dim() == 3
        assert y_pred.dim() == 3

        if y_true.size(-1) == self.lat * self.lon:

            y_true = torch.reshape(y_true, (y_true.size(0), y_true.size(1), self.lat, self.lon))
            y_pred = torch.reshape(y_pred, (y_pred.size(0), y_pred.size(1), self.lat, self.lon))

            # calculate the spectra of the true values
            # note we calculate the spectra across space, and then take the mean across the batch
            fft_true = torch.fft.rfft(y_true, dim=3)
            # calculate the spectra of the predicted values
            fft_pred = torch.fft.rfft(y_pred, dim=3)

        elif y_true.size(-1) == self.d_x:

            y_true = y_true
            y_pred = y_pred

            # calculate the spectra of the true values
            # note we calculate the spectra across space, and then take the mean across the batch
            fft_true = torch.fft.rfft(y_true, dim=2)
            # calculate the spectra of the predicted values
            fft_pred = torch.fft.rfft(y_pred, dim=2)
        else:
            raise ValueError("The size of the input is a surprise, and should be addressed here.")

        if take_log:
            idx_pos = torch.logical_or(torch.abs(fft_pred) < 1e-4, torch.abs(fft_true) < 1e-4)
            fft_true = torch.where(idx_pos, fft_true, 0.0)
            fft_pred = torch.where(idx_pos, fft_pred, 0.0)
            fft_true = torch.log(torch.abs(fft_true) + 1e-4)
            fft_pred = torch.log(torch.abs(fft_pred) + 1e-4)

        spectral_loss = torch.mean(torch.abs(fft_pred - fft_true), dim=0)
        # spectral_loss = torch.mean(torch.nan_to_num(spectral_loss, 0), dim=0)

        # Calculate the power spectrum
        if self.optim_params.fraction_highest_wavenumbers is not None:
            spectral_loss = spectral_loss[
                :, round(self.optim_params.fraction_highest_wavenumbers * spectral_loss.shape[1]) :
            ]
        if self.optim_params.fraction_lowest_wavenumbers is not None:
            spectral_loss = spectral_loss[
                :, : round(self.optim_params.fraction_lowest_wavenumbers * spectral_loss.shape[1])
            ]

        return torch.mean(spectral_loss)

    def get_temporal_spectral_loss(self, x, y_true, y_pred):
        """
        Calculate the temporal spectra (frequency domain) of the true values compared to the predicted values. This
        needs to look at the power spectra through time per grid cell of predicted and true values.

        Args:
            x: torch.Tensor, the input values, past timesteps
            y_true: torch.Tensor, the true value of the timestep we predict
            y_pred: torch.Tensor, the predicted values of the timestep we predict
        """
        # concatenate x and y_true along the time axis
        obs = torch.cat((x, y_true), dim=1)
        pred = torch.cat((x, y_pred), dim=1)
        # Calculate the power spectrum
        # compute the distance between the losses...
        temporal_spectral_loss = torch.nan_to_num(
            torch.mean(torch.abs(torch.fft.rfft(obs, dim=1) - torch.fft.rfft(pred, dim=1))), 0
        )

        return temporal_spectral_loss
        # the shape here is (time/2 + 1, num_vars, coords)

    def connectivity_reg_complete(self):
        """
        Calculate the connectivity constraint, ie the sum of all the distances.

        inside each clusters.
        Not used yet - could be interesting :)
        """
        c = torch.as_tensor([0.0])
        w = self.model.autoencoder.get_w_encoder()
        d = self.data.distances
        for i in self.d:
            for k in self.d_z:
                c = c + torch.sum(torch.outer(w[i, :, k], w[i, :, k]) * d)
        return self.optim_params.reg_coeff_connect * c

    def connectivity_reg(self, ratio: float = 0.0005):
        """Calculate a connectivity regularisation only on a subsample of the complete data."""
        c = torch.as_tensor([0.0])
        w = self.model.autoencoder.get_w_encoder()
        n = int(self.d_x * ratio)
        points = np.random.choice(np.arange(self.d_x), n)

        if n <= 1:
            raise ValueError(
                "You should use a higher value for the ratio of \
                             considered points for the connectivity constraint"
            )

        # fixed here to remove self.data.coordinates, now coordinates is direct
        for d in range(self.d):
            for k in range(self.d_z):
                for i, c1 in enumerate(self.coordinates[points]):
                    for j, c2 in enumerate(self.coordinates[points]):
                        if i > j:
                            dist = distance.geodesic(c1, c2).km
                            c = c + w[d, i, k] * w[d, j, k] * dist
        return self.optim_params.reg_coeff_connect * c

    # Here I am going to add some functions which will seek to save predictions and true values
    # And also to complete autoregressive rollout every so often...
    # I am going to add this to the train_step and valid_step functions.

    def autoregress_prediction_original(self, valid: bool = False, timesteps: int = 120):
        """
        Calculate the MSE and SMAPE between X_{t+1} and X_hat_{t+1}. We also do an autoregressive lead out for set
        number of timesteps, with a default of 120 timesteps of rollout.

        Args:
            valid: bool, whether we are operating on the validation data
            timesteps: int, the number of timesteps to predict into the future autoregressively
        """

        self.model.eval()

        if not valid:

            # make an empty list to store the predictions
            predictions = []

            # Make the iterator again, since otherwise we have iterated through it already...
            train_dataloader = iter(self.datamodule.train_dataloader(accelerator=self.accelerator))
            batch = next(train_dataloader)

            # Extract data from batch (handles both dict and tuple formats)
            if isinstance(batch, dict):
                x = batch["x"]
                y = batch["y"]
                y_co2 = batch.get("co2_forcing", None)
                y_aerosol = batch.get("aerosol_forcing", None)
            else:
                x, y = batch
                y_co2, y_aerosol = None, None

            x = torch.nan_to_num(x)
            y = torch.nan_to_num(y)
            if y_co2 is not None:
                y_co2 = torch.nan_to_num(y_co2)
            if y_aerosol is not None:
                y_aerosol = torch.nan_to_num(y_aerosol)

            y = y[:, 0]
            z = None

            # print("First up, I will do the reconstruction effort")
            (
                nll,
                recons,
                kl,
                y_pred_recons,
                forcing_co2_loss,
                forcing_aerosol_loss,
                forcing_latent_supervision_loss,
                _precip_recons_loss,
                _temp_recons_loss,
            ) = self.get_nll(x, y, z, y_co2, y_aerosol)

            # ensure these are correct
            with torch.no_grad():
                y_pred, y, z, pz_mu, pz_std = self.model.predict(x, y, y_co2, y_aerosol)

                # Here we predict, but taking 100 samples from the latents
                # TODO: make this into an argument
                samples_from_xs, samples_from_zs, y = self.model.predict_sample(x, y, 10, y_co2, y_aerosol)

            # append the first prediction
            predictions.append(y_pred)

            # make a copy of y_pred, which is a tensor
            x_original = x.clone().detach()
            y_original = y.clone().detach()
            y_original_pred = y_pred.clone().detach()
            y_original_recons = y_pred_recons.clone().detach()

            # save these original values, x_original, y_orginal, y_original_pred
            np.save(self.save_path / "train_x_ar_0.npy", x_original.detach().cpu().numpy())
            np.save(self.save_path / "train_y_ar_0.npy", y_original.detach().cpu().numpy())
            np.save(self.save_path / "train_y_pred_ar_0.npy", y_original_pred.detach().cpu().numpy())
            np.save(self.save_path / "train_y_recons_0.npy", y_original_recons.detach().cpu().numpy())
            # np.save(os.path.join(self.hp.exp_path, "train_encoded_z_ar_0.npy"), z.detach().cpu().numpy())
            # np.save(os.path.join(self.hp.exp_path, "train_pz_mu_ar_0.npy"), pz_mu.detach().cpu().numpy())
            # np.save(os.path.join(self.hp.exp_path, "train_pz_std_ar_0.npy"), pz_std.detach().cpu().numpy())

            # saving the samples
            np.save(self.save_path / "train_samples_from_xs.npy", samples_from_xs.detach().cpu().numpy())
            np.save(self.save_path / "train_samples_from_zs.npy", samples_from_zs.detach().cpu().numpy())

            # Now doing the autoregressive rollout...
            # TODO: implement the autoregressive rollout and also take samples
            for i in range(1, timesteps):

                # assert that x_original and x are the same
                if i == 1:
                    assert torch.allclose(x_original, x)

                # remove the first timestep, so now we have (tau - 1) timesteps,
                # then append the prediction
                x = x[:, 1:, :, :]

                x = torch.cat([x, y_pred.unsqueeze(1)], dim=1)

                # then predict the next timestep
                # y at this point is pointless!!!
                with torch.no_grad():
                    y_pred, y, z, pz_mu, pz_std = self.model.predict(x, y, y_co2, y_aerosol)

                # append the prediction
                predictions.append(y_pred)

                assert i != 0

                np.save(self.save_path / f"train_x_ar_{i}.npy", x.detach().cpu().numpy())
                np.save(self.save_path / f"train_y_ar_{i}.npy", y.detach().cpu().numpy())
                np.save(self.save_path / f"train_y_pred_ar_{i}.npy", y_pred.detach().cpu().numpy())
                # np.save(os.path.join(self.hp.exp_path, f"train_encoded_z_ar_{i}.npy"), z.detach().cpu().numpy())
                # np.save(os.path.join(self.hp.exp_path, f"train_pz_mu_ar_{i}.npy"), pz_mu.detach().cpu().numpy())
                # np.save(os.path.join(self.hp.exp_path, f"train_pz_std_ar_{i}.npy"), pz_std.detach().cpu().numpy())

                # saving the samples here:
                # np.save(os.path.join(self.hp.exp_path, f"train_samples_from_xs_{i}.npy"), samples_from_xs.detach().cpu().numpy())
                # np.save(os.path.join(self.hp.exp_path, f"train_samples_from_zs_{i}.npy"), samples_from_zs.detach().cpu().numpy())

            # at the end of this for loop, make the prediction a tensor

            predictions = torch.stack(predictions, dim=1)
            # the resulting shape of this tensor is (batch_size, timesteps, num_vars, coords)

            logger.debug("What is the shape of the predictions, once I made it into a tensor? %s", predictions.shape)

            # then calculate the mean of the predictions along the timesteps
            y_pred_mean = torch.mean(predictions, dim=1)
            # calculate the variance of the predictions along the timesteps dimension
            y_pred_var = torch.var(predictions, dim=1)
            logger.debug("What is the shape of the mean of the predictions? %s", y_pred_mean.shape)
            logger.debug("What is the shape of the variance of the predictions? %s", y_pred_var.shape)

            # take the mean of the predictions along the batch and coordinates dimension:
            logger.debug(
                "What is the shape when I try to take the mean across the batch and coordinates: %s",
                torch.mean(y_pred_mean, dim=(0, 2)),
            )

            # Ok, well done me. Now actually, what I want to do is to compare the spatial spectra of the true values and the predicted values.
            # I will do this by calculating the spatial spectra of the true values and the predicted values, and then calculating a score between them.
            # This is a measure of how well the model is predicting the spatial spectra of the true values.

            # here I calculate the spatial spectra across the coordinates, then I average across the batch and across the timesteps
            fft_true = torch.mean(torch.abs(torch.fft.rfft(x_original[:, :, :, :], dim=3)), dim=(0, 1))

            # calculate the average spatial spectra of the individual predicted fields - I think this below is wrong
            fft_pred = torch.mean(torch.abs(torch.fft.rfft(predictions[:, :, :, :], dim=3)), dim=(0, 1))

            # calculate the difference between the true and predicted spatial spectra
            spatial_spectra_score = torch.abs(fft_pred - fft_true)
            # take the mean across the frequencies, the 1st dimension
            spatial_spectra_score = torch.mean(spatial_spectra_score, dim=1)

            logger.debug(
                "Spatial spectra score, lower is better...should be a spectra for each var %s", spatial_spectra_score
            )

            # if this spatial_spectra_score is the lowest we have seen, then save the predictions
            if self.best_spatial_spectra_score is None:
                self.best_spatial_spectra_score = spatial_spectra_score

            # assert that self.best_spatial_spectra_score is not None
            assert self.best_spatial_spectra_score is not None

            # check if every element of spatial_spectra_score is less than the best_spatial_spectra_score:
            logger.debug("%s", torch.all(spatial_spectra_score < self.best_spatial_spectra_score))

            logger.debug("new score %s", spatial_spectra_score)
            logger.debug("previous best score %s", self.best_spatial_spectra_score)

            if torch.all(spatial_spectra_score < self.best_spatial_spectra_score):
                logger.info("The spatial spectra score is the best we have seen for all variables, I am in the if.")

                self.best_spatial_spectra_score = spatial_spectra_score
                logger.info(f"Best spatial spectra score: {self.best_spatial_spectra_score}")

                # save the model in its current state
                logger.info(
                    "Saving the model, since the spatial spectra score is the best we have seen for all variables."
                )
                torch.save(self.model.state_dict(), self.save_path / "best_model_for_average_spectra.pth")

        else:

            # bs = np.min([self.data.n_valid, 1000])
            # Make the iterator again
            val_dataloader = iter(self.datamodule.val_dataloader())
            batch = next(val_dataloader)

            # Extract data from batch (handles both dict and tuple formats)
            if isinstance(batch, dict):
                x = batch["x"]
                y = batch["y"]
                y_co2 = batch.get("co2_forcing", None)
                y_aerosol = batch.get("aerosol_forcing", None)
            else:
                x, y = batch
                y_co2, y_aerosol = None, None

            # old, using existing dataloader
            # x, y = next(self.data_loader_val)

            y = torch.nan_to_num(y)
            x = torch.nan_to_num(x)
            if y_co2 is not None:
                y_co2 = torch.nan_to_num(y_co2)
            if y_aerosol is not None:
                y_aerosol = torch.nan_to_num(y_aerosol)

            y = y[:, 0]
            z = None

            # print("First up, I will do the reconstruction effort")
            (
                nll,
                recons,
                kl,
                y_pred_recons,
                forcing_co2_loss,
                forcing_aerosol_loss,
                forcing_latent_supervision_loss,
                _precip_recons_loss,
                _temp_recons_loss,
            ) = self.get_nll(x, y, z, y_co2, y_aerosol)

            # swap
            with torch.no_grad():
                y_pred, y, z, pz_mu, pz_std = self.model.predict(x, y, y_co2, y_aerosol)

                # predict and take 100 samples too
                samples_from_xs, samples_from_zs, y = self.model.predict_sample(x, y, 100, y_co2, y_aerosol)

            x_original = x.clone().detach()
            y_original = y.clone().detach()
            y_original_pred = y_pred.clone().detach()
            y_original_recons = y_pred_recons.clone().detach()

            # # FOLLOWING LINES FOR DEBUGGING ONLY make a copy of y_pred, which is a tensor
            # # saving these
            # np.save(self.save_path / "val_x_ar_0.npy", x_original.detach().cpu().numpy())
            # np.save(self.save_path / "val_y_ar_0.npy", y_original.detach().cpu().numpy())
            # np.save(self.save_path / "val_y_pred_ar_0.npy", y_original_pred.detach().cpu().numpy())
            # np.save(self.save_path / "val_y_recons_0.npy", y_original_recons.detach().cpu().numpy())
            # # np.save(os.path.join(self.hp.exp_path, "val_encoded_z_ar_0.npy"), z.detach().cpu().numpy())
            # # np.save(os.path.join(self.hp.exp_path, "val_pz_mu_ar_0.npy"), pz_mu.detach().cpu().numpy())
            # # np.save(os.path.join(self.hp.exp_path, "val_pz_std_ar_0.npy"), pz_std.detach().cpu().numpy())

            # # saving the samples
            # np.save(self.save_path / "val_samples_from_xs.npy", samples_from_xs.detach().cpu().numpy())
            # np.save(self.save_path / "val_samples_from_zs.npy", samples_from_zs.detach().cpu().numpy())

            for i in range(1, timesteps):

                # remove the first timestep, so now we have (tau - 1) timesteps

                x = x[:, 1:, :, :]
                x = torch.cat([x, y_pred.unsqueeze(1)], dim=1)

                with torch.no_grad():
                    # then predict the next timestep
                    y_pred, y, z, pz_mu, pz_std = self.model.predict(x, y, y_co2, y_aerosol)

                np.save(self.save_path / f"val_x_ar_{i}.npy", x.detach().cpu().numpy())
                np.save(self.save_path / f"val_y_ar_{i}.npy", y.detach().cpu().numpy())
                np.save(self.save_path / f"val_y_pred_ar_{i}.npy", y_pred.detach().cpu().numpy())
                # np.save(os.path.join(self.hp.exp_path, f"val_encoded_z_ar_{i}.npy"), z.detach().cpu().numpy())
                # np.save(os.path.join(self.hp.exp_path, f"val_pz_mu_ar_{i}.npy"), pz_mu.detach().cpu().numpy())
                # np.save(os.path.join(self.hp.exp_path, f"val_pz_std_ar_{i}.npy"), pz_std.detach().cpu().numpy())

            # not finished, probably need to add some metrics here.
            # what are the shapes here?

        with torch.no_grad():

            # NOTE: just looking at some metrics...

            # I guess there are different MAEs that we can calculate here.
            # mae1 = torch.mean(torch.abs(y_original - y_original_pred))
            # print('Overall MAE:', mae1)

            # do the same for the MSE
            # mse1 = torch.mean((y_original - y_original_pred) ** 2)
            # print('Overall MSE:', mse1)

            # check
            mse = torch.mean(torch.sum(0.5 * torch.square(y_original - y_original_pred), dim=2))
            # print("MSE:", mse)
            # print("MSE shape:", mse.shape)

            smape = torch.mean(
                torch.sum(2 * (y_original - y_original_pred).abs() / (y_original.abs() + y_original_pred.abs()), dim=2)
            )
            # print("SMAPE:", smape)
            # print()

        return mse.item(), smape.item(), y_original, y_original_pred, y_original_recons, x_original

    def score_the_samples_for_spatial_spectra(self, y_true, y_pred_samples, num_samples=100):
        """
        Calculate the spatial spectra of the true values and the predicted values, and then calculate a score between
        them. This is a measure of how well the model is predicting the spatial spectra of the true values.

        Args:
            true_values: torch.Tensor, observed values in a batch
            y_pred: torch.Tensor, a selection of predicted values
            num_samples: int, the number of samples that have been taken from the model
        """

        # calculate the average spatial spectra of the true values, averaging across the batch
        logger.debug("y_true shape: %s", y_true.shape)
        fft_true = torch.mean(torch.abs(torch.fft.rfft(y_true, dim=3)), dim=0)
        # calculate the average spatial spectra of the individual predicted fields - I think this below is wrong
        logger.debug("y_pred shape: %s", y_pred_samples.shape)
        fft_pred = torch.mean(torch.abs(torch.fft.rfft(y_pred_samples, dim=3)), dim=0)

        # extend fft_true so it is the same value but extended to the same shape as fft_pred
        fft_true = fft_true.repeat(num_samples, 1, 1)

        # calculate the difference between the true and predicted spatial spectra
        spatial_spectra_score = torch.abs(fft_pred - fft_true)

        # then normalise all the values of spatial_spectra_score by the maximum value
        # this is to make sure that the score is between 0 and 1
        spatial_spectra_score = spatial_spectra_score / torch.max(spatial_spectra_score)

        # the do 1 - score to give the score to be increasing...
        spatial_spectra_score = 1 - spatial_spectra_score

        # score = ...

        return spatial_spectra_score

    def particle_filter(self, x, y, num_particles, timesteps=120, y_co2=None, y_aerosol=None):
        """Implement a particle filter to make a set of autoregressive predictions, where each created sample is
        evaluated by some score, and we do a particle filter to select only best samples to continue the autoregressive
        rollout."""

        particles = torch.randn(num_particles)
        weights = torch.ones(num_particles) / num_particles

        for _ in range(timesteps):
            # Prediction
            # make all the new predictions, taking samples from the latents
            _, samples_from_zs, y = self.model.predict_sample(x, y, 100, y_co2, y_aerosol)

            # then calculate the score of each of the samples
            # Update the weights, where we want the weights to increase as the score improves
            new_weights = weights * self.score_the_samples_for_spatial_spectra(y, samples_from_zs)
            new_weights /= new_weights.sum()

            # Resampling (e.g., systematic resampling)
            indices = torch.multinomial(new_weights, num_particles, replacement=True)
            selected_samples = samples_from_zs[indices]
            weights = torch.ones(num_particles) / num_particles

            # alternative here for rejection sampling, where we only keep the best samples
            # indices = torch.argsort(new_weights, descending=True)
            # particles = samples_from_zs[indices[:num_particles]]
            # weights = torch.ones(num_particles) / num_particles

            # store these selected_samples
            np.save(self.save_path / f"selected_samples_{_}.npy", selected_samples.detach().cpu().numpy())

            # then we are going to be passing the selected samples to the next timestep, so we need to make the input again
            # first drop the first value of x, then
            x = x[:, 1:, :, :]

            # then we need to append the selected samples to x, along the right axis
            x = torch.cat([x, selected_samples.unsqueeze(1)], dim=1)

            # then we are going back to the top of the loop

        return particles
