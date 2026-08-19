from typing import List

from climatem.constants import SEQ_LEN_MAPPING


class expParams:
    """Experiment setup: paths, dimensions, random seed, and hardware config."""

    def __init__(
        self,
        exp_path,  # Path to where the output will be saved i.e. model runs, plots
        _target_: str = "climatem.data_loader.climate_datamodule.ClimateDataModule",
        latent: bool = True,  # Are you using latent variables or not (if not, learn causal variables between all observations)
        d_z: int = 90,  # Latent dimension
        d_x: int = 6250,  # Observation dimension
        lon: int = 144,  # Longitude
        lat: int = 96,  # Latitude
        tau: int = 5,  # Number of timesteps
        future_timesteps: int = 1,  # Number of future timesteps to include in the future
        random_seed: int = 1,
        gpu: bool = True,  # Running code on GPU?
        num_workers: int = 0,
        pin_memory: bool = False,
        verbose: bool = True,
    ):
        self.exp_path = exp_path
        self._target_ = _target_
        self.latent = latent
        self.d_z = d_z
        self.d_x = d_x
        self.lon = lon
        self.lat = lat
        self.tau = tau
        self.future_timesteps = future_timesteps
        self.random_seed = random_seed
        self.gpu = gpu
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.verbose = verbose


class dataParams:
    """Data loading: paths, scenarios, variables, batch size, and preprocessing options."""

    def __init__(
        self,
        data_dir,  # The processed (normalized, deseasonalized, numpy...) data will be stored here
        climateset_data,  # The raw data is found here (typically .grib or .nc files)
        reload_climate_set_data,  # If True, will reload the numpy data directly from data_dir
        icosahedral_coordinates_path,  # Path to coordinates
        train_historical_years,  # If "historical" in train_scenarios use these years to train
        test_years,  # use these years to test
        train_years,  # use these years to train
        train_scenarios,  # training scenarios i.e. piControl, ssp245 ...
        test_scenarios,  # test scenarios
        train_models,  # train_models i.e. Nor-ESM
        #  test_models, TODO: enable training and testing on two different models
        in_var_ids,  # input variables i.e. ts, pr, gases. If "savar" uses synthetic data
        out_var_ids,  # output variables i.e. ts, pr, gases
        num_ensembles: int = 1,  # number of ensembles
        num_levels: int = 1,
        temp_res: str = "mon",  # temporal resolution. Only "mon" is accepted for now
        batch_size: int = 256,  # batch size for loading the data
        eval_batch_size: int = 256,  # batch size for loading the evaluation data
        map_to_healpix: bool = False,
        global_normalization: bool = True,  # normalize the data?
        seasonality_removal: bool = False,  # deseasonalize the data?
        channels_last: bool = False,  # last dimension of data is the channel
        ishdf5: bool = False,  # numpy vs hdf5. for now only numpy is supported. Redundant with next param
        data_format: str = "numpy",  # numpy vs hdf5. for now only numpy is supported
        forcing_conditioning: str = "raw",  # how to condition on forcings: raw | template | mode | region (SAVAR)
        seq_to_seq: bool = True,  # predicting a sequence from a sequence?
        train_val_interval_length: int = 11,
        load_train_into_mem: bool = True,
        load_test_into_mem: bool = True,
        num_months_aggregated: List[int] = [
            1
        ],  # Aggregate num_months_aggregated months i.e. if you want yearly temporal resolution set this param to [12]
    ):
        self.data_dir = data_dir
        self.climateset_data = climateset_data
        self.reload_climate_set_data = reload_climate_set_data
        self.icosahedral_coordinates_path = icosahedral_coordinates_path
        self.train_historical_years = train_historical_years
        self.test_years = test_years
        self.train_years = train_years
        self.train_scenarios = train_scenarios
        self.test_scenarios = test_scenarios
        self.train_models = train_models
        # self.test_models = test_models
        self.in_var_ids = in_var_ids
        self.out_var_ids = out_var_ids
        self.num_ensembles = num_ensembles
        self.num_levels = num_levels
        try:
            self.seq_len = SEQ_LEN_MAPPING[temp_res]
        except ValueError:
            print(f"Only monthly resolution is implemented for now, you entered resolution {temp_res}")
        self.temp_res = temp_res
        self.batch_size = batch_size
        self.eval_batch_size = eval_batch_size
        self.map_to_healpix = map_to_healpix
        self.global_normalization = global_normalization
        self.seasonality_removal = seasonality_removal
        self.channels_last = channels_last
        self.ishdf5 = ishdf5
        self.data_format = data_format
        self.forcing_conditioning = forcing_conditioning
        self.seq_to_seq = seq_to_seq
        self.train_val_interval_length = train_val_interval_length
        self.load_train_into_mem = load_train_into_mem
        self.load_test_into_mem = load_test_into_mem
        self.num_months_aggregated = num_months_aggregated


# # This class is only for debugging and for setting some params to the true aprams when training picabu
# class gtParams:
#     def __init__(
#         self,
#         no_gt: bool = True,  # do we have GT to compare? If synthetic data, will be True and overwritten
#         debug_gt_z: bool = False,  # below params help debugging the code when we have ground truth
#         debug_gt_w: bool = False,
#         debug_gt_graph: bool = False,
#     ):
#         self.no_gt = no_gt
#         self.debug_gt_z = debug_gt_z
#         self.debug_gt_w = debug_gt_w
#         self.debug_gt_graph = debug_gt_graph


class trainParams:
    """Training loop: learning rate, iterations, patience for phase transition, and validation frequency."""

    def __init__(
        self,
        ratio_train: float = 0.9,
        lr: float = 0.001,
        lr_scheduler_epochs: List[int] = [10000, 20000],
        lr_scheduler_gamma: float = 1,  # multiply lr by this value at iterations specified in lr_scheduler_epochs
        max_iteration: int = 100000,  # maximum trainign iteration
        patience: int = 5000,  # Only learn mapping from obs to latents for patience iteration
        patience_post_thresh: int = 50,  # NOT SURE: if mapping converges before patience, and for patience_post_thresh it's stable, then optimize everything
        valid_freq: int = 5,  # get validation metrics every valid_freq iteration
        # here valid_freq is critical for updating the parameters of the ALM method as they get updated every valid_freq
    ):
        self.ratio_train = ratio_train
        self.ratio_valid = 1 - self.ratio_train
        self.lr = lr
        self.lr_scheduler_epochs = lr_scheduler_epochs
        self.lr_scheduler_gamma = lr_scheduler_gamma
        self.max_iteration = max_iteration
        self.patience = patience
        self.patience_post_thresh = patience_post_thresh
        self.valid_freq = valid_freq


class modelParams:
    """Model architecture: latent dynamics type, MLP sizes, embedding, and causal mask options."""

    def __init__(
        self,
        instantaneous: bool = False,  # Allow instantaneous connections?
        no_w_constraint: bool = False,  # If True, no single parent assumption i.e. no causal graph
        tied_w: bool = False,  # NOT SURE, to clarify
        nonneg_decoder: bool = False,  # Enforce climate decoder W ≥ 0 (CDSD-style). With this, "background" pixels collapse to 0 naturally and no spare background latent is needed.
        nonlinear_mixing: bool = True,  # If False, latent dynamics are linear
        num_hidden_mixing: int = 16,  # MLP params for latent dynamics if non-linear
        num_layers_mixing: int = 2,
        nonlinear_dynamics: bool = True,
        num_hidden: int = 8,  # MLP params for mapping from obs to latents. If 0, then linear. SHould add a flag as `nonlinear_mixing`
        num_layers: int = 2,
        num_output: int = 2,  # NOT SURE
        position_embedding_dim: int = 100,  # Dimension of positional embedding
        reduce_encoding_pos_dim: bool = False,  # Reduce encoder positional embedding dimension by x10
        tau_neigh: int = 0,  # Legacy neighborhood radius used in older configs
        hard_gumbel: bool = False,  # Legacy mask sampling flag used in analysis scripts
        transition_param_sharing: bool = True,
        position_embedding_transition: int = 100,
        fixed: bool = False,  # Do we fix the causal graph? Should be in gt_params maybe
        fixed_output_fraction=None,  # This is used if we fix the mask, and want to get a fix number of 0 and 1
        constraint_func: str = "trace",  # This is used for the constraint - trace is the correct one here
        use_exogenous: bool = False,  # NEW: Enable conditioning on exogenous forcings (CO2 + aerosols)
        d_y_co2: int = 1,  # NEW: Dimension of CO2 forcing (typically 1 for global, or spatial_dim for local)
        d_y_aerosol: int = 900,  # NEW: Dimension of aerosol forcing (typically spatial_dim for local effects)
        use_forced_latents: bool = False,  # NEW: Map forcings directly to dedicated latent dimensions
        n_forced_latents_co2: int = 1,  # NEW: Number of latent dimensions for CO2 forcing
        n_forced_latents_aerosol: int = 2,  # NEW: Number of latent dimensions for aerosol forcing
        forcing_arch: str = "baseline",  # NEW: baseline | transitioned | predefined
        # Multi-variable SAVAR Phase 3 (precipitation head): NEW downstream z_P latents.
        # When n_precip_latents > 0 and precip_w is provided, model adds a PrecipHead
        # that learns z_W -> z_P edges (mask L) and decodes pr via a frozen W_P.
        n_precip_latents: int = 0,
        # Multi-variable SAVAR v2 (SLP → Temp → Precip). Temp is a full AR latent block
        # with its own decoder W_temp; when >0 the encoder becomes dual-channel and
        # z = [z_W, z_T, z_F]. See docs/MULTIVAR_V2_GUIDE.md.
        n_temp_latents: int = 0,
        dual_channel_encoder: bool = False,  # auto-enabled downstream when n_temp_latents > 0
        init_heads_from_gt: bool = False,  # DEBUG ONLY: initialise learnable W_k / W_T from GT artefacts. Leaks GT into the model — keep False for benchmark runs; failures are findings.
        # Learn the precipitation spatial patterns W_P instead of freezing them to the GT
        # file. Freezing handed the model the true rainfall patterns, so precip results were
        # given rather than earned. False restores the old frozen-GT behaviour as an ablation.
        learn_precip_w: bool = True,
        # CRITICAL INFRASTRUCTURE. Give each variable its own decoder log-variance. One
        # shared value settles at whichever variable has the larger residual and is then
        # badly wrong for the other (measured dual-channel SAVAR: 223x too large for SLP,
        # making its CRPS 2.1x worse). This corrupts the CRPS term and the particle-filter
        # weights while leaving every mean-based score looking fine. False = old shared
        # tensor and old state_dict layout, so existing checkpoints still load.
        per_variable_decoder_logvar: bool = False,
    ):
        self.instantaneous = instantaneous
        self.no_w_constraint = no_w_constraint
        self.tied_w = tied_w
        self.nonneg_decoder = nonneg_decoder
        self.nonlinear_mixing = nonlinear_mixing
        self.nonlinear_dynamics = nonlinear_dynamics
        self.num_hidden = num_hidden
        self.num_layers = num_layers
        self.num_output = num_output
        self.num_hidden_mixing = num_hidden_mixing
        self.num_layers_mixing = num_layers_mixing
        self.position_embedding_dim = position_embedding_dim
        self.reduce_encoding_pos_dim = reduce_encoding_pos_dim
        self.tau_neigh = tau_neigh
        self.hard_gumbel = hard_gumbel
        self.transition_param_sharing = transition_param_sharing
        self.position_embedding_transition = position_embedding_transition
        self.fixed = fixed
        self.fixed_output_fraction = fixed_output_fraction
        self.constraint_func = constraint_func
        self.use_exogenous = use_exogenous
        self.d_y_co2 = d_y_co2
        self.d_y_aerosol = d_y_aerosol
        self.use_forced_latents = use_forced_latents
        self.n_forced_latents_co2 = n_forced_latents_co2
        self.n_forced_latents_aerosol = n_forced_latents_aerosol
        self.forcing_arch = forcing_arch
        self.n_precip_latents = n_precip_latents
        self.n_temp_latents = n_temp_latents
        # Explicit flag — NOT auto-enabled by n_temp_latents. Head-only mode
        # (TempHead) uses n_temp_latents>0 with dual off; dual-channel mode
        # encodes Temp as variable 2 (d=2) and disables TempHead.
        self.dual_channel_encoder = dual_channel_encoder
        self.init_heads_from_gt = init_heads_from_gt
        self.learn_precip_w = learn_precip_w
        self.per_variable_decoder_logvar = per_variable_decoder_logvar


class optimParams:
    """Optimization: loss coefficients, ALM penalty parameters, and constraint schedules."""

    def __init__(
        self,
        optimizer: str = "rmsprop",
        use_sparsity_constraint: bool = True,  # If False, use sparsity penalty
        binarize_transition: bool = True,  # If True, start adding the variance term of the matrix instead of the sparsity once constraint has been achieved
        crps_coeff: float = 1,  # Loss penalty coefficient for CRPS
        spectral_coeff: float = 20,  # for spatial spectrum
        temporal_spectral_coeff: float = 2000,  # for temporal spectrum
        coeff_kl: float = 1,  # for KL div
        loss_decay_future_timesteps: float = 1,  # if we predict more than 1 timestep, the loss ecay will reduce the weight of far away timesteps in the loss
        reg_coeff: float = 0.01,  # for sparsity penalty if penalty
        reg_coeff_connect: float = 0,  # for cluster connectivity penalty if we want to enforce it
        fraction_highest_wavenumbers: float = None,
        fraction_lowest_wavenumbers: float = None,
        take_log_spectra: bool = True,
        scheduler_spectra: List[
            int
        ] = None,  # the spectra term coefficient in the loss will be linearly increased from 0 to 1 if this is not None, ex: [0, 30_000, 50_000]
        schedule_reg: int = 0,  # when we start adding penalties to the loss
        schedule_ortho: int = 0,  # when we start adding ortho constraint to the loss
        schedule_sparsity: int = 0,  # when we start adding sparsity constraint to the loss
        ortho_mu_init: float = 10_000,  # Initial orthogonality constraint coeff
        ortho_mu_mult_factor: float = 1.2,  # Multiply coeff by mult_factor every ortho_min_iter_convergence
        ortho_omega_gamma: float = 0.01,  # Not sure, related to ALM
        ortho_omega_mu: float = 0.9,  # Not sure, related to ALM
        ortho_h_threshold: float = 0.01,  # orthogonality threshold i.e. achieved when below this threshold
        ortho_min_iter_convergence: float = 1_000,  # orthogonality threshold i.e. achieved when below above threshold for at least ortho_min_iter_convergence
        # Ceiling on every ALM penalty coefficient mu. A constraint that cannot reach its
        # h_threshold otherwise grows mu by mu_mult_factor forever until the penalty
        # gradient overflows to inf -> NaN weights (killed the SAVAR [9,5] runs at ~11k).
        # Default inf == the historical behaviour, so every existing pipeline is
        # bit-identical; set a finite value (e.g. 1e12) to opt in to the guard.
        alm_mu_max: float = float("inf"),
        sparsity_mu_init: float = 0.1,  # Below same aprams for sparsity  and acyclicity constraint
        sparsity_mu_mult_factor: float = 1.2,
        sparsity_omega_gamma: float = 0.01,
        sparsity_omega_mu: float = 0.95,
        sparsity_h_threshold: float = 0.0001,
        sparsity_min_iter_convergence: float = 1_000,
        sparsity_upper_threshold: float = 0.5,
        # Per-constraint ceiling on the SPARSITY mu only, overriding alm_mu_max when set.
        # The sparsity ALM is bistable: too small a mu never fires (the SAVAR 4/4 baseline
        # sat at mu=1e-4 for 20k iterations and left the graph 73% dense), while a mu that
        # does fire ramps to ~1e5 within a few hundred validation steps and then, once the
        # band constraint is met, hands that same huge mu/gamma to the binarisation term —
        # which drove every adjacency entry below the 0.5 final threshold, i.e. an empty
        # graph. Ortho genuinely needs its 1e5, so the ceiling has to be per-constraint
        # rather than shared. None == fall back to alm_mu_max (historical behaviour).
        sparsity_mu_max: "float | None" = None,
        # Scalar on the SAVAR sparsity budget derived in main_picabu from the generator's
        # design parameters. sparsity_upper_threshold is overwritten there, so this is the
        # only way to sweep the budget from a config or --hp. 1.0 == derived value.
        sparsity_budget_multiplier: float = 1.0,
        sparsity_forcing_weight: float = 1.0,  # Scale on forcing→climate edges in sparsity L1; <1 protects weak forcing edges from being pruned first
        acyclic_mu_init: float = 1,
        acyclic_mu_mult_factor: float = 2,
        acyclic_omega_gamma: float = 0.01,
        acyclic_omega_mu: float = 0.9,
        acyclic_h_threshold: float = 1e-8,
        acyclic_min_iter_convergence: float = 1_000,
        mu_acyclic_init: float = 0,
        h_acyclic_threshold: float = 0,
        forcing_co2_coeff: float = 10.0,  # Weight for CO2 forcing reconstruction loss
        forcing_aerosol_coeff: float = 10.0,  # Weight for aerosol forcing reconstruction loss
        forcing_latent_supervision_coeff: float = 10.0,  # Weight for direct forcing latent supervision loss
        decoder_utilization_coeff: float = 0.1,  # Penalty coefficient for underutilized forcing latent decoder weights
        precip_recons_coeff: float = 1.0,  # Weight on pr-reconstruction loss when the model has a PrecipHead (Phase 3)
        temp_recons_coeff: float = 1.0,  # Weight on Temp-reconstruction MSE when the model has a Temp head (v2 architecture)
        min_forcing_decoder_norm: float = 1.5,  # Target minimum L2 norm for forcing latent decoder weights
        udpate_ALM_using_valid: bool = True,  # If False use training loss convergence if True uses valid loss convergence
        udpate_ALM_using_nll: bool = True,  # If False use augmented loss convergence if True uses NLL convergence
    ):

        self.optimizer = optimizer
        self.use_sparsity_constraint = use_sparsity_constraint
        self.binarize_transition = binarize_transition
        self.crps_coeff = crps_coeff
        self.spectral_coeff = spectral_coeff
        self.temporal_spectral_coeff = temporal_spectral_coeff
        self.loss_decay_future_timesteps = loss_decay_future_timesteps
        self.coeff_kl = coeff_kl
        self.reg_coeff = reg_coeff
        self.reg_coeff_connect = reg_coeff_connect

        self.fraction_highest_wavenumbers = fraction_highest_wavenumbers
        self.fraction_lowest_wavenumbers = fraction_lowest_wavenumbers
        self.take_log_spectra = take_log_spectra
        self.scheduler_spectra = scheduler_spectra

        self.schedule_reg = schedule_reg
        self.schedule_ortho = schedule_ortho
        self.schedule_sparsity = schedule_sparsity

        self.ortho_mu_init = ortho_mu_init
        self.ortho_mu_mult_factor = ortho_mu_mult_factor
        self.ortho_omega_gamma = ortho_omega_gamma
        self.ortho_omega_mu = ortho_omega_mu
        self.ortho_h_threshold = ortho_h_threshold
        self.ortho_min_iter_convergence = ortho_min_iter_convergence
        self.alm_mu_max = alm_mu_max

        self.sparsity_mu_init = sparsity_mu_init
        self.sparsity_mu_mult_factor = sparsity_mu_mult_factor
        self.sparsity_omega_gamma = sparsity_omega_gamma
        self.sparsity_omega_mu = sparsity_omega_mu
        self.sparsity_h_threshold = sparsity_h_threshold
        self.sparsity_min_iter_convergence = sparsity_min_iter_convergence
        self.sparsity_upper_threshold = sparsity_upper_threshold
        self.sparsity_mu_max = sparsity_mu_max
        self.sparsity_budget_multiplier = sparsity_budget_multiplier
        self.sparsity_forcing_weight = sparsity_forcing_weight

        self.acyclic_mu_init = acyclic_mu_init
        self.acyclic_mu_mult_factor = acyclic_mu_mult_factor
        self.acyclic_omega_gamma = acyclic_omega_gamma
        self.acyclic_omega_mu = acyclic_omega_mu
        self.acyclic_h_threshold = acyclic_h_threshold
        self.acyclic_min_iter_convergence = acyclic_min_iter_convergence
        self.mu_acyclic_init = mu_acyclic_init
        self.h_acyclic_threshold = h_acyclic_threshold

        self.forcing_co2_coeff = forcing_co2_coeff
        self.forcing_aerosol_coeff = forcing_aerosol_coeff
        self.forcing_latent_supervision_coeff = forcing_latent_supervision_coeff
        self.decoder_utilization_coeff = decoder_utilization_coeff
        self.precip_recons_coeff = precip_recons_coeff
        self.temp_recons_coeff = temp_recons_coeff
        self.min_forcing_decoder_norm = min_forcing_decoder_norm

        self.udpate_ALM_using_valid = udpate_ALM_using_valid
        self.udpate_ALM_using_nll = udpate_ALM_using_nll


class plotParams:
    """Plotting frequency and toggle options for training diagnostics."""

    def __init__(
        self, plot_freq: int = 500, plot_through_time: bool = True, print_freq: int = 500, savar: bool = False
    ):
        self.plot_freq = plot_freq
        self.plot_through_time = plot_through_time
        self.print_freq = print_freq
        self.savar = savar


class savarParams:
    """
    Configuration for SAVAR synthetic data generation.

    Controls all aspects of the Seasonal Vector Auto-Regressive data generator:
    spatial grid, temporal length, causal graph structure, seasonality, external
    forcing (CO2 + aerosol), and noise characteristics.
    See ``climatem/synthetic_data/savar.py`` for the generator implementation.
    """

    def __init__(
        self,
        # Basic data generation parameters
        time_len: int = 10_000,  # Total number of timesteps to generate (longer = more data for training)
        comp_size: int = 10,  # Size of each spatial component/mode
        noise_val: float = 0.02,  # Noise strength relative to signal (higher = noisier data)
        n_per_col: int = 2,  # Number of grid points per row/column in square spatial grid (total spatial size = n_per_col^2 * comp_size)
        n_extra_climate_latents: int = 0,  # Spare climate latents added beyond the n_per_col^2 GT modes; lets one absorb the background pattern
        # Causal graph structure
        difficulty: str = "easy",  # Complexity of causal graph: "easy" (sparse), "med_easy", "med_hard", "hard" (dense/complex)
        # Seasonality parameters
        seasonality: bool = False,  # Whether to add seasonal variations (e.g., annual cycles like climate data)
        periods: List[float] = [
            365,
            182.5,
            60,
        ],  # Seasonal periods in days (e.g., annual=365, semi-annual=182.5, bi-monthly=60)
        amplitudes: List[float] = [0.06, 0.02, 0.01],  # Amplitude of each seasonal component (matched to periods list)
        phases: List[float] = [
            0.0,
            0.7853981634,
            1.5707963268,
        ],  # Phase shifts for seasonality in radians (0, π/4, π/2)
        yearly_jitter_amp: float = 0.05,  # Year-to-year random variation in seasonal amplitude (adds realism)
        yearly_jitter_phase: float = 0.10,  # Year-to-year random variation in seasonal phase (adds realism)
        # Spatial structure
        overlap: float = 0,  # Whether spatial modes can overlap between 0 and 1 (True = modes share spatial regions)
        # External forcing parameters
        is_forced: bool = False,  # Whether to include external forcings like CO2 and aerosols (mimics climate change)
        f_1: int = 0,  # Initial forcing value at start of ramp (baseline level). NOTE: used as float downstream
        f_2: int = 1,  # Final forcing value at end of ramp (target level). NOTE: used as float downstream
        f_time_1: int = 4000,  # Timestep when forcing ramp begins (relative to start after transient)
        f_time_2: int = 8000,  # Timestep when forcing ramp ends and forcing becomes constant at f_2
        ramp_type: str = "linear",  # Temporal evolution of forcing: "linear", "quadratic", "exponential", "sigmoid", "sinusoidal"
        # Dynamics type
        linearity: str = "linear",  # Type of dynamics: "linear" (VAR model), "polynomial", or "nonlinear" (neural net)
        poly_degrees: List[int] = [
            2
        ],  # Polynomial degrees to use if linearity="polynomial" (e.g., [2] for quadratic, [2,3] for quad+cubic)
        # Visualization
        plot_original_data: bool = True,  # Whether to generate plots during data generation
        # Separate forcing fields (more realistic than single forcing)
        use_separate_forcings: bool = False,  # Use distinct CO2 and aerosol forcing fields with different dynamics
        forcing_amplification: float = 1.2,  # Overall scaling factor for forcing magnitudes
        # Aerosol forcing parameters
        aerosol_scale: float = 0.02,  # Strength of aerosol forcing (typically negative for cooling effect, positive here for magnitude)
        aerosol_spatial_contrast: float = 1.05,  # Regional variability of aerosol effects (>1 increases heterogeneity across space)
        aerosol_ramp_up_time: int = 2000,  # When aerosol forcing starts increasing (default: 20% of time_len)
        aerosol_peak_time: int = 5000,  # When aerosol forcing reaches maximum (default: 50% of time_len)
        aerosol_decline_time: int = 8000,  # When aerosol forcing finishes declining to baseline (default: 80% of time_len)
        aerosol_timing_stagger: float = 0.3,  # Fraction of timeline to stagger aerosol latents (creates distinct temporal patterns per latent)
        # Forcing causal structure parameters
        n_co2_latents: int = 1,  # Number of latent variables representing CO2 forcing in causal graph (typically 1 for global)
        n_aerosol_latents: int = 2,  # Number of latent variables representing aerosol forcing (multiple for regional effects)
        co2_effect_strength: float = 0.25,  # Causal coefficient strength for CO2 → climate mode links (larger = stronger influence)
        aerosol_effect_strength: float = 0.20,  # Causal coefficient strength for aerosol → climate mode links (larger = stronger influence)
        # Noise temporal correlation (AR(1) / Ornstein-Uhlenbeck)
        noise_ar1_rho: float = 0.95,  # AR(1) persistence parameter ρ (0=white noise, 0.95=realistic red noise). Can also be "decay" for mode-dependent ρₖ = exp(-k/K)
        noise_ar1: bool = True,  # Use AR(1) (red) noise instead of white noise for realistic temporal correlations
        use_correct_hyperparams: bool = True,  # Override some of the model params to match those of savar data if true
        # CMIP6 scenario presets (see climatem/synthetic_data/cmip_presets.py)
        scenario: str = None,  # CMIP6 scenario name: "piControl", "historical", "ssp119", "ssp126", "ssp245", "ssp370", "ssp585". Overrides individual forcing fields when set.
        scenario_overrides: dict = None,  # Raw absolute values to shallow-override specific forcing fields from the scenario preset (not re-scaled by scenario_amplitude_scale)
        scenario_amplitude_scale: float = 1.0,  # Multiplier on CO2 amplitudes (f_1, f_2, f_3) and aerosol_scale when using a scenario preset
        # Multi-variable SAVAR — precipitation (see docs/chat_summary_multivar_savar.md; defaults live in climatem/synthetic_data/precipitation.py)
        enable_precip: bool = False,  # Generate an additional pr.npy field driven by SLP modes + CO2 + aerosols (downstream-only, no AR)
        # Multi-variable SAVAR v2 — Temperature intermediate latent (see docs/MULTIVAR_V2_GUIDE.md)
        # z_T is an AR latent driven by z_W(t) + forcings. Its own decoder W_T produces Temp obs.
        # It modulates precip via the Gamma shape parameter k(x) = softplus(W_k_gt · z_T).
        enable_temp: bool = False,  # Generate a Temp field and z_T trajectory alongside SLP
        n_temp_latents: int = 3,  # Number of temperature latent modes
        temp_slp_lag: int = 1,
        temp_mode_offset_frac: float = 0.5,  # Displace Temp modes off the SLP mode grid (fraction of comp_size). 0.0 = co-located = ill-posed benchmark (Temp/SLP modes 92-98% collinear); 0.5 = half-tile stagger  # Lag of the SLP → Temp coupling. 1 (default) makes the edge representable by the model's lagged-only transition; 0 reproduces the original instantaneous design (head-only mode only)
        precip_kernel_sigma: float = 0.18,  # Gaussian width (normalized grid units) for SLP→precip link decay. 0.18 → local 1-to-1 (each precip mode driven by its single nearest SLP mode, given the current mode geometry). 0.30 (old default) coupled precip to SLP modes ~0.5 domain away → 12/16-dense graph dominated by weak tail edges. See PROJECT_STATE §precip-locality.
        temp_ar_diag_range: tuple = (0.5, 0.8),  # Diagonal (persistence) range for L_TT
        temp_slp_effect_strength: float = 0.4,  # Max magnitude for SLP → Temp coefficients (L_TW)
        # --- L_TW realism (mimics real teleconnection structure; see PROJECT_STATE) ---
        temp_slp_kernel_sigma: float = 0.20,  # Gaussian width (normalized grid units) for SLP→Temp decay. 0.20 → each Temp mode driven by its ~4 adjacent SLP modes. 0.35 (old default) barely decayed over the domain → 93%-dense near-complete-bipartite block: nothing to discover and collinear Temp latents. Same defect/fix as precip_kernel_sigma.
        temp_slp_kernel_sigma_rel: float = None,  # Kernel width in units of MODE SPACING instead of absolute normalized units. When set, temp_slp_kernel_sigma := temp_slp_kernel_sigma_rel / n_per_col. Absolute sigma does not scale: mode spacing is 1/n_per_col, so a fixed 0.20 gives ~3.6 SLP drivers per Temp mode at n_per_col=3 but ~31 at n_per_col=10 — the non-local, near-degenerate L_TW this benchmark was cleaned up to avoid. 0.6 reproduces sigma=0.20 at n_per_col=3 and holds ~4 drivers per mode at every grid size. None = absolute (legacy behaviour).
        temp_link_signed: bool = True,  # Dipolar SLP→Temp signs (advection warms one flank, cools the other; cf. positive NAO = mild NW Europe AND cold Greenland). False = all-positive (old behaviour), which makes every Temp mode a positive sum of its drivers → collinearity. Applied to signs only, so |L_TW| and hence the GT adjacency are unchanged.
        temp_teleconnection_prob: float = 0.10,  # Fraction of NON-adjacent SLP modes that get a long-range link (ENSO-like). Magnitude drawn from temp_off_diag_range, NOT kernel-decayed — a real teleconnection is a strong remote driver, and a decayed one would fall below the identifiability floor and corrupt recall.
        # Random per-mode displacement of Temp centres (fraction of the temp tile) on top of temp_mode_offset_frac. The regular grid leaves each Temp mode exactly equidistant from its 4 nearest SLP modes → identical edge magnitudes (a lattice artifact). Jitter gives the dominant-plus-weaker hierarchy real regions have. Keep well below 0.5 so modes stay spatially separable for Hungarian alignment.
        temp_mode_jitter_frac: float = 0.15,
        # |coef| range for ALL L_TW edges. Set from a MEASURED result: measure_edge_identifiability.py found the identifiability floor at |coef| ~0.222 (57-60% recovery below, 83-100% above), and the natural kernel range (0.146-0.255) put ~half the local edges under it — labelled GT but undetectable in principle. The kernel still decides WHICH edges exist and how they rank; this only sets their scale, so density and hierarchy are unchanged.
        temp_link_magnitude_range: tuple = (0.25, 0.40),
        # Temp modes sit one-per-tile on an (n_per_col * this) grid. 1 = share the SLP grid, which caps n_temp at n_per_col**2 and so forces n_temp <= n_slp. Raising it gives multiplier**2 times the tiles (proportionally smaller), letting temperature carry MORE modes than SLP — the physically realistic case, since pressure is smooth and large-scale while surface temperature is not. One blob per tile still guarantees spatial separability. Requires lat/lon divisible by n_per_col * multiplier.
        temp_grid_multiplier: int = 1,
        # SLP persistence. The self-link sits at this lag with a magnitude drawn from slp_persistence_range, and is NOT scaled by difficulty. Previously the self-link went to a uniformly random lag in [1, tau] and was halved with everything else, leaving z_W essentially white (measured lag-1 autocorrelation 0.007, best-possible one-step R^2 only 0.106) — which makes the emulation task meaningless and is unphysical: real monthly SLP/teleconnection indices carry lag-1 autocorrelation ~0.2-0.5. Cross-links keep their random lags and difficulty scaling, since those are the structure to discover.
        slp_self_loop_lag: int = 1,
        slp_persistence_range: tuple = (0.20, 0.60),
        temp_co2_effect_strength: float = 0.5,  # CO2 → Temp coefficient magnitude (positive)
        temp_aerosol_effect_strength: float = 0.3,  # aerosol → Temp coefficient magnitude (positive, per aerosol sign convention)
        # Gamma likelihood parameters (only used when enable_precip=True in v2 mode)
        gamma_k_min: float = 0.5,  # Floor on Gamma shape k(x); guards NLL against blow-up
        gamma_shape_kernel_scale: float = 5.0,  # Spatial decay for W_k_gt kernel between temp modes and precip pixels
        # Slow mean/variance signal (red-ellipse "Slow changes in mean/variance" in diagram — feeds z_W only)
        enable_slow_dynamics: bool = False,
        slow_drift_correlation_time: int = 2000,  # OU relaxation time (much longer than tau or forcing timescales)
        slow_drift_amplitude: float = 0.15,  # Std of additive slow-mean signal, relative to z_W amplitude
        slow_variance_amplitude: float = 0.3,  # Relative amplitude of the noise-std envelope (0 disables the variance channel)
    ):
        self.time_len = time_len
        self.comp_size = comp_size
        self.noise_val = noise_val
        self.n_per_col = n_per_col
        self.n_extra_climate_latents = n_extra_climate_latents
        self.difficulty = difficulty
        self.seasonality = seasonality
        self.periods = periods
        self.amplitudes = amplitudes
        self.phases = phases
        self.yearly_jitter_amp = yearly_jitter_amp
        self.yearly_jitter_phase = yearly_jitter_phase
        self.overlap = overlap
        self.is_forced = is_forced
        self.f_1 = f_1
        self.f_2 = f_2
        self.f_time_1 = f_time_1
        self.f_time_2 = f_time_2
        self.ramp_type = ramp_type
        self.linearity = linearity
        self.poly_degrees = poly_degrees
        self.plot_original_data = plot_original_data
        self.use_separate_forcings = use_separate_forcings
        self.forcing_amplification = forcing_amplification
        self.aerosol_scale = aerosol_scale
        self.aerosol_spatial_contrast = aerosol_spatial_contrast
        self.aerosol_ramp_up_time = aerosol_ramp_up_time
        self.aerosol_peak_time = aerosol_peak_time
        self.aerosol_decline_time = aerosol_decline_time
        self.aerosol_timing_stagger = aerosol_timing_stagger
        # Forcing causal structure
        self.n_co2_latents = n_co2_latents
        self.n_aerosol_latents = n_aerosol_latents
        self.co2_effect_strength = co2_effect_strength
        self.aerosol_effect_strength = aerosol_effect_strength
        # Noise temporal correlation
        self.noise_ar1_rho = noise_ar1_rho
        self.noise_ar1 = noise_ar1
        self.use_correct_hyperparams = use_correct_hyperparams
        # CMIP6 scenario presets
        self.scenario = scenario
        self.scenario_overrides = scenario_overrides
        self.scenario_amplitude_scale = scenario_amplitude_scale
        # Multi-variable SAVAR
        self.enable_precip = enable_precip
        # Multi-variable SAVAR v2 — Temperature
        self.enable_temp = enable_temp
        self.n_temp_latents = n_temp_latents
        self.temp_slp_lag = temp_slp_lag
        self.temp_mode_offset_frac = temp_mode_offset_frac
        self.precip_kernel_sigma = precip_kernel_sigma
        self.temp_ar_diag_range = temp_ar_diag_range
        self.temp_slp_effect_strength = temp_slp_effect_strength
        self.temp_slp_kernel_sigma = temp_slp_kernel_sigma
        self.temp_slp_kernel_sigma_rel = temp_slp_kernel_sigma_rel
        self.temp_link_signed = temp_link_signed
        self.temp_teleconnection_prob = temp_teleconnection_prob
        self.temp_mode_jitter_frac = temp_mode_jitter_frac
        self.temp_link_magnitude_range = temp_link_magnitude_range
        self.temp_grid_multiplier = temp_grid_multiplier
        self.slp_self_loop_lag = slp_self_loop_lag
        self.slp_persistence_range = slp_persistence_range
        self.temp_co2_effect_strength = temp_co2_effect_strength
        self.temp_aerosol_effect_strength = temp_aerosol_effect_strength
        # Gamma likelihood parameters
        self.gamma_k_min = gamma_k_min
        self.gamma_shape_kernel_scale = gamma_shape_kernel_scale
        # Slow mean/variance
        self.enable_slow_dynamics = enable_slow_dynamics
        self.slow_drift_correlation_time = slow_drift_correlation_time
        self.slow_drift_amplitude = slow_drift_amplitude
        self.slow_variance_amplitude = slow_variance_amplitude


class rolloutParams:
    # Params for generating synthetic data
    def __init__(
        self,
        final_30_years_of_ssps: bool = True,  # Do prediction on the last years?
        batch_size: int = 10,  # number of initial conditions to look at the rollout on
        num_particles: int = 50,  # number of particles to propagate at each step
        num_particles_per_particle: int = 10,  # num particles to sample for each particle and compute fft
        num_timesteps: int = 1200,  # Time length of the prediction
        score: str = "log_bayesian",  # log_bayesian should be used
        tempering: bool = True,  # tempering the variance when sampling allows to propagate uncertainty
        sample_trajectories: bool = False,  # sample each trajectory separately
        batch_memory: bool = True,
    ):
        self.num_timesteps = num_timesteps
        self.final_30_years_of_ssps = final_30_years_of_ssps
        self.score = score
        self.tempering = tempering
        self.batch_size = batch_size
        self.num_particles = num_particles
        self.num_particles_per_particle = num_particles_per_particle
        self.sample_trajectories = sample_trajectories
        self.batch_memory = batch_memory
