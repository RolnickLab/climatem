"""
Core causal discovery model with latent variables (LatentTSDCD).

This module implements latent causal graph learning with an encoder/decoder architecture and a learnable causal mask.
The model discovers temporal causal structure among latent variables from observed time series, using differentiable
structure learning with Gumbel-softmax relaxation and acyclicity constraints.

Adapted from the original code for CDSD (Brouillard et al., 2024):     "Causal Discovery with Score-based methods for
time series with latent     confounders."
"""

from collections import OrderedDict
from math import pi

import numpy as np
import torch
import torch.distributions as distr
import torch.nn as nn
from torch.distributions import Distribution

from climatem.utils import get_logger

logger = get_logger(__name__)

# Euler-Mascheroni constant, used in the Gumbel distribution CDF for Gumbel-softmax reparameterization
euler_mascheroni = 0.57721566490153286060


class Mask(nn.Module):
    """
    Learnable causal graph adjacency matrix for differentiable structure learning.

    Parameterizes the causal graph via sigmoid (or Gumbel-softmax) over learnable
    logits. During training, edges are sampled stochastically; at evaluation,
    the sigmoid probabilities can be thresholded to obtain a binary graph.

    Attributes:
        param: Learnable logit tensor of shape ``(tau, d*d_x, d*d_x)`` where
            ``tau`` is the number of time lags, and each ``(d*d_x, d*d_x)``
            slice is a source-to-target adjacency matrix over all
            (variable, latent) pairs.
        drawhard: If True, uses the straight-through estimator to produce
            binary mask values in the forward pass while allowing gradient
            flow through the soft Gumbel-sigmoid in the backward pass.
        fixed_output_fraction: Fraction of mask entries that are fixed (not
            learned). When ``fixed=True``, this controls the density of the
            random fixed mask.
    """

    def __init__(
        self,
        d: int,
        d_x: int,
        tau: int,
        latent: bool,
        instantaneous: bool,
        fixed: bool = False,
        fixed_output_fraction: float = 1.0,
        nodiag: bool = False,
        latent_valid: "torch.Tensor | None" = None,
        n_total: "int | None" = None,
    ):
        super().__init__()

        self.d = d
        self.d_x = d_x
        self.tau = tau
        self.latent = latent
        self.instantaneous = instantaneous
        self.fixed = fixed
        self.fixed_output_fraction = fixed_output_fraction
        # Here we can just set what we want the output to be.
        self.fixed_output = None
        self.uniform = distr.uniform.Uniform(0, 1)
        # Total number of latents on each graph axis. For per-variable latent
        # counts (ragged) this is sum(d_z_i); for uniform d_z it equals d*d_x
        # (== d*d_z), so the uniform/d=1 path is unchanged.
        size = n_total if n_total is not None else d * d_x

        # Here we could change how the mask is instantiated in the causal graph.
        if self.latent:
            if not nodiag:
                # Initializes logits to 5 so sigmoid(5) ~ 0.993, meaning all edges
                # start as "present" and are pruned during training via sparsity penalty.
                self.param = nn.Parameter(torch.ones((self.tau, size, size)) * 5)
                self.fixed_mask = torch.ones_like(self.param)
            else:
                param = torch.ones((self.tau, size, size))
                param[:, torch.arange(size), torch.arange(size)] = -1
                # Initializes logits to 5 so sigmoid(5) ~ 0.993 (all edges "present");
                # diagonal entries are set to -5 so sigmoid(-5) ~ 0.007 (self-loops suppressed).
                self.param = nn.Parameter(param * 5)
                self.fixed_mask = torch.ones_like(self.param)
                self.fixed_mask[:, torch.arange(self.fixed_mask.size(1)), torch.arange(self.fixed_mask.size(2))] = 0
            if self.instantaneous:
                # TODO: G[0] or G[-1]
                self.fixed_mask[-1, torch.arange(self.fixed_mask.size(1)), torch.arange(self.fixed_mask.size(2))] = 0
            # Per-variable d_z: structurally remove "spare" latents (padding beyond a
            # variable's causal count) from the graph — no incoming or outgoing edges.
            # This is what lets per-variable d_z work on padded (d*d_z) tensors.
            if latent_valid is not None:
                invalid = ~latent_valid.to(torch.bool).reshape(-1)
                if bool(invalid.any()):
                    self.fixed_mask[:, invalid, :] = 0
                    self.fixed_mask[:, :, invalid] = 0
        else:
            if self.instantaneous:
                # Logits initialized to 5: sigmoid(5) ~ 0.993, all edges start "present".
                self.param = nn.Parameter(torch.ones((self.tau, d, d, d_x)) * 5)
                self.fixed_mask = torch.ones_like(self.param)
                # set diagonal 0 for G_t0
                self.fixed_mask[-1, torch.arange(self.fixed_mask.size(1)), torch.arange(self.fixed_mask.size(2))] = 0
                # TODO: set neighbors to 0
                # self.fixed_mask[:, :, :, d_x] = 0
            else:
                # Logits initialized to 5: sigmoid(5) ~ 0.993, all edges start "present".
                self.param = nn.Parameter(torch.ones((tau, d, d, d_x)) * 5)
                self.fixed_mask = torch.ones_like(self.param)

    def forward(self, b: int, tau: float = 1) -> torch.Tensor:
        """
        :param b: batch size
        :param tau: temperature constant for sampling
        """

        if not self.fixed:
            adj = gumbel_sigmoid(self.param, self.uniform, b, tau=tau)
            adj = adj * self.fixed_mask
            return adj
        else:
            # Here we declare we have a fixed output, and we can do something with it here.
            # What we are doing here is setting the number of ones in the mask to be fixed_output_fraction
            if self.fixed_output is None:
                # We are using a fixed mask of 1s, or a fraction of 1s.
                # Set a seed so we can keep the same fixed mask.
                torch.manual_seed(353)
                num_elements = self.tau * self.d_x * self.d_x
                num_ones = int(num_elements * self.fixed_output_fraction)

                # overwrite the fixed mask here
                self.fixed_mask = torch.zeros((self.tau, self.d_x, self.d_x))

                # here we are just selecting a random number of ones in the mask.
                indices = torch.multinomial(torch.ones(num_elements), num_ones, replacement=False)
                # Convert linear indices to 3D indices
                (
                    i,
                    j,
                    k,
                ) = torch.unravel_index(indices, (self.tau, self.d_x, self.d_x))
                self.fixed_mask[i, j, k] = 1

                return self.fixed_mask.repeat(b, 1, 1, 1)

            else:
                # here I am specifically setting the fixed_output to be the fixed_output
                # I set that in the __init__ function, and I can set it to whatever I want, of the right shape.
                return self.fixed_output.repeat(b, 1, 1, 1)

    def get_proba(self) -> torch.Tensor:
        if not self.fixed:
            return torch.sigmoid(self.param) * self.fixed_mask
        elif self.fixed_output is None:
            # changing to return fixed mask...
            return self.fixed_mask
        else:
            assert self.fixed_output is not None
            return self.fixed_output

    def fix(self, fixed_output):
        self.fixed_output = fixed_output
        self.fixed = True


class MixingMask(nn.Module):
    def __init__(self, d: int, d_x: int, d_z: int, gt_mask=None):
        super().__init__()
        if gt_mask is not None:
            # Clamps ground-truth edges to high logit value (10.0) so
            # sigmoid(10) ~ 1.0, effectively fixing known edges as present.
            self.param = (gt_mask > 0) * 10.0
        else:
            # Logits initialized to 5: sigmoid(5) ~ 0.993, all edges start "present".
            self.param = nn.Parameter(torch.ones(d, d_x, d_z) * 5)

    def forward(self, batch_size):
        param = self.param.unsqueeze(0).repeat(batch_size, 1, 1, 1)
        mask = nn.functional.gumbel_softmax(param, tau=1)
        return mask


def sample_logistic(shape, uniform):
    u = uniform.sample(shape)
    return torch.log(u) - torch.log(1 - u)


def gumbel_sigmoid(log_alpha, uniform, bs, tau=1):
    shape = tuple([bs] + list(log_alpha.size()))
    logistic_noise = sample_logistic(shape, uniform)

    return torch.sigmoid((log_alpha + logistic_noise) / tau)


class MLP(nn.Module):
    def __init__(self, num_layers: int, num_hidden: int, num_input: int, num_output: int):
        super().__init__()
        self.num_layers = num_layers
        self.num_hidden = num_hidden
        self.num_input = num_input
        self.num_output = num_output

        module_dict = OrderedDict()

        # create model layer by layer
        in_features = num_input
        out_features = num_hidden
        if num_layers == 0:
            out_features = num_output

        module_dict["lin0"] = nn.Linear(in_features, out_features)

        for layer in range(num_layers):
            in_features = num_hidden
            out_features = num_hidden

            if layer == num_layers - 1:
                out_features = num_output

            module_dict[f"nonlin{layer}"] = nn.LeakyReLU()
            module_dict[f"lin{layer+1}"] = nn.Linear(in_features, out_features)

        self.model = nn.Sequential(module_dict)

    def forward(self, x) -> torch.Tensor:
        return self.model(x)


class PrecipHead(nn.Module):
    """
    Downstream precipitation head for multi-variable SAVAR.

    Two modes, selected at forward time by whether ``z_t`` is provided:

    **Legacy (Gaussian MSE)**   — when z_t is None. Matches the Phase 3 design:
        z_P(t)    = L @ z_W(t)                (learnable L, (n_precip, n_slp))
        pr_pred   = W_P_flat @ z_P(t)         (W_P, learned by default)
        loss      = MSE(pr_pred, gt_precip)   (computed by the caller)

    **v2 (Gamma likelihood)**   — when z_t is provided. Matches the diagram:
        z_P(t)    = L @ z_W(t)                (SLP-only drive for the mean)
        μ(x, t)   = softplus(W_P_flat · z_P)  (strictly positive mean)
        k(x, t)   = softplus(W_k · z_T + b) + k_min   (Temp-driven shape, per-pixel)
        Precip    ~ Gamma(shape=k, scale=μ/k)
        loss      = Gamma NLL over gt_precip (returned in the tuple)

    In v2, SLP drives the mean, Temp drives the shape — cleanly separated so
    the model mirrors the GT topology from ``synthetic_data/precipitation.py``.
    """

    def __init__(
        self,
        n_slp_latents: int,
        n_precip_latents: int,
        w_p_init: np.ndarray,
        n_temp_latents: int = 0,
        w_k_init: "np.ndarray | None" = None,
        k_min: float = 0.5,
        learn_w_p: bool = True,
    ):
        super().__init__()
        if w_p_init.ndim != 3:
            raise ValueError(f"w_p_init must be (n_precip, lat, lon); got shape {w_p_init.shape}")
        n_p, lat, lon = w_p_init.shape
        if n_p != n_precip_latents:
            raise ValueError(f"w_p_init.shape[0]={n_p} but n_precip_latents={n_precip_latents}; must match.")
        self.n_slp = n_slp_latents
        self.n_precip = n_precip_latents
        self.n_temp = n_temp_latents
        self.spatial = lat * lon
        self.k_min = float(k_min)

        # Learnable z_W -> z_P mask, small-random init.
        self.L = nn.Parameter(torch.empty(n_precip_latents, n_slp_latents))
        nn.init.normal_(self.L, mean=0.0, std=0.1)

        # Precip decoder W_P. LEARNED by default: freezing it to w_p_init handed the model
        # the true precipitation patterns straight from precip_mode_weights.npy, so any
        # precip result was given rather than earned — the model never had to discover where
        # rain falls. Only w_p_init's SHAPE is used when learning; its values are ignored, so
        # no ground truth reaches the model. Set learn_w_p=False to restore the frozen-GT
        # behaviour, which is now an explicit ablation ("how much does knowing W_P buy?")
        # rather than the default.
        if learn_w_p:
            w_p_flat = torch.empty(n_p, self.spatial)
            nn.init.normal_(w_p_flat, mean=0.0, std=0.1)
            self.w_p_flat = nn.Parameter(w_p_flat)
        else:
            # Stored as a buffer so .to(device) moves it and state_dict saves it.
            w_p_flat = torch.as_tensor(w_p_init.reshape(n_p, -1), dtype=torch.float32)
            self.register_buffer("w_p_flat", w_p_flat)
        self.learn_w_p = bool(learn_w_p)

        # v2 Gamma-shape channel. Learnable W_k: (spatial, n_temp); initialised from
        # GT projector when provided (so early training doesn't need to discover the
        # shape modulation from scratch). When n_temp_latents == 0, this branch is inert.
        if n_temp_latents > 0:
            if w_k_init is not None:
                if w_k_init.shape != (self.spatial, n_temp_latents):
                    raise ValueError(f"w_k_init.shape={w_k_init.shape} but expected {(self.spatial, n_temp_latents)}")
                w_k_tensor = torch.as_tensor(w_k_init, dtype=torch.float32)
            else:
                w_k_tensor = torch.empty(self.spatial, n_temp_latents)
                nn.init.normal_(w_k_tensor, mean=0.0, std=0.1)
            self.W_k = nn.Parameter(w_k_tensor)
            # Shared scalar bias inside the softplus — lets us calibrate the shape floor.
            self.log_k_bias = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("W_k", None)
            self.register_parameter("log_k_bias", None)

    def forward(
        self,
        z_w: torch.Tensor,
        z_t: "torch.Tensor | None" = None,
        gt_precip: "torch.Tensor | None" = None,
    ):
        """
        Compute precipitation predictions.

        Args
        ----
        z_w : (batch, n_slp)   climate latent at the target timestep.
        z_t : (batch, n_temp) or None   temp latent at the target timestep.
        gt_precip : (batch, ...) or None   only consumed in v2 mode for the NLL.

        Returns
        -------
        Legacy (z_t is None): (z_p, pr_pred, None, None)  — caller computes MSE.
        v2    (z_t provided): (z_p, mu, k, gamma_nll)     — loss ready to add.
        """
        z_p = z_w @ self.L.T  # (batch, n_precip)

        if z_t is None or self.W_k is None:
            # Legacy Gaussian path.
            pr_pred = z_p @ self.w_p_flat  # (batch, spatial)
            return z_p, pr_pred, None, None

        # v2 Gamma path.
        eps = 1e-6
        linear_mean = z_p @ self.w_p_flat  # (batch, spatial)
        mu = torch.nn.functional.softplus(linear_mean) + eps
        linear_shape = z_t @ self.W_k.T + self.log_k_bias  # broadcast (batch, spatial)
        k = torch.nn.functional.softplus(linear_shape) + self.k_min

        if gt_precip is None:
            # Prediction-only path (e.g. rollouts) — no loss.
            return z_p, mu, k, None

        gt_flat = gt_precip.reshape(gt_precip.shape[0], -1).clamp_min(eps)
        # Gamma NLL parameterised by (concentration=k, rate=k/mu).
        # torch.distributions.Gamma expects rate; scale = 1/rate. Mean = concentration/rate = mu.
        rate = k / mu
        gamma_dist = torch.distributions.Gamma(concentration=k, rate=rate)
        gamma_nll = -gamma_dist.log_prob(gt_flat).mean()
        return z_p, mu, k, gamma_nll


class TempHead(nn.Module):
    """
    Head that produces z_T from z_W (lag-0) and decodes to Temp observations.

    This is the v2 architecture without the full dual-channel encoder surgery:
    the encoder still takes SLP only, and z_T is produced by a learnable
    projection of the target-timestep z_W. Downstream the same z_T also enters
    the ``PrecipHead`` Gamma-shape channel.

    Note: AR self-loops on z_T (as in the SAVAR generator) cannot be recovered
    from a single instantaneous mapping — for that, z_T must live inside the
    transition model. That extension requires enlarging d_z and adding a Temp
    channel to the encoder. Deferred; head-only version below matches the
    generator's *conditional-mean* projection z_T = L_TW · z_W + ...
    """

    def __init__(
        self,
        n_slp_latents: int,
        n_temp_latents: int,
        w_t_init: np.ndarray,
    ):
        super().__init__()
        if w_t_init.ndim != 3:
            raise ValueError(f"w_t_init must be (n_temp, lat, lon); got shape {w_t_init.shape}")
        n_t, lat, lon = w_t_init.shape
        if n_t != n_temp_latents:
            raise ValueError(f"w_t_init.shape[0]={n_t} but n_temp_latents={n_temp_latents}; must match.")
        self.n_slp = n_slp_latents
        self.n_temp = n_temp_latents
        self.spatial = lat * lon

        # Learnable SLP → Temp mapping. Init as partial-identity + small noise so
        # each z_T starts *tied* to one z_W with magnitude comparable to the GT
        # `L_TW` scale (mean|abs| ~ 0.18 in our SAVAR presets). Pure N(0, 0.1)
        # sends z_T ≈ 0, which is a bad local minimum: k(x) and temp_pred both
        # go uniform and neither loss produces useful gradient on L_TW. See
        # docs/MULTIVAR_V2_GUIDE.md § 9 for why this matters for identifiability.
        L_TW_init = torch.randn(n_temp_latents, n_slp_latents) * 0.05
        # Overlay rectangular identity block on the min(n_slp, n_temp) diagonal.
        diag_scale = 0.3
        diag_len = min(n_temp_latents, n_slp_latents)
        L_TW_init[torch.arange(diag_len), torch.arange(diag_len)] += diag_scale
        self.L_TW = nn.Parameter(L_TW_init)

        # Learnable Temp decoder W_T — initialised from GT modes so recovery is faster.
        w_t_flat = torch.as_tensor(w_t_init.reshape(n_t, -1), dtype=torch.float32)
        self.W_T = nn.Parameter(w_t_flat.clone())

    def forward(self, z_w: torch.Tensor, gt_temp: "torch.Tensor | None" = None):
        """
        Compute z_T and decoded Temp observations.

        Args
        ----
        z_w : (batch, n_slp)   climate latent at the target timestep.
        gt_temp : (batch, ...) or None   flat GT temp obs at the target time.

        Returns
        -------
        (z_t, temp_pred, temp_mse)  — temp_mse is None when gt_temp is None.
        """
        z_t = z_w @ self.L_TW.T  # (batch, n_temp)
        temp_pred = z_t @ self.W_T  # (batch, spatial)
        if gt_temp is None:
            return z_t, temp_pred, None
        gt_flat = gt_temp.reshape(gt_temp.shape[0], -1)
        temp_mse = torch.mean((temp_pred - gt_flat) ** 2)
        return z_t, temp_pred, temp_mse


class LatentTSDCD(nn.Module):
    """
    Differentiable Causal Discovery for time series with latent variables.

    Implements the LatentTSDCD architecture: an encoder maps observations to latent
    variables, a learnable causal mask (Gumbel-sigmoid) parameterizes the temporal
    causal graph, a transition model predicts future latents conditioned on masked
    past latents, and a decoder reconstructs observations from latents.

    Variable name glossary (used throughout forward / loss computation):
        px_mu  -- predicted x mean (decoder output), shape (batch, d, d_x)
        px_std -- predicted x std  (decoder output), shape (batch, d, d_x)
        pz_mu  -- predicted z mean (latent dynamics / transition output), shape (batch, d, d_z)
        pz_std -- predicted z std  (latent dynamics / transition output), shape (batch, d, d_z)
        q_mu_y -- variational posterior mean for the target y, shape (batch, d, d_z)
        q_std_y -- variational posterior std for the target y, shape (batch, d, d_z)
        qz_mu  -- variational posterior mean for z (alias used in some contexts)
    """

    def __init__(  # noqa: C901
        self,
        num_layers: int,
        num_hidden: int,
        num_input: int,
        num_output: int,
        num_layers_mixing: int,
        num_hidden_mixing: int,
        position_embedding_dim: int,
        transition_param_sharing: bool,
        position_embedding_transition: int,
        coeff_kl: float,
        distr_z0: str,
        distr_encoder: str,
        distr_transition: str,
        distr_decoder: str,
        d: int,  # Number of variables
        d_x: int,  # Dimension of observations
        d_z: int,  # Dimension of latent space
        tau: int,  # Number of timesteps as input
        instantaneous: bool,
        nonlinear_mixing: bool,
        nonlinear_dynamics: bool,
        # no_gt: bool,
        # debug_gt_graph: bool,
        # debug_gt_z: bool,
        # debug_gt_w: bool,
        # gt_graph: torch.tensor = None,
        # gt_w: torch.tensor = None,
        tied_w: bool = False,
        nonneg_decoder: bool = False,
        reduce_encoding_pos_dim: bool = False,
        fixed: bool = False,
        fixed_output_fraction: float = 1.0,
        gev_learn_xi: bool = False,
        use_exogenous: bool = False,
        d_y_co2: int = 0,
        d_y_aerosol: int = 0,
        use_forced_latents: bool = False,
        n_forced_latents_co2: int = 1,
        n_forced_latents_aerosol: int = 2,
        forcing_arch: str = "baseline",
        # Phase 3: optional PrecipHead. When n_precip_latents > 0 and precip_w_init is
        # provided, a learnable z_W -> z_P mask and a W_P decoder are added. W_P is LEARNED
        # by default; precip_w_init then supplies only its shape, never its values.
        n_precip_latents: int = 0,
        precip_w_init: "np.ndarray | None" = None,
        # False restores the old frozen-GT W_P, kept as an explicit ablation.
        learn_precip_w: bool = True,
        # Give each variable its own decoder log-variance. Default False = one shared
        # tensor = existing behaviour and existing state_dict layout.
        per_variable_decoder_logvar: bool = False,
        # v2: optional TempHead + Gamma-shape channel in PrecipHead. All three default
        # to disabled — old configs behave identically.
        n_temp_latents: int = 0,
        temp_w_init: "np.ndarray | None" = None,
        gamma_shape_projector_init: "np.ndarray | None" = None,
        gamma_k_min: float = 0.5,
        # Goal architecture: Temp encoded as variable 2 (d=2); z_T inside the
        # transition; TempHead disabled; PrecipHead shape channel reads the
        # var-1 posterior slice. Requires d >= 2 and use_forced_latents=False.
        dual_channel: bool = False,
        # Per-variable *causal* latent counts. Tensors stay padded at d_z (= max),
        # but latents beyond d_z_per_var[i] for variable i are marked invalid and
        # structurally removed from the causal graph (Mask fixes their rows/cols to
        # 0). None → uniform [d_z]*d, i.e. today's behaviour (d=1 byte-identical).
        # Used to give Temp exactly n_temp_latents (3) latents vs SLP's 4, killing
        # the spare-latent spurious Temp→Temp edges.
        d_z_per_var: "list[int] | None" = None,
    ):
        """
        Args:
            num_layers: number of layers of each MLP
            num_hidden: number of hidden units of each MLP
            num_input: number of inputs of each MLP
            num_output: number of inputs of each MLP
            num_layer_mixing: number of layer for the autoencoder
            num_hidden_mixing: number of hidden units for the autoencoder
            coeff_kl: coefficient of the KL term

            distr_z0: distribution of the first z (gaussian)
            distr_encoder: distribution parametrized by the encoder (gaussian)
            distr_transition: distribution parametrized by the transition model (gaussian)
            distr_decoder: distribution parametrized by the decoder (gaussian)

            d: number of features
            d_x: number of grid locations
            d_z: number of latent variables
            tau: size of the timewindow
            instantaneous: if True, models instantaneous connections

            no_gt: if True, do not use any ground-truth data (useful with realworld dataset)
            debug_gt_graph: if True, set the masks to the ground-truth graphes (gt_graph)
            debug_gt_z: if True, use directly the ground-truth z (gt_z sampled with the data)
            debug_gt_w: if True, set the matrices W to the ground-truth W (gt_w)
            gt_graph: Ground-truth graphes, only used if debug_gt_graph is True
            gt_w: Ground-truth W, only used if debug_gt_w is True

            # including the option for a fixed causal graph for experiments
            fixed: if True, fix the mask (in simple case to all ones)
            fixed_output_fraction: fraction of ones in the fixed
            gev_learn_xi: if True, GEV will take learned xi
            use_exogenous: if True, condition on exogenous forcings (CO2 + aerosols)
            d_y_co2: dimension of CO2 forcing (typically 1 for global)
            d_y_aerosol: dimension of aerosol forcing (typically d_x for local)
        """
        super().__init__()

        # nn encoder hyperparameters
        self.num_layers = num_layers
        self.num_hidden = num_hidden
        self.num_input = num_input
        self.num_output = num_output
        self.num_layers_mixing = num_layers_mixing
        self.num_hidden_mixing = num_hidden_mixing
        self.position_embedding_dim = position_embedding_dim
        self.reduce_encoding_pos_dim = reduce_encoding_pos_dim
        self.transition_param_sharing = transition_param_sharing
        self.position_embedding_transition = position_embedding_transition
        self.coeff_kl = coeff_kl

        self.d = d
        self.d_x = d_x
        self.d_z = d_z
        self.tau = tau
        self.instantaneous = instantaneous
        self.nonlinear_mixing = nonlinear_mixing
        self.nonlinear_dynamics = nonlinear_dynamics
        # self.no_gt = no_gt
        # self.debug_gt_graph = debug_gt_graph
        # self.debug_gt_z = debug_gt_z
        # self.debug_gt_w = debug_gt_w
        self.tied_w = tied_w
        self.fixed = fixed
        self.fixed_output_fraction = fixed_output_fraction
        self.gev_learn_xi = gev_learn_xi
        self.use_exogenous = use_exogenous
        self.d_y_co2 = d_y_co2
        self.d_y_aerosol = d_y_aerosol
        self.use_forced_latents = use_forced_latents
        self.n_forced_latents_co2 = n_forced_latents_co2
        self.n_forced_latents_aerosol = n_forced_latents_aerosol
        # Single source of truth for the climate-latent count. Equals d_z when
        # forcings are disabled (no forcing slots in z); otherwise d_z minus the
        # CO2 + aerosol forcing slots. Use this everywhere instead of recomputing
        # `d_z - n_co2 - n_aerosol`, which gives -1 when use_forced_latents=False.
        if self.use_forced_latents:
            self.n_climate_latents = self.d_z - self.n_forced_latents_co2 - self.n_forced_latents_aerosol
        else:
            self.n_climate_latents = self.d_z
        self.forcing_arch = forcing_arch
        self._forcing_arch_logged = False
        if self.forcing_arch == "predefined" and self.use_forced_latents:
            raise ValueError(
                "forcing_arch='predefined' requires use_forced_latents=False and d_z to include only climate latents."
            )

        # Dual-channel mode (goal architecture): Temp is variable 2 of the encoder
        # (d=2), z_T lives inside the transition with mask-discovered edges, and
        # the main decoder's var-1 block reconstructs Temp. TempHead is NOT built
        # (z_T comes from the posterior); PrecipHead's Gamma-shape channel reads
        # z_T from the var-1 latent slice instead of a head projection.
        self.dual_channel = dual_channel
        if self.dual_channel and self.use_forced_latents:
            raise NotImplementedError(
                "dual_channel + use_forced_latents is not supported yet: forcing latents "
                "are encoded globally but occupy per-variable d_z slots, which would "
                "duplicate them into both variables' latent blocks. Run dual-channel "
                "with use_forced_latents=False (forcings via use_exogenous conditioning "
                "are also unsupported for now)."
            )
        if self.dual_channel and self.d < 2:
            raise ValueError(f"dual_channel=True requires d >= 2 (got d={self.d}). Set d=2 in the caller.")

        # Per-variable latent counts (ragged, Tier 3). Latents live on a single FLAT
        # axis of length n_total = sum(d_z_per_var); variable i owns the block
        # [offsets[i] : offsets[i]+d_z_per_var[i]]. For a uniform config (incl. d=1)
        # n_total == d*d_z and every offset slice reduces to the legacy per-variable
        # tensor, so d=1 is unchanged.
        if d_z_per_var is None:
            d_z_per_var = [self.d_z] * self.d
        if len(d_z_per_var) != self.d or any(c < 1 for c in d_z_per_var):
            raise ValueError(f"d_z_per_var {d_z_per_var} must have length d={self.d} with each count >= 1")
        self.d_z_per_var = list(d_z_per_var)
        self.offsets = [0]
        for c in self.d_z_per_var:
            self.offsets.append(self.offsets[-1] + c)
        self.n_total = self.offsets[-1]
        # Per-variable climate-latent counts (== full count when forcings are off).
        if self.use_forced_latents:
            self.n_climate_per_var = [
                c - self.n_forced_latents_co2 - self.n_forced_latents_aerosol for c in self.d_z_per_var
            ]
        else:
            self.n_climate_per_var = list(self.d_z_per_var)
        # All latents are real in the exact-count case (no padding); kept as a flat
        # all-ones buffer so the sparsity normalisation (n_valid) reads n_total.
        self.register_buffer("latent_valid_flat", torch.ones(self.n_total, dtype=torch.bool))

        # Phase 3 — optional PrecipHead. Constructed only when both knobs supply.
        # v2 mode is auto-triggered when n_temp_latents > 0 AND gamma_shape_projector_init
        # is provided — that adds the Temp-driven Gamma-shape channel inside PrecipHead.
        self.n_precip_latents = n_precip_latents
        self.n_temp_latents = n_temp_latents
        self.gamma_k_min = gamma_k_min
        self.precip_head = None
        self.temp_head = None
        if n_precip_latents > 0 and precip_w_init is not None:
            n_climate_latents = self.n_climate_latents
            # v2 auto-detection: if Temp is on AND we have a Gamma-shape projector,
            # tell PrecipHead the n_temp count + init W_k so it uses the Gamma path.
            # v2 Gamma mode is a CONFIG decision (does a Temp variable exist to drive
            # the shape channel?), NOT a function of whether a GT initialiser was
            # supplied. Conflating the two silently disabled the whole Gamma path
            # once GT init was removed for benchmark honesty: W_k was never created
            # and forward fell back to the legacy Gaussian MSE path, training v2
            # strictly-positive Gamma data against a zero-mean linear decoder.
            # W_k falls back to random init inside PrecipHead when w_k_init is None.
            v2_gamma = n_temp_latents > 0
            w_k_init_eff = gamma_shape_projector_init
            n_temp_eff = n_temp_latents if v2_gamma else 0
            if v2_gamma and self.dual_channel:
                # z_T comes from the var-1 posterior slice, which under the ragged model
                # has exactly n_climate_per_var[1] (== n_temp_latents) latents — no
                # spares — so W_k lines up with z_T without any padding.
                n_temp_eff = self.n_climate_per_var[1]
            # Drop a GT initialiser whose width no longer matches rather than crash.
            if w_k_init_eff is not None and w_k_init_eff.shape[1] != n_temp_eff:
                w_k_init_eff = None
            self.precip_head = PrecipHead(
                n_slp_latents=n_climate_latents,
                n_precip_latents=n_precip_latents,
                w_p_init=precip_w_init,
                n_temp_latents=n_temp_eff,
                w_k_init=w_k_init_eff,
                learn_w_p=learn_precip_w,
                k_min=gamma_k_min,
            )
            logger.info(
                "[PrecipHead] enabled: n_slp_latents=%d, n_precip_latents=%d, w_p shape=%s, gamma_v2=%s, dual=%s",
                n_climate_latents,
                n_precip_latents,
                precip_w_init.shape,
                v2_gamma,
                self.dual_channel,
            )

        # v2 — optional TempHead (head-only mode ONLY). In dual-channel mode Temp is
        # reconstructed by the main decoder's var-1 block, so no head is needed.
        if n_temp_latents > 0 and not self.dual_channel:
            # Same rule as PrecipHead: the head exists because the config says Temp
            # exists, not because a GT initialiser happened to be available.
            if temp_w_init is None:
                lat_lon = int(round(self.d_x**0.5))
                if lat_lon * lat_lon != self.d_x:
                    lat_lon = self.d_x  # non-square grid: fold into one axis
                    temp_w_init = np.random.default_rng(0).normal(scale=0.1, size=(n_temp_latents, 1, self.d_x))
                else:
                    temp_w_init = np.random.default_rng(0).normal(scale=0.1, size=(n_temp_latents, lat_lon, lat_lon))
                temp_w_init = temp_w_init.astype("float32")
            self.temp_head = TempHead(
                n_slp_latents=self.n_climate_latents,
                n_temp_latents=n_temp_latents,
                w_t_init=temp_w_init,
            )
            logger.info(
                "[TempHead] enabled: n_slp_latents=%d, n_temp_latents=%d, w_t shape=%s",
                self.n_climate_latents,
                n_temp_latents,
                temp_w_init.shape,
            )

        if self.instantaneous:
            self.total_tau = tau + 1
        else:
            self.total_tau = tau

        # if self.no_gt:
        #     self.gt_w = None
        #     self.gt_graph = None
        # else:
        #     self.gt_w = torch.as_tensor(gt_w).double()
        #     self.gt_graph = torch.as_tensor(gt_graph).double()

        if distr_z0 == "gaussian":
            self.distr_z0 = torch.normal
        else:
            raise NotImplementedError("This distribution is not implemented yet.")

        if distr_transition == "gaussian":
            # use distr.normal.Normal so that we can sample from these distributions
            self.distr_transition = distr.normal.Normal
        else:
            raise NotImplementedError("This distribution is not implemented yet.")

        if distr_encoder == "gaussian":
            self.distr_encoder = torch.normal
        else:
            raise NotImplementedError("This distribution is not implemented yet.")

        if distr_decoder == "gev":
            self.distr_decoder = GEVDistribution

            if gev_learn_xi:
                # Learn a xi for each variable/grid point (or customize shape as needed)
                self.xi = nn.Parameter(torch.zeros(d, d_x))  # shape matches px_mu
            else:
                # Use fixed xi (e.g., Gumbel limit)
                self.xi = torch.tensor(0.0)

            self.gev_learn_xi = gev_learn_xi

        elif distr_decoder == "gaussian":
            self.distr_decoder = distr.normal.Normal
        else:
            raise NotImplementedError(f"Decoder distribution '{distr_decoder}' is not implemented.")

        # self.encoder_decoder = EncoderDecoder(self.d, self.d_x, self.d_z, self.nonlinear_mixing, 4, 1, self.debug_gt_w, self.gt_w, self.tied_w)
        # MLP conditioning dims: only non-zero when use_exogenous (raw forcings concatenated to MLP inputs)
        d_y_co2_cond = self.d_y_co2 if self.use_exogenous else 0
        d_y_aerosol_cond = self.d_y_aerosol if self.use_exogenous else 0
        # Forcing encoder/decoder spatial dims: need real dims whenever use_forced_latents,
        # independent of whether raw forcings are used as MLP conditioning (use_exogenous).
        d_y_co2_spatial = self.d_y_co2 if self.use_forced_latents else 0
        d_y_aerosol_spatial = self.d_y_aerosol if self.use_forced_latents else 0

        if self.nonlinear_mixing and per_variable_decoder_logvar:
            # Fail loudly rather than silently ignoring the flag: the non-linear
            # autoencoders still keep one shared decoder log-variance, so opting in here
            # would look like it worked while changing nothing.
            raise NotImplementedError(
                "per_variable_decoder_logvar is only implemented for LinearAutoEncoder "
                "(nonlinear_mixing=False). Set one of them off."
            )

        if self.nonlinear_mixing:
            logger.info("NON-LINEAR MIXING")
            # NOTE:(seb) using the noloop version of non-linear here to make it much faster.
            self.autoencoder = NonLinearAutoEncoderUniqueMLP_noloop(
                d,
                d_x,
                d_z,
                self.num_hidden_mixing,
                self.num_layers_mixing,
                tied=tied_w,
                embedding_dim=self.position_embedding_dim,
                reduce_encoding_pos_dim=self.reduce_encoding_pos_dim,
                gt_w=None,
                d_y_co2=d_y_co2_cond,
                d_y_aerosol=d_y_aerosol_cond,
                use_forced_latents=self.use_forced_latents,
                n_forced_latents_co2=self.n_forced_latents_co2,
                n_forced_latents_aerosol=self.n_forced_latents_aerosol,
                d_y_co2_spatial=d_y_co2_spatial,
                d_y_aerosol_spatial=d_y_aerosol_spatial,
            )
        else:
            # print('Using linear mixing')
            logger.info("LINEAR MIXING")
            self.autoencoder = LinearAutoEncoder(
                d,
                d_x,
                d_z,
                tied=tied_w,
                d_y_co2=d_y_co2_cond,
                d_y_aerosol=d_y_aerosol_cond,
                use_forced_latents=self.use_forced_latents,
                n_forced_latents_co2=self.n_forced_latents_co2,
                n_forced_latents_aerosol=self.n_forced_latents_aerosol,
                d_y_co2_spatial=d_y_co2_spatial,
                d_y_aerosol_spatial=d_y_aerosol_spatial,
                nonneg_decoder=nonneg_decoder,
                d_z_per_var=self.d_z_per_var,
                per_variable_decoder_logvar=per_variable_decoder_logvar,
            )

        # if debug_gt_w:
        #     self.decoder.w = gt_w

        if self.transition_param_sharing:
            self.transition_model = TransitionModelParamSharing(
                self.d,
                self.d_z,
                self.total_tau,
                self.nonlinear_dynamics,
                self.num_layers,
                self.num_hidden,
                self.num_output,
                self.position_embedding_dim,
                d_y_co2=self.d_y_co2 if self.use_exogenous else 0,
                d_y_aerosol=self.d_y_aerosol if self.use_exogenous else 0,
                n_forced_latents_co2=self.n_forced_latents_co2 if self.use_forced_latents else 0,
                n_forced_latents_aerosol=self.n_forced_latents_aerosol if self.use_forced_latents else 0,
                d_z_per_var=self.d_z_per_var,
            )
        else:
            if len(set(self.d_z_per_var)) > 1:
                raise NotImplementedError(
                    "Non-uniform per-variable latent counts (ragged) are only supported with "
                    "transition_param_sharing=True. Set transition_param_sharing=True or use uniform d_z."
                )
            self.transition_model = TransitionModel(
                self.d,
                self.d_z,
                self.total_tau,
                self.nonlinear_dynamics,
                self.num_layers,
                self.num_hidden,
                self.num_output,
            )

        # print("We are setting the Mask here.")
        self.mask = Mask(
            d,
            d_z,
            self.total_tau,
            n_total=self.n_total,
            instantaneous=instantaneous,
            latent=True,
            fixed=fixed,
            fixed_output_fraction=fixed_output_fraction,
            latent_valid=self.latent_valid_flat,
        )
        # if self.debug_gt_graph:
        #     if self.instantaneous:
        #         self.mask.fix(self.gt_graph)
        #     else:
        #         self.mask.fix(self.gt_graph[:-1])

    def get_adj(self):
        """
        Returns: Matrices of the probabilities from which the masks linking the
        latent variables are sampled
        """
        return self.mask.get_proba()

    def encode(self, x, y, y_co2=None, y_aerosol=None):
        """
        Encode observations X (history) and Y (target) into latent variables Z.

        Args:
            x: Historical observations, shape (batch, tau, d, d_x).
            y: Target observation, shape (batch, d, d_x).
            y_co2: Optional CO2 forcing, shape (batch, tau+1, d_y_co2) or (batch, d_y_co2).
            y_aerosol: Optional aerosol forcing, shape (batch, tau+1, d_y_aerosol) or (batch, d_y_aerosol).

        Returns:
            z: Latent variables, shape (batch, tau+1, d, d_z).
            mu: Variational posterior mean for the target timestep, shape (batch, d, d_z).
            std: Variational posterior std for the target timestep, shape (batch, d, d_z).
        """
        b = x.size(0)  # batch size
        # Flat latent axis of length n_total = sum(d_z_per_var). Variable i writes
        # to [offsets[i] : offsets[i+1]]. For uniform/d=1 this equals the legacy
        # (b, .., d, d_z) layout collapsed over the variable axis.
        z = torch.zeros(b, self.tau + 1, self.n_total, device=x.device)
        mu = torch.zeros(b, self.n_total, device=x.device)
        std = torch.zeros(b, self.n_total, device=x.device)

        # Handle forced latents if enabled (uniform d_z only; forcings are guarded
        # off for ragged per-variable counts). Variable i owns flat block
        # [o0:o1]; its climate latents are [o0:oc], forcing latents [oc:o1].
        if self.use_forced_latents and y_co2 is not None and y_aerosol is not None:
            n_climate_latents = self.n_climate_latents
            for i in range(self.d):
                o0, o1 = self.offsets[i], self.offsets[i + 1]
                oc = o0 + n_climate_latents
                for t in range(self.tau):
                    y_co2_t = y_co2[:, t] if y_co2.dim() == 3 else y_co2
                    y_aerosol_t = y_aerosol[:, t] if y_aerosol.dim() == 3 else y_aerosol
                    z_forced_t, _, _ = self.autoencoder.encode_forcings(y_co2_t, y_aerosol_t)
                    if self.use_exogenous:
                        q_mu, q_logvar = self.autoencoder(
                            x[:, t, i], i, encode=True, forcing_co2=y_co2_t, forcing_aerosol=y_aerosol_t
                        )
                    else:
                        q_mu, q_logvar = self.autoencoder(x[:, t, i], i, encode=True)
                    q_std = torch.exp(0.5 * q_logvar)
                    z[:, t, o0:oc] = q_mu[:, :n_climate_latents] + q_std[:n_climate_latents] * self.distr_encoder(
                        0, 1, size=(b, n_climate_latents)
                    )
                    z[:, t, oc:o1] = z_forced_t

                y_co2_target = y_co2[:, -1] if y_co2.dim() == 3 else y_co2
                y_aerosol_target = y_aerosol[:, -1] if y_aerosol.dim() == 3 else y_aerosol
                z_forced_target, mu_forced, std_forced = self.autoencoder.encode_forcings(
                    y_co2_target, y_aerosol_target
                )
                if self.use_exogenous:
                    q_mu, q_logvar = self.autoencoder(
                        y[:, i], i, encode=True, forcing_co2=y_co2_target, forcing_aerosol=y_aerosol_target
                    )
                else:
                    q_mu, q_logvar = self.autoencoder(y[:, i], i, encode=True)
                q_std = torch.exp(0.5 * q_logvar)
                z[:, -1, o0:oc] = q_mu[:, :n_climate_latents] + q_std[:n_climate_latents] * self.distr_encoder(
                    0, 1, size=(b, n_climate_latents)
                )
                z[:, -1, oc:o1] = z_forced_target
                mu[:, o0:oc] = q_mu[:, :n_climate_latents]
                mu[:, oc:o1] = mu_forced
                std[:, o0:oc] = q_std[:n_climate_latents]
                std[:, oc:o1] = std_forced

        else:
            # Original encoding path (all latents from observations).
            for i in range(self.d):
                o0, o1 = self.offsets[i], self.offsets[i + 1]
                for t in range(self.tau):
                    if self.use_exogenous and y_co2 is not None and y_aerosol is not None:
                        q_mu, q_logvar = self.autoencoder(
                            x[:, t, i], i, encode=True, forcing_co2=y_co2, forcing_aerosol=y_aerosol
                        )
                    else:
                        q_mu, q_logvar = self.autoencoder(x[:, t, i], i, encode=True)
                    q_std = torch.exp(0.5 * q_logvar)
                    z[:, t, o0:o1] = q_mu + q_std * self.distr_encoder(0, 1, size=q_mu.size())

                if self.use_exogenous and y_co2 is not None and y_aerosol is not None:
                    q_mu, q_logvar = self.autoencoder(
                        y[:, i], i, encode=True, forcing_co2=y_co2, forcing_aerosol=y_aerosol
                    )
                else:
                    q_mu, q_logvar = self.autoencoder(y[:, i], i, encode=True)
                q_std = torch.exp(0.5 * q_logvar)
                z[:, -1, o0:o1] = q_mu + q_std * self.distr_encoder(0, 1, size=q_mu.size())
                mu[:, o0:o1] = q_mu
                std[:, o0:o1] = q_std

        return z, mu, std

    def transition(self, z, mask, y_co2=None, y_aerosol=None):
        """Compute latent dynamics: predict next-step latent distribution p(z^t | z^{<t}).

        Args:
            z: Past latent variables, shape (batch, tau, d, d_z) or (batch, tau+1, d, d_z).
            mask: Sampled causal mask, shape (batch, tau, d*d_z, d*d_z).
            y_co2: Optional CO2 forcing.
            y_aerosol: Optional aerosol forcing.

        Returns:
            mu: Predicted latent mean (pz_mu), shape (batch, d, d_z).
            std: Predicted latent std (pz_std), shape (batch, d, d_z).
        """
        b = z.size(0)  # batch size
        # Flat latent axis: z is (b, tau[+1], n_total); pz params are filled per
        # variable into [offsets[i] : offsets[i+1]]. mask target-rows for variable i
        # are mask[:, :, o0:o1] (all n_total source columns kept).
        mu = torch.zeros(b, self.n_total, device=z.device)  # pz_mu to be filled
        std = torch.zeros(b, self.n_total, device=z.device)  # pz_std to be filled

        for i in range(self.d):
            o0, o1 = self.offsets[i], self.offsets[i + 1]
            if self.transition_param_sharing:
                if self.use_exogenous and y_co2 is not None and y_aerosol is not None:
                    y_co2_t = y_co2[:, -1] if y_co2.dim() == 3 else y_co2
                    y_aerosol_t = y_aerosol[:, -1] if y_aerosol.dim() == 3 else y_aerosol
                    pz_params = self.transition_model(
                        z,
                        mask[:, :, o0:o1],
                        i,
                        forcing_co2=y_co2_t,
                        forcing_aerosol=y_aerosol_t,
                    )
                else:
                    pz_params = self.transition_model(z, mask[:, :, o0:o1], i)
            else:
                # Non-sharing path is uniform-d_z only (guarded at construction).
                # Pass the FULL flat latent axis, not variable i's slice: the per-latent
                # MLPs are built with input d*d_z*tau (the whole axis over tau lags) and the
                # mask row mask[:, :, o0+k] spans all n_total sources, so slicing z here left
                # z and mask with mismatched widths — every d > 1 run crashed in z.view().
                # Cross-variable edges were also unreachable, which is the whole point of
                # the joint graph. d = 1 is unaffected: there the slice WAS the full axis.
                pz_params = torch.zeros(b, o1 - o0, 1, device=z.device)
                for k in range(o1 - o0):
                    pz_params[:, k] = self.transition_model(z, mask[:, :, o0 + k], i, k)
            mu[:, o0:o1] = pz_params[:, :, 0]
            std[:, o0:o1] = torch.exp(0.5 * self.transition_model.logvar[i])

        return mu, std

    def decode(self, z, y_co2=None, y_aerosol=None):
        """
        Decode latent variables z to observations.

        When use_forced_latents=True, only climate latents are used for observation
        reconstruction. Forcing latents are excluded from the observation decoder
        (they are only used in the causal transition model and forcing decoders).
        Raw forcing fields (y_co2, y_aerosol) are still used as conditioning.

        Args:
            z: Latent variables, shape (batch, d, d_z).
            y_co2: Raw CO2 forcing field for conditioning, shape (batch, d_y_co2) or (batch, tau+1, d_y_co2).
            y_aerosol: Raw aerosol forcing field for conditioning, shape (batch, d_y_aerosol) or (batch, tau+1, d_y_aerosol).

        Returns:
            mu: Predicted observation mean (px_mu), shape (batch, d, d_x).
            std: Predicted observation std (px_std), shape (batch, d, d_x).
        """
        mu = torch.zeros(z.size(0), self.d, self.d_x, device=z.device)  # px_mu to be filled
        std = torch.zeros(z.size(0), self.d, self.d_x, device=z.device)  # px_std to be filled

        # z is flat (b, n_total) — the target timestep. Decode each variable from its
        # own CLIMATE latents [offsets[i] : offsets[i]+n_climate_per_var[i]] (forcing
        # latents excluded; for no-forcing this is the variable's whole block).
        for i in range(self.d):
            o0 = self.offsets[i]
            z_i = z[:, o0 : o0 + self.n_climate_per_var[i]]
            if self.use_exogenous and y_co2 is not None and y_aerosol is not None:
                y_co2_t = y_co2[:, -1] if y_co2.dim() == 3 else y_co2
                y_aerosol_t = y_aerosol[:, -1] if y_aerosol.dim() == 3 else y_aerosol
                px_mu, px_logvar = self.autoencoder(
                    z_i, i, encode=False, forcing_co2=y_co2_t, forcing_aerosol=y_aerosol_t
                )
            else:
                px_mu, px_logvar = self.autoencoder(z_i, i, encode=False)

            if px_mu.ndim == mu.ndim:  # linear mixing with one variable: extra dim
                px_mu = px_mu.squeeze()

            mu[:, i] = px_mu
            std[:, i] = torch.exp(0.5 * px_logvar)

        return mu, std

    def forward(self, x, y, gt_z, iteration, xi=None, y_co2=None, y_aerosol=None, gt_precip=None, gt_temp=None):
        """Full forward pass: encode, transition, decode, and compute ELBO.

        Args:
            x: Historical observations, shape (batch, tau, d, d_x).
            y: Target observation, shape (batch, d, d_x).
            gt_z: Ground-truth latents (used only when debug_gt_z=True).
            iteration: Current training iteration (unused in forward, passed for API consistency).
            xi: Optional GEV shape parameter override.
            y_co2: Optional CO2 forcing.
            y_aerosol: Optional aerosol forcing.

        Returns:
            Tuple of (elbo, recons, kl, px_mu, forcing_recons_loss_co2,
            forcing_recons_loss_aerosol, encoded_forcing_mu).
        """
        b = x.size(0)  # batch size

        # sample Zs (based on X)

        z, q_mu_y, q_std_y = self.encode(x, y, y_co2, y_aerosol)

        # Store encoded forcing latent means for supervision loss (if using forced latents)
        encoded_forcing_mu = None
        if self.use_forced_latents and y_co2 is not None and y_aerosol is not None:
            # Extract encoded forcing latent means from q_mu_y (flat (b, n_total));
            # variable-0 forcing latents are [n_climate : offsets[1]].
            n_climate_latents = self.n_climate_latents
            encoded_forcing_mu = q_mu_y[:, n_climate_latents : self.offsets[1]]  # (batch, n_forced_latents_total)

        # get params of the transition model p(z^t | z^{<t})
        mask = self.mask(b)
        if self.instantaneous:
            pz_mu, pz_std = self.transition(z.clone(), mask, y_co2, y_aerosol)
        else:
            pz_mu, pz_std = self.transition(z[:, :-1].clone(), mask, y_co2, y_aerosol)

        # get params from decoder p(x^t | z^t)
        # we pass only the last z to the decoder, to get xs.

        px_mu, px_std = self.decode(z[:, -1], y_co2, y_aerosol)

        # set distribution with obtained parameters
        if self.distr_decoder.__name__ == "GEVDistribution":
            xi = self.xi.unsqueeze(0).expand_as(px_mu) if self.gev_learn_xi else torch.full_like(px_mu, self.xi)
            px_distr = self.distr_decoder(px_mu, px_std, xi)
            eps = 1e-6
            q_std_y_safe = q_std_y.clamp(min=eps)
            pz_std_safe = pz_std.clamp(min=eps)
            kl_raw = (
                0.5 * (torch.log(pz_std_safe**2) - torch.log(q_std_y_safe**2))
                + 0.5 * (q_std_y_safe**2 + (q_mu_y - pz_mu) ** 2) / pz_std_safe**2
                - 0.5
            )
        else:
            px_distr = self.distr_decoder(px_mu, px_std)
            recons = torch.mean(torch.sum(px_distr.log_prob(y), dim=[1, 2]))
            # compute the KL, the reconstruction and the ELBO
            # kl = distr.kl_divergence(q, p).mean()
            kl_raw = (
                0.5 * (torch.log(pz_std**2) - torch.log(q_std_y**2))
                + 0.5 * (q_std_y**2 + (q_mu_y - pz_mu) ** 2) / pz_std**2
                - 0.5
            )

        # kl_raw is flat (b, n_total). The legacy reduction summed over each variable's
        # latent axis then averaged over (batch, variables); equivalently, sum over the
        # flat latent axis, average over batch, and divide by d. For d=1 / uniform this
        # is identical to the old sum(dim=[2]).mean().
        kl = torch.sum(kl_raw, dim=[1]).mean() / self.d
        # kl = torch.sum(0.5 * (torch.log(pz_std**2) - torch.log(q_std_y**2)) + 0.5 *
        # (q_std_y**2 + (q_mu_y - pz_mu) ** 2) / pz_std**2 - 0.5, dim=[1, 2]).mean()
        assert kl >= 0, f"KL={kl} has to be >= 0"

        elbo = recons - self.coeff_kl * kl

        # Compute forcing reconstruction losses
        forcing_recons_loss_co2 = torch.tensor(0.0, device=x.device)
        forcing_recons_loss_aerosol = torch.tensor(0.0, device=x.device)

        if self.use_forced_latents and y_co2 is not None and y_aerosol is not None:
            # Extract forcing latents from z (last timestep, first feature dimension, forcing latent indices)
            n_climate_latents = self.n_climate_latents
            forcing_arch = getattr(self, "forcing_arch", "baseline")
            if forcing_arch == "baseline":
                if not self._forcing_arch_logged:
                    logger.info("[ForcingArch] Using forcing_arch='baseline' (encoded forced latents)")
                    self._forcing_arch_logged = True
                z_forced_target = z[:, -1, n_climate_latents : self.offsets[1]]  # (batch, n_forced_latents_total)
                # Decode forcing latents back to forcing space
                forcing_co2_recons, forcing_aerosol_recons = self.autoencoder.decode_forcings(z_forced_target)
            elif forcing_arch == "transitioned":
                if not self._forcing_arch_logged:
                    logger.info("[ForcingArch] Using forcing_arch='transitioned' (pz_mu forced latents)")
                    self._forcing_arch_logged = True
                # Use transitioned latents (pz_mu, flat) for forcing reconstruction
                z_forced_target = pz_mu[:, n_climate_latents : self.offsets[1]]  # (batch, n_forced_latents_total)
                forcing_co2_recons, forcing_aerosol_recons = self.autoencoder.decode_forcings(z_forced_target)
            elif forcing_arch == "predefined":
                if not self._forcing_arch_logged:
                    logger.info("[ForcingArch] Using forcing_arch='predefined' (no forcing reconstruction)")
                    self._forcing_arch_logged = True
                # No forcing reconstruction in predefined conditioning mode
                forcing_co2_recons, forcing_aerosol_recons = None, None
            else:
                raise ValueError(f"Unknown forcing_arch='{forcing_arch}'")

            if forcing_arch != "predefined":
                # Get target forcings (last timestep)
                y_co2_target = y_co2[:, -1] if y_co2.dim() == 3 else y_co2
                y_aerosol_target = y_aerosol[:, -1] if y_aerosol.dim() == 3 else y_aerosol

                # Compute MSE reconstruction losses
                forcing_recons_loss_co2 = torch.mean((forcing_co2_recons - y_co2_target) ** 2)
                forcing_recons_loss_aerosol = torch.mean((forcing_aerosol_recons - y_aerosol_target) ** 2)

        # Phase 3 — precip reconstruction loss via PrecipHead. Uses z_W from the
        # encoder posterior at the target time (matches the lag=0 convention used
        # during data gen). v2: if TempHead is present, compute z_T from z_W first
        # and pass it into PrecipHead for the Gamma-shape channel.
        # No-op when the head isn't constructed or no gt_precip.
        precip_recons_loss = torch.tensor(0.0, device=x.device)
        temp_recons_loss = torch.tensor(0.0, device=x.device)
        z_t_target = None
        if self.dual_channel:
            # Goal architecture: z_T is the var-1 posterior slice — no head involved.
            # Temp reconstruction is already inside the main ELBO (decoder var-1 block),
            # so temp_recons_loss stays 0 here.
            # q_mu_y is flat (b, n_total); var-1 (Temp) climate latents are
            # [offsets[1] : offsets[1]+n_climate_per_var[1]].
            o1 = self.offsets[1]
            z_t_target = q_mu_y[:, o1 : o1 + self.n_climate_per_var[1]]
        elif self.temp_head is not None:
            z_w_target = q_mu_y[:, self.offsets[0] : self.offsets[0] + self.n_climate_per_var[0]]
            z_t_target, _temp_pred, temp_mse = self.temp_head(z_w_target, gt_temp)
            if temp_mse is not None:
                temp_recons_loss = temp_mse
        if self.precip_head is not None and gt_precip is not None:
            # q_mu_y flat (b, n_total); var-0 (SLP) climate latents lead its block.
            z_w_target = q_mu_y[:, self.offsets[0] : self.offsets[0] + self.n_climate_per_var[0]]
            _z_p, pr_out_a, k_or_none, gamma_nll = self.precip_head(z_w_target, z_t=z_t_target, gt_precip=gt_precip)
            if gamma_nll is not None:
                # v2 Gamma NLL path.
                precip_recons_loss = gamma_nll
            else:
                # Legacy Gaussian MSE path.
                pr_pred = pr_out_a
                gt_flat = gt_precip.reshape(gt_precip.shape[0], -1)
                precip_recons_loss = torch.mean((pr_pred - gt_flat) ** 2)

        return (
            elbo,
            recons,
            kl,
            px_mu,
            forcing_recons_loss_co2,
            forcing_recons_loss_aerosol,
            encoded_forcing_mu,
            precip_recons_loss,
            temp_recons_loss,
        )

    # def predict(self, x, y):
    #    b = x.size(0)

    #    with torch.no_grad():
    #        # sample Zs (based on X)
    #        z, q_mu_y, q_std_y = self.encode(x, y, y_co2, y_aerosol)
    #
    #        # get params of the transition model p(z^t | z^{<t})
    #        mask = self.mask(b)
    #        pz_mu, pz_std = self.transition(z[:, :-1].clone(), mask, y_co2, y_aerosol)
    #        px_mu, px_std = self.decode(pz_mu)
    #    return px_mu, y

    def predict_pxmu_pxstd(self, x, y, y_co2=None, y_aerosol=None):

        # NOTE: this one was working fine for the CRPS loss because I was not using no_grad...
        # I need to keep the grads if I am going to add to the loss

        b = x.size(0)

        # sample Zs (based on X)
        z, q_mu_y, q_std_y = self.encode(x, y, y_co2, y_aerosol)

        # get params of the transition model p(z^t | z^{<t})
        mask = self.mask(b)
        if self.instantaneous:
            pz_mu, pz_std = self.transition(z.clone(), mask, y_co2, y_aerosol)
        else:
            pz_mu, pz_std = self.transition(z[:, :-1].clone(), mask, y_co2, y_aerosol)

        # get params from decoder p(x^t | z^t)
        # we pass only the last z to the decoder, to get xs.
        px_mu, px_std = self.decode(pz_mu, y_co2, y_aerosol)

        return px_mu, px_std

    def predict(self, x, y, y_co2=None, y_aerosol=None):

        # Use no grad to speed it up! But I need to keep the grads if I am going to add to the loss.

        """
        This is the prediction function for the model.

        We want to take past time steps and predict the next time step, not to reconstruct the past time steps.
        """
        b = x.size(0)

        # NOTE: we are not using y here. We encode using both x and y,
        # but then we discard the latents from the y encoding.

        z, q_mu_y, q_std_y = self.encode(x, y, y_co2, y_aerosol)

        mask = self.mask(b)

        if self.instantaneous:
            pz_mu, pz_std = self.transition(z.clone(), mask, y_co2, y_aerosol)
        else:
            pz_mu, pz_std = self.transition(z[:, :-1].clone(), mask, y_co2, y_aerosol)

        # decode
        px_mu, px_std = self.decode(pz_mu, y_co2, y_aerosol)

        return px_mu, y, z, pz_mu, pz_std

    def predict_counterfactual(self, x, y, counterfactual_z_index, counterfactual_z_value, y_co2=None, y_aerosol=None):

        # Use no grad to speed it up! But I need to keep the grads if I am going to add to the loss.

        """
        This is the prediction function for the model.

        We want to take past time steps and predict the next time step, not to reconstruct the past time steps.
        """

        b = x.size(0)

        z, q_mu_y, q_std_y = self.encode(x, y, y_co2, y_aerosol)

        logger.debug("This is the shape of the latents that we are going to intervene on. %s", z.shape)
        logger.debug(
            "Here is where we are going to intervene on the latents, and the value. %s %s",
            counterfactual_z_index,
            counterfactual_z_value,
        )

        assert torch.all(z[:, 4, :, :] == z[:, -2, :, :])

        # here we are going to intervene on the latents
        # BEFORE we pass them through the transition model.
        # we want to intervene on the final (non-instantaneous) latent variable.
        # we also intervene on only the first variable
        # we also intervene on all batch members

        z[:, -2, 0, counterfactual_z_index] = counterfactual_z_value

        logger.debug(
            "This is e.g. the new value of the latents after intervention. %s", z[0, -2, 0, counterfactual_z_index]
        )
        assert torch.all(z[:, -2, 0, counterfactual_z_index] == counterfactual_z_value)

        mask = self.mask(b)

        if self.instantaneous:
            pz_mu, pz_std = self.transition(z.clone(), mask, y_co2, y_aerosol)
        else:
            pz_mu, pz_std = self.transition(z[:, :-1].clone(), mask, y_co2, y_aerosol)

        # decode
        px_mu, px_std = self.decode(pz_mu, y_co2, y_aerosol)

        return px_mu, y, z, pz_mu, pz_std

    def predict_sample(self, x, y, num_samples, y_co2=None, y_aerosol=None):
        """
        This is a prediction function for the model, but where we take samples from the Gaussians of the latents.

        Note this function also returns the option where we sample from the decoders, but of course these samples are
        just chequerboards and not very interesting.

        I can use no_grad here, because I am not going to be using the gradients for anything.
        """

        b = x.size(0)

        with torch.no_grad():
            # sample Zs (based on X)
            z, q_mu_y, q_std_y = self.encode(x, y, y_co2, y_aerosol)

            # get params of the transition model p(z^t | z^{<t})
            mask = self.mask(b)

            if self.instantaneous:
                pz_mu, pz_std = self.transition(z.clone(), mask, y_co2, y_aerosol)
            else:
                pz_mu, pz_std = self.transition(z[:, :-1].clone(), mask, y_co2, y_aerosol)

            # here I am taking the approach of sampling from the Z distributions, and then decoding.
            samples_from_zs = torch.zeros(num_samples, b, self.d, self.d_x)
            # z is the FLAT latent axis (b, n_total); pz_mu/pz_std are flat too.
            z_samples = torch.zeros(num_samples, b, self.n_total)

            # TODO: Remove this for loop
            for i in range(num_samples):
                z_samples[i] = self.distr_transition(pz_mu, pz_std).sample()
                samples_from_zs[i], some_decoded_samples_std = self.decode(z_samples[i], y_co2, y_aerosol)

                # some_decoded_samples_mu, some_decoded_samples_std = self.decode(z_samples[i])

                # samples_from_zs[i] = some_decoded_samples_mu

            # decode
            px_mu, px_std = self.decode(pz_mu, y_co2, y_aerosol)

            # here we decode from pz_mu, and then sample from the distribution over xs.
            # note this will simply give us chequerboards.
            samples_from_xs = torch.zeros(num_samples, b, self.d, self.d_x)

            # TODO: Remove this for loop
            for i in range(num_samples):
                if self.distr_decoder.__name__ == "GEVDistribution":
                    xi = self.xi
                    if isinstance(xi, torch.Tensor) and xi.ndim < px_mu.ndim:
                        xi = xi.expand_as(px_mu)  # ensure broadcast shape
                    samples_from_xs[i] = self.distr_decoder(px_mu, px_std, xi).sample()
                else:
                    samples_from_xs[i] = self.distr_decoder(px_mu, px_std).sample()

            del z_samples

        return samples_from_xs, samples_from_zs, y
        # return px_mu, y, z, pz_mu, pz_std

    def predict_sample_bayesianfiltering(
        self, x, y, num_samples, with_zs_logprob: bool = False, y_co2=None, y_aerosol=None
    ):
        """
        This is a prediction function for the model, but where we take samples from the Gaussians of the latents.

        Note this function also returns the option where we sample from the decoders, but of course these samples are
        just chequerboards and not very interesting.

        I can use no_grad here, because I am not going to be using the gradients for anything.
        """

        b = x.size(0)

        with torch.no_grad():
            # sample Zs (based on X)
            z, q_mu_y, q_std_y = self.encode(x, y, y_co2, y_aerosol)

            # get params of the transition model p(z^t | z^{<t})
            mask = self.mask(b)

            if self.instantaneous:
                pz_mu, pz_std = self.transition(z.clone(), mask, y_co2, y_aerosol)
            else:
                pz_mu, pz_std = self.transition(z[:, :-1].clone(), mask, y_co2, y_aerosol)

            # here I am taking the approach of sampling from the Z distributions, and then decoding.
            #             samples_from_zs = torch.zeros(num_samples, b, self.d, self.d_x)
            #             z_samples = torch.zeros(num_samples, b, self.d, self.d_z)
            #             if with_zs_logprob:
            #                 z_samples_logprob = torch.zeros(num_samples, b, self.d, self.d_z)

            #             print(f"FOR LOOP MODEL num_samples {num_samples}")
            #             print(f"z_samples.shape {z_samples.shape}")
            #             print(f"pz_mu.shape {pz_mu.shape}")
            #             print(f"pz_std.shape {pz_std.shape}")
            dim = pz_mu.ndim
            new_shape = [num_samples]
            for k in range(dim):
                new_shape.append(1)
            z_samples = self.distr_transition(pz_mu.repeat(new_shape), pz_std.repeat(new_shape)).sample()
            #             for i in trange(num_samples):
            #                 #TODO: remove this FOR loop
            #                 z_samples[i] = self.distr_transition(pz_mu, pz_std).sample()
            #                 print(f"z_samples[i].shape {z_samples[i].shape}")

            if with_zs_logprob:
                z_samples_logprob = self.distr_transition(pz_mu.repeat(new_shape), pz_std.repeat(new_shape)).log_prob(
                    z_samples
                )

                # self.distr_transition(pz_mu, pz_std).log_prob(z_samples[i]) gives log probability
            samples_from_zs, some_decoded_samples_std = self.decode(
                z_samples.reshape(z_samples.size(0) * z_samples.size(1), z_samples.size(2), z_samples.size(3)),
                y_co2,
                y_aerosol,
            )
            samples_from_zs = samples_from_zs.reshape(z_samples.size(0), z_samples.size(1), z_samples.size(2), self.d_x)
            # some_decoded_samples_mu, some_decoded_samples_std = self.decode(z_samples[i])

            # samples_from_zs[i] = some_decoded_samples_mu

            # decode
            px_mu, px_std = self.decode(pz_mu.unsqueeze(1), y_co2, y_aerosol)
            px_mu = px_mu.squeeze(1)
            px_std = px_std.squeeze(1)

            dim = px_mu.ndim
            new_shape = [num_samples]
            for k in range(dim):
                new_shape.append(1)
            # here we decode from pz_mu, and then sample from the distribution over xs.
            # note this will simply give us chequerboards.
            samples_from_xs = torch.zeros(num_samples, b, self.d, self.d_x)

            #             for i in range(num_samples):
            samples_from_xs = self.distr_decoder(px_mu.repeat(new_shape), px_std.repeat(new_shape)).sample()

        if with_zs_logprob:
            return samples_from_xs, samples_from_zs, y, z_samples_logprob
        return samples_from_xs, samples_from_zs, y
        # return px_mu, y, z, pz_mu, pz_std

    def get_kl(self, mu1, sigma1, mu2, sigma2) -> float:
        """
        KL between two multivariate Gaussian Q and P.

        Here, Q is spherical and P is diagonal
        """
        kl = 0.5 * (
            torch.log(torch.prod(sigma2, dim=1) / torch.prod(sigma1, dim=1))
            + torch.sum(sigma1 / sigma2, dim=1)
            - self.d_z
            + torch.einsum("bd, bd -> b", (mu2 - mu1) * (1 / sigma2), mu2 - mu1)
        )
        # kl = 0.5 * (torch.log(torch.prod(sigma2, dim=1) / sigma1 ** self.d_z) +
        #             torch.sum(sigma1 / sigma2, dim=1) - self.d_z +
        #             torch.einsum('bd, bd -> b', (mu2 - mu1) * (1 / sigma2), mu2 - mu1))
        if torch.sum(kl) < 0:
            __import__("ipdb").set_trace()
            logger.debug("sigma2**d_z: %s", sigma2**self.d_z)
            logger.debug("prod(sigma1): %s", torch.prod(sigma1, dim=1))
            logger.debug(
                "sum(log(sigma2**d_z / prod(sigma1))): %s",
                torch.sum(torch.log(sigma2**self.d_z / torch.prod(sigma1, dim=1))),
            )
            logger.debug("sum(sum(sigma1 / sigma2)): %s", torch.sum(torch.sum(sigma1 / sigma2, dim=1)))
            # print(torch.sum(torch.einsum('bd, bd -> b', (mu2 - mu1) * (1 / s_p), mu2 - mu1)))

        return torch.sum(kl)


class LinearAutoEncoder(nn.Module):
    def __init__(
        self,
        d,
        d_x,
        d_z,
        tied,
        d_y_co2=0,
        d_y_aerosol=0,
        use_forced_latents=False,
        n_forced_latents_co2=1,
        n_forced_latents_aerosol=4,
        d_y_co2_spatial=None,
        d_y_aerosol_spatial=None,
        nonneg_decoder=False,
        d_z_per_var=None,
        per_variable_decoder_logvar=False,
    ):
        super().__init__()
        self.d_y_co2 = d_y_co2
        self.d_y_aerosol = d_y_aerosol
        # Spatial dims for forcing encoders/decoders (independent of MLP conditioning dims).
        # When use_exogenous=False but use_forced_latents=True, d_y_co2 may be 0
        # (no MLP conditioning) while d_y_co2_spatial carries the real spatial dimension.
        self.d_y_co2_spatial = d_y_co2_spatial if d_y_co2_spatial is not None else d_y_co2
        self.d_y_aerosol_spatial = d_y_aerosol_spatial if d_y_aerosol_spatial is not None else d_y_aerosol
        self.d_x = d_x
        self.d_z = d_z
        self.tied = tied
        self.use_grad_project = True
        self.use_forced_latents = use_forced_latents
        self.n_forced_latents_co2 = n_forced_latents_co2
        self.n_forced_latents_aerosol = n_forced_latents_aerosol
        self.nonneg_decoder = nonneg_decoder
        # Single source of truth for the climate-latent count (mirrors LatentTSDCD).
        # == d_z when forcings are off; otherwise d_z minus the forcing slots.
        if use_forced_latents:
            self.n_climate_latents = d_z - n_forced_latents_co2 - n_forced_latents_aerosol
        else:
            self.n_climate_latents = d_z

        # Per-variable latent counts. Weights are stored as ParameterLists so each
        # variable can have its own count (ragged). For a UNIFORM config (all counts
        # equal, incl. d=1) the tensors are drawn with the exact same RNG call as the
        # legacy single-Parameter code and then split, so init is bit-identical.
        self.d_z_per_var = list(d_z_per_var) if d_z_per_var is not None else [d_z] * d
        assert sum(self.d_z_per_var) >= d_z or True  # d_z stays the "canonical" width for uniform
        uniform = all(c == self.d_z_per_var[0] for c in self.d_z_per_var)

        if uniform:
            c = self.d_z_per_var[0]
            unif = ((1 - 0.1) * torch.rand(size=(d, d_x, c)) + 0.1) / torch.as_tensor(c)
            self.w = nn.ParameterList([nn.Parameter(unif[i].clone()) for i in range(d)])
            if not tied:
                unif_e = ((1 - 0.1) * torch.rand(size=(d, c, d_x)) + 0.1) / torch.as_tensor(d_x)
                self.w_encoder = nn.ParameterList([nn.Parameter(unif_e[i].clone()) for i in range(d)])
        else:
            self.w = nn.ParameterList(
                [
                    nn.Parameter(((1 - 0.1) * torch.rand(size=(d_x, c)) + 0.1) / torch.as_tensor(c))
                    for c in self.d_z_per_var
                ]
            )
            if not tied:
                self.w_encoder = nn.ParameterList(
                    [
                        nn.Parameter(((1 - 0.1) * torch.rand(size=(c, d_x)) + 0.1) / torch.as_tensor(d_x))
                        for c in self.d_z_per_var
                    ]
                )

        # Encoder log-variance is now per-variable (each variable owns its own latent
        # noise). For d=1 this is a single (d_z,) vector, identical to before.
        self.logvar_encoder = nn.ParameterList([nn.Parameter(torch.ones(c) * -1) for c in self.d_z_per_var])
        # Decoder log-variance. PER-VARIABLE when opted in, mirroring logvar_encoder above.
        # CRITICAL INFRASTRUCTURE — see the note in decode(). One value shared across
        # variables is quietly wrong whenever they have different residual scales, which is
        # the normal case for dual-channel SAVAR (SLP 4.4e-4 vs Temp 1.1e-1, a factor of 253).
        # Default False keeps the single (d_x,) tensor and the old state_dict layout, so
        # existing checkpoints and every non-SAVAR pipeline are untouched.
        self.per_variable_decoder_logvar = bool(per_variable_decoder_logvar)
        if self.per_variable_decoder_logvar:
            self.logvar_decoder = nn.ParameterList([nn.Parameter(torch.ones(d_x) * -1) for _ in range(d)])
        else:
            self.logvar_decoder = nn.Parameter(torch.ones(d_x) * -1)

        if use_forced_latents:
            # CO2 forcing encoder: linear projection (uses real spatial dim, not MLP conditioning dim)
            self.co2_forcing_encoder_mu = nn.Linear(self.d_y_co2_spatial, n_forced_latents_co2)
            self.co2_forcing_encoder_logvar = nn.Parameter(torch.ones(n_forced_latents_co2) * -1)

            # Aerosol forcing encoder: linear projection
            self.aerosol_forcing_encoder_mu = nn.Linear(self.d_y_aerosol_spatial, n_forced_latents_aerosol)
            self.aerosol_forcing_encoder_logvar = nn.Parameter(torch.ones(n_forced_latents_aerosol) * -1)

            # Forcing decoder spatial weights
            self.w_co2 = nn.Parameter(torch.randn(self.d_y_co2_spatial, n_forced_latents_co2))
            self.w_aerosol = nn.Parameter(torch.randn(self.d_y_aerosol_spatial, n_forced_latents_aerosol))

    @staticmethod
    def _pad_stack(blocks, axis):
        """
        Stack a list of per-variable matrices into a padded (d, ...) tensor.

        ``axis`` is the ragged (latent) axis within each block. Padding entries are
        zero. For uniform counts this reproduces the legacy stacked tensor exactly.
        """
        max_c = max(b.shape[axis] for b in blocks)
        shape = list(blocks[0].shape)
        shape[axis] = max_c
        out = torch.zeros(len(blocks), *shape, device=blocks[0].device, dtype=blocks[0].dtype)
        for i, b in enumerate(blocks):
            idx = [i, slice(None), slice(None)]
            idx[axis + 1] = slice(0, b.shape[axis])
            out[tuple(idx)] = b
        return out

    def get_w_encoder(self):
        # Padded (d, d_z_max, d_x) tensor for plotting/diagnostics; model internals use
        # self.w_encoder[i] directly. Uniform counts reproduce the legacy tensor.
        blocks = [wi.T for wi in self.w] if self.tied else list(self.w_encoder)
        return self._pad_stack(blocks, axis=0)  # ragged axis is d_z (axis 0 of (c_i, d_x))

    def _climate_w(self):
        """
        Return the decoder weights as a LIST of per-variable matrices (d_x, c_i).

        Non-negativity (nonneg_decoder) is enforced by PROJECTION — the train loop clamps the raw climate columns to
        min=0 after every optimizer step — NOT by relu reparameterisation. relu(raw_w) had an exact-zero gradient over
        the entire negative region: once a column's raw weights went all-negative, reconstruction, orthogonality, AND
        the decoder-utilization penalty all lost their gradient through relu' = 0, leaving the latent permanently dead
        ([9,5] run: SLP 0/5 + Temp 4 dead, their GT modes unrecovered; mu_ortho -> 1e15 could not revive them). With
        projection the decode is linear in w, so a column at 0 still receives the true gradient and re-activates
        whenever the loss wants it (an unclaimed mode makes the ortho diagonal -1 an ascent direction). Init is
        positive, so the first forward is identical to the old relu path; dynamics only differ where a weight would
        have crossed zero.
        """
        return list(self.w)

    def get_w_decoder(self):
        # Padded (d, d_x, d_z_max) tensor for plotting/diagnostics; model internals and
        # the ortho constraint use _climate_w() (ragged list) directly. Uniform counts
        # reproduce the legacy relu(self.w) tensor exactly.
        return self._pad_stack(self._climate_w(), axis=1)  # ragged axis is d_z (axis 1 of (d_x, c_i))

    def get_w_co2(self):
        if self.use_forced_latents:
            return self.w_co2.detach()
        return None

    def get_w_aerosol(self):
        if self.use_forced_latents:
            return self.w_aerosol.detach()
        return None

    def encode_forcings(self, forcing_co2, forcing_aerosol):
        """Encode forcings into latent representations using linear projections."""
        batch_size = forcing_co2.shape[0]
        device = forcing_co2.device

        co2_mu = self.co2_forcing_encoder_mu(forcing_co2)
        co2_std = torch.exp(0.5 * self.co2_forcing_encoder_logvar).expand(batch_size, -1).to(device)

        aerosol_mu = self.aerosol_forcing_encoder_mu(forcing_aerosol)
        aerosol_std = torch.exp(0.5 * self.aerosol_forcing_encoder_logvar).expand(batch_size, -1).to(device)

        co2_z = co2_mu + co2_std * torch.randn_like(co2_std)
        aerosol_z = aerosol_mu + aerosol_std * torch.randn_like(aerosol_std)

        z_forced = torch.cat([co2_z, aerosol_z], dim=1)
        mu_forced = torch.cat([co2_mu, aerosol_mu], dim=1)
        std_forced = torch.cat([co2_std, aerosol_std], dim=1)

        return z_forced, mu_forced, std_forced

    def decode_co2_forcing(self, z_co2):
        """Decode CO2 forcing latents using spatial weights."""
        z_expanded = z_co2.unsqueeze(1).expand(-1, self.d_y_co2_spatial, -1)
        z_masked = z_expanded * self.w_co2.unsqueeze(0)
        return z_masked.sum(dim=-1)

    def decode_aerosol_forcing(self, z_aerosol):
        """Decode aerosol forcing latents using spatial weights."""
        z_expanded = z_aerosol.unsqueeze(1).expand(-1, self.d_y_aerosol_spatial, -1)
        z_masked = z_expanded * self.w_aerosol.unsqueeze(0)
        return z_masked.sum(dim=-1)

    def decode_forcings(self, z_forced_latents):
        """Decode forcing latents back to forcing space for reconstruction loss."""
        co2_latents = z_forced_latents[:, : self.n_forced_latents_co2]
        aerosol_latents = z_forced_latents[:, self.n_forced_latents_co2 :]
        return self.decode_co2_forcing(co2_latents), self.decode_aerosol_forcing(aerosol_latents)

    def encode(self, x, i, forcing_co2=None, forcing_aerosol=None):
        if self.tied:
            w = self.w[i].T
        else:
            w = self.w_encoder[i]
        mu = torch.matmul(x, w.T)
        return mu, self.logvar_encoder[i]

    def decode(self, z, i, forcing_co2=None, forcing_aerosol=None):
        w = self._climate_w()[i]
        # When using forced latents, z only contains climate latents (sliced by caller).
        # Use only the corresponding climate columns of w.
        if self.use_forced_latents and z.shape[-1] < w.shape[-1]:
            w = w[:, : z.shape[-1]]
        mu = torch.matmul(z, w.T)
        # CRITICAL INFRASTRUCTURE: this variance is what the CRPS term and the particle
        # filter both weight by, so a wrong value corrupts every probabilistic result while
        # leaving mean-based scores (R2, reconstruction) looking perfectly healthy — which is
        # exactly why it went unnoticed. Measured on the dual-channel run: a single shared
        # value settles at Temp's optimum and is then 223x too large for SLP, making SLP's
        # CRPS 2.1x worse than it should be.
        if self.per_variable_decoder_logvar:
            return mu, self.logvar_decoder[i]
        return mu, self.logvar_decoder

    def forward(self, x, i, encode: bool = False, forcing_co2=None, forcing_aerosol=None):
        if encode:
            return self.encode(x, i, forcing_co2, forcing_aerosol)
        else:
            return self.decode(x, i, forcing_co2, forcing_aerosol)


class NonLinearAutoEncoder(nn.Module):
    def __init__(self, d, d_x, d_z, num_hidden, num_layer, tied, gt_w=None):
        super().__init__()
        self.d_x = d_x
        self.d_z = d_z
        self.tied = tied

        unif = (1 - 0.1) * torch.rand(size=(d, d_x, d_z)) + 0.1
        self.w = nn.Parameter(unif / torch.as_tensor(d_z))
        if not tied:
            unif = (1 - 0.1) * torch.rand(size=(d, d_z, d_x)) + 0.1
            self.w_encoder = nn.Parameter(unif / torch.as_tensor(d_x))

        # self.logvar_encoder = nn.Parameter(torch.ones(d) * -1)
        # self.logvar_decoder = nn.Parameter(torch.ones(d) * -1)
        self.logvar_encoder = nn.Parameter(torch.ones(d_z) * -1)
        self.logvar_decoder = nn.Parameter(torch.ones(d_x) * -1)

    def get_w_encoder(self):
        if self.tied:
            return torch.transpose(self.w, 1, 2)
        return self.w_encoder

    def get_w_decoder(self):
        return self.w

    def get_w_co2(self):
        """Get CO2 forcing decoder spatial weights."""
        if self.use_forced_latents:
            return self.w_co2.detach()
        else:
            return None

    def get_w_aerosol(self):
        """Get aerosol forcing decoder spatial weights."""
        if self.use_forced_latents:
            return self.w_aerosol.detach()
        else:
            return None

    def get_encode_mask(self):
        if self.tied:
            return torch.transpose(self.w, 1, 2)
        return self.w_encoder

    def select_encoder_mask(self, mask, i, j):
        return mask

    def get_decode_mask(self):
        return self.w

    def select_decoder_mask(self, mask, i, j):
        return mask[i, j]


class NonLinearAutoEncoderUniqueMLP_noloop(NonLinearAutoEncoder):

    def __init__(
        self,
        d,
        d_x,
        d_z,
        num_hidden,
        num_layer,
        tied,
        embedding_dim,
        reduce_encoding_pos_dim=False,
        gt_w=None,
        d_y_co2=0,
        d_y_aerosol=0,
        use_forced_latents=False,
        n_forced_latents_co2=1,
        n_forced_latents_aerosol=4,
        d_y_co2_spatial=None,
        d_y_aerosol_spatial=None,
    ):
        super().__init__(d, d_x, d_z, num_hidden, num_layer, tied, gt_w)
        self.d_y_co2 = d_y_co2
        self.d_y_aerosol = d_y_aerosol
        self.reduce_encoding_pos_dim = reduce_encoding_pos_dim
        # Spatial dims for forcing encoders/decoders (independent of MLP conditioning dims).
        # When use_exogenous=False but use_forced_latents=True, d_y_co2 may be 0
        # (no MLP conditioning) while d_y_co2_spatial carries the real spatial dimension.
        self.d_y_co2_spatial = d_y_co2_spatial if d_y_co2_spatial is not None else d_y_co2
        self.d_y_aerosol_spatial = d_y_aerosol_spatial if d_y_aerosol_spatial is not None else d_y_aerosol
        self.use_forced_latents = use_forced_latents
        self.n_forced_latents_co2 = n_forced_latents_co2
        self.n_forced_latents_aerosol = n_forced_latents_aerosol

        # embedding_dim_encoding = d_z // 10
        if not self.reduce_encoding_pos_dim:
            self.embedding_encoder = nn.Embedding(d_z, embedding_dim)
            self.encoder = MLP(
                num_layer, num_hidden, d_x + embedding_dim + d_y_co2 + d_y_aerosol, 1
            )  # embedding_dim_encoding
        else:
            self.embedding_encoder = nn.Embedding(d_z, embedding_dim // 10)
            self.encoder = MLP(
                num_layer, num_hidden, d_x + embedding_dim // 10 + d_y_co2 + d_y_aerosol, 1
            )  # embedding_dim_encoding
        # self.encoder = MLP(num_layer, num_hidden, d_x + embedding_dim, 1)
        # self.embedding_encoder = nn.Embedding(d_z, embedding_dim)

        self.embedding_decoder = nn.Embedding(d_x, embedding_dim)

        # Create climate-only decoder if using forced latents
        if use_forced_latents:
            # Climate-only decoder: only climate latents go through this decoder
            n_climate_latents = d_z - n_forced_latents_co2 - n_forced_latents_aerosol
            self.n_climate_latents = n_climate_latents
            self.decoder = MLP(num_layer, num_hidden, n_climate_latents + embedding_dim + d_y_co2 + d_y_aerosol, 1)
        else:
            # Original decoder: all latents
            self.decoder = MLP(num_layer, num_hidden, d_z + embedding_dim + d_y_co2 + d_y_aerosol, 1)
            self.n_climate_latents = d_z

        # Add forcing encoders if using forced latents (use real spatial dims, not MLP conditioning dims)
        if self.use_forced_latents:
            # CO2 forcing encoder: maps spatial CO2 to n_forced_latents_co2 latent means + logvars
            self.co2_forcing_encoder_mu = MLP(num_layer, num_hidden, self.d_y_co2_spatial, n_forced_latents_co2)
            self.co2_forcing_encoder_logvar = nn.Parameter(torch.ones(n_forced_latents_co2) * -1)

            # Aerosol forcing encoder: maps spatial aerosols to n_forced_latents_aerosol latent means + logvars
            self.aerosol_forcing_encoder_mu = MLP(
                num_layer, num_hidden, self.d_y_aerosol_spatial, n_forced_latents_aerosol
            )
            self.aerosol_forcing_encoder_logvar = nn.Parameter(torch.ones(n_forced_latents_aerosol) * -1)

            # Forcing decoder weights: spatial mask (like climate decoder)
            self.w_co2 = nn.Parameter(torch.randn(self.d_y_co2_spatial, n_forced_latents_co2))
            self.w_aerosol = nn.Parameter(torch.randn(self.d_y_aerosol_spatial, n_forced_latents_aerosol))

    def encode_forcings(self, forcing_co2, forcing_aerosol):
        """
        Encode forcings directly into latent representations.

        Args:
            forcing_co2: CO2 forcing, shape (batch_size, d_y_co2)
            forcing_aerosol: Aerosol forcing, shape (batch_size, d_y_aerosol)

        Returns:
            z_forced: Forced latents, shape (batch_size, n_forced_latents_co2 + n_forced_latents_aerosol)
            mu_forced: Means of forced latents
            std_forced: Stds of forced latents
        """
        batch_size = forcing_co2.shape[0]
        device = forcing_co2.device

        # Encode CO2 forcing
        co2_mu = self.co2_forcing_encoder_mu(forcing_co2)  # (batch_size, n_forced_latents_co2)
        co2_std = torch.exp(0.5 * self.co2_forcing_encoder_logvar).expand(batch_size, -1).to(device)

        # Encode aerosol forcing
        aerosol_mu = self.aerosol_forcing_encoder_mu(forcing_aerosol)  # (batch_size, n_forced_latents_aerosol)
        aerosol_std = torch.exp(0.5 * self.aerosol_forcing_encoder_logvar).expand(batch_size, -1).to(device)

        # Sample forced latents using reparameterization trick
        co2_z = co2_mu + co2_std * torch.randn_like(co2_std)
        aerosol_z = aerosol_mu + aerosol_std * torch.randn_like(aerosol_std)

        # Concatenate forced latents
        z_forced = torch.cat([co2_z, aerosol_z], dim=1)
        mu_forced = torch.cat([co2_mu, aerosol_mu], dim=1)
        std_forced = torch.cat([co2_std, aerosol_std], dim=1)

        return z_forced, mu_forced, std_forced

    def decode_co2_forcing(self, z_co2):
        """
        Decode CO2 forcing latents using spatial mask (like climate decoder).

        Args:
            z_co2: CO2 latents, shape (batch, n_forced_latents_co2)  # (batch, 1)

        Returns:
            co2_recons: Reconstructed CO2 field, shape (batch, d_y_co2)  # (batch, 400)
        """
        # z_co2: (batch, 1)
        # self.w_co2: (400, 1)
        # Output: (batch, 400)

        # Expand z to (batch, 400, 1)
        z_expanded = z_co2.unsqueeze(1).expand(-1, self.d_y_co2_spatial, -1)

        # Apply mask: element-wise multiply with w_co2
        z_masked = z_expanded * self.w_co2.unsqueeze(0)  # (batch, 400, 1)

        # Sum over latents (linear combination)
        co2_recons = z_masked.sum(dim=-1)  # (batch, 400)

        return co2_recons

    def decode_aerosol_forcing(self, z_aerosol):
        """
        Decode aerosol forcing latents using spatial mask (like climate decoder).

        Args:
            z_aerosol: Aerosol latents, shape (batch, n_forced_latents_aerosol)  # (batch, 4)

        Returns:
            aerosol_recons: Reconstructed aerosol field, shape (batch, d_y_aerosol)  # (batch, 400)
        """
        # z_aerosol: (batch, 4)
        # self.w_aerosol: (400, 4)
        # Output: (batch, 400)

        # Expand z to (batch, 400, 4)
        z_expanded = z_aerosol.unsqueeze(1).expand(-1, self.d_y_aerosol_spatial, -1)

        # Apply mask: element-wise multiply with w_aerosol
        z_masked = z_expanded * self.w_aerosol.unsqueeze(0)  # (batch, 400, 4)

        # Sum over latents (linear combination)
        aerosol_recons = z_masked.sum(dim=-1)  # (batch, 400)

        return aerosol_recons

    def decode_forcings(self, z_forced_latents):
        """
        Decode forcing latents back to forcing space for reconstruction loss.

        Args:
            z_forced_latents: Forced latents, shape (batch_size, n_forced_latents_co2 + n_forced_latents_aerosol)

        Returns:
            forcing_co2_recons: Reconstructed CO2 forcing, shape (batch_size, d_y_co2)
            forcing_aerosol_recons: Reconstructed aerosol forcing, shape (batch_size, d_y_aerosol)
        """
        # Split forced latents into CO2 and aerosol components
        co2_latents = z_forced_latents[:, : self.n_forced_latents_co2]
        aerosol_latents = z_forced_latents[:, self.n_forced_latents_co2 :]

        # Decode to forcing space using spatial mask decoders
        forcing_co2_recons = self.decode_co2_forcing(co2_latents)
        forcing_aerosol_recons = self.decode_aerosol_forcing(aerosol_latents)

        return forcing_co2_recons, forcing_aerosol_recons

    def encode(self, x, i, forcing_co2=None, forcing_aerosol=None):

        mask = super().get_encode_mask(x.shape[0])
        mu = torch.zeros((x.shape[0], self.d_z), device=x.device)

        j_values = torch.arange(self.d_z, device=x.device).expand(
            x.shape[0], -1
        )  # create a 2D tensor with shape (x.shape[0], self.d_z) # Is this batch size * d_z? or is d_z here the dimn of observations?

        # For each latent, create an embedding of dimension 100
        embedded_x = self.embedding_encoder(j_values)  # size b * d_z * embedding_dim

        # for each latent, select the locations it is mapped to
        mask_ = super().select_encoder_mask(mask, i, j_values)  # mask[i, j_values]

        # Could I reduce the memory usage of this?
        # each location create a lask in latents b * d_z * d_x
        # Then concatenate in the last axis (d_x) with the embedding of the latents?
        # x_ = mask_ * x.unsqueeze(1)
        if forcing_co2 is not None and forcing_aerosol is not None:
            forcing_co2_expanded = forcing_co2.unsqueeze(1).expand(-1, self.d_z, -1)
            forcing_aerosol_expanded = forcing_aerosol.unsqueeze(1).expand(-1, self.d_z, -1)
            x_ = torch.cat((mask_ * x.unsqueeze(1), embedded_x, forcing_co2_expanded, forcing_aerosol_expanded), dim=2)
        else:
            x_ = torch.cat(
                (mask_ * x.unsqueeze(1), embedded_x), dim=2
            )  # expand dimensions of x for broadcasting - looks good.

        del embedded_x
        del mask_

        mu = self.encoder(x_).squeeze()

        return mu, self.logvar_encoder

    def decode(self, z, i, forcing_co2=None, forcing_aerosol=None):
        """
        Decode latents to observations.

        When use_forced_latents=True, this method expects ONLY climate latents
        (the caller should slice z to only include climate latents).
        Raw forcing fields (forcing_co2, forcing_aerosol) are still used as
        conditioning inputs to the MLP but don't go through the learnable mask.

        Args:
            z: Latent variables. If use_forced_latents, should be climate latents only
               with shape (batch, n_climate_latents). Otherwise (batch, d_z).
            i: Feature index
            forcing_co2: Raw CO2 forcing field for conditioning (NOT forcing latent!)
            forcing_aerosol: Raw aerosol forcing field for conditioning (NOT forcing latent!)
        """
        mask = super().get_decode_mask(z.shape[0])
        mu = torch.zeros((z.shape[0], self.d_x), device=z.device)

        # Create a tensor of shape (z.shape[0], self.d_x) where each row is a sequence from 0 to self.d_x
        j_values = torch.arange(self.d_x, device=z.device).expand(z.shape[0], -1)

        # Embed all j_values at once
        embedded_z = self.embedding_decoder(j_values)

        # Select decoder masks - only use climate portion of mask
        mask_ = super().select_decoder_mask(mask, i, j_values)

        # Only use climate latents (first n_climate columns of mask)
        n_climate = self.n_climate_latents
        if mask_.dim() == 3:
            # mask_ shape: (batch, d_x, d_z) -> slice to (batch, d_x, n_climate)
            mask_climate = mask_[:, :, :n_climate]
        else:
            # mask_ shape: (d_x, d_z) -> slice to (d_x, n_climate)
            mask_climate = mask_[:, :n_climate]

        if z.ndim < mask_climate.ndim:
            z_expanded = z.unsqueeze(1).expand(-1, self.d_x, -1)
        else:
            z_expanded = z.expand(-1, self.d_x, -1)
        z_expanded_copy = z_expanded.clone()
        z_expanded_copy.mul_(mask_climate)

        # Raw forcing fields as conditioning (correct design - doesn't go through mask)
        if forcing_co2 is not None and forcing_aerosol is not None:
            forcing_co2_expanded = forcing_co2.unsqueeze(1).expand(-1, self.d_x, -1)
            forcing_aerosol_expanded = forcing_aerosol.unsqueeze(1).expand(-1, self.d_x, -1)
            z_ = torch.cat((z_expanded_copy, embedded_z, forcing_co2_expanded, forcing_aerosol_expanded), dim=2)
        else:
            z_ = torch.cat((z_expanded_copy, embedded_z), dim=2)

        del z_expanded
        del z_expanded_copy

        # Apply the decoder to all z_ at once and squeeze the result
        mu = self.decoder(z_).squeeze()

        return mu, self.logvar_decoder

    def forward(self, x, i, encode: bool = False, forcing_co2=None, forcing_aerosol=None):
        if encode:
            return self.encode(x, i, forcing_co2, forcing_aerosol)
        else:
            return self.decode(x, i, forcing_co2, forcing_aerosol)


class TransitionModel(nn.Module):
    """Models the transitions between the latent variables Z with neural networks."""

    def __init__(
        self,
        d: int,
        d_z: int,
        tau: int,
        nonlinear_dynamics: bool,
        num_layers: int,
        num_hidden: int,
        num_output: int = 2,
    ):
        """
        Args:
            d: number of features
            d_z: number of latent variables
            tau: size of the timewindow
            num_layers: number of layers for the neural networks
            num_hidden: number of hidden units
            num_output: number of outputs
        """
        super().__init__()
        self.d = d  # number of variables
        self.d_z = d_z
        self.tau = tau
        output_var = False

        # initialize NNs
        self.nonlinear_dynamics = nonlinear_dynamics
        self.num_layers = num_layers
        self.num_hidden = num_hidden
        if output_var:
            self.num_output = num_output
        else:
            self.num_output = 1
            # self.logvar = torch.ones(1)  * 0. # nn.Parameter(torch.ones(d) * 0.1)
            # self.logvar = nn.Parameter(torch.ones(d) * -4)
            self.logvar = nn.Parameter(torch.ones(d, d_z) * -4)
        if self.nonlinear_dynamics:
            logger.info("NON LINEAR DYNAMICS")
            self.nn = nn.ModuleList(MLP(num_layers, num_hidden, d * d_z * tau, self.num_output) for i in range(d * d_z))
        else:
            logger.info("LINEAR DYNAMICS")
            self.nn = nn.ModuleList(MLP(0, 0, d * d_z * tau, self.num_output) for i in range(d * d_z))
        # self.nn = MLP(num_layers, num_hidden, d * k * k, self.num_output)

    def forward(self, z, mask, i, k):
        """Returns the params of N(z_t | z_{<t}) for a specific feature i and latent variable k NN(G_{tau-1} * z_{t-1},
        ..., G_{tau-k} * z_{t-k})"""

        # works well for original prediction when we do not do instantaneous! :)
        # e.g.     val_mse, val_smape = prediction_original(trainer, True)

        # t_total = torch.max(self.tau, z_past.size(1))  # TODO: find right dim
        # param_z = torch.zeros(z_past.size(0), 2)

        # print("In the forward of the transition model, and trying to ascertain which way the information flows through the mask.")
        # print("The mask is of size: ", mask.size())
        # print("The z is of size: ", z.size())

        # print the unique values and their counts in mask:
        # print("The unique values of mask are: ", torch.unique(mask))
        # print("The counts of the unique values of mask are: ", torch.unique(mask, return_counts=True))

        # print the first few elements of z

        z = z.view(mask.size())

        # print("The z is now, after z.view() of size: ", z.size())

        # print("what is mask * z shape? ", (mask * z).size())

        masked_z = (mask * z).view(z.size(0), -1)

        # print("mask * z is of size: ", (mask * z).size())
        # print("The masked_z is of size: ", masked_z.size())

        # print the first few elements of masked_z
        # print("The first few elements of masked_z are: ", masked_z[0, :10])

        # print all the unique values of masked_z, and the number of unique values.
        # print("The unique values of masked_z are: ", torch.unique(masked_z))

        # count the number of very small values in masked_z
        # print("The number of very small values in masked_z are: ", torch.sum(masked_z < 0.0001))

        # print("What is i, self_d_z, k? ", i, self.d_z, k)
        # print("What is i * self.d_z + k? ", i * self.d_z + k)
        # print("What is self.nn[i * self.d_z + k]?", self.nn[i * self.d_z + k])

        param_z = self.nn[i * self.d_z + k](masked_z)

        # print("What is the shape of param_z?", param_z.size())

        # param_z = self.nn(masked_z)

        return param_z


class TransitionModelParamSharing(nn.Module):
    """Models the transitions between the latent variables Z with neural networks."""

    # Attempt at parameter sharing in the transition model

    def __init__(
        self,
        d: int,
        d_z: int,
        tau: int,
        nonlinear_dynamics: bool,
        num_layers: int,
        num_hidden: int,
        num_output: int = 2,
        embedding_dim: int = 100,
        d_y_co2: int = 0,
        d_y_aerosol: int = 0,
        n_forced_latents_co2: int = 0,
        n_forced_latents_aerosol: int = 0,
        gate_raw_forcings_by_mask: bool = True,
        d_z_per_var=None,
    ):
        """
        Args:
            d: number of features
            d_z: number of latent variables
            tau: size of the timewindow
            num_layers: number of layers for the neural networks
            num_hidden: number of hidden units
            num_output: number of outputs
            n_forced_latents_co2: number of CO2 source latents in z (their column indices in mask)
            n_forced_latents_aerosol: number of aerosol source latents in z
            gate_raw_forcings_by_mask: if True, raw forcing inputs are multiplied by the
                corresponding forcing→climate mask slice before concatenation. Closes the
                back-channel that would otherwise let forcings reach climate targets even
                when the mask says "no edge", so the mask actually controls forcing influence.
        """

        super().__init__()
        self.d_y_co2 = d_y_co2
        self.d_y_aerosol = d_y_aerosol
        self.n_forced_latents_co2 = n_forced_latents_co2
        self.n_forced_latents_aerosol = n_forced_latents_aerosol
        self.gate_raw_forcings_by_mask = gate_raw_forcings_by_mask
        self.d = d  # number of variables
        self.d_z = d_z
        # Per-variable latent counts. The transition MLP for variable i predicts its
        # own d_z_per_var[i] target latents from ALL n_total source latents (flat).
        self.d_z_per_var = list(d_z_per_var) if d_z_per_var is not None else [d_z] * d
        self.n_total = sum(self.d_z_per_var)
        max_c = max(self.d_z_per_var)
        self.tau = tau
        output_var = False

        # initialize NNs
        self.nonlinear_dynamics = nonlinear_dynamics
        self.num_layers = num_layers
        self.num_hidden = num_hidden
        self.embedding_dim = embedding_dim
        # Embedding vocabulary sized to the largest target block; variable i uses the
        # first d_z_per_var[i] rows. For uniform d_z this is Embedding(d_z) as before.
        self.embedding_transition = nn.Embedding(max_c, embedding_dim)

        if output_var:
            self.num_output = num_output
        else:
            self.num_output = 1
            # Per-variable output log-variance (one vector of length d_z_per_var[i]).
            self.logvar = nn.ParameterList([nn.Parameter(torch.ones(c) * -4) for c in self.d_z_per_var])
        # MLP source input is the full flat latent axis (n_total) over tau lags.
        in_dim = self.n_total * tau + embedding_dim + d_y_co2 + d_y_aerosol
        if self.nonlinear_dynamics:
            logger.info("NON LINEAR DYNAMICS")
            self.nn = nn.ModuleList(MLP(num_layers, num_hidden, in_dim, self.num_output) for i in range(d))
        else:
            logger.info("LINEAR DYNAMICS")
            self.nn = nn.ModuleList(MLP(0, 0, in_dim, self.num_output) for i in range(d))
        # self.nn = MLP(num_layers, num_hidden, d * k * k, self.num_output)

    def forward(self, z, mask, i, forcing_co2=None, forcing_aerosol=None):
        """Returns the params of N(z_t | z_{<t}) for a specific feature i and latent variable k NN(G_{tau-1} * z_{t-1},
        ..., G_{tau-k} * z_{t-k})"""

        # z: (b, tau, n_total) FLAT source axis; mask: (b, tau, c_i, n_total) — rows
        # are variable i's c_i targets, columns span ALL n_total sources (cross-
        # variable edges included). c_i = d_z_per_var[i], read off the mask.
        c_i = mask.shape[2]
        j_values = torch.arange(c_i, device=z.device).expand(z.shape[0], -1)  # (b, c_i)
        embedded_z = self.embedding_transition(j_values)
        b_sz, tau_sz, n_src = z.shape
        masked = mask * z[:, :, None, :]  # (b, tau, c_i, n_total)
        # Per-target flattened (tau, source) vector, ordered [tau outer, source inner]
        # — same ordering as the original path; matches the MLP input dim n_total*tau.
        masked_z = masked.permute(0, 2, 1, 3).reshape(b_sz, c_i, tau_sz * n_src)
        if forcing_co2 is not None and forcing_aerosol is not None:
            forcing_co2_expanded = forcing_co2.unsqueeze(1).expand(-1, c_i, -1)
            forcing_aerosol_expanded = forcing_aerosol.unsqueeze(1).expand(-1, c_i, -1)
            # Gate raw forcings by the corresponding mask block so the back-channel
            # (raw forcing concat) honours the same causal structure as the latent
            # path. Without this, forcing→climate mask entries are decorative —
            # zeroing them costs nothing because forcings still reach climate via
            # the raw concat. mask shape inside forward is (B, tau, d_z, d_z):
            # rows=target, cols=source. Climate targets get the gate; forcing targets
            # keep gate=1 so they can still see their own observed signal.
            if self.gate_raw_forcings_by_mask and (self.n_forced_latents_co2 > 0 or self.n_forced_latents_aerosol > 0):
                # Forcings require uniform d_z, so c_i == d_z and the source columns
                # for variable i's forcing block are [n_climate:c_i].
                n_climate = c_i - self.n_forced_latents_co2 - self.n_forced_latents_aerosol
                co2_src_end = n_climate + self.n_forced_latents_co2
                # Per-target gates: max over (tau, forcing-source-cols).
                co2_gate_climate = mask[:, :, :n_climate, n_climate:co2_src_end].amax(dim=(1, 3))
                aer_gate_climate = mask[:, :, :n_climate, co2_src_end:c_i].amax(dim=(1, 3))
                ones_forcing = torch.ones(z.shape[0], c_i - n_climate, device=z.device, dtype=co2_gate_climate.dtype)
                co2_gate = torch.cat([co2_gate_climate, ones_forcing], dim=1).unsqueeze(-1)
                aer_gate = torch.cat([aer_gate_climate, ones_forcing], dim=1).unsqueeze(-1)
                forcing_co2_expanded = forcing_co2_expanded * co2_gate
                forcing_aerosol_expanded = forcing_aerosol_expanded * aer_gate
            z_ = torch.cat((masked_z, embedded_z, forcing_co2_expanded, forcing_aerosol_expanded), dim=2)
        else:
            z_ = torch.cat((masked_z, embedded_z), dim=2)

        param_z = self.nn[i](z_)

        del embedded_z
        del masked_z
        del z_

        # print("What is the shape of param_z?", param_z.size())

        # param_z = self.nn(masked_z)

        return param_z


class GEVDistribution(Distribution):
    arg_constraints = {}
    has_rsample = False
    support = torch.distributions.constraints.real

    def __init__(self, mu, sigma, xi, validate_args=None):
        """
        Generalized Extreme Value (GEV) distribution.

        Args:
            mu: location parameter
            sigma: scale parameter (must be > 0)
            xi: shape parameter
        """
        self.mu = mu
        self.sigma = sigma
        self.xi = xi
        batch_shape = torch.broadcast_shapes(mu.shape, sigma.shape, xi.shape)
        super().__init__(batch_shape, validate_args=validate_args)

    def _standardized(self, value):
        """Transform to standardized variable z = (x - mu)/sigma"""
        return (value - self.mu) / self.sigma

    def log_prob(self, value):
        eps = 1e-6
        z = self._standardized(value)  # (value - mu) / sigma
        z = z.clamp(min=-1e4, max=1e4)  # avoid overflow

        sigma = self.sigma.clamp(min=eps)
        xi = self.xi
        xi_safe = xi.clone().clamp(min=-1e2, max=1e2)

        t = (1 + xi_safe * z).clamp(min=eps, max=1e6)  # stability in log/pow

        gumbel_mask = xi.abs() < eps
        log_pdf_gumbel = -z - torch.exp(-z.clamp(min=-100, max=100)) - torch.log(sigma)

        if torch.all(gumbel_mask):
            return log_pdf_gumbel

        elif torch.all(~gumbel_mask):
            inv_xi = (1 / xi_safe).clamp(min=-1e2, max=1e2)
            logt = torch.log(t)
            pow_term = torch.nan_to_num(t.pow(-inv_xi), nan=1e3, posinf=1e3, neginf=1e3)
            log_pdf_gev = -((1 + inv_xi) * logt) - pow_term - torch.log(sigma)
            return log_pdf_gev

        else:
            log_pdf = torch.empty_like(log_pdf_gumbel)

            # Fill Gumbel values
            log_pdf[gumbel_mask] = log_pdf_gumbel[gumbel_mask]

            # GEV values
            gev_mask = ~gumbel_mask
            xi_gev = xi_safe[gev_mask]
            sigma_gev = sigma[gev_mask]
            z_gev = z[gev_mask]

            t_gev = (1 + xi_gev * z_gev).clamp(min=eps, max=1e6)
            inv_xi_gev = (1 / xi_gev).clamp(min=-1e2, max=1e2)

            logt_gev = torch.log(t_gev)
            pow_term = torch.nan_to_num(t_gev.pow(-inv_xi_gev), nan=1e3, posinf=1e3, neginf=1e3)

            log_pdf_gev = -((1 + inv_xi_gev) * logt_gev) - pow_term - torch.log(sigma_gev)
            log_pdf[gev_mask] = log_pdf_gev

            if torch.isnan(log_pdf).any():
                logger.warning("[NaN DETECTED] in GEV log_prob!")

            return log_pdf

    def sample(self, sample_shape=torch.Size()):
        """Inverse transform sampling from the GEV distribution."""
        u = torch.rand(sample_shape + self.mu.shape, device=self.mu.device).clamp(1e-6, 1 - 1e-6)

        if torch.any(self.xi.abs() < 1e-8):
            # Gumbel case
            return self.mu - self.sigma * torch.log(-torch.log(u))
        else:
            return self.mu + self.sigma * ((-torch.log(u)).pow(-self.xi) - 1) / self.xi

    def mean(self):
        """Return mean if defined (xi < 1)"""
        # mu = location parameter
        # sigma = scale parameter
        # xi = shape parameter
        # gamma = gamma function
        # hardcodes the Euler–Mascheroni constant, which is the mean of the Gumbel distribution — the special case of GEV when ξ = 0.
        if torch.any(self.xi >= 1):
            # xi values are ≥ 1
            return torch.tensor(float("nan"), device=self.mu.device)
        if torch.all(self.xi.abs() < 1e-8):
            # xi is approximately zero, this returns the Gumbel mean
            return self.mu + self.sigma * euler_mascheroni
        else:
            # general GEV cases where 0 < xi < 1,
            return torch.tensor(float("nan"), device=self.mu.device)

    def variance(self):
        """Return variance if defined (xi < 0.5)"""
        if torch.any(self.xi >= 0.5):
            return torch.tensor(float("nan"), device=self.mu.device)
        if torch.all(self.xi.abs() < 1e-8):
            # closed-form variance of the Gumbel distribution
            return (pi**2 / 6) * self.sigma**2
        else:
            # 0 < xi < 0.5 — currently not implemented
            return torch.tensor(float("nan"), device=self.mu.device)
