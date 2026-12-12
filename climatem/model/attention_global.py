"""
Attention-based global transition for the hierarchical model (thesis, opt-in).

Drop-in replacement for ``TransitionModelGlobal`` in ``tsdcd_latent_hierarchy_raw.py``: same call signature
``forward(z, i, k, y_co2=None, y_ch4=None)``, same ``logvar`` parameter, same output (the mean of the next global
latent). What changes is *how* the inputs are combined:

- every scalar input becomes a token: the global latent at each of the ``tau`` past steps, CO2 at each of its lag
  samples, CH4 at each of its lag samples (Shan's loader gives 6 response-interval samples per forcing), plus, when
  ``data_params.global_memory_years`` is set, one exponential forcing-memory value per timescale (``mem10y`` ...);
- one learned query per output latent attends over the tokens (single head, softmax);
- the attention weights are the implicit causal graph: one weight per (variable, lag), readable as effect size and lag
  response (variant A);
- optionally a learned gate per (output, token) multiplies the attention logits (added as ``log gate``), with Gumbel
  noise during training; an L1 penalty on the gates (``gate_penalty``) lets the trainer enforce sparsity (variant B).

Selected from the config with ``model_params.global_transition = "attention"``; the default ``"mlp"`` keeps Shan's model
unchanged.
"""

from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Shan's RESPONSE_INTERVALS, oldest first
FORCING_LAG_LABELS = ["lag60", "lag12-59", "lag5-11", "lag2-4", "lag1", "lag0"]


def _mlp(num_layers: int, num_hidden: int, num_input: int, num_output: int) -> nn.Sequential:
    layers: List[nn.Module] = []
    n_in = num_input
    for _ in range(num_layers):
        layers += [nn.Linear(n_in, num_hidden), nn.LeakyReLU()]
        n_in = num_hidden
    layers.append(nn.Linear(n_in, num_output))
    return nn.Sequential(*layers)


class AttentionTransitionGlobal(nn.Module):
    """Attention over (variable, lag) tokens -> mean of the next global latent, one query per output latent."""

    def __init__(
        self,
        d: int,
        d_z: int,
        tau: int,
        num_layers: int,
        num_hidden: int,
        num_output: int = 2,
        d_y_co2: int = 0,
        d_y_ch4: int = 0,
        attention_dim: int = 16,
        gate: bool = False,
        gate_init: float = 3.0,
        n_forcing_lags: Optional[int] = None,
        gate_anchor: bool = False,
        memory_labels: Optional[List[str]] = None,  # thesis: labels of the forcing-memory channels after the 6 lags
        forcing_response: str = "free",  # thesis opt-in: "physics" = fixed-shape forcing term (see class docstring)
        aerosol_target: str = "global",  # thesis opt-in: "local" = the "aer" channels are not added to z2 here
        ebm_per_gas: bool = False,  # thesis opt-in: with "ebm", one learned strength per gas instead of one for both
        physics_co2: Optional[List[float]] = None,  # [norm mean, norm std, pre-industrial raw] of co2mass
        physics_ch4: Optional[List[float]] = None,  # [norm mean, norm std, pre-industrial raw] of ch4global
    ):
        super().__init__()
        self.d = d
        self.d_z = d_z
        self.tau = tau
        self.num_output = 1  # same as TransitionModelGlobal: the variance is a separate learned logvar
        self.logvar = nn.Parameter(torch.ones(d, d_z) * -4)
        self.use_co2 = d_y_co2 > 0
        self.use_ch4 = d_y_ch4 > 0
        self.use_exogenous = self.use_co2 or self.use_ch4
        self.n_forcing_lags = n_forcing_lags if n_forcing_lags is not None else tau + 1  # Shan: tau + 1 samples
        self.memory_labels = list(memory_labels) if memory_labels else []
        # thesis (opt-in) "physics": the forcings no longer enter the free head. The next z2 is
        #   head(attention over the z2 tokens only)
        #   + a * sum_j w_j ln(CO2_j / CO2_PI) + b * sum_j v_j (sqrt(CH4_j / CH4_PI) - 1)
        # with w, v the (gated) attention weights over the CO2 and CH4 tokens and a, b two learned scalars. The
        # log (Myhre et al. 1998 / Etminan et al. 2016) and the square root (Myhre et al. 1998) are the standard
        # radiative-forcing shapes, so the model learns only the strength (K per doubling) and the lag weights.
        # thesis (opt-in) "ebm": the last token of each gas is the ocean-response channel (K, from the loader); the next
        # z2 is head(attention over the z2 tokens only) + a * (ebm_CO2 + ebm_CH4). One learned strength a; the timing
        # comes from the 3-layer ocean model, the forcing shapes from Myhre et al. 1998.
        # With an "aer" channel as well (data_params.spatial_forcing_ebm): the CO2 block carries the ocean response
        # to the first aerosol map's global mean, the CH4 block that of the second; each gets its own learned
        # strength, started at 0 (so the model starts as the one without the channel).
        # thesis (opt-in) "physics_now": "physics" with the whole weight of each gas fixed on this month's value (the
        # last of the six lag values), so no lag weights are learned. After a jump in a gas the warming then comes in
        # only as fast as the z2 dynamics let any departure of z2 fade.
        if forcing_response not in ("free", "physics", "physics_now", "ebm"):
            raise ValueError(
                f"forcing_response must be 'free', 'physics', 'physics_now' or 'ebm', got {forcing_response!r}"
            )
        self.forcing_now = forcing_response == "physics_now"
        if self.forcing_now:
            forcing_response = "physics"  # same term and parameters; only the lag weights are fixed
        self.forcing_response = forcing_response
        if aerosol_target not in ("global", "local"):
            raise ValueError(f"aerosol_target must be 'global' or 'local', got {aerosol_target!r}")
        self.aerosol_target = aerosol_target
        self.aer_index = None
        if ebm_per_gas and forcing_response != "ebm":
            raise ValueError("ebm_per_gas needs forcing_response='ebm'")
        # False: the next z2 gets a * (ebm_CO2 + ebm_CH4), so the share of each gas is fixed by the ocean model.
        # True: a_CO2 * ebm_CO2 + a_CH4 * ebm_CH4, both strengths learned (both start at 0.5, as the single one does).
        self.ebm_per_gas = ebm_per_gas
        if forcing_response == "ebm":
            if "ebm" not in self.memory_labels:
                raise ValueError("forcing_response='ebm' needs the 'ebm' channel (data_params.global_forcing_ebm)")
            self.forcing_scale = nn.Parameter(torch.full((d * d_z, 2), 0.5))  # only [:, 0] is used (one strength)
            # position of the channels inside one gas block (the memory channels follow the lag values)
            first_memory = self.n_forcing_lags - len(self.memory_labels)
            self.ebm_index = first_memory + self.memory_labels.index("ebm")
            self.aer_index = first_memory + self.memory_labels.index("aer") if "aer" in self.memory_labels else None
            if self.aer_index is not None:
                if not (self.use_co2 and self.use_ch4):
                    raise ValueError("the 'aer' channel needs both the CO2 and the CH4 block")
                # with aerosol_target == "local" the model adds the channels to the local latents instead (see
                # HierarchicalLatentTSDCD.transition), so no strength is created here and z2 does not get them
                if aerosol_target == "global":
                    self.aerosol_scale = nn.Parameter(torch.zeros(d * d_z, 2))  # one strength per aerosol map
        if forcing_response == "physics":
            if (self.use_co2 and not physics_co2) or (self.use_ch4 and not physics_ch4):
                raise ValueError(
                    "forcing_response='physics' needs physics_co2 / physics_ch4 = [mean, std, pre-industrial]"
                )
            self.register_buffer("co2_stats", torch.tensor(physics_co2 or [0.0, 1.0, 1.0], dtype=torch.float32))
            self.register_buffer("ch4_stats", torch.tensor(physics_ch4 or [0.0, 1.0, 1.0], dtype=torch.float32))
            n_out_ = d * d_z
            self.forcing_scale = nn.Parameter(torch.full((n_out_, 2), 0.5))  # a (CO2) and b (CH4) per output
        self.attention_dim = attention_dim
        self.use_gate = gate

        # token layout, oldest first inside each variable block
        self.token_labels: List[str] = [f"z2 t-{tau - j}" for j in range(tau)]
        self.n_z_tokens = tau
        if self.use_co2:
            self.token_labels += [f"CO2 {lab}" for lab in self._lag_labels()]
        if self.use_ch4:
            self.token_labels += [f"CH4 {lab}" for lab in self._lag_labels()]
        self.n_tokens = len(self.token_labels)
        self.variable_of_token = torch.tensor(
            [0] * tau
            + ([1] * self.n_forcing_lags if self.use_co2 else [])
            + ([2] * self.n_forcing_lags if self.use_ch4 else [])
        )

        n_out = d * d_z
        # scalar value -> embedding, one per variable kind (z2, CO2, CH4) so each keeps its own scale
        self.value_embed = nn.ModuleList(nn.Linear(1, attention_dim) for _ in range(3))
        self.pos_embed = nn.Parameter(torch.randn(self.n_tokens, attention_dim) * 0.1)
        self.key = nn.Linear(attention_dim, attention_dim, bias=False)
        self.value = nn.Linear(attention_dim, attention_dim, bias=False)
        self.query = nn.Parameter(torch.randn(n_out, attention_dim) * 0.1)
        self.head = nn.ModuleList(_mlp(num_layers, num_hidden, attention_dim, self.num_output) for _ in range(n_out))
        self.use_anchor = gate and gate_anchor
        if gate:
            # sigmoid(3) = 0.95: every edge open at the start, like PICABU's mask init
            self.gate_logits = nn.Parameter(torch.full((n_out, self.n_tokens), float(gate_init)))
            # anchor: the self-link token (z2 at t-1) keeps gate = 1 and is not penalised. Softmax is shift-invariant,
            # so without an anchor the L1 shrinks ALL gates together for free (run 11867039); cf. Mask2Cause's γI.
            anchor = torch.zeros(self.n_tokens, dtype=torch.bool)
            anchor[self.n_z_tokens - 1] = True
            self.register_buffer("anchor_mask", anchor)
        self.last_attention: Optional[torch.Tensor] = None  # (b, n_out, n_tokens) of the last forward pass
        self._attn_batch: List[Optional[torch.Tensor]] = [None] * n_out

    def _lag_labels(self) -> List[str]:
        if self.n_forcing_lags == len(FORCING_LAG_LABELS) + len(self.memory_labels):
            return list(FORCING_LAG_LABELS) + self.memory_labels
        return [f"lag{self.n_forcing_lags - 1 - j}" for j in range(self.n_forcing_lags)]

    # ------------------------------------------------------------------ gates
    def gate(self, sample: bool) -> torch.Tensor:
        """(n_out, n_tokens) in (0, 1); Gumbel-logistic noise when sampling (training)."""
        logits = self.gate_logits
        if sample:
            u = torch.rand_like(logits).clamp(1e-6, 1 - 1e-6)
            logits = logits + torch.log(u) - torch.log(1 - u)
        g = torch.sigmoid(logits)
        if self.use_anchor:
            g = torch.where(self.anchor_mask, torch.ones_like(g), g)
        return g

    def gate_penalty(self) -> torch.Tensor:
        """Mean gate value: an L1 edge penalty in [0, 1]; 0 when no gate."""
        if not self.use_gate:
            return torch.zeros((), device=self.logvar.device)
        g = torch.sigmoid(self.gate_logits)
        if self.use_anchor:
            g = g[:, ~self.anchor_mask]
        return g.mean()

    # ---------------------------------------------------------------- forward
    def tokens(self, z: torch.Tensor, y_co2: Optional[torch.Tensor], y_ch4: Optional[torch.Tensor]) -> torch.Tensor:
        """z: (b, tau, d_z, 1) history of ONE variable's global latents; y_*: (b, n_lags, 1).

        Returns (b, n_tokens, D).
        """
        b = z.size(0)
        # (b, tau, D); with d_z > 1 only the first global latent is tokenised (d_z_global = 1 is the tested case)
        parts = [self.value_embed[0](z.reshape(b, self.tau, -1)[:, :, :1])]
        if self.use_co2:
            parts.append(self.value_embed[1](y_co2.reshape(b, -1, 1)))
        if self.use_ch4:
            parts.append(self.value_embed[2](y_ch4.reshape(b, -1, 1)))
        tok = torch.cat(parts, dim=1)
        if tok.size(1) != self.n_tokens:
            raise ValueError(f"got {tok.size(1)} tokens, expected {self.n_tokens} ({self.token_labels})")
        return tok + self.pos_embed

    def forward(self, z, i, k, y_co2=None, y_ch4=None):
        """
        Mean of N(z2_t | tokens) for variable i, latent k.

        Same contract as TransitionModelGlobal.forward.
        """
        out_idx = i * self.d_z + k
        tok = self.tokens(z, y_co2 if self.use_co2 else None, y_ch4 if self.use_ch4 else None)  # (b, T, D)
        keys = self.key(tok)
        vals = self.value(tok)
        logits = keys @ self.query[out_idx] / math.sqrt(self.attention_dim)  # (b, T)
        if self.use_gate:
            g = self.gate(sample=self.training)[out_idx]  # (T,)
            logits = logits + torch.log(g + 1e-6)
        if self.forcing_response == "physics":
            return self._forward_physics(logits, vals, out_idx, y_co2, y_ch4)
        if self.forcing_response == "ebm":
            return self._forward_ebm(logits, vals, out_idx, y_co2, y_ch4)
        alpha = F.softmax(logits, dim=-1)  # (b, T): the implicit graph row for this output
        ctx = (alpha.unsqueeze(-1) * vals).sum(dim=1)  # (b, D)
        self._attn_batch[out_idx] = alpha.detach()
        if all(a is not None for a in self._attn_batch):
            self.last_attention = torch.stack(self._attn_batch, dim=1)  # (b, n_out, T)
        return self.head[out_idx](ctx)

    def aerosol_channels(self, y_co2, y_ch4):
        """The two "aer" values of this month, (b, 2): ocean response to the first and to the second aerosol map."""
        if self.aer_index is None:
            raise ValueError("no 'aer' channel in the global forcings (data_params.spatial_forcing_ebm is off)")
        b = y_co2.size(0)
        return torch.stack([y.reshape(b, -1)[:, self.aer_index] for y in (y_co2, y_ch4)], dim=1)

    def _forward_ebm(self, logits, vals, out_idx, y_co2, y_ch4):
        """
        Ocean-response term: a * (CO2 ebm channel + CH4 ebm channel), the loader's 3-layer ocean temperatures (K).

        With an "aer" channel also b1 * (aerosol channel of the CO2 block) + b2 * (aerosol channel of the CH4 block).
        """
        b = logits.size(0)
        nz = self.n_z_tokens
        alpha_z = F.softmax(logits[:, :nz], dim=-1)
        ctx = (alpha_z.unsqueeze(-1) * vals[:, :nz]).sum(dim=1)  # dynamics: z2 tokens only
        out = self.head[out_idx](ctx)
        term = torch.zeros(b, 1, device=logits.device, dtype=logits.dtype)
        alphas = [alpha_z]
        aerosol = torch.zeros(b, 1, device=logits.device, dtype=logits.dtype)
        for j, (use, y) in enumerate(((self.use_co2, y_co2), (self.use_ch4, y_ch4))):
            if not use:
                continue
            tok = y.reshape(b, -1)
            if self.ebm_per_gas:  # each gas with its own strength: forcing_scale[:, 0] = CO2, [:, 1] = CH4
                aerosol = aerosol + self.forcing_scale[out_idx, j] * tok[:, self.ebm_index : self.ebm_index + 1]
            else:
                term = term + tok[:, self.ebm_index : self.ebm_index + 1]
            one_hot = torch.zeros(b, tok.size(1), device=logits.device, dtype=logits.dtype)
            one_hot[:, self.ebm_index] = 1.0
            if self.aer_index is not None and self.aerosol_target == "global":
                aerosol = aerosol + self.aerosol_scale[out_idx, j] * tok[:, self.aer_index : self.aer_index + 1]
                one_hot[:, self.aer_index] = 1.0
            alphas.append(one_hot)  # readout: the gas groups read their ocean-response channels only
        out = out + self.forcing_scale[out_idx, 0] * term + aerosol
        self._attn_batch[out_idx] = torch.cat(alphas, dim=-1).detach()
        if all(a is not None for a in self._attn_batch):
            self.last_attention = torch.stack(self._attn_batch, dim=1)
        return out

    def _forward_physics(self, logits, vals, out_idx, y_co2, y_ch4):
        """Fixed-shape forcing term; the softmax runs separately inside each token group (z2, CO2, CH4)."""
        b = logits.size(0)
        nz = self.n_z_tokens
        groups = [(0, nz)]
        if self.use_co2:
            groups.append((nz, nz + self.n_forcing_lags))
        if self.use_ch4:
            start = nz + (self.n_forcing_lags if self.use_co2 else 0)
            groups.append((start, start + self.n_forcing_lags))
        alphas = [F.softmax(logits[:, lo:hi], dim=-1) for lo, hi in groups]
        if self.forcing_now:  # "physics_now": each gas reads this month's value only
            standard = self.n_forcing_lags == len(FORCING_LAG_LABELS) + len(self.memory_labels)
            now = len(FORCING_LAG_LABELS) - 1 if standard else self.n_forcing_lags - 1
            for g in range(1, len(alphas)):
                one_hot = torch.zeros_like(alphas[g])
                one_hot[:, now] = 1.0
                alphas[g] = one_hot
        ctx = (alphas[0].unsqueeze(-1) * vals[:, : groups[0][1]]).sum(dim=1)  # dynamics: z2 tokens only
        out = self.head[out_idx](ctx)
        k = 1
        if self.use_co2:
            m, sd, pi = self.co2_stats
            raw = (y_co2.reshape(b, -1) * sd + m).clamp(min=1e-3 * pi)
            term = (alphas[k] * torch.log(raw / pi)).sum(dim=1, keepdim=True)  # weighted ln(CO2 / CO2_PI)
            out = out + self.forcing_scale[out_idx, 0] * term
            k += 1
        if self.use_ch4:
            m, sd, pi = self.ch4_stats
            raw = (y_ch4.reshape(b, -1) * sd + m).clamp(min=1e-3 * pi)
            term = (alphas[k] * (torch.sqrt(raw / pi) - 1.0)).sum(dim=1, keepdim=True)  # weighted sqrt shape
            out = out + self.forcing_scale[out_idx, 1] * term
        alpha = torch.cat(alphas, dim=-1)  # readout: each group sums to 1 on its own
        self._attn_batch[out_idx] = alpha.detach()
        if all(a is not None for a in self._attn_batch):
            self.last_attention = torch.stack(self._attn_batch, dim=1)
        return out

    # ---------------------------------------------------------------- readout
    @torch.no_grad()
    def attention_matrix(self) -> Optional[torch.Tensor]:
        """Batch-mean attention of the last forward pass: (n_out, n_tokens). None before the first pass."""
        if self.last_attention is None:
            return None
        return self.last_attention.mean(dim=0).cpu()

    @torch.no_grad()
    def gate_matrix(self) -> Optional[torch.Tensor]:
        if not self.use_gate:
            return None
        return self.gate(sample=False).detach().cpu()
