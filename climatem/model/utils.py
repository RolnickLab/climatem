import numpy as np
import torch


class ALM:
    """Augmented Lagrangian Method To use the quadratic penalty method (e.g. for the acyclicity constraint), just
    ignore."""

    def __init__(
        self,
        mu_init: float,
        mu_mult_factor: float,
        omega_gamma: float,
        omega_mu: float,
        h_threshold: float,
        min_iter_convergence: int,
        dim_gamma=(1,),
        valid_freq: int = 100,
        mu_max: float = float("inf"),
    ):
        self.gamma = torch.zeros(*dim_gamma)
        self.delta_gamma = -np.inf
        self.mu = mu_init
        # Ceiling on the penalty coefficient. A constraint that cannot reach
        # h_threshold (e.g. an irreducible violation, or simply a hard problem) would
        # otherwise grow mu by mu_mult_factor indefinitely until the penalty gradient
        # overflows to inf -> NaN weights -> crash on the next forward. That is what
        # killed the SAVAR [9,5] runs at ~iter 11k. Capping mu keeps the constraint at
        # maximum pressure instead of diverging; it does NOT weaken enforcement.
        # DEFAULT inf == historical behaviour, so every pipeline that does not opt in
        # (via optim_params.alm_mu_max) is bit-identical to before.
        self.mu_max = mu_max
        self.min_iter_convergence = min_iter_convergence
        self.h_threshold = h_threshold
        self.omega_mu = omega_mu
        self.omega_gamma = omega_gamma
        self.mu_mult_factor = mu_mult_factor
        self.stop_crit_window = valid_freq  # This is actually the rate of update of the ALM
        self.constraint_violation = []
        self.has_converged = False
        self.dim_gamma = dim_gamma

    def _compute_delta_gamma(self, iteration: int, val_loss: list):
        # compute delta for gamma
        if iteration >= 2 * self.stop_crit_window and iteration % (2 * self.stop_crit_window) == 0:
            t0, t1 = val_loss[-2], val_loss[-1]

            # if the validation loss went up and down, do not update lagrangian and penalty coefficients.
            # if not (min(t0, t1) < t_half < max(t0, t1)):
            #     self.delta_gamma = -np.inf
            # else:
            self.delta_gamma = (t1 - t0) / self.stop_crit_window
        else:
            self.delta_gamma = -np.inf  # do not update gamma nor mu

    def update(self, iteration: int, h_list: list, val_loss: list):
        """
        Update the value of mu and gamma.

        Return True if it has converged.
        Args:
            iteration: number of training iterations completed
            h_list: list of the values of the constraint
            val_loss: list of validation loss
        """
        self.has_increased_mu = False

        if len(val_loss) >= 3:
            h = h_list[-1]
            if len(self.dim_gamma) > 1:
                # Convergence/mu-growth must use a NON-NEGATIVE norm of the matrix
                # constraint. torch.sum(h) is a SIGNED sum: for the orthogonality
                # constraint (W^T W - I), a collapsed decoder (column norms < 1) has
                # negative diagonal violations, so the signed sum goes negative and
                # trivially satisfies `h_scalar <= h_threshold` — the constraint then
                # switches off and latents can die undetected. Absolute value catches
                # under- and over-scaling alike. The Lagrange multiplier update below
                # still uses the signed h (correct for an equality constraint).
                #
                # SUM (not mean). A mean over the Gram cells is ~numel times looser
                # (106 cells at [9,5]) and let the constraint declare convergence with
                # max |off-diagonal| ~1.0 — i.e. the ortho ALM switched OFF while
                # decoder columns still overlapped heavily. Since non-negative +
                # orthogonal is what forces DISJOINT supports, that silently destroys
                # the single-parent property. Measured: mean-criterion run converged at
                # 3.8e-5 with max|G|=1.05; sum-criterion run stayed at 1.7e-3 and kept
                # enforcing (max|G|=0.45). Keep the sum.
                #
                # NOTE the [9,5] NaN crash was NOT a sum-vs-mean scaling problem (that
                # earlier diagnosis was wrong): a DEAD latent contributes an irreducible
                # |0 - 1| / ortho_normalization = 1/8100 = 1.23e-4 to the sum — exactly
                # the max|h|=1.23e-04 seen in the logs — which alone exceeds
                # h_threshold=1e-4, so convergence was unreachable and mu escalated
                # until the penalty gradient overflowed. The real fix was removing the
                # dead-latent trap (relu-at-decode -> projection); `mu_max` below now
                # bounds mu so a non-convergent constraint can never again reach NaN.
                h_scalar = torch.sum(torch.abs(h))
            else:
                h_scalar = h

            # check if QPM has converged
            if iteration > self.min_iter_convergence and h_scalar <= self.h_threshold:
                self.has_converged = True
            else:
                # update delta_gamma
                self._compute_delta_gamma(iteration, val_loss)

                # if we have found a stationary point of the augmented loss i.e. we found an approximate minimizer
                # PROBLEM : Val loss is just NLL here, not the augmented loss
                if self.delta_gamma > -abs(self.omega_gamma):
                    self.gamma += self.mu * h
                    self.constraint_violation.append(h_scalar)

                    # increase mu if the constraint has not sufficiently decreased
                    # since the last subproblem
                    if len(self.constraint_violation) >= 2:
                        if h_scalar > self.omega_mu * self.constraint_violation[-2]:
                            if self.mu < self.mu_max:
                                self.mu = min(self.mu * self.mu_mult_factor, self.mu_max)
                                self.has_increased_mu = True
