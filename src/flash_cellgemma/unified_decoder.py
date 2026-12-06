"""Unified Assay-Conditioned FiLM Hyper-Decoder with dual baseline/prior dispersion equivariance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class AssayCovariates:
    """Continuous assay physics covariates inferred directly from (x_ctrl, x_base) inputs."""

    log10_depth_S: float         # log10 effective library depth S_eff (Table M.4 or empirical sum expm1)
    log10_pseudobulk_k: float    # log10 pseudobulk cluster size k
    zero_fraction: float         # baseline dropout / sparsity fraction P(x_ctrl == 0)
    log_xbase_std: float         # log(std(x_ctrl))
    log_prior_shift_std: float   # log(std(x_base - x_ctrl)) - background perturbation dynamic range!
    cv_inv: float                # mean(x_ctrl) / std(x_ctrl)
    q95_over_std: float          # q95(x_ctrl) / std(x_ctrl)

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                self.log10_depth_S,
                self.log10_pseudobulk_k,
                self.zero_fraction,
                self.log_xbase_std,
                self.log_prior_shift_std,
                self.cv_inv,
                self.q95_over_std,
            ],
            dtype=np.float32,
        )

    @property
    def physical_scale(self) -> float:
        """Equivariant physical residual scale combining baseline spread and assay responsiveness."""
        sx = float(np.exp(self.log_xbase_std))
        sd = float(np.exp(self.log_prior_shift_std))
        return float((sx ** 0.55) * (sd ** 0.45))


def compute_assay_covariates_from_control(
    ctrl_expr: np.ndarray,
    pseudobulk_k: float = 3.0,
    known_depth_S: float | None = None,
    baseline_expr: np.ndarray | None = None,
) -> AssayCovariates:
    """Infer continuous assay covariates directly from unperturbed control and baseline prior vectors."""
    arr = np.asarray(ctrl_expr, dtype=np.float64)
    zero_frac = float(np.mean(arr <= 1e-8))
    has_neg = bool(np.any(arr < -1e-4))
    mean_val = float(np.mean(arr))
    std_val = max(float(np.std(arr)), 1e-3)
    q95_val = float(np.quantile(arr, 0.95))

    if baseline_expr is not None:
        prior_diff = np.asarray(baseline_expr, dtype=np.float64) - arr
        prior_std = max(float(np.std(prior_diff)), 5e-4)
    else:
        prior_std = max(0.03 * std_val, 1e-3)

    is_bulk = has_neg or (zero_frac < 0.05 and mean_val > 3.5)
    if known_depth_S is not None and not np.isnan(known_depth_S):
        log10_s = float(np.log10(max(known_depth_S, 1.0)))
    elif is_bulk:
        log10_s = float(np.clip(3.2 + 0.22 * mean_val, 3.0, 5.0))
    else:
        implied_s = float(np.sum(np.expm1(np.clip(arr, 0.0, 14.0))))
        log10_s = float(np.log10(max(implied_s, 10.0)))

    return AssayCovariates(
        log10_depth_S=log10_s,
        log10_pseudobulk_k=float(np.log10(max(pseudobulk_k, 1.0))),
        zero_fraction=zero_frac,
        log_xbase_std=float(np.log(std_val)),
        log_prior_shift_std=float(np.log(prior_std)),
        cv_inv=float(np.clip(mean_val / std_val, -3.0, 5.0)),
        q95_over_std=float(np.clip(q95_val / std_val, 0.0, 6.0)),
    )


def build_scale_invariant_gene_features(
    raw_feats_12d: np.ndarray,
    x_base: np.ndarray,
    cov: AssayCovariates,
    n_genes: int = 19881,
) -> np.ndarray:
    """Transform raw [is_up, rank, N_up, N_down, task_oh(8)] + x_base into dimensionless features."""
    is_up = raw_feats_12d[:, 0:1]
    signed_dir = 2.0 * is_up - 1.0
    rank = np.maximum(raw_feats_12d[:, 1:2], 0.0)
    n_up = np.maximum(raw_feats_12d[:, 2:3], 1.0)
    n_down = np.maximum(raw_feats_12d[:, 3:4], 1.0)
    task_oh = raw_feats_12d[:, 4:12]

    n_dir = is_up * n_up + (1.0 - is_up) * n_down
    rel_rank = np.clip(rank / np.maximum(n_dir, 1.0), 0.0, 5.0)
    log_rank = np.log1p(rank) / np.log1p(n_genes)
    log_nup_frac = np.log1p(n_up) / np.log1p(n_genes)
    log_ndown_frac = np.log1p(n_down) / np.log1p(n_genes)

    x_std = float(np.exp(cov.log_xbase_std))
    x_mean = float(cov.cv_inv * x_std)
    xb = x_base.reshape(-1, 1).astype(np.float32)
    xb_over_std = np.clip(xb / max(x_std, 1e-3), -5.0, 12.0)
    xb_z = np.clip((xb - x_mean) / max(x_std, 1e-3), -5.0, 10.0)
    xb_log = np.log1p(np.maximum(xb, 0.0))

    return np.hstack([
        signed_dir,
        rel_rank,
        np.exp(-2.0 * rel_rank),
        np.exp(-5.0 * rel_rank),
        log_rank,
        log_nup_frac,
        log_ndown_frac,
        xb_over_std,
        xb_z,
        xb_log,
        task_oh,
    ]).astype(np.float32)


def create_unified_assay_decoder(
    gene_feat_dim: int = 18,
    assay_cov_dim: int = 7,
    hidden_dims: Sequence[int] = (64, 64, 64),
    max_exp_arg: float = 88.0,
):
    """Instantiate Dual-Dispersion Equivariant FiLM UnifiedAssayDecoder."""
    import torch
    from torch import nn

    class _UnifiedAssayDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gene_feat_dim = gene_feat_dim
            self.assay_cov_dim = assay_cov_dim
            self.hidden_dims = tuple(hidden_dims)
            self.max_exp_arg = max_exp_arg

            total_film = 2 * sum(hidden_dims) + 1
            self.context_net = nn.Sequential(
                nn.Linear(assay_cov_dim, 32),
                nn.Tanh(),
                nn.Linear(32, total_film),
            )

            self.in_norm = nn.LayerNorm(gene_feat_dim)
            self.layers = nn.ModuleList()
            self.norms = nn.ModuleList()
            d_in = gene_feat_dim
            for h in hidden_dims:
                self.layers.append(nn.Linear(d_in, h))
                self.norms.append(nn.LayerNorm(h))
                d_in = h
            self.out_head = nn.Linear(d_in, 1)

        def forward(
            self,
            gene_features: torch.Tensor,
            assay_covariates_norm: torch.Tensor,
            control_expression: torch.Tensor,
            physical_scale: torch.Tensor,
        ) -> torch.Tensor:
            if assay_covariates_norm.dim() == 1:
                assay_covariates_norm = assay_covariates_norm.unsqueeze(0).expand(gene_features.shape[0], -1)
            if physical_scale.dim() == 0:
                physical_scale = physical_scale.view(1, 1).expand(gene_features.shape[0], 1)
            elif physical_scale.dim() == 1:
                physical_scale = physical_scale.view(-1, 1)

            cov_safe = torch.clamp(assay_covariates_norm, -2.5, 2.5)
            film_params = self.context_net(cov_safe)

            h = self.in_norm(gene_features)
            offset = 0
            for lin, ln, width in zip(self.layers, self.norms, self.hidden_dims):
                gamma = film_params[:, offset : offset + width]
                beta = film_params[:, offset + width : offset + 2 * width]
                offset += 2 * width
                h_next = ln(lin(h))
                h_mod = (1.0 + 0.35 * torch.tanh(gamma)) * h_next + 0.35 * torch.tanh(beta)
                h = torch.nn.functional.silu(h_mod) + (h if h.shape[-1] == width else 0.0)

            amp_mult = torch.exp(0.65 * torch.tanh(film_params[:, offset : offset + 1]))
            raw_shift = self.out_head(h) * physical_scale * amp_mult

            eps = 1e-6
            ctrl = control_expression.view(-1, 1)
            ctrl_pos = torch.clamp(ctrl, min=0.0) + eps
            exp_term = (raw_shift / ctrl_pos).clamp(min=-30.0, max=self.max_exp_arg)
            bounded_neg = ctrl_pos * (torch.exp(exp_term) - 1.0)
            return torch.where(raw_shift > 0.0, raw_shift, bounded_neg)

    return _UnifiedAssayDecoder()


class UnifiedAssayDecoder:
    """Wrapper with strict train-only covariate scaling and physical-scale-balanced loss."""

    def __init__(
        self,
        hidden_dims: Sequence[int] = (64, 64, 64),
        asymmetric_alpha: float = 1.0,
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
    ) -> None:
        self.hidden_dims = tuple(hidden_dims)
        self.asymmetric_alpha = asymmetric_alpha
        self.lr = lr
        self.weight_decay = weight_decay
        self.cov_mean_: np.ndarray | None = None
        self.cov_std_: np.ndarray | None = None
        self.feat_mean_: np.ndarray | None = None
        self.feat_std_: np.ndarray | None = None
        self.model_: object | None = None

    @staticmethod
    def _compute_phys_scale(assay_covariates: np.ndarray) -> np.ndarray:
        return np.exp(0.55 * assay_covariates[:, 3] + 0.45 * assay_covariates[:, 4]).astype(np.float32)

    def fit(
        self,
        gene_features: np.ndarray,
        assay_covariates: np.ndarray,
        control_expr: np.ndarray,
        target_deltas: np.ndarray,
        sample_weights: np.ndarray | None = None,
        use_unit_dispersion: bool = False,
        epochs: int = 35,
        batch_size: int = 8192,
        seed: int = 42,
        device: str = "cpu",
    ) -> list[float]:
        import torch

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        self.cov_mean_ = assay_covariates.mean(axis=0).astype(np.float32)
        self.cov_std_ = np.maximum(assay_covariates.std(axis=0), 1e-3).astype(np.float32)
        self.feat_mean_ = gene_features.mean(axis=0).astype(np.float32)
        self.feat_std_ = np.maximum(gene_features.std(axis=0), 1e-3).astype(np.float32)

        gf_norm = (gene_features - self.feat_mean_) / self.feat_std_
        cov_norm = (assay_covariates - self.cov_mean_) / self.cov_std_
        phys_vec = (
            np.ones(len(control_expr), dtype=np.float32)
            if use_unit_dispersion
            else self._compute_phys_scale(assay_covariates)
        )

        if sample_weights is None:
            sample_weights = 1.0 / np.maximum(phys_vec**2, 1e-5)
            sample_weights = (sample_weights / sample_weights.mean()).astype(np.float32)

        net = create_unified_assay_decoder(
            gene_feat_dim=gene_features.shape[1],
            assay_cov_dim=assay_covariates.shape[1],
            hidden_dims=self.hidden_dims,
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=self.lr * 0.05)

        n = len(target_deltas)
        gf_t = torch.tensor(gf_norm, dtype=torch.float32, device=device)
        cov_t = torch.tensor(cov_norm, dtype=torch.float32, device=device)
        ctrl_t = torch.tensor(control_expr, dtype=torch.float32, device=device)
        phys_t = torch.tensor(phys_vec, dtype=torch.float32, device=device)
        tgt_t = torch.tensor(target_deltas.reshape(-1, 1), dtype=torch.float32, device=device)
        sw_t = torch.tensor(sample_weights.reshape(-1, 1), dtype=torch.float32, device=device)

        losses: list[float] = []
        net.train()
        for _ in range(epochs):
            perm = rng.permutation(n)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                pred = net(gf_t[idx], cov_t[idx], ctrl_t[idx], phys_t[idx])
                y = tgt_t[idx]
                over = (torch.abs(pred) > torch.abs(y)).float()
                asym = 1.0 + (self.asymmetric_alpha - 1.0) * over
                loss = torch.mean(sw_t[idx] * asym * (pred - y) ** 2)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                ep_loss += float(loss.item())
                n_batches += 1
            sched.step()
            losses.append(ep_loss / max(n_batches, 1))

        net.eval()
        self.model_ = net
        return losses

    def predict(
        self,
        gene_features: np.ndarray,
        assay_covariates: np.ndarray,
        control_expr: np.ndarray,
        use_unit_dispersion: bool = False,
        device: str = "cpu",
    ) -> np.ndarray:
        import torch

        assert self.model_ is not None and self.feat_mean_ is not None and self.cov_mean_ is not None
        gf_norm = (gene_features - self.feat_mean_) / self.feat_std_
        cov_norm = (assay_covariates - self.cov_mean_) / self.cov_std_
        phys_vec = (
            np.ones(len(control_expr), dtype=np.float32)
            if use_unit_dispersion
            else self._compute_phys_scale(assay_covariates)
        )

        net = self.model_.to(device).eval()
        with torch.no_grad():
            pred = net(
                torch.tensor(gf_norm, dtype=torch.float32, device=device),
                torch.tensor(cov_norm, dtype=torch.float32, device=device),
                torch.tensor(control_expr, dtype=torch.float32, device=device),
                torch.tensor(phys_vec, dtype=torch.float32, device=device),
            )
        return pred.cpu().numpy().flatten().astype(np.float32)

    def count_trainable_parameters(self) -> int:
        """Return exact count of trainable scalar parameters in the fitted UnifiedAssayDecoder."""
        assert self.model_ is not None, "Model must be initialized/fit before counting parameters."
        return int(sum(p.numel() for p in self.model_.parameters() if p.requires_grad))


def count_module_parameters(module: object) -> int:
    """Return exact count of scalar parameters in any PyTorch nn.Module."""
    return int(sum(p.numel() for p in module.parameters()))
