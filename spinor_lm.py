"""PyTorch reproduction of 'From Non-Local Open Spinor Dynamics to the Looped Transformer'.

Implements:
  - Byte-native stride-4 UV front-end & strictly causal intra-patch output scribe (Sec. 10.2)
  - Conformal Spin+(D,1) Mobius integrator with safe rapidity ceiling v_tilde_max=0.40,
    axial Larmor half-steps, and commuting field-aligned gyroscopic precession (Sec. 3)
  - Overflow-free shifted Gilbert-damped eps-Loxo-Rel attention + Chiral SU(2) POVM
    Born-Lowdin 2x2 matrix Softmax with Remark 3's C^2 Pauli-radius ceiling (Sec. 5)
  - Chiral-Pair 2:1 GQA (k2=Jk1, v2=Jv1) vs Colinear 2:1 GQA (E6 vs E6_naive) (Sec. 5.3)
  - Fast Abelian damped-RoPE + NoPE doublet attention (E4) and standard RoPE control (E0)
  - Activation-Free Pure Bilinear FFN (E2) vs Two-State GLU (E1) vs SwiGLU (E0) (Sec. 6)
  - Prelude-Core-Coda weight-tied Floquet architecture + Huginn fixed-point training (Sec. 7.3)
  - Two-sided Kronecker MP-2S(p=1/2) optimizer with Moonlight RMS scaling, coupled
    Newton-Schulz inverse square root, Soft-Stiefel W_Q, W_2 norm floor, and SO(dh) retraction (Sec. 8)
  - FP64 spectral rank health diagnostics (r_eff, E_1%) and 15-doublet de-crushing probe (Sec. 10.2)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Basic geometric primitives
# ---------------------------------------------------------------------------
def apply_J(x: torch.Tensor) -> torch.Tensor:
    """Canonical block-diagonal complex structure J = bigoplus_r [[0, -1], [1, 0]]."""
    xp = x.reshape(*x.shape[:-1], -1, 2)
    return torch.stack((-xp[..., 1], xp[..., 0]), dim=-1).reshape_as(x)


def apply_2plane_rot(x: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor) -> torch.Tensor:
    """Rotate 2-planes (2r, 2r+1) by R2(theta) = [[cos, -sin], [sin, cos]]."""
    xp = x.reshape(*x.shape[:-1], -1, 2)
    x0, x1 = xp[..., 0], xp[..., 1]
    y0 = cos_t * x0 - sin_t * x1
    y1 = sin_t * x0 + cos_t * x1
    return torch.stack((y0, y1), dim=-1).reshape_as(x)


def rms_norm(x: torch.Tensor, weight: Optional[torch.Tensor] = None, eps: float = 1e-6) -> torch.Tensor:
    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = x * rms
    return y if weight is None else y * weight


def unit_sphere_project(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).sum(dim=-1, keepdim=True) + eps)


# ---------------------------------------------------------------------------
# Section 3: Conformal Spin+(D,1) Spherical Integrator (Mobius + Larmor + Gyro)
# ---------------------------------------------------------------------------
class SpinorVerticalStep(nn.Module):
    """Exact O(D) Conformal Spin+(D,1) step on S^{D-1} (or product (S^{dh-1})^H)."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        factorized_heads: bool = False,
        v_tilde_max: float = 0.40,
        use_larmor: bool = True,
        use_gyro: bool = True,
        anchored: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.factorized_heads = factorized_heads
        self.v_tilde_max = v_tilde_max
        self.use_larmor = use_larmor
        self.use_gyro = use_gyro
        self.anchored = anchored

        n_groups = n_heads if factorized_heads else 1
        # Learnable relaxation rate gamma > 0 via softplus (init ~ 0.25)
        self.gamma_raw = nn.Parameter(torch.full((n_groups,), -1.25))
        if use_gyro:
            self.omega_gyro = nn.Parameter(torch.zeros(n_groups))
        else:
            self.register_parameter("omega_gyro", None)
        if use_larmor:
            self.larmor_angles = nn.Parameter(torch.zeros(dim // 2))
        else:
            self.register_parameter("larmor_angles", None)
        if anchored:
            # Init lambda_anc ~ 0.15
            self.lambda_anc_raw = nn.Parameter(torch.full((n_groups,), -1.8))
        else:
            self.register_parameter("lambda_anc_raw", None)

    def _mobius_and_gyro(
        self,
        s_in: torch.Tensor,
        field: torch.Tensor,
        anchor: Optional[torch.Tensor],
        gamma: torch.Tensor,
        omega_g: Optional[torch.Tensor],
        lam_anc: Optional[torch.Tensor],
        dt: float = 1.0,
    ) -> torch.Tensor:
        # s_in, field: (..., d); gamma: (...) broadcastable
        orig_dtype = s_in.dtype
        s = s_in.float()
        f = field.float()
        if anchor is not None and lam_anc is not None:
            f = f + lam_anc.float().unsqueeze(-1) * anchor.float()

        # 1. Opening axial Larmor half-step
        if self.use_larmor and self.larmor_angles is not None:
            half_ang = (0.5 * dt) * self.larmor_angles.float()
            if self.factorized_heads:
                half_ang = half_ang.view(self.n_heads, self.head_dim // 2)
            c_l, s_l = torch.cos(half_ang), torch.sin(half_ang)
            s1 = apply_2plane_rot(s, c_l, s_l)
        else:
            s1 = s

        # 2. Commuting field-aligned gyroscopic Rodrigues-Cayley precession (Eq. 3.6)
        f2 = f.pow(2).sum(dim=-1, keepdim=True)
        eps2 = 1e-6
        if self.use_gyro and omega_g is not None:
            inv_denom = torch.rsqrt(f2 + eps2)
            Jf = apply_J(f)

            def apply_Om(v: torch.Tensor) -> torch.Tensor:
                Jv = apply_J(v)
                f_dot_v = (f * v).sum(dim=-1, keepdim=True)
                Jf_dot_v = (Jf * v).sum(dim=-1, keepdim=True)
                return (f2 * Jv + f * Jf_dot_v - Jf * f_dot_v) * inv_denom

            c_om = 0.5 * dt * omega_g.float().unsqueeze(-1)
            w1 = c_om * apply_Om(s1)
            w2 = c_om * apply_Om(w1)
            r2 = (c_om * c_om) * (f2 * f2) / (f2 + eps2)
            s_gyro = s1 + (2.0 / (1.0 + r2)) * (w1 + w2)
        else:
            s_gyro = s1

        # 3. Conformal Spin+(D,1) Mobius boost in normalized rapidity form (Sec. 3.3)
        f_norm = torch.sqrt(f2 + 1e-12)
        v_max = self.v_tilde_max
        g_eff = gamma.float().unsqueeze(-1) * dt
        scale = (v_max * torch.tanh(g_eff * f_norm / (2.0 * v_max))) / f_norm
        p_tilde = scale * f

        pt2 = p_tilde.pow(2).sum(dim=-1, keepdim=True)
        pts = (p_tilde * s_gyro).sum(dim=-1, keepdim=True)
        num = (1.0 - pt2) * s_gyro + 2.0 * (1.0 + pts) * p_tilde
        den = 1.0 + 2.0 * pts + pt2
        s_boost = num / den

        # 4. Closing axial Larmor half-step
        if self.use_larmor and self.larmor_angles is not None:
            s_out = apply_2plane_rot(s_boost, c_l, s_l)
        else:
            s_out = s_boost

        return s_out.to(orig_dtype)

    def forward(
        self,
        s_in: torch.Tensor,
        field: torch.Tensor,
        anchor: Optional[torch.Tensor] = None,
        gamma_override: Optional[torch.Tensor] = None,
        lam_anc_override: Optional[torch.Tensor] = None,
        dt: float = 1.0,
    ) -> torch.Tensor:
        gamma = F.softplus(self.gamma_raw if gamma_override is None else gamma_override)
        lam_anc = (
            F.softplus(self.lambda_anc_raw if lam_anc_override is None else lam_anc_override)
            if (self.anchored or lam_anc_override is not None)
            else None
        )
        if self.factorized_heads:
            B, M, D = s_in.shape
            s_h = s_in.view(B, M, self.n_heads, self.head_dim)
            f_h = field.view(B, M, self.n_heads, self.head_dim)
            a_h = anchor.view(B, M, self.n_heads, self.head_dim) if anchor is not None else None
            out = self._mobius_and_gyro(s_h, f_h, a_h, gamma, self.omega_gyro, lam_anc, dt=dt)
            return out.reshape(B, M, D)
        else:
            return self._mobius_and_gyro(s_in, field, anchor, gamma, self.omega_gyro, lam_anc, dt=dt)


# ---------------------------------------------------------------------------
# Section 5: Attention Variants
#   - Standard RoPE (E0)
#   - Abelian Damped-RoPE + NoPE doublets (E4 / E0_damped)
#   - Full eps-Loxo-Rel + Chiral SU(2) POVM Born-Lowdin 2x2 Matrix Softmax
#     supporting Full 1:1 KV (E1/E2), Chiral-Pair 2:1 GQA (E6), Colinear 2:1 GQA (E6_naive)
# ---------------------------------------------------------------------------
def build_rope_freqs(n_heads: int, head_dim: int, n_nope_heads: int = 0, theta_base: float = 10000.0, octave: bool = False) -> torch.Tensor:
    """Returns rotary frequency table of shape (n_heads, head_dim // 2)."""
    m = head_dim // 2
    base = theta_base ** (-2.0 * torch.arange(m, dtype=torch.float32) / head_dim)
    freqs = torch.zeros(n_heads, m, dtype=torch.float32)
    n_rot = n_heads - n_nope_heads
    for h in range(n_rot):
        if octave:
            d_idx = h // 2
            freqs[h] = (4.0 ** (-d_idx)) * base
        else:
            freqs[h] = base
    return freqs


class StandardRoPEAttention(nn.Module):
    """E0 (or E0_damped with passive ALiBi-like decay + NoPE heads)."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        damped: bool = False,
        n_nope_heads: int = 0,
        qk_norm: bool = True,
        theta_base: float = 10000.0,
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.damped = damped
        self.qk_norm = qk_norm

        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

        if qk_norm:
            self.q_norm_w = nn.Parameter(torch.ones(self.head_dim))
            self.k_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.register_buffer(
            "freqs", build_rope_freqs(n_heads, self.head_dim, n_nope_heads=n_nope_heads, theta_base=theta_base, octave=damped)
        )
        if damped:
            # Per-head isotropic passive decay Gamma_0,h >= 0
            init_decay = torch.linspace(-4.5, -2.5, n_heads)
            self.gamma0_raw = nn.Parameter(init_decay)
        else:
            self.register_parameter("gamma0_raw", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, M, D = x.shape
        q = self.wq(x).view(B, M, self.n_heads, self.head_dim)
        k = self.wk(x).view(B, M, self.n_heads, self.head_dim)
        v = self.wv(x).view(B, M, self.n_heads, self.head_dim)
        if self.qk_norm:
            q = rms_norm(q, self.q_norm_w)
            k = rms_norm(k, self.k_norm_w)

        pos = torch.arange(M, device=x.device, dtype=torch.float32)
        ang = torch.einsum("m,hr->mhr", pos, self.freqs)  # (M, H, dh/2)
        cos_a = torch.cos(ang).unsqueeze(0).to(q.dtype)
        sin_a = torch.sin(ang).unsqueeze(0).to(q.dtype)
        q = apply_2plane_rot(q, cos_a, sin_a).transpose(1, 2)  # (B, H, M, dh)
        k = apply_2plane_rot(k, cos_a, sin_a).transpose(1, 2)
        v = v.transpose(1, 2)

        if not self.damped:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # Passive causal bias -Gamma_0,h * (tau_i - tau_j)
            lag = pos[:, None] - pos[None, :]  # (M, M)
            gamma0 = F.softplus(self.gamma0_raw).view(1, self.n_heads, 1, 1)
            bias = -gamma0 * lag.clamp_min(0.0).view(1, 1, M, M)
            mask = torch.triu(torch.ones(M, M, device=x.device, dtype=torch.bool), diagonal=1)
            bias = bias.masked_fill(mask.view(1, 1, M, M), float("-inf"))
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))

        return self.wo(out.transpose(1, 2).contiguous().view(B, M, D))


class AbelianDampedRoPEAttention(nn.Module):
    """Fast Abelian damped-RoPE specialization (E4) on unit-sphere Q/K with Haar beta_h."""

    def __init__(self, dim: int, n_heads: int, n_nope_heads: int = 2, theta_base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

        self.beta_raw = nn.Parameter(torch.full((n_heads,), 0.5413))  # softplus(0.5413) ~ 1.0 -> beta = sqrt(dh)
        self.gamma0_raw = nn.Parameter(torch.linspace(-4.5, -2.5, n_heads))
        self.register_buffer(
            "freqs", build_rope_freqs(n_heads, self.head_dim, n_nope_heads=n_nope_heads, theta_base=theta_base, octave=True)
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        B, M, D = s.shape
        q = unit_sphere_project(self.wq(s).view(B, M, self.n_heads, self.head_dim))
        k = unit_sphere_project(self.wk(s).view(B, M, self.n_heads, self.head_dim))
        v = self.wv(s).view(B, M, self.n_heads, self.head_dim)

        pos = torch.arange(M, device=s.device, dtype=torch.float32)
        ang = torch.einsum("m,hr->mhr", pos, self.freqs)
        cos_a, sin_a = torch.cos(ang).unsqueeze(0).to(q.dtype), torch.sin(ang).unsqueeze(0).to(q.dtype)
        q = apply_2plane_rot(q, cos_a, sin_a).transpose(1, 2)  # (B, H, M, dh)
        k = apply_2plane_rot(k, cos_a, sin_a).transpose(1, 2)
        v = v.transpose(1, 2)

        beta = math.sqrt(self.head_dim) * F.softplus(self.beta_raw).view(1, self.n_heads, 1, 1)
        gamma0 = F.softplus(self.gamma0_raw).view(1, self.n_heads, 1, 1)
        lag = pos[:, None] - pos[None, :]
        bias = -gamma0 * lag.clamp_min(0.0).view(1, 1, M, M)
        mask = torch.triu(torch.ones(M, M, device=s.device, dtype=torch.bool), diagonal=1)
        bias = bias.masked_fill(mask.view(1, 1, M, M), float("-inf"))

        # Scale q by beta * sqrt(dh) so SDPA's 1/sqrt(dh) gives exact beta * (q^T k)
        q_scaled = q * (beta * math.sqrt(self.head_dim)).to(q.dtype)
        out = F.scaled_dot_product_attention(q_scaled, k, v, attn_mask=bias.to(q.dtype))
        return self.wo(out.transpose(1, 2).contiguous().view(B, M, D))


class ChiralSU2POVMAttention(nn.Module):
    """Full eps-Loxo-Rel + Chiral SU(2) POVM Born-Lowdin 2x2 Matrix Softmax (Sec. 5.2-5.3).

    Supports:
      - gqa_mode="none": independent 6-KV heads (E1/E2)
      - gqa_mode="chiral": Chiral-Pair 2:1 GQA k2 = J k1, v2 = J v1 (E6)
      - gqa_mode="naive": Colinear 2:1 GQA k2 = k1, v2 = v1 (E6_naive)
    Includes Remark 3's C^2 Pauli-radius ceiling (R0=3.0, W=1.0, Rmax=4.0).
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_nope_heads: int = 2,
        gqa_mode: str = "none",
        theta_base: float = 10000.0,
        eps_rel_sq: float = 1e-4,
        pauli_r0: float = 3.0,
        pauli_w: float = 1.0,
    ):
        super().__init__()
        assert n_heads % 2 == 0
        self.dim = dim
        self.n_heads = n_heads
        self.n_doublets = n_heads // 2
        self.head_dim = dim // n_heads
        self.m_planes = self.head_dim // 2
        self.gqa_mode = gqa_mode
        self.eps_rel_sq = eps_rel_sq
        self.pauli_r0 = pauli_r0
        self.pauli_w = pauli_w

        kv_heads = self.n_doublets if gqa_mode in ("chiral", "naive") else n_heads
        self.kv_heads = kv_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

        # Learnable Haar inverse temperatures beta_h = sqrt(dh) * softplus(beta_raw)
        self.beta_raw = nn.Parameter(torch.full((n_heads,), 0.5413))
        # Doublet couplings (kappa_x, kappa_y) per doublet
        self.kappa_x = nn.Parameter(torch.full((self.n_doublets,), 0.05))
        self.kappa_y = nn.Parameter(torch.full((self.n_doublets,), 0.05))

        # Structurally passive 32-plane Gilbert-damped spectrum (Eq. 5.8)
        # In 2:1 GQA, shared per doublet; in full KV, per head
        self.gamma0_raw = nn.Parameter(torch.full((kv_heads,), -4.0))
        self.alpha_g_raw = nn.Parameter(torch.full((kv_heads,), -4.5))
        self.delta_raw = nn.Parameter(torch.full((kv_heads, self.m_planes), -4.5))

        freqs = build_rope_freqs(n_heads, self.head_dim, n_nope_heads=n_nope_heads, theta_base=theta_base, octave=True)
        self.register_buffer("freqs", freqs)  # (H, m_planes)
        self.last_probe: Optional[Dict[str, float]] = None

    def _compute_decay_spectrum(self) -> torch.Tensor:
        """Returns lambda_{h,r} >= 0 of shape (n_heads, m_planes)."""
        g0 = F.softplus(self.gamma0_raw).unsqueeze(-1)  # (kv_h, 1)
        ag = F.softplus(self.alpha_g_raw).unsqueeze(-1)  # (kv_h, 1)
        dl = F.softplus(self.delta_raw)  # (kv_h, m)
        if self.kv_heads == self.n_doublets:
            # Shared doublet rotary ladder freqs[0::2]
            om = self.freqs[0::2]
            lam_d = g0 + 2.0 * ag * om + dl  # (n_doublets, m)
            return lam_d.repeat_interleave(2, dim=0)
        return g0 + 2.0 * ag * self.freqs + dl

    def _apply_pauli_cap(self, hx: torch.Tensor, hy: torch.Tensor, hz: torch.Tensor):
        r = torch.sqrt(hx * hx + hy * hy + hz * hz + 1e-12)
        R0, W = self.pauli_r0, self.pauli_w
        over = (r - R0).clamp_min(0.0)
        r_capped = torch.where(r <= R0, r, R0 + W * torch.tanh(over / W))
        scale = r_capped / r
        return hx * scale, hy * scale, hz * scale, r_capped

    def forward(self, s: torch.Tensor, record_probe: bool = False) -> torch.Tensor:
        B, M, D = s.shape
        H, dh, m = self.n_heads, self.head_dim, self.m_planes
        nd = self.n_doublets
        orig_dtype = s.dtype

        q = unit_sphere_project(self.wq(s).float().view(B, M, H, dh))
        k_base = unit_sphere_project(self.wk(s).float().view(B, M, self.kv_heads, dh))
        v_base = self.wv(s).float().view(B, M, self.kv_heads, dh)

        # Build paired (h1, h2) keys and values
        if self.gqa_mode == "chiral":
            k1 = k_base  # (B, M, nd, dh)
            k2 = apply_J(k_base)
            k = torch.stack([k1, k2], dim=3).view(B, M, H, dh)
            v1 = v_base
            v2 = apply_J(v_base)
            v = torch.stack([v1, v2], dim=3).view(B, M, H, dh)
        elif self.gqa_mode == "naive":
            k = k_base.repeat_interleave(2, dim=2)
            v = v_base.repeat_interleave(2, dim=2)
        else:
            k = k_base
            v = v_base

        # RoPE rotation on q and k (since R2(-Omega*(i-j)) = R2(Omega*i)^T R2(Omega*j))
        pos = torch.arange(M, device=s.device, dtype=torch.float32)
        ang = torch.einsum("m,hr->mhr", pos, self.freqs)  # (M, H, m)
        cos_a, sin_a = torch.cos(ang).unsqueeze(0), torch.sin(ang).unsqueeze(0)
        q_rot = apply_2plane_rot(q, cos_a, sin_a)  # (B, M, H, dh)
        k_rot = apply_2plane_rot(k, cos_a, sin_a)

        # Overflow-free shifted Gilbert-damped Loxo-Rel survival & damped inner products
        lam = self._compute_decay_spectrum()  # (H, m) >= 0
        lam_min = lam.min(dim=-1, keepdim=True).values  # (H, 1)
        dlam = lam - lam_min  # (H, m) >= 0

        lag = (pos[:, None] - pos[None, :]).clamp_min(0.0)  # (M, M)
        causal_mask = torch.triu(torch.ones(M, M, device=s.device, dtype=torch.bool), diagonal=1)

        # Key 2-plane energies: (B, M, H, m)
        k_pairs = k_rot.view(B, M, H, m, 2)
        q_pairs = q_rot.view(B, M, H, m, 2)
        k_e = k_pairs.pow(2).sum(dim=-1)  # sums to 1 over m
        p_j = (k_e + self.eps_rel_sq / m) / (1.0 + self.eps_rel_sq)  # (B, M, H, m)

        # exp(-dlam * lag): (H, M, M, m) -> keep compact via einsum
        exp_full = torch.exp(-lag.view(1, M, M, 1) * dlam.view(H, 1, 1, m))  # (H, M, M, m)
        exp_half = torch.exp(-0.5 * lag.view(1, M, M, 1) * dlam.view(H, 1, 1, m))

        # K_tilde[b, h, i, j] = sum_r p_j[b, j, h, r] * exp(-dlam[h, r] * lag[i, j])
        K_tilde = torch.einsum("bjhr,hijr->bhij", p_j, exp_full).clamp_min(1e-7)  # (B, H, M, M)
        inv_sqrt_Kt = torch.rsqrt(K_tilde)
        log_K = -lam_min.view(1, H, 1, 1) * lag.view(1, 1, M, M) + torch.log(K_tilde)

        # Split into doublets d = 0..nd-1 -> h1 = 2d, h2 = 2d+1
        # Compute 4 pairwise alignment scores (s11, s22, c12, c21) using shared exp_half
        q1p = q_pairs[:, :, 0::2]  # (B, M, nd, m, 2)
        q2p = q_pairs[:, :, 1::2]
        k1p = k_pairs[:, :, 0::2]
        k2p = k_pairs[:, :, 1::2]
        eh1 = exp_half[0::2]  # (nd, M, M, m)
        eh2 = exp_half[1::2]

        # Per-plane dot products: (B, nd, M, M, m) -> contract with exp_half
        # Fast form: dot_r[b, d, i, j, r] = sum_c q[b,i,d,r,c]*k[b,j,d,r,c]
        s11 = torch.einsum("bidrc,bjdrc,dijr->bdij", q1p, k1p, eh1) * inv_sqrt_Kt[:, 0::2]
        s22 = torch.einsum("bidrc,bjdrc,dijr->bdij", q2p, k2p, eh2) * inv_sqrt_Kt[:, 1::2]
        c12 = torch.einsum("bidrc,bjdrc,dijr->bdij", q1p, k2p, eh2) * inv_sqrt_Kt[:, 1::2]
        c21 = torch.einsum("bidrc,bjdrc,dijr->bdij", q2p, k1p, eh1) * inv_sqrt_Kt[:, 0::2]

        beta = math.sqrt(dh) * F.softplus(self.beta_raw)
        b1 = beta[0::2].view(1, nd, 1, 1)
        b2 = beta[1::2].view(1, nd, 1, 1)
        b_geo = torch.sqrt(b1 * b2)

        l11 = b1 * s11
        l22 = b2 * s22
        kx = self.kappa_x.view(1, nd, 1, 1)
        ky = self.kappa_y.view(1, nd, 1, 1)
        hx = 0.5 * b_geo * kx * (c12 + c21)
        hy = 0.5 * b_geo * ky * (c12 - c21)
        h0 = 0.5 * (l11 + l22)
        hz = 0.5 * (l11 - l22)

        # Remark 3: C^2 Pauli-radius ceiling
        hx_c, hy_c, hz_c, rh = self._apply_pauli_cap(hx, hy, hz)

        # Closed-form 2x2 Hermitian matrix exponential exp(H_ij - m_i I)
        # Eigenvalues of H_ij are h0 +/- rh; combine with log_K1, log_K2 for shift stability
        lk1 = log_K[:, 0::2]
        lk2 = log_K[:, 1::2]
        max_score = h0 + rh + torch.maximum(lk1, lk2)
        max_score = max_score.masked_fill(causal_mask.view(1, 1, M, M), float("-inf"))
        m_i = max_score.max(dim=-1, keepdim=True).values  # (B, nd, M, 1)

        # exp(H_ij - m_i I) = exp(h0 - m_i) * (cosh(rh) I + (sinh(rh)/rh) (hx s1 + hy s2 + hz s3))
        e_h0 = torch.exp((h0 - m_i).masked_fill(causal_mask.view(1, 1, M, M), float("-inf")))
        # sinh(rh)/rh with smooth series near 0
        sinhc = torch.where(rh > 1e-4, torch.sinh(rh) / rh, 1.0 + (rh * rh) / 6.0)
        ch = torch.cosh(rh)

        # Congruence W_ij = K_ij^{1/2} exp(H_ij - m_i I) K_ij^{1/2}
        # Note K1^{1/2} = exp(0.5 * lk1), etc.
        sk1 = torch.exp(0.5 * lk1)
        sk2 = torch.exp(0.5 * lk2)
        k1 = sk1 * sk1
        k2 = sk2 * sk2
        sk12 = sk1 * sk2

        # Zero out future positions strictly
        valid = (~causal_mask).float().view(1, 1, M, M)
        w11 = valid * k1 * e_h0 * (ch + sinhc * hz_c)
        w22 = valid * k2 * e_h0 * (ch - sinhc * hz_c)
        w12_re = valid * sk12 * e_h0 * (sinhc * hx_c)
        w12_im = valid * sk12 * e_h0 * (-sinhc * hy_c)

        # Row partition matrix Z_i = sum_{j<=i} W_ij in FP64 for exact conditioning (Remark 3)
        z11 = w11.double().sum(dim=-1)  # (B, nd, M)
        z22 = w22.double().sum(dim=-1)
        z12_re = w12_re.double().sum(dim=-1)
        z12_im = w12_im.double().sum(dim=-1)

        det_z = (z11 * z22 - (z12_re * z12_re + z12_im * z12_im)).clamp_min(1e-30)
        d_i = torch.sqrt(det_z)
        s_i = torch.sqrt((z11 + z22 + 2.0 * d_i).clamp_min(1e-30))
        inv_ds = 1.0 / (d_i * s_i)

        # S = Z^{-1/2} (Hermitian): s11, s22 real; s12 = s12_re + i s12_im
        S11 = ((z22 + d_i) * inv_ds).float().unsqueeze(-1)
        S22 = ((z11 + d_i) * inv_ds).float().unsqueeze(-1)
        S12_re = (-z12_re * inv_ds).float().unsqueeze(-1)
        S12_im = (-z12_im * inv_ds).float().unsqueeze(-1)

        # Compute A_ij = S W_ij S (Hermitian 2x2):
        # First T = S W:
        # T11 = S11 w11 + S12 w12*
        # T12 = S11 w12 + S12 w22
        # T21 = S12* w11 + S22 w12*
        # T22 = S12* w12 + S22 w22
        T11_re = S11 * w11 + S12_re * w12_re + S12_im * w12_im
        T11_im = -S12_re * w12_im + S12_im * w12_re
        T12_re = S11 * w12_re + S12_re * w22
        T12_im = S11 * w12_im + S12_im * w22
        T21_re = S12_re * w11 + S22 * w12_re
        T21_im = -S12_im * w11 - S22 * w12_im
        T22_re = S12_re * w12_re + S12_im * w12_im + S22 * w22
        T22_im = S12_re * w12_im - S12_im * w12_re

        # A = T S (a11, a22 real; a12 = a12_re + i a12_im):
        a11 = T11_re * S11 + T12_re * S12_re + T12_im * S12_im
        a22 = T21_re * S12_re - T21_im * S12_im + T22_re * S22
        a12_re = T11_re * S12_re - T11_im * S12_im + T12_re * S22
        a12_im = T11_re * S12_im + T11_im * S12_re + T12_im * S22

        if record_probe:
            with torch.no_grad():
                m_flat = (~causal_mask).view(1, 1, M, M).expand(B, nd, M, M)
                hy_v = hy[m_flat]
                hz_v = hz[m_flat]
                hy_c0 = hy_v - hy_v.mean()
                hz_c0 = hz_v - hz_v.mean()
                corr = (hy_c0 * hz_c0).sum() / (torch.sqrt(hy_c0.pow(2).sum() * hz_c0.pow(2).sum()) + 1e-12)
                povm_err = torch.maximum(
                    (a11.sum(dim=-1) - 1.0).abs().max(),
                    torch.maximum((a22.sum(dim=-1) - 1.0).abs().max(), torch.hypot(a12_re.sum(dim=-1), a12_im.sum(dim=-1)).max()),
                )
                self.last_probe = {
                    "abs_r_hy_hz": float(corr.abs().item()),
                    "mean_abs_hy": float(hy_v.abs().mean().item()),
                    "mean_abs_im_a12": float(a12_im[m_flat].abs().mean().item()),
                    "mean_kappa_x": float(self.kappa_x.mean().item()),
                    "mean_kappa_y": float(self.kappa_y.mean().item()),
                    "max_povm_err": float(povm_err.item()),
                }

        # Doublet value synthesis (Eq. 5.11):
        # o_{i,h1} = sum_j (a11 v1 + Re(a12) v2 + Im(a12) J v2)
        # o_{i,h2} = sum_j (Re(a12) v1 - Im(a12) J v1 + a22 v2)
        v1 = v[:, :, 0::2].transpose(1, 2)  # (B, nd, M, dh)
        v2 = v[:, :, 1::2].transpose(1, 2)
        Jv1 = apply_J(v1)
        Jv2 = apply_J(v2)

        o1 = torch.matmul(a11, v1) + torch.matmul(a12_re, v2) + torch.matmul(a12_im, Jv2)
        o2 = torch.matmul(a12_re, v1) - torch.matmul(a12_im, Jv1) + torch.matmul(a22, v2)

        out = torch.stack([o1, o2], dim=2).view(B, H, M, dh).transpose(1, 2).contiguous().view(B, M, D)
        return self.wo(out.to(orig_dtype))


# ---------------------------------------------------------------------------
# Section 6: Local FFN Variants (SwiGLU, Two-State GLU, Activation-Free Pure Bilinear)
# ---------------------------------------------------------------------------
class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(dim, d_ff, bias=False)
        self.wg = nn.Linear(dim, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.w1(x) * F.silu(self.wg(x)))


class TwoStateGLUFFN(nn.Module):
    """Bias-free Two-State open spin-1/2 GLU (Eq. 6.4) with learnable beta_ch,c."""

    def __init__(self, dim: int, d_ff: int):
        super().__init__()
        self.dim = dim
        self.kappa = math.sqrt(dim)
        self.w1 = nn.Linear(dim, d_ff, bias=False)
        self.wg = nn.Linear(dim, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, dim, bias=False)
        self.beta_ch_raw = nn.Parameter(torch.full((d_ff,), 0.5413))  # softplus ~ 1.0

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        x = self.kappa * s
        h = self.w1(x)
        g = self.wg(x)
        beta = F.softplus(self.beta_ch_raw).to(s.dtype)
        return self.w2(h * torch.sigmoid(beta * g)) / self.kappa


class PureBilinearFFN(nn.Module):
    """Activation-Free Pure Bilinear local field on S^{D-1} (Eq. 6.6).

    Zero pointwise nonlinearities (no sigmoid, SiLU, GELU, or ReLU).
    """

    def __init__(self, dim: int, d_ff: int):
        super().__init__()
        self.dim = dim
        self.kappa = math.sqrt(dim)
        self.w_lin = nn.Linear(dim, dim, bias=False)
        self.w1 = nn.Linear(dim, d_ff, bias=False)
        self.wg = nn.Linear(dim, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, dim, bias=False)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        x = self.kappa * s
        quad = self.w2(self.wg(x) * self.w1(x)) * (0.5 / self.kappa)
        return self.w_lin(s) + quad


# ---------------------------------------------------------------------------
# Blocks: Standard Pre/Post RMSNorm (E0) vs LayerNorm-Free Spinor Block (E1-E6)
# ---------------------------------------------------------------------------
class StandardBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, d_ff: int, damped: bool = False, n_nope_heads: int = 0):
        super().__init__()
        self.norm1_pre = nn.Parameter(torch.ones(dim))
        self.norm1_post = nn.Parameter(torch.ones(dim))
        self.norm2_pre = nn.Parameter(torch.ones(dim))
        self.norm2_post = nn.Parameter(torch.ones(dim))
        self.attn = StandardRoPEAttention(dim, n_heads, damped=damped, n_nope_heads=n_nope_heads, qk_norm=True)
        self.ffn = SwiGLUFFN(dim, d_ff)

    def forward(self, x: torch.Tensor, anchor: Optional[torch.Tensor] = None, **kwargs) -> torch.Tensor:
        h = self.attn(rms_norm(x, self.norm1_pre))
        x = x + rms_norm(h, self.norm1_post)
        h2 = self.ffn(rms_norm(x, self.norm2_pre))
        x = x + rms_norm(h2, self.norm2_post)
        return x


class SpinorBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        d_ff: int,
        attn_kind: str = "abelian",  # "abelian", "povm", "povm_chiral_gqa", "povm_naive_gqa"
        ffn_kind: str = "bilinear",  # "bilinear", "glu"
        factorized_heads: bool = False,
        anchored: bool = True,
        n_nope_heads: int = 2,
        v_tilde_max: float = 0.40,
    ):
        super().__init__()
        if attn_kind == "abelian":
            self.attn = AbelianDampedRoPEAttention(dim, n_heads, n_nope_heads=n_nope_heads)
        elif attn_kind == "povm":
            self.attn = ChiralSU2POVMAttention(dim, n_heads, n_nope_heads=n_nope_heads, gqa_mode="none")
        elif attn_kind == "povm_chiral_gqa":
            self.attn = ChiralSU2POVMAttention(dim, n_heads, n_nope_heads=n_nope_heads, gqa_mode="chiral")
        elif attn_kind == "povm_naive_gqa":
            self.attn = ChiralSU2POVMAttention(dim, n_heads, n_nope_heads=n_nope_heads, gqa_mode="naive")
        else:
            raise ValueError(f"Unknown attn_kind: {attn_kind}")

        if ffn_kind == "bilinear":
            self.ffn = PureBilinearFFN(dim, d_ff)
        elif ffn_kind == "glu":
            self.ffn = TwoStateGLUFFN(dim, d_ff)
        else:
            raise ValueError(f"Unknown ffn_kind: {ffn_kind}")

        self.step_attn = SpinorVerticalStep(
            dim, n_heads, factorized_heads=factorized_heads, v_tilde_max=v_tilde_max, anchored=False
        )
        self.step_ffn = SpinorVerticalStep(
            dim, n_heads, factorized_heads=factorized_heads, v_tilde_max=v_tilde_max, anchored=anchored
        )

    def forward(
        self,
        s: torch.Tensor,
        anchor: Optional[torch.Tensor] = None,
        gamma_a_override: Optional[torch.Tensor] = None,
        gamma_m_override: Optional[torch.Tensor] = None,
        lam_anc_override: Optional[torch.Tensor] = None,
        record_probe: bool = False,
    ) -> torch.Tensor:
        if isinstance(self.attn, ChiralSU2POVMAttention):
            b_nl = self.attn(s, record_probe=record_probe)
        else:
            b_nl = self.attn(s)
        s = self.step_attn(s, b_nl, anchor=None, gamma_override=gamma_a_override)
        b_loc = self.ffn(s)
        s = self.step_ffn(s, b_loc, anchor=anchor, gamma_override=gamma_m_override, lam_anc_override=lam_anc_override)
        return s


# ---------------------------------------------------------------------------
# Complete Byte-Native Stride-4 Looped Architecture (Prelude-Core-Coda)
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    arm: str = "E2"  # E0, E0_damped, E1, E2, E2_huginn, E4, E6, E6_naive
    dim: int = 128
    n_heads: int = 4
    d_ff_base: int = 384  # Base FFN width for SwiGLU/GLU; Pure Bilinear auto-adjusts for exact 2D param parity
    d_byte: int = 64
    patch_size: int = 4
    n_core: int = 3
    R_train: int = 3
    huginn: bool = False
    r_pre_max: int = 5
    r_bptt: int = 2
    use_so_bridge: bool = True
    n_nope_heads: int = 2
    v_tilde_max: float = 0.40


class SpinorLoopLM(nn.Module):
    """Byte-native stride-4 Prelude-Core-Coda Looped LM matching Section 10.2."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D, H = cfg.dim, cfg.n_heads
        dh = D // H
        assert D % H == 0 and dh % 2 == 0
        self.dh = dh

        arm = cfg.arm
        self.is_spinor = arm != "E0" and arm != "E0_damped"
        self.huginn = cfg.huginn or arm.endswith("_huginn")
        self.factorized_heads = arm in ("E3", "E4_factorized")

        # Determine attention and FFN kinds and exact parameter-matched d_ff
        if arm in ("E0", "E0_damped"):
            d_ff = cfg.d_ff_base
            mk_block = lambda anchored: StandardBlock(
                D, H, d_ff, damped=(arm == "E0_damped"), n_nope_heads=(cfg.n_nope_heads if arm == "E0_damped" else 0)
            )
        else:
            if arm.startswith("E1"):
                attn_kind, ffn_kind = "povm", "glu"
                d_ff = cfg.d_ff_base
            elif arm.startswith("E2"):
                attn_kind, ffn_kind = "povm", "bilinear"
                # Exact 2D parameter parity: 3 * D * (d_ff_base - d_ff) == D^2 => delta = D // 3
                d_ff = cfg.d_ff_base - (D // 3)
            elif arm.startswith("E4"):
                attn_kind, ffn_kind = "abelian", "bilinear" if "bilin" in arm else "glu"
                d_ff = cfg.d_ff_base - (D // 3) if ffn_kind == "bilinear" else cfg.d_ff_base
            elif arm == "E6":
                attn_kind, ffn_kind = "povm_chiral_gqa", "bilinear"
                # Reinvest saved 2:1 GQA KV projection params (2 * (D/2) * D = D^2) back into FFN!
                # That cancels W_lin's D^2 exactly, bringing d_ff back to d_ff_base!
                d_ff = cfg.d_ff_base
            elif arm == "E6_naive":
                attn_kind, ffn_kind = "povm_naive_gqa", "bilinear"
                d_ff = cfg.d_ff_base
            else:
                raise ValueError(f"Unknown arm: {arm}")

            mk_block = lambda anchored: SpinorBlock(
                D,
                H,
                d_ff,
                attn_kind=attn_kind,
                ffn_kind=ffn_kind,
                factorized_heads=self.factorized_heads,
                anchored=anchored,
                n_nope_heads=cfg.n_nope_heads,
                v_tilde_max=cfg.v_tilde_max,
            )

        # UV byte-level stride-4 front-end (strictly causal)
        self.e_in = nn.Embedding(256, cfg.d_byte)
        self.conv_k = 5
        self.dw_conv = nn.Conv1d(cfg.d_byte, cfg.d_byte, kernel_size=self.conv_k, groups=cfg.d_byte, bias=True)
        self.w_in = nn.Linear(cfg.patch_size * cfg.d_byte, D, bias=False)

        # Prelude (untied), Core (n_core weight-tied blocks), Coda (untied)
        self.prelude = mk_block(False)
        self.core = nn.ModuleList([mk_block(True) for _ in range(cfg.n_core)])
        self.coda = mk_block(False)

        # Optional per-head isometric SO(dh) cycle bridge Q_cyc,h
        if self.is_spinor and cfg.use_so_bridge:
            eye = torch.eye(dh).unsqueeze(0).repeat(H, 1, 1)
            self.q_cyc = nn.Parameter(eye)
        else:
            self.register_parameter("q_cyc", None)

        # Untied per-cycle rate scalars ONLY for fixed-R non-Huginn training (Sec. 7.3)
        if self.is_spinor and not self.huginn:
            n_groups = H if self.factorized_heads else 1
            self.cycle_gamma_a = nn.Parameter(torch.full((cfg.R_train, cfg.n_core, n_groups), -1.25))
            self.cycle_gamma_m = nn.Parameter(torch.full((cfg.R_train, cfg.n_core, n_groups), -1.25))
            self.cycle_lam_anc = nn.Parameter(torch.full((cfg.R_train, cfg.n_core, n_groups), -1.8))
        else:
            self.register_parameter("cycle_gamma_a", None)
            self.register_parameter("cycle_gamma_m", None)
            self.register_parameter("cycle_lam_anc", None)

        # Strictly 1-byte-ahead causal UV output scribe (Sec. 10.2)
        self.s_bos = nn.Parameter(torch.randn(1, 1, D) * (1.0 / math.sqrt(D)))
        if not self.is_spinor:
            self.final_norm_w = nn.Parameter(torch.ones(D))
        else:
            self.register_parameter("final_norm_w", None)
        self.w_unpatch = nn.Linear(D, cfg.patch_size * cfg.d_byte, bias=False)
        # Strictly lower-triangular intra-patch byte feedback W_intra^{(k,j)} for j < k
        self.w_intra = nn.ModuleList(
            [nn.Linear(cfg.d_byte, cfg.d_byte, bias=False) for k in range(cfg.patch_size) for j in range(k)]
        )
        self.w_lm = nn.Linear(cfg.d_byte, 256, bias=False)

        self._init_weights()

    def _init_weights(self):
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                std = 1.0 / math.sqrt(m.in_features)
                nn.init.normal_(m.weight, mean=0.0, std=std)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _project_manifold(self, x: torch.Tensor) -> torch.Tensor:
        if not self.is_spinor:
            return x
        if self.factorized_heads:
            B, M, D = x.shape
            return unit_sphere_project(x.view(B, M, self.cfg.n_heads, self.dh)).reshape(B, M, D)
        return unit_sphere_project(x)

    def _apply_bridge(self, s: torch.Tensor) -> torch.Tensor:
        if self.q_cyc is None:
            return s
        B, M, D = s.shape
        sh = s.view(B, M, self.cfg.n_heads, self.dh)
        out = torch.einsum("hij,bmhj->bmhi", self.q_cyc.to(s.dtype), sh)
        return out.reshape(B, M, D)

    def _run_core_cycle(
        self,
        s: torch.Tensor,
        anchor: torch.Tensor,
        cycle_idx: int,
        collect_stages: Optional[List[torch.Tensor]] = None,
        record_probe: bool = False,
    ) -> torch.Tensor:
        if self.is_spinor and cycle_idx >= 1 and self.q_cyc is not None:
            s = self._apply_bridge(s)
        for b_idx, blk in enumerate(self.core):
            if self.cycle_gamma_a is not None:
                c_clamp = min(cycle_idx, self.cycle_gamma_a.shape[0] - 1)
                ga = self.cycle_gamma_a[c_clamp, b_idx]
                gm = self.cycle_gamma_m[c_clamp, b_idx]
                la = self.cycle_lam_anc[c_clamp, b_idx]
                s = blk(s, anchor=anchor, gamma_a_override=ga, gamma_m_override=gm, lam_anc_override=la, record_probe=record_probe)
            else:
                s = blk(s, anchor=anchor, record_probe=record_probe)
            if collect_stages is not None:
                collect_stages.append(s.detach())
        return s

    def forward(
        self,
        x_bytes: torch.Tensor,
        R_override: Optional[int] = None,
        collect_stages: bool = False,
        record_probe: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """x_bytes: (B, T) uint8/long where T is a multiple of patch_size=4."""
        B, T = x_bytes.shape
        P = self.cfg.patch_size
        assert T % P == 0
        M = T // P

        # Strictly causal byte front-end
        e = self.e_in(x_bytes.long())  # (B, T, d_byte)
        e_t = e.transpose(1, 2)  # (B, d_byte, T)
        e_pad = F.pad(e_t, (self.conv_k - 1, 0))
        e_conv = self.dw_conv(e_pad).transpose(1, 2)  # (B, T, d_byte)
        u = e_conv.reshape(B, M, P * self.cfg.d_byte)
        s0 = self._project_manifold(self.w_in(u))  # (B, M, D)

        stages: Optional[List[torch.Tensor]] = [] if collect_stages else None

        # Prelude
        s_pre = self.prelude(s0, anchor=None, record_probe=record_probe)
        if stages is not None:
            stages.append(s_pre.detach())

        # Anchor choice: Huginn uses post-prelude S_pre (Sec. 7.3(iii)); fixed-R uses S_0
        anchor = s_pre if self.huginn else s0

        # Recurrent core
        if self.training and self.huginn and R_override is None:
            r_pre = random.randint(0, self.cfg.r_pre_max)
            r_bptt = self.cfg.r_bptt
            s = s_pre
            if r_pre > 0:
                with torch.no_grad():
                    for r in range(r_pre):
                        s = self._run_core_cycle(s, anchor.detach(), r, collect_stages=stages, record_probe=False)
                s = s.detach()
            for r in range(r_bptt):
                s = self._run_core_cycle(s, anchor, r_pre + r, collect_stages=stages, record_probe=record_probe)
        else:
            R = self.cfg.R_train if R_override is None else R_override
            s = s_pre
            for r in range(R):
                s = self._run_core_cycle(s, anchor, r, collect_stages=stages, record_probe=record_probe)

        # Coda
        s_top = self.coda(s, anchor=None, record_probe=record_probe)
        if stages is not None:
            stages.append(s_top.detach())

        # Strictly 1-byte-ahead causal UV output scribe
        bos = self._project_manifold(self.s_bos.expand(B, 1, -1))
        s_prev = torch.cat([bos, s_top[:, :-1, :]], dim=1)  # patch m sees only bytes < 4m
        if self.final_norm_w is not None:
            s_prev = rms_norm(s_prev, self.final_norm_w)
        h_slots = self.w_unpatch(s_prev).view(B, M, P, self.cfg.d_byte)
        e_patches = e.view(B, M, P, self.cfg.d_byte)

        h_out = []
        idx = 0
        for k in range(P):
            hk = h_slots[:, :, k, :]
            for j in range(k):
                hk = hk + self.w_intra[idx](e_patches[:, :, j, :])
                idx += 1
            h_out.append(hk)
        h_all = torch.stack(h_out, dim=2).view(B, T, self.cfg.d_byte)
        logits = self.w_lm(h_all)  # (B, T, 256)
        return logits, stages

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def collect_chiral_probes(self) -> Dict[str, float]:
        probes = []
        for m in self.modules():
            if isinstance(m, ChiralSU2POVMAttention) and m.last_probe is not None:
                probes.append(m.last_probe)
        if not probes:
            return {}
        keys = probes[0].keys()
        return {k: sum(p[k] for p in probes) / len(probes) for k in keys}


# ---------------------------------------------------------------------------
# Section 8: Two-Sided Kronecker MP-2S(p=1/2) Optimizer + SO(dh) Retraction
# ---------------------------------------------------------------------------
@torch.no_grad()
def _coupled_ns_inv_sqrt(A: torch.Tensor, K_inv: int = 12) -> torch.Tensor:
    """Higham's coupled Newton-Schulz inverse square root in strict FP32 (Eq. 8.2)."""
    A32 = A.float()
    alpha = 0.5 * float(torch.linalg.matrix_norm(A32.double(), ord="fro").item())
    alpha = max(alpha, 1e-12)
    Y = A32 / alpha
    d = A32.shape[0]
    I = torch.eye(d, device=A32.device, dtype=torch.float32)
    Z = I.clone()
    for k in range(K_inv):
        T = 0.5 * (3.0 * I - Z @ Y)
        if k < K_inv - 1:
            Y = Y @ T
        Z = T @ Z
    return (0.5 * (Z + Z.T)) / math.sqrt(alpha)


@torch.no_grad()
def _polar5(X: torch.Tensor) -> torch.Tensor:
    """5-step Muon quintic Newton-Schulz polar factor (Eq. 8.3)."""
    X32 = X.float()
    transposed = X32.shape[0] > X32.shape[1]
    if transposed:
        X32 = X32.T
    I = torch.eye(X32.shape[0], device=X32.device, dtype=torch.float32)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(5):
        A = X32 @ X32.T
        X32 = (a * I + b * A + c * (A @ A)) @ X32
    return X32.T if transposed else X32


@torch.no_grad()
def _polar_ex(W: torch.Tensor) -> torch.Tensor:
    """Exact polar projection: 6 quintic + 4 cubic steps in FP32 (Sec. 8.3)."""
    X = W.float()
    nrm = torch.linalg.matrix_norm(X, ord="fro").clamp_min(1e-12)
    X = X / nrm
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    I = torch.eye(X.shape[0], device=X.device, dtype=torch.float32)
    for _ in range(6):
        A = X @ X.T
        X = (3.4445 * I - 4.7750 * A + 2.0315 * (A @ A)) @ X
    for _ in range(4):
        A = X @ X.T
        X = (1.875 * I - 1.25 * A + 0.375 * (A @ A)) @ X
    return X.T if transposed else X


class MP2SOptimizer:
    """Two-Sided Kronecker MP-2S(p=1/2) + Moonlight RMS scaling + guardrails (Sec. 8).

    Hooks 2D Linear layers inside blocks to collect empirical-Bayes (C_in, L_out) covariances,
    uses coupled Newton-Schulz inverse square root every 4 steps, Soft-Stiefel on W_Q only,
    W_2 channel-norm floor, Riemannian SO(dh) retraction on q_cyc, and decoupled AdamW on all
    remaining parameters.
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1.5e-3,
        c_rms: float = 0.45,
        wd: float = 0.01,
        mu: float = 0.95,
        beta_c: float = 0.92,
        lam_c: float = 0.10,
        refresh_every: int = 4,
        stiefel_rho0: float = 0.002,
        w2_floor: float = 0.05,
    ):
        self.model = model
        self.lr_max = lr
        self.lr = lr
        self.c_rms = c_rms
        self.wd = wd
        self.mu = mu
        self.beta_c = beta_c
        self.lam_c = lam_c
        self.refresh_every = refresh_every
        self.stiefel_rho0 = stiefel_rho0
        self.w2_floor = w2_floor
        self.step_count = 0

        self.mp2s_modules: Dict[str, nn.Linear] = {}
        self.mp2s_param_ids = set()
        self.so_params: List[nn.Parameter] = []
        self.adamw_params: List[nn.Parameter] = []

        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear):
                # Exclude byte readout & intra-patch feedback (Sec. 8.2: non-preconditioned)
                if any(tok in name for tok in ("w_lm", "w_intra")):
                    continue
                self.mp2s_modules[name] = mod
                self.mp2s_param_ids.add(id(mod.weight))

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if id(p) in self.mp2s_param_ids:
                continue
            elif name.endswith("q_cyc"):
                self.so_params.append(p)
            else:
                self.adamw_params.append(p)

        # Register hooks on MP-2S Linear layers
        self._cov_accum: Dict[str, Dict[str, torch.Tensor | int]] = {}
        self._state: Dict[str, Dict[str, torch.Tensor]] = {}
        self._hooks = []
        self._n_tok = 1

        for name, mod in self.mp2s_modules.items():
            d_in = mod.in_features
            d_out = mod.out_features
            dev = mod.weight.device
            self._state[name] = {
                "B": torch.zeros(d_in, d_out, device=dev, dtype=torch.float32),
                "C_ema": torch.zeros(d_in, d_in, device=dev, dtype=torch.float32),
                "L_ema": torch.zeros(d_out, d_out, device=dev, dtype=torch.float32),
                "P_L": torch.eye(d_in, device=dev, dtype=torch.float32),
                "P_R": torch.eye(d_out, device=dev, dtype=torch.float32),
            }
            self._cov_accum[name] = {"C": None, "L": None, "v_c": 0, "v_l": 0}

            def _fwd_hook(m, inp, out, _name=name):
                if not m.training:
                    return
                x = inp[0].detach().float().reshape(-1, m.in_features)
                n_site = max(x.shape[0], 1)
                c_raw = (x.T @ x) / float(n_site)
                acc = self._cov_accum[_name]
                acc["C"] = c_raw if acc["C"] is None else (acc["C"] + c_raw)
                acc["v_c"] += 1

            def _bwd_hook(m, grad_in, grad_out, _name=name):
                if not m.training or grad_out[0] is None:
                    return
                gy = grad_out[0].detach().float().reshape(-1, m.out_features)
                n_site = max(gy.shape[0], 1)
                # Cancel 1/N_tok mean-loss normalization inside G_Y (Eq. 8.1)
                scale = (float(self._n_tok) ** 2) / float(n_site)
                l_raw = (gy.T @ gy) * scale
                acc = self._cov_accum[_name]
                acc["L"] = l_raw if acc["L"] is None else (acc["L"] + l_raw)
                acc["v_l"] += 1

            self._hooks.append(mod.register_forward_hook(_fwd_hook))
            self._hooks.append(mod.register_full_backward_hook(_bwd_hook))

        self.so_mom = [torch.zeros_like(p, dtype=torch.float32) for p in self.so_params]
        self.adamw = torch.optim.AdamW(self.adamw_params, lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=wd)

    def set_n_tok(self, n_tok: int):
        self._n_tok = n_tok

    def set_lr(self, lr: float):
        self.lr = lr
        for pg in self.adamw.param_groups:
            pg["lr"] = lr

    def zero_grad(self):
        self.model.zero_grad(set_to_none=True)
        for acc in self._cov_accum.values():
            acc["C"] = None
            acc["L"] = None
            acc["v_c"] = 0
            acc["v_l"] = 0

    @torch.no_grad()
    def step(self, grad_clip: float = 1.0) -> float:
        # Global L2 gradient clipping (Sec. 8.1)
        all_p = [p for p in self.model.parameters() if p.grad is not None]
        sq_norm = sum(p.grad.detach().float().pow(2).sum().item() for p in all_p)
        g_norm = math.sqrt(sq_norm)
        s_g = min(1.0, grad_clip / (g_norm + 1e-12))
        if s_g < 1.0:
            for p in all_p:
                p.grad.mul_(s_g)

        self.step_count += 1
        t = self.step_count
        nu_t = 1.0 / (1.0 - self.beta_c ** t)
        refresh = ((t - 1) % self.refresh_every) == 0

        # 1. MP-2S(p=1/2) on 2D matrices (row-major W_rm = weight.T in R^{d_in x d_out})
        for name, mod in self.mp2s_modules.items():
            w = mod.weight
            if w.grad is None:
                continue
            st = self._state[name]
            acc = self._cov_accum[name]
            d_in, d_out = mod.in_features, mod.out_features

            if acc["C"] is not None and acc["v_c"] > 0:
                c_raw = acc["C"] / float(acc["v_c"])
                st["C_ema"].mul_(self.beta_c).add_(c_raw, alpha=1.0 - self.beta_c)
            if acc["L"] is not None and acc["v_l"] > 0:
                l_raw = (s_g * s_g) * (acc["L"] / float(acc["v_l"]))
                st["L_ema"].mul_(self.beta_c).add_(l_raw, alpha=1.0 - self.beta_c)

            if refresh:
                tau_c = max(nu_t * float(torch.trace(st["C_ema"]).item()) / d_in, 1e-24)
                tau_l = max(nu_t * float(torch.trace(st["L_ema"]).item()) / d_out, 1e-24)
                C_hat = (1.0 - self.lam_c) * (nu_t / tau_c) * st["C_ema"] + self.lam_c * torch.eye(
                    d_in, device=w.device, dtype=torch.float32
                )
                L_hat = (1.0 - self.lam_c) * (nu_t / tau_l) * st["L_ema"] + self.lam_c * torch.eye(
                    d_out, device=w.device, dtype=torch.float32
                )
                st["P_L"] = _coupled_ns_inv_sqrt(C_hat, K_inv=12)
                st["P_R"] = _coupled_ns_inv_sqrt(L_hat, K_inv=12)

            # Gradient in row-major (d_in, d_out)
            G_t = w.grad.detach().float().T
            B_buf = st["B"]
            B_buf.mul_(self.mu).add_(G_t)
            M_t = self.mu * B_buf + G_t

            P_L, P_R = st["P_L"], st["P_R"]
            PM = P_L @ M_t @ P_R
            X0 = PM / (torch.linalg.matrix_norm(PM, ord="fro") + 1e-7)
            Q_t = _polar5(X0)
            U_t = P_L @ Q_t @ P_R
            q_nrm = torch.linalg.matrix_norm(Q_t, ord="fro")
            u_nrm = torch.linalg.matrix_norm(U_t, ord="fro")
            U_hat = (q_nrm / (u_nrm + 1e-7)) * U_t

            # Moonlight RMS-matched update (Eq. 8.4)
            is_wq = name.endswith(".wq")
            W_rm = w.detach().float().T
            if not is_wq and self.wd > 0.0:
                W_rm.mul_(1.0 - self.lr * self.wd)
            step_scale = self.lr * self.c_rms * math.sqrt(max(d_in, d_out))
            W_rm.add_(U_hat, alpha=-step_scale)

            # Guardrail 1: Selective Soft-Stiefel conditioning on W_Q only (Sec. 8.3(1))
            if is_wq and self.stiefel_rho0 > 0.0:
                rho_t = self.stiefel_rho0 * (self.lr / max(self.lr_max, 1e-12))
                W_rm = (1.0 - rho_t) * W_rm + rho_t * _polar_ex(W_rm)

            # Guardrail 2: W_2 channel-norm floor (Sec. 8.3(2))
            if name.endswith(".w2") and self.w2_floor > 0.0:
                row_norms = torch.linalg.vector_norm(W_rm, dim=1, keepdim=True)
                scale_floor = torch.where(row_norms < self.w2_floor, self.w2_floor / row_norms.clamp_min(1e-12), torch.ones_like(row_norms))
                W_rm.mul_(scale_floor)

            w.copy_(W_rm.T.to(w.dtype))

        # 2. Fused strict-FP32 Riemannian SO(dh) retraction on q_cyc (Eq. 8.5)
        for p, m_buf in zip(self.so_params, self.so_mom):
            if p.grad is None:
                continue
            G = p.grad.detach().float()
            m_buf.mul_(self.mu).add_(G)
            M_t = self.mu * m_buf + G
            Q_cur = p.detach().float()
            H, dh, _ = Q_cur.shape
            eta_so = self.lr * self.c_rms * math.sqrt(dh)
            Q_new = torch.empty_like(Q_cur)
            for h in range(H):
                Qh = Q_cur[h]
                Mh = M_t[h]
                Om = 0.5 * (Mh @ Qh.T - Qh @ Mh.T)
                tan_dir = Om @ Qh
                Q_tilde = _polar5(tan_dir / (torch.linalg.matrix_norm(tan_dir, ord="fro") + 1e-7))
                Q_new[h] = _polar_ex(Qh - eta_so * Q_tilde)
            p.copy_(Q_new.to(p.dtype))

        # 3. Decoupled AdamW on all non-2D parameters
        self.adamw.step()
        return g_norm

    def close(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


class AdamWWithSORetraction:
    """Standard AdamW baseline (plus exact SO(dh) retraction when applied to Spinor models)."""

    def __init__(self, model: nn.Module, lr: float = 1.5e-3, wd: float = 0.01):
        self.model = model
        self.lr = lr
        self.so_params = [p for n, p in model.named_parameters() if p.requires_grad and n.endswith("q_cyc")]
        decay, no_decay = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim >= 2 and not n.endswith("q_cyc") and "e_in" not in n:
                decay.append(p)
            else:
                no_decay.append(p)
        self.opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
            lr=lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )

    def set_n_tok(self, n_tok: int):
        pass

    def set_lr(self, lr: float):
        self.lr = lr
        for pg in self.opt.param_groups:
            pg["lr"] = lr

    def zero_grad(self):
        self.model.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self, grad_clip: float = 1.0) -> float:
        g_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip).item())
        self.opt.step()
        # Keep SO(dh) cycle bridges strictly isometric (Sec. 8.3(3))
        for p in self.so_params:
            Q = p.detach().float()
            for h in range(Q.shape[0]):
                Q[h] = _polar_ex(Q[h])
            p.copy_(Q.to(p.dtype))
        return g_norm

    def close(self):
        pass


# ---------------------------------------------------------------------------
# WSD Learning-Rate Schedule (5% warmup, 75% plateau, 20% 1-sqrt(q) quench)
# ---------------------------------------------------------------------------
def wsd_lr(step: int, total_steps: int, peak_lr: float, min_ratio: float = 0.05) -> float:
    w = max(1, int(0.05 * total_steps))
    p_end = int(0.80 * total_steps)
    if step < w:
        return peak_lr * float(step + 1) / float(w)
    if step < p_end:
        return peak_lr
    q = min(1.0, max(0.0, float(step - p_end) / max(1, total_steps - p_end)))
    factor = 1.0 - (1.0 - min_ratio) * math.sqrt(q)
    return peak_lr * factor


# ---------------------------------------------------------------------------
# Diagnostics: FP64 Spectral Rank Health (r_eff, E_1%) & Norm Error
# ---------------------------------------------------------------------------
@torch.no_grad()
def spectral_rank_health(activations: torch.Tensor) -> Tuple[float, float]:
    """Computes FP64 Shannon effective rank r_eff and top-1 variance share E_1% (Sec. 10.2)."""
    X = activations.detach().double().reshape(-1, activations.shape[-1])
    C = (X.T @ X) / float(X.shape[0])
    eigs = torch.linalg.eigvalsh(C).clamp_min(0.0)
    total = float(eigs.sum().item())
    if total <= 0.0:
        return 0.0, 0.0
    p = (eigs / total).clamp_min(1e-30)
    r_eff = math.exp(float(-(p * torch.log(p)).sum().item()))
    e1_pct = 100.0 * float(eigs[-1].item()) / total
    return r_eff, e1_pct


@torch.no_grad()
def max_sphere_norm_error(stages: List[torch.Tensor]) -> float:
    return max(float((s.float().norm(dim=-1) - 1.0).abs().max().item()) for s in stages)
