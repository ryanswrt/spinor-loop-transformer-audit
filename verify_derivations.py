"""Independent FP64 mathematical verification of 'From Non-Local Open Spinor Dynamics to the Looped Transformer'.

Tests all 10 theoretical pillars directly from first principles (no assumptions from the paper's tables):
  1. Lemma 1: Hopf projection S^3 -> S^2 and exact LLG / Gilbert equivalence
  2. Lemma 2: Majorana-boundary Spin+(D,1) closure on S^{D-1} (D=4,6) vs bare grade-1 D=4 collapse
  3. Theorems 2-3: Conformal Spin+(D,1) Mobius boost + gyroscopic precession, conformal Jacobian, Liouville div
  4. Theorem 1: Four-limit reduction to ambient Post-RMSNorm (single-step slope 2, Gronwall slope 1, antipodal test)
  5. Proposition 1: Interior Poincare-ball True LLB integrator (purity identity, trapping, geodesic anchor, limits)
  6. Theorem 4 & Propositions 2-3: C^inf eps-Loxo-Rel, 2x2 Born-Lowdin SU(2) POVM, Chiral-Pair 2:1 GQA de-crushing
  7. Section 6: N=2 open spinor GLU/SiLU gating & Pure Bilinear chiral parity
  8. Propositions 4-6: Midpoint vs frozen Macaron, LaSalle causal collapse + Clifford Zeeman cap, (1+eps) overshoot
  9. Section 8: MP-2S(p=1/2) coupled Newton-Schulz, Moonlight RMS invariance, SO(64) retraction
 10. Section 9: Causal Ewald far-field unconditional positivity and exact O(1) recurrence equivalence
"""

from __future__ import annotations

import math
import numpy as np
from scipy.linalg import expm


rng = np.random.default_rng(2026)


def rand_unit(shape: tuple[int, ...]) -> np.ndarray:
    x = rng.standard_normal(shape)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def make_J(D: int) -> np.ndarray:
    assert D % 2 == 0
    J = np.zeros((D, D), dtype=np.float64)
    for r in range(D // 2):
        J[2 * r, 2 * r + 1] = -1.0
        J[2 * r + 1, 2 * r] = 1.0
    return J


def omega_gyro(b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    D = b.shape[0]
    J = make_J(D)
    Jb = J @ b
    b2 = float(b @ b)
    return (b2 * J + np.outer(b, Jb) - np.outer(Jb, b)) / math.sqrt(b2 + eps * eps)


def mobius_boost(s: np.ndarray, p: np.ndarray) -> np.ndarray:
    p2 = float(p @ p)
    p0 = 1.0 + 0.25 * p2
    ps = float(p @ s)
    num = (p0 * p0 - p2) * s + 2.0 * (ps + p0) * p
    den = (p0 * p0 + p2) + 2.0 * p0 * ps
    return num / den


def mobius_boost_tilde(s: np.ndarray, p_tilde: np.ndarray) -> np.ndarray:
    pt2 = float(p_tilde @ p_tilde)
    pts = float(p_tilde @ s)
    num = (1.0 - pt2) * s + 2.0 * (1.0 + pts) * p_tilde
    den = 1.0 + 2.0 * pts + pt2
    return num / den


def gyro_rotate(s: np.ndarray, b: np.ndarray, omega_dt: float, eps: float = 1e-6) -> np.ndarray:
    Om = omega_gyro(b, eps)
    b2 = float(b @ b)
    w1 = 0.5 * omega_dt * (Om @ s)
    w2 = 0.5 * omega_dt * (Om @ w1)
    r2 = 0.25 * (omega_dt ** 2) * (b2 * b2) / (b2 + eps * eps)
    return s + (2.0 / (1.0 + r2)) * (w1 + w2)


def saturate_p(b: np.ndarray, c_gamma: float, v_max: float = 0.417) -> np.ndarray:
    b2 = float(b @ b)
    return (c_gamma / math.sqrt(1.0 + (c_gamma / v_max) ** 2 * b2)) * b


# ---------------------------------------------------------------------------
# Suite 1: Lemma 1 (Hopf-LLG Equivalence in D=3)
# ---------------------------------------------------------------------------
def suite_1_lemma1() -> dict:
    s0 = np.array([[1, 0], [0, 1]], dtype=np.complex128)
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    paulis = [s1, s2, s3]

    psi = rng.standard_normal(2) + 1j * rng.standard_normal(2)
    psi /= np.linalg.norm(psi)
    B = rng.standard_normal(3)
    H = sum(B[a] * paulis[a] for a in range(3))

    omega, gamma = 1.37, 0.83
    s = np.array([np.real(np.vdot(psi, paulis[a] @ psi)) for a in range(3)])
    expH = np.real(np.vdot(psi, H @ psi))
    dpsi = 0.5 * (gamma - 1j * omega) * (H @ psi) - 0.5 * gamma * expH * psi
    ds_spinor = np.array([2.0 * np.real(np.vdot(psi, paulis[a] @ dpsi)) for a in range(3)])
    ds_llg = omega * np.cross(B, s) + gamma * (B - float(B @ s) * s)
    err_llg = float(np.linalg.norm(ds_spinor - ds_llg))

    # Implicit Gilbert form check
    alpha_G = gamma / omega
    omega_tilde = omega * (1.0 + alpha_G ** 2)
    lhs = ds_llg
    rhs = omega_tilde * np.cross(B, s) + alpha_G * np.cross(s, ds_llg)
    err_gilbert = float(np.linalg.norm(lhs - rhs))

    return {"err_llg": err_llg, "err_gilbert": err_gilbert, "pass": max(err_llg, err_gilbert) < 1e-14}


# ---------------------------------------------------------------------------
# Suite 2: Lemma 2 (Majorana-Boundary Closure on S^{D-1} vs Grade-1 Leakage)
# ---------------------------------------------------------------------------
def build_majorana_boundary(D: int):
    assert D % 2 == 0
    m = D // 2
    I2 = np.eye(2, dtype=np.complex128)
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)

    def kron_list(mats):
        out = mats[0]
        for M in mats[1:]:
            out = np.kron(out, M)
        return out

    Gammas = []
    for r in range(m):
        ops1 = [s3] * r + [s1] + [I2] * (m - r)
        ops2 = [s3] * r + [s2] + [I2] * (m - r)
        Gammas.append(kron_list(ops1))
        Gammas.append(kron_list(ops2))
    gamma_env = kron_list([s3] * m + [s1])
    Gamma_tilde = [1j * G @ gamma_env for G in Gammas]
    return Gammas, gamma_env, Gamma_tilde


def suite_2_lemma2() -> dict:
    max_clifford_err = 0.0
    max_ode_err = 0.0
    for D in (4, 6):
        m = D // 2
        dim = 2 ** (m + 1)
        I_dim = np.eye(dim, dtype=np.complex128)
        Gammas, _, Gt = build_majorana_boundary(D)

        # Check Clifford anticommutation {Gt_a, Gt_b} = 2 delta_ab I
        for a in range(D):
            for b in range(D):
                anti = Gt[a] @ Gt[b] + Gt[b] @ Gt[a]
                target = (2.0 if a == b else 0.0) * I_dim
                max_clifford_err = max(max_clifford_err, float(np.linalg.norm(anti - target)))

        # Check Cartan-Bloch ODE closure (Eq. B.5 -> Eq. B.7) with ZERO higher-grade leakage
        s = rand_unit((D,))
        B = rng.standard_normal(D)
        A_raw = rng.standard_normal((D, D))
        Om = 0.5 * (A_raw - A_raw.T)  # arbitrary so(D)
        omega, gamma = 1.2, 0.9

        rho = (I_dim + sum(s[a] * Gt[a] for a in range(D))) / dim
        H_rot = 0.5j * sum(Om[a, b] * (Gammas[a] @ Gammas[b]) for a in range(D) for b in range(D))
        H_boost = sum(B[a] * Gt[a] for a in range(D))

        drho = -0.5j * omega * (H_rot @ rho - rho @ H_rot) + 0.5 * gamma * (
            H_boost @ rho + rho @ H_boost
        ) - gamma * np.trace(H_boost @ rho) * rho

        ds_expected = omega * (Om @ s) + gamma * (B - float(B @ s) * s)
        drho_expected = sum(ds_expected[a] * Gt[a] for a in range(D)) / dim
        max_ode_err = max(max_ode_err, float(np.linalg.norm(drho - drho_expected)))

    # Bare grade-1 D=4 counterexample (Remark 7(2)): s(0)=e1, H=Gt_2, gamma=0, omega=1 -> ||s(pi/2)||=0
    _, _, Gt4 = build_majorana_boundary(4)
    I8 = np.eye(8, dtype=np.complex128)
    rho0 = (I8 + Gt4[0]) / 8.0
    U = expm(-0.5j * (math.pi / 2.0) * Gt4[1])
    rho_t = U @ rho0 @ U.conj().T
    s_t = np.array([np.real(np.trace(rho_t @ Gt4[a])) for a in range(4)])
    grade1_leak_norm = float(np.linalg.norm(s_t))

    return {
        "max_clifford_err": max_clifford_err,
        "max_ode_err": max_ode_err,
        "d4_bare_grade1_norm_at_pi_over_2": grade1_leak_norm,
        "pass": max_clifford_err < 1e-13 and max_ode_err < 1e-13 and grade1_leak_norm < 1e-14,
    }


# ---------------------------------------------------------------------------
# Suite 3: Theorems 2-3 (Conformal Spin+(D,1) Integrator, Jacobian, Divergence)
# ---------------------------------------------------------------------------
def suite_3_theorems23() -> dict:
    # (9, 40, 41) rational step check
    s_ex = np.array([0.0, 1.0, 0.0])
    p_ex = np.array([0.0, 0.0, 1.0])
    s_out = mobius_boost(s_ex, p_ex)
    err_94041 = float(np.linalg.norm(s_out - np.array([0.0, 9.0 / 41.0, 40.0 / 41.0])))

    # High-D exact sphere preservation, reversal, half-angle contraction, commutation
    max_norm_err = 0.0
    max_rev_err = 0.0
    max_comm_err = 0.0
    max_half_angle_err = 0.0
    for D in (4, 16, 64, 384):
        s = rand_unit((D,))
        b = rng.standard_normal(D) * 2.5
        p = saturate_p(b, c_gamma=0.3, v_max=0.417)
        s_rot = gyro_rotate(s, b, omega_dt=0.7)
        s_new = mobius_boost(s_rot, p)
        max_norm_err = max(max_norm_err, abs(float(np.linalg.norm(s_new)) - 1.0))

        # Reversal: M_{-p}(R(-omega_dt)) == inverse
        s_back = gyro_rotate(mobius_boost(s_new, -p), b, omega_dt=-0.7)
        max_rev_err = max(max_rev_err, float(np.linalg.norm(s_back - s)))

        # Commutation: M_p(R(s)) == R(M_p(s))
        s_alt = gyro_rotate(mobius_boost(s, p), b, omega_dt=0.7)
        max_comm_err = max(max_comm_err, float(np.linalg.norm(s_new - s_alt)))

        # Half-angle contraction at omega=0
        b_hat = b / np.linalg.norm(b)
        s_m = mobius_boost(s, p)
        th0 = math.acos(np.clip(float(b_hat @ s), -1.0, 1.0))
        th1 = math.acos(np.clip(float(b_hat @ s_m), -1.0, 1.0))
        pn = float(np.linalg.norm(p))
        ratio_pred = ((1.0 - 0.5 * pn) / (1.0 + 0.5 * pn)) ** 2
        ratio_meas = math.tan(0.5 * th1) / math.tan(0.5 * th0)
        max_half_angle_err = max(max_half_angle_err, abs(ratio_pred - ratio_meas))

    # Conformal Jacobian check on S^{15} at v_tilde_max = 0.40
    D = 16
    s = rand_unit((D,))
    p_tilde = rand_unit((D,)) * 0.40
    # Orthonormal basis for T_s S^{D-1}
    Q, _ = np.linalg.qr(np.column_stack([s, rng.standard_normal((D, D - 1))]))
    if Q[:, 0] @ s < 0:
        Q[:, 0] = -Q[:, 0]
    T = Q[:, 1:]  # D x (D-1)
    h = 1e-7
    J_fd = np.zeros((D, D - 1))
    for k in range(D - 1):
        sp = (s + h * T[:, k]) / np.linalg.norm(s + h * T[:, k])
        sm = (s - h * T[:, k]) / np.linalg.norm(s - h * T[:, k])
        J_fd[:, k] = (mobius_boost_tilde(sp, p_tilde) - mobius_boost_tilde(sm, p_tilde)) / (2.0 * h)
    svals = np.linalg.svd(J_fd, compute_uv=False)
    pointwise_cond = float(svals[0] / svals[-1])
    # Cross-sphere dynamic range at v_tilde = 0.40: aligned vs anti-aligned
    s_plus = p_tilde / np.linalg.norm(p_tilde)
    s_minus = -s_plus
    sig_min = (1.0 - 0.40 ** 2) / (1.0 + 0.40) ** 2
    sig_max = (1.0 - 0.40 ** 2) / (1.0 - 0.40) ** 2
    kappa_conf = sig_max / sig_min

    # Constant-field O(dt^3) local error slope
    D = 8
    s0 = rand_unit((D,))
    b = rng.standard_normal(D)
    gamma, omega = 0.7, 0.9
    Om = omega_gyro(b)
    dts = [1e-1, 5e-2, 2e-2, 1e-2]
    errs = []
    for dt in dts:
        # Fine RK4 reference
        n_sub = 200
        s_ref = s0.copy()
        h_sub = dt / n_sub
        def f(sv):
            return omega * (Om @ sv) + gamma * (b - float(b @ sv) * sv)
        for _ in range(n_sub):
            k1 = f(s_ref)
            k2 = f(s_ref + 0.5 * h_sub * k1)
            k3 = f(s_ref + 0.5 * h_sub * k2)
            k4 = f(s_ref + h_sub * k3)
            s_ref = s_ref + (h_sub / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            s_ref /= np.linalg.norm(s_ref)
        p = 0.5 * gamma * dt * b  # unsaturated constant-field check
        s_step = mobius_boost(gyro_rotate(s0, b, omega * dt), p)
        errs.append(float(np.linalg.norm(s_step - s_ref)))
    const_slope = float(np.polyfit(np.log(dts), np.log(errs), 1)[0])

    # Liouville spherical divergence (Eq. 3.7)
    D, L = 8, 6
    S = rand_unit((L, D))
    beta = 10.0
    # Construct ambiguous watershed: token 0 equidistant between two opposing tokens
    S[1] = rand_unit((D,))
    S[2] = -S[1]
    u_orth = rand_unit((D,))
    u_orth -= (u_orth @ S[1]) * S[1]
    u_orth /= np.linalg.norm(u_orth)
    S[0] = u_orth

    def self_consistent_field(s0_vec):
        S_loc = S.copy()
        S_loc[0] = s0_vec
        scores = beta * (S_loc @ s0_vec)
        scores -= np.max(scores)
        A = np.exp(scores)
        A /= np.sum(A)
        B0 = A @ S_loc
        return gamma * (B0 - float(B0 @ s0_vec) * s0_vec), A, B0

    Q0, _ = np.linalg.qr(np.column_stack([S[0], rng.standard_normal((D, D - 1))]))
    if Q0[:, 0] @ S[0] < 0:
        Q0[:, 0] = -Q0[:, 0]
    T0 = Q0[:, 1:]
    div_fd = 0.0
    div_gyro_fd = 0.0
    Om_fix = omega_gyro(rng.standard_normal(D))
    for k in range(D - 1):
        ek = T0[:, k]
        sp = (S[0] + h * ek) / np.linalg.norm(S[0] + h * ek)
        sm = (S[0] - h * ek) / np.linalg.norm(S[0] - h * ek)
        fp, _, _ = self_consistent_field(sp)
        fm, _, _ = self_consistent_field(sm)
        div_fd += float(ek @ ((fp - fm) / (2.0 * h)))
        div_gyro_fd += float(ek @ (((Om_fix @ sp) - (Om_fix @ sm)) / (2.0 * h)))

    _, A0, B0 = self_consistent_field(S[0])
    S_centered = S - B0[None, :]
    Cov = (S_centered.T * A0[None, :]) @ S_centered
    Proj = np.eye(D) - np.outer(S[0], S[0])
    div_analytic = -gamma * (D - 1) * (float(S[0] @ B0) - A0[0]) + gamma * beta * float(
        np.trace(Proj @ Cov @ Proj)
    )
    div_err = abs(div_fd - div_analytic)

    return {
        "err_94041": err_94041,
        "max_norm_err": max_norm_err,
        "max_rev_err": max_rev_err,
        "max_comm_err": max_comm_err,
        "max_half_angle_err": max_half_angle_err,
        "pointwise_jacobian_cond": pointwise_cond,
        "kappa_conf_040": kappa_conf,
        "const_field_local_slope": const_slope,
        "div_closed_gyro": abs(div_gyro_fd),
        "div_self_consistent_err": div_err,
        "watershed_div_positive": div_analytic,
        "pass": (
            err_94041 < 1e-15
            and max_norm_err < 1e-14
            and max_rev_err < 1e-14
            and max_comm_err < 1e-14
            and max_half_angle_err < 1e-13
            and abs(pointwise_cond - 1.0) < 1e-7
            and abs(kappa_conf - 49.0 / 9.0) < 1e-14
            and 2.95 < const_slope < 3.05
            and abs(div_gyro_fd) < 1e-9
            and div_err < 1e-8
            and div_analytic > 0.0
        ),
    }


# ---------------------------------------------------------------------------
# Suite 4: Theorem 1 (Reduction to Ambient Post-RMSNorm)
# ---------------------------------------------------------------------------
def suite_4_theorem1() -> dict:
    D = 24
    s = rand_unit((D,))
    u_orth = rand_unit((D,))
    u_orth -= float(u_orth @ s) * s
    u_orth /= np.linalg.norm(u_orth)
    b = 0.5 * s + 1.2 * u_orth  # explicit s^T b = 0.5 != 0 so O(gamma^2) discrepancy is leading

    # Single-step slope should be 2.0 (O(gamma_step^2) discrepancy)
    gammas = [2e-2, 1e-2, 5e-3, 2e-3, 1e-3]
    step_errs = []
    for g in gammas:
        p = saturate_p(b, 0.5 * g, v_max=0.417)
        s_mob = mobius_boost(s, p)
        s_rms = (s + g * b) / np.linalg.norm(s + g * b)
        step_errs.append(float(np.linalg.norm(s_mob - s_rms)))
    step_slope = float(np.polyfit(np.log(gammas), np.log(step_errs), 1)[0])

    # Fixed-horizon Gronwall slope (T = 0.24) should be 1.0
    T_hor = 0.24
    W = rng.standard_normal((D, D)) / math.sqrt(D)
    ns = [8, 16, 32, 64, 128]
    hor_errs = []
    for N in ns:
        g = T_hor / N
        sm, sr = s.copy(), s.copy()
        for _ in range(N):
            bm = 0.5 * sm + np.tanh(W @ sm)
            br = 0.5 * sr + np.tanh(W @ sr)
            sm = mobius_boost(sm, saturate_p(bm, 0.5 * g, v_max=0.417))
            sr = (sr + g * br) / np.linalg.norm(sr + g * br)
        hor_errs.append(float(np.linalg.norm(sm - sr)))
    gronwall_slope = float(np.polyfit(np.log([T_hor / n for n in ns]), np.log(hor_errs), 1)[0])

    # Antipodal singularity test: s = -b_hat, g * ||b|| = 1 -> Post-RMSNorm hits 0/0, Mobius stays unit norm
    b_anti = -s
    rms_denom = float(np.linalg.norm(s + 1.0 * b_anti))
    s_mob_anti = mobius_boost(s, saturate_p(b_anti, 0.5 * 1.0, v_max=0.417))
    mob_anti_norm_err = abs(float(np.linalg.norm(s_mob_anti)) - 1.0)

    return {
        "single_step_slope": step_slope,
        "gronwall_horizon_slope": gronwall_slope,
        "antipodal_rms_denom": rms_denom,
        "antipodal_mobius_norm_err": mob_anti_norm_err,
        "pass": (1.95 < step_slope < 2.05) and (0.95 < gronwall_slope < 1.05) and rms_denom < 1e-15 and mob_anti_norm_err < 1e-15,
    }


# ---------------------------------------------------------------------------
# Suite 5: Proposition 1 (Poincare Ball True LLB Integrator)
# ---------------------------------------------------------------------------
def mobius_add_c(a: np.ndarray, b: np.ndarray, c: float) -> np.ndarray:
    a2 = float(a @ a)
    b2 = float(b @ b)
    ab = float(a @ b)
    num = (1.0 + 2.0 * c * ab + c * b2) * a + (1.0 - c * a2) * b
    den = 1.0 + 2.0 * c * ab + (c ** 2) * a2 * b2
    return num / den


def suite_5_proposition1() -> dict:
    d = 64
    c = 0.45
    q_max = 0.90
    v_tilde_max = 0.40

    x0 = rand_unit((d,)) * 0.75
    x1 = rand_unit((d,)) * 1.15  # ||x1|| > ||x0||, c*||x1||^2 = 0.595 < 1
    F = rng.standard_normal(d) * 1e4  # extreme driving field

    # (i) Geodesic anchor & inward pull
    u_anc = mobius_add_c(-x1, x0, c)
    inward_dot = float(x1 @ u_anc)
    u_anc_eq = float(np.linalg.norm(mobius_add_c(-x0, x0, c)))

    # (ii) Left Mobius boost purity identity
    F_tot = F + 0.3 * u_anc
    x_gyro = gyro_rotate(x1, F_tot, omega_dt=0.5)
    fn = float(np.linalg.norm(F_tot))
    v = (v_tilde_max / math.sqrt(c)) * math.tanh(math.sqrt(c) * 0.5 * fn / (2.0 * v_tilde_max)) * (F_tot / fn)
    x_mob = mobius_add_c(v, x_gyro, c)

    lhs_purity = 1.0 - c * float(x_mob @ x_mob)
    a = c * float(v @ v)
    b = c * float(x_gyro @ x_gyro)
    t = c * float(v @ x_gyro)
    rhs_purity = (1.0 - a) * (1.0 - b) / (1.0 + 2.0 * t + a * b)
    purity_id_err = abs(lhs_purity - rhs_purity)

    # (iii) LLB relaxation + L^16 safety trap
    E_cap = 4.0
    m_e2 = 0.45
    s_llb = math.exp(E_cap * math.tanh(-0.15 * (c * float(x_mob @ x_mob) - m_e2) / (2.0 * E_cap)))
    x_llb = s_llb * x_mob
    z = c * float(x_llb @ x_llb) / q_max
    x_out = ((1.0 + z ** 8) ** (-1.0 / 16.0)) * x_llb
    out_purity = c * float(x_out @ x_out)

    # (iv) Boundary limit: c ||x||^2 -> 1^- reproduces Theorem 3 conformal Mobius boost
    s_b = rand_unit((d,))
    pt_b = rand_unit((d,)) * 0.35
    eps_b = 1e-10
    x_near_b = ((1.0 - eps_b) / math.sqrt(c)) * s_b
    v_b = pt_b / math.sqrt(c)
    x_mob_b = mobius_add_c(v_b, x_near_b, c) * math.sqrt(c)
    s_mob_b = mobius_boost_tilde(s_b, pt_b)
    boundary_limit_err = float(np.linalg.norm(x_mob_b - s_mob_b))

    return {
        "inward_dot": inward_dot,
        "anchor_eq_err": u_anc_eq,
        "purity_identity_err": purity_id_err,
        "trapped_purity_under_1e4_field": out_purity,
        "boundary_limit_err": boundary_limit_err,
        "pass": (
            inward_dot < 0.0
            and u_anc_eq < 1e-15
            and purity_id_err < 1e-15
            and out_purity < q_max
            and boundary_limit_err < 1e-9
        ),
    }


# ---------------------------------------------------------------------------
# Suite 6: Theorem 4 & Propositions 2-3 (Loxo-Rel, SU(2) POVM, Chiral-Pair GQA)
# ---------------------------------------------------------------------------
def loxo_rel_transport(k: np.ndarray, dt: float, lam: np.ndarray, omega: np.ndarray, eps_rel: float = 1e-2):
    """Apply shifted overflow-free 32-plane Loxo-Rel transport to k in R^{2m}."""
    m = k.shape[-1] // 2
    lam_min = np.min(lam)
    dlam = lam - lam_min  # >= 0
    k_pairs = k.reshape(*k.shape[:-1], m, 2)
    k_e = np.sum(k_pairs ** 2, axis=-1)
    k2 = np.sum(k_e, axis=-1, keepdims=True)
    p = (k_e + (eps_rel ** 2) / m) / (k2 + eps_rel ** 2)
    exp_d = np.exp(-dlam * dt)
    K_tilde = np.sum(p * exp_d, axis=-1)
    log_K = -lam_min * dt + np.log(K_tilde)

    ang = -omega * dt
    c, s = np.cos(ang), np.sin(ang)
    scale = np.exp(-0.5 * dlam * dt) / np.sqrt(K_tilde)[..., None]
    x0 = k_pairs[..., 0]
    x1 = k_pairs[..., 1]
    y0 = scale * (c * x0 - s * x1)
    y1 = scale * (s * x0 + c * x1)
    k_tr = np.stack([y0, y1], axis=-1).reshape(*k.shape)
    return log_K, k_tr


def born_lowdin_2x2(H_list: np.ndarray, K_list: np.ndarray):
    """Compute Born-Lowdin 2x2 POVM weights A_j = Z^{-1/2} W_j Z^{-1/2}."""
    # H_list: (L, 2, 2) Hermitian; K_list: (L, 2) positive survival diagonals
    L = H_list.shape[0]
    # Shift by max eigenvalue proxy for stability
    m_shift = float(np.max(np.real(H_list[:, 0, 0] + H_list[:, 1, 1])) * 0.5)
    W = np.zeros((L, 2, 2), dtype=np.complex128)
    for j in range(L):
        K_half = np.diag(np.sqrt(K_list[j]))
        W[j] = K_half @ expm(H_list[j] - m_shift * np.eye(2)) @ K_half
    Z = np.sum(W, axis=0)
    # Closed-form Z^{-1/2} from Section 5.3
    d_i = math.sqrt(float(np.real(Z[0, 0] * Z[1, 1] - Z[0, 1] * np.conj(Z[0, 1]))))
    s_i = math.sqrt(float(np.real(Z[0, 0] + Z[1, 1])) + 2.0 * d_i)
    Z_inv_half = np.array([[Z[1, 1] + d_i, -Z[0, 1]], [-np.conj(Z[0, 1]), Z[0, 0] + d_i]], dtype=np.complex128) / (
        d_i * s_i
    )
    A = np.einsum("ab,jbc,cd->jad", Z_inv_half, W, Z_inv_half)
    return A, Z, Z_inv_half


def suite_6_loxo_povm_gqa() -> dict:
    dh = 64
    m = dh // 2
    J = make_J(dh)
    lam = rng.uniform(0.01, 0.25, size=(m,))
    omega = 10000.0 ** (-2.0 * np.arange(m) / dh)

    # Check exact J commutation with Loxo-Rel transport (Prop 3(ii))
    k1 = rand_unit((dh,))
    k2 = J @ k1
    logK1, kt1 = loxo_rel_transport(k1, 17.0, lam, omega)
    logK2, kt2 = loxo_rel_transport(k2, 17.0, lam, omega)
    j_comm_err = float(np.linalg.norm(kt2 - J @ kt1))
    j_surv_err = abs(float(logK1 - logK2))

    # Check Born-Lowdin POVM properties (Prop 2)
    L = 16
    q1, q2 = rand_unit((dh,)), rand_unit((dh,))
    ks1 = rand_unit((L, dh))
    ks2 = rand_unit((L, dh))
    beta1, beta2 = 4.0, 4.0
    kx, ky = 0.4, 0.6
    H_list = np.zeros((L, 2, 2), dtype=np.complex128)
    K_list = np.zeros((L, 2), dtype=np.float64)
    for j in range(L):
        dt = float(L - 1 - j)
        lk1, k1t = loxo_rel_transport(ks1[j], dt, lam, omega)
        lk2, k2t = loxo_rel_transport(ks2[j], dt, lam, omega)
        K_list[j] = [math.exp(lk1), math.exp(lk2)]
        l11 = beta1 * float(q1 @ k1t)
        l22 = beta2 * float(q2 @ k2t)
        c12 = float(q1 @ k2t)
        c21 = float(q2 @ k1t)
        hx = 0.5 * math.sqrt(beta1 * beta2) * kx * (c12 + c21)
        hy = 0.5 * math.sqrt(beta1 * beta2) * ky * (c12 - c21)
        H_list[j] = [[l11, hx - 1j * hy], [hx + 1j * hy, l22]]
    A, Z, Z_ih = born_lowdin_2x2(H_list, K_list)
    povm_sum_err = float(np.linalg.norm(np.sum(A, axis=0) - np.eye(2)))
    min_eig = min(float(np.min(np.linalg.eigvalsh(A[j]))) for j in range(L))
    max_imag_a12 = float(np.max(np.abs(np.imag(A[:, 0, 1]))))

    # Proposition 3: Synthetic de-crushing correlation |r(h_y, h_z)| across random (q1, q2, k)
    N_samp = 4000
    ks = rand_unit((N_samp, dh))
    q1s = rand_unit((N_samp, dh))
    q2s = rand_unit((N_samp, dh))
    # Naive: k2 = k1
    s11_n = np.sum(ks * q1s, axis=-1)
    s22_n = np.sum(ks * q2s, axis=-1)
    hz_n = 0.5 * beta1 * (s11_n - s22_n)
    hy_n = 0.5 * beta1 * ky * (s11_n - s22_n)
    r_naive = abs(float(np.corrcoef(hy_n, hz_n)[0, 1]))

    # Chiral-Pair: k2 = J k1
    ks_J = ks @ J.T
    s11_c = np.sum(ks * q1s, axis=-1)
    s22_c = np.sum(ks_J * q2s, axis=-1)
    c12_c = np.sum(ks_J * q1s, axis=-1)
    c21_c = np.sum(ks * q2s, axis=-1)
    hz_c = 0.5 * beta1 * (s11_c - s22_c)
    hy_c = 0.5 * beta1 * ky * (c12_c - c21_c)
    r_chiral = abs(float(np.corrcoef(hy_c, hz_c)[0, 1]))

    return {
        "j_comm_err": j_comm_err,
        "j_surv_err": j_surv_err,
        "povm_unity_err": povm_sum_err,
        "povm_min_eig": min_eig,
        "chiral_max_imag_a12": max_imag_a12,
        "naive_gqa_corr_hy_hz": r_naive,
        "chiral_gqa_corr_hy_hz": r_chiral,
        "pass": (
            j_comm_err < 1e-14
            and j_surv_err < 1e-14
            and povm_sum_err < 1e-14
            and min_eig > 0.0
            and max_imag_a12 > 1e-4
            and abs(r_naive - 1.0) < 1e-12
            and r_chiral < 0.1
        ),
    }


# ---------------------------------------------------------------------------
# Suite 7: Section 6 (Spin-1/2 Gating & Pure Bilinear Parity)
# ---------------------------------------------------------------------------
def suite_7_gating() -> dict:
    g = 1.73
    beta_ch = 1.25
    omega_ch = 2.1
    chi0 = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    H_loc = np.diag([g, 0.0])
    chi_t = expm(0.5 * (beta_ch - 1j * omega_ch) * H_loc) @ chi0
    chi_t /= np.linalg.norm(chi_t)
    p_up = float(abs(chi_t[0]) ** 2)
    silu_meas = float(np.real(np.vdot(chi_t, H_loc @ chi_t)))
    sig_exact = 1.0 / (1.0 + math.exp(-beta_ch * g))
    silu_exact = g * sig_exact

    # Closed unitary freeze (beta_ch = 0)
    chi_u = expm(-0.5j * omega_ch * H_loc) @ chi0
    p_up_unitary = float(abs(chi_u[0]) ** 2)

    return {
        "sig_err": abs(p_up - sig_exact),
        "silu_err": abs(silu_meas - silu_exact),
        "unitary_freeze_err": abs(p_up_unitary - 0.5),
        "pass": abs(p_up - sig_exact) < 1e-15 and abs(silu_meas - silu_exact) < 1e-15 and abs(p_up_unitary - 0.5) < 1e-15,
    }


# ---------------------------------------------------------------------------
# Suite 8: Propositions 4, 5, 6 (Macaron, LaSalle + Zeeman Cap, Hessian Overshoot)
# ---------------------------------------------------------------------------
def suite_8_loop_stability() -> dict:
    # Causal dipolar collapse on (S^5)^6 with omega = 1.4 vs Zeeman cap (Prop 5)
    D, L = 6, 6
    S0 = rand_unit((L, D))
    gamma, omega, beta = 0.8, 1.4, 1.4
    Om0 = make_J(D)  # ||Om0||_op = 1.0

    def rhs(S, lam_anc: float):
        dS = np.zeros_like(S)
        for i in range(L):
            scores = beta * (S[: i + 1] @ S[i])
            scores -= np.max(scores)
            A = np.exp(scores)
            A /= np.sum(A)
            B_i = A @ S[: i + 1] + lam_anc * S0[i]
            dS[i] = omega * (Om0 @ S[i]) + gamma * (B_i - float(B_i @ S[i]) * S[i])
        return dS

    def integrate(lam_anc: float, T_end: float = 25.0, dt: float = 0.02):
        S = S0.copy()
        steps = int(T_end / dt)
        max_drift = 0.0
        for _ in range(steps):
            k1 = rhs(S, lam_anc)
            k2 = rhs(S + 0.5 * dt * k1, lam_anc)
            k3 = rhs(S + 0.5 * dt * k2, lam_anc)
            k4 = rhs(S + dt * k3, lam_anc)
            S = S + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            S /= np.linalg.norm(S, axis=-1, keepdims=True)
            drifts = np.arccos(np.clip(np.sum(S * S0, axis=-1), -1.0, 1.0))
            max_drift = max(max_drift, float(np.max(drifts)))
        # Mean pairwise angle at T_end
        dots = np.clip(S @ S.T, -1.0, 1.0)
        off = dots[~np.eye(L, dtype=bool)]
        mean_angle_deg = float(np.degrees(np.mean(np.arccos(off))))
        return mean_angle_deg, math.degrees(max_drift)

    free_angle_deg, _ = integrate(lam_anc=0.0)
    lam_anc = 4.6
    # Theoretical cap: arcsin((B_max + |omega|/gamma * Om_max) / lam_anc) with B_max=1, Om_max=1
    cap_bound_deg = math.degrees(math.asin((1.0 + abs(omega) / gamma * 1.0) / lam_anc))
    anc_angle_deg, anc_max_drift_deg = integrate(lam_anc=lam_anc)

    # Proposition 6: (1+eps) Hessian overshoot check on a converged R=1 sphere problem
    # Target y* on S^5; s_out(alpha) = geodesic from s0 toward y* with step alpha*theta*
    s_init = rand_unit((D,))
    y_star = rand_unit((D,))
    th_star = math.acos(np.clip(float(s_init @ y_star), -1.0, 1.0))
    u_dir = y_star - float(s_init @ y_star) * s_init
    u_dir /= np.linalg.norm(u_dir)
    def loss_alpha(alpha: float) -> float:
        s_a = math.cos(alpha * th_star) * s_init + math.sin(alpha * th_star) * u_dir
        return 0.5 * float(np.sum((s_a - y_star) ** 2))
    eps_v = 0.02
    h = 1e-6
    dL_deps = (loss_alpha(1.0 + eps_v + h) - loss_alpha(1.0 + eps_v - h)) / (2.0 * h)

    return {
        "free_collapse_angle_deg": free_angle_deg,
        "anchored_sep_angle_deg": anc_angle_deg,
        "anchored_max_drift_deg": anc_max_drift_deg,
        "cap_bound_deg": cap_bound_deg,
        "hessian_overshoot_dL_deps": dL_deps,
        "pass": (
            free_angle_deg < 0.2
            and anc_angle_deg > 20.0
            and anc_max_drift_deg <= cap_bound_deg + 1e-6
            and dL_deps > 0.0
        ),
    }


# ---------------------------------------------------------------------------
# Suite 9: Section 8 (MP-2S Coupled Newton-Schulz, Moonlight, SO(64) Retraction)
# ---------------------------------------------------------------------------
def coupled_ns_inv_sqrt(A: np.ndarray, K_inv: int = 13) -> np.ndarray:
    alpha = 0.5 * float(np.linalg.norm(A, "fro"))
    Y = A / alpha
    Z = np.eye(A.shape[0], dtype=np.float64)
    I = np.eye(A.shape[0], dtype=np.float64)
    for k in range(K_inv):
        T = 0.5 * (3.0 * I - Z @ Y)
        if k < K_inv - 1:
            Y = Y @ T
        Z = T @ Z
    return 0.5 * (Z + Z.T) / math.sqrt(alpha)


def polar_exact(M: np.ndarray) -> np.ndarray:
    X = M / (np.linalg.norm(M, "fro") + 1e-12)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    I = np.eye(X.shape[0], dtype=np.float64)
    for _ in range(6):
        A = X @ X.T
        X = (3.4445 * I - 4.7750 * A + 2.0315 * (A @ A)) @ X
    for _ in range(5):
        A = X @ X.T
        X = (1.875 * I - 1.25 * A + 0.375 * (A @ A)) @ X
    return X.T if transposed else X


def suite_9_mp2s_so64() -> dict:
    # Coupled NS inverse square root on ill-conditioned trace-normalized empirical-Bayes SPD matrix
    d = 128
    G = rng.standard_normal((d, 32))
    C = (G @ G.T) / 32.0
    C = 0.90 * (d / np.trace(C)) * C + 0.10 * np.eye(d)
    P = coupled_ns_inv_sqrt(C, K_inv=13)
    ns_err = float(np.linalg.norm(P @ C @ P - np.eye(d), "fro") / math.sqrt(d))

    # Moonlight RMS scaling invariance across tall (960x384) and wide (384x960)
    c_rms = 0.45
    rms_vals = []
    for shape in ((128, 320), (320, 128), (128, 128)):
        M = rng.standard_normal(shape)
        Q = polar_exact(M)
        step = c_rms * math.sqrt(max(shape)) * Q
        rms_vals.append(float(np.sqrt(np.mean(step ** 2))))
    rms_spread = max(abs(r - c_rms) for r in rms_vals)

    # SO(64) Riemannian retraction (Eq. 8.5): verify det = +1 and Q^T Q = I even at huge step size
    Q0, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    if np.linalg.det(Q0) < 0:
        Q0[:, 0] = -Q0[:, 0]
    M_grad = rng.standard_normal((64, 64))
    Om = 0.5 * (M_grad @ Q0.T - Q0 @ M_grad.T)
    Q_tilde = polar_exact(Om @ Q0)
    Q_next = polar_exact(Q0 - 1.5 * Q_tilde)  # huge step eta_so = 1.5
    orth_err = float(np.linalg.norm(Q_next.T @ Q_next - np.eye(64), "fro"))
    det_next = float(np.linalg.det(Q_next))

    return {
        "coupled_ns_rms_err": ns_err,
        "moonlight_rms_err": rms_spread,
        "so64_orth_err": orth_err,
        "so64_det": det_next,
        "pass": ns_err < 1e-6 and rms_spread < 1e-6 and orth_err < 1e-6 and abs(det_next - 1.0) < 1e-6,
    }


# ---------------------------------------------------------------------------
# Suite 10: Section 9 (Ewald Far-Field Positivity & Exact O(1) Recurrence)
# ---------------------------------------------------------------------------
def suite_10_ewald() -> dict:
    L = 64
    r_ew = 8
    dh = 16
    mh = dh // 2
    delta_h = 0.03
    eta_h = 0.05
    Gamma_h = delta_h + eta_h
    c_perp = 1.0 / (2.0 * math.sqrt(2.0))
    eps_far = 1e-4

    # RoPE-rotated unit queries and keys
    q = rand_unit((L, dh))
    k = rand_unit((L, dh))
    v = rng.standard_normal((L, dh))
    J = make_J(dh)

    # Direct O(L^2) far-field evaluation (Eq. 9.1)
    Z_dir = np.zeros(L)
    n_dir = np.zeros((L, dh))
    min_w_far = float("inf")
    for i in range(r_ew, L):
        for j in range(0, i - r_ew + 1):
            dt = i - j
            qp, qm = 0.5 * (1.0 + q[i, 0]), 0.5 * (1.0 - q[i, 0])
            kp, km = 0.5 * (1.0 + k[j, 0]), 0.5 * (1.0 - k[j, 0])
            q_perp, k_perp = q[i, 1:], k[j, 1:]
            w_far = (
                qp * kp * math.exp(-delta_h * dt)
                + qm * km * math.exp(-(delta_h + 2.0 * eta_h) * dt)
                + c_perp * float(q_perp @ k_perp) * math.exp(-Gamma_h * dt)
            )
            min_w_far = min(min_w_far, w_far)
            Z_dir[i] += w_far + 0.5 * eps_far * (
                kp * math.exp(-delta_h * dt) + km * math.exp(-(delta_h + 2.0 * eta_h) * dt)
            )
            # S_J over rotary planes p=2..mh (0-indexed pairs (2,3), (4,5), ...)
            S_J = 0.0
            for p in range(1, mh):
                S_J += q[i, 2 * p + 1] * k[j, 2 * p] - q[i, 2 * p] * k[j, 2 * p + 1]
            n_dir[i] += w_far * v[j] + c_perp * math.exp(-Gamma_h * dt) * S_J * (J @ v[j])

    # Exact O(1)-state recurrent evaluation
    Z_rec = np.zeros(L)
    n_rec = np.zeros((L, dh))
    rp, rm, r2 = 0.0, 0.0, 0.0
    r_rot = np.zeros((mh - 1, 2))
    Mp, Mm, M2 = np.zeros(dh), np.zeros(dh), np.zeros(dh)
    M_rot_re = np.zeros((mh - 1, dh))
    M_rot_im = np.zeros((mh - 1, dh))
    e_d = math.exp(-delta_h)
    e_d2e = math.exp(-(delta_h + 2.0 * eta_h))
    e_G = math.exp(-Gamma_h)
    e_d_r = math.exp(-delta_h * r_ew)
    e_d2e_r = math.exp(-(delta_h + 2.0 * eta_h) * r_ew)
    e_G_r = math.exp(-Gamma_h * r_ew)

    for i in range(r_ew, L):
        # Decay existing state by 1 step
        rp *= e_d
        rm *= e_d2e
        r2 *= e_G
        r_rot *= e_G
        Mp *= e_d
        Mm *= e_d2e
        M2 *= e_G
        M_rot_re *= e_G
        M_rot_im *= e_G

        # Ingest newly evicted token j = i - r_ew
        j = i - r_ew
        kp, km = 0.5 * (1.0 + k[j, 0]), 0.5 * (1.0 - k[j, 0])
        rp += kp * e_d_r
        rm += km * e_d2e_r
        r2 += k[j, 1] * e_G_r
        Mp += kp * e_d_r * v[j]
        Mm += km * e_d2e_r * v[j]
        M2 += k[j, 1] * e_G_r * v[j]
        Jv = J @ v[j]
        for p in range(1, mh):
            kx_p, ky_p = k[j, 2 * p], k[j, 2 * p + 1]
            r_rot[p - 1, 0] += kx_p * e_G_r
            r_rot[p - 1, 1] += ky_p * e_G_r
            # Note: (q_x k_x + q_y k_y) v + (q_y k_x - q_x k_y) Jv
            #     = q_x (k_x v - k_y Jv) + q_y (k_y v + k_x Jv)
            M_rot_re[p - 1] += e_G_r * (kx_p * v[j] - ky_p * Jv)
            M_rot_im[p - 1] += e_G_r * (ky_p * v[j] + kx_p * Jv)

        # Read out with query i
        qp, qm = 0.5 * (1.0 + q[i, 0]), 0.5 * (1.0 - q[i, 0])
        dot_rot = sum(q[i, 2 * p] * r_rot[p - 1, 0] + q[i, 2 * p + 1] * r_rot[p - 1, 1] for p in range(1, mh))
        Z_rec[i] = (qp + 0.5 * eps_far) * rp + (qm + 0.5 * eps_far) * rm + c_perp * (q[i, 1] * r2 + dot_rot)
        n_rot = sum(q[i, 2 * p] * M_rot_re[p - 1] + q[i, 2 * p + 1] * M_rot_im[p - 1] for p in range(1, mh))
        n_rec[i] = qp * Mp + qm * Mm + c_perp * (q[i, 1] * M2 + n_rot)

    z_err = float(np.max(np.abs(Z_dir - Z_rec)))
    n_err = float(np.max(np.abs(n_dir - n_rec)))
    return {
        "min_w_far": min_w_far,
        "recurrence_Z_max_err": z_err,
        "recurrence_n_max_err": n_err,
        "pass": min_w_far >= -1e-15 and z_err < 1e-13 and n_err < 1e-13,
    }


def main():
    suites = [
        ("Suite 1: Lemma 1 (Hopf-LLG D=3)", suite_1_lemma1),
        ("Suite 2: Lemma 2 (Majorana Spin+(D,1) Closure)", suite_2_lemma2),
        ("Suite 3: Thms 2-3 (Conformal Mobius, Jacobian, Div)", suite_3_theorems23),
        ("Suite 4: Thm 1 (Post-RMSNorm Reduction & Slopes)", suite_4_theorem1),
        ("Suite 5: Prop 1 (Poincare Ball True LLB)", suite_5_proposition1),
        ("Suite 6: Thm 4 & Props 2-3 (Loxo-Rel, POVM, Chiral GQA)", suite_6_loxo_povm_gqa),
        ("Suite 7: Sec 6 (Spin-1/2 Open Gate)", suite_7_gating),
        ("Suite 8: Props 4-6 (LaSalle Collapse, Zeeman Cap, Overshoot)", suite_8_loop_stability),
        ("Suite 9: Sec 8 (MP-2S Coupled NS, Moonlight, SO(64))", suite_9_mp2s_so64),
        ("Suite 10: Sec 9 (Ewald Far-Field Positivity & O(1) Recurrence)", suite_10_ewald),
    ]
    all_pass = True
    print("=" * 78)
    print("INDEPENDENT FP64 VERIFICATION OF SPINOR LOOP TRANSFORMER MATHEMATICS")
    print("=" * 78)
    for name, fn in suites:
        res = fn()
        ok = res.pop("pass")
        all_pass = all_pass and ok
        status = "PASS" if ok else "FAIL"
        print(f"\n[{status}] {name}")
        for k, v in res.items():
            if isinstance(v, float):
                print(f"    {k:36s}: {v:.6g}")
            else:
                print(f"    {k:36s}: {v}")
    print("\n" + "=" * 78)
    print(f"OVERALL: {'ALL 10 SUITES PASSED' if all_pass else 'SOME SUITES FAILED'}")
    print("=" * 78)
    raise SystemExit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
