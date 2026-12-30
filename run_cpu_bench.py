"""Unconfounded CPU micro-benchmark for Spinor Loop Transformer claims.

Tests on strictly zero-overlap Python 3.12 stdlib source bytes (train vs held-out files):
  1. 2x2 Unconfounded Optimizer x Architecture Factorial:
       E0 (RoPE/SwiGLU/RMSNorm) x {AdamW, MP-2S}
       E4_bilin (S^{D-1} Mobius + Pure Bilinear + Abelian damped-RoPE) x {AdamW, MP-2S}
  2. Fair Long-Context Control:
       E0_damped (RoPE + passive decay + 2 NoPE heads) + MP-2S vs E0 vs Spinor arms at T -> 4T
  3. Fixed-R Ballistic Blow-up vs Huginn Fixed-Point Cure:
       E4_bilin (fixed R=3) vs E4_bilin_huginn across R in {1, 2, 3, 4, 6, 8}
  4. Single-Factor Chiral-Pair 2:1 GQA De-Crushing Control (Proposition 3):
       E6 (k2=Jk1, v2=Jv1) vs E6_naive (k2=k1, v2=v1) with SU(2) POVM matrix Softmax
  5. FP64 Spectral Rank Health (r_eff, E_1%) across all 11 stages & unit-sphere norm error.
"""

from __future__ import annotations

import glob
import json
import math
import os
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from spinor_lm import (
    AdamWWithSORetraction,
    MP2SOptimizer,
    ModelConfig,
    SpinorLoopLM,
    max_sphere_norm_error,
    spectral_rank_health,
    wsd_lr,
)

LN2 = math.log(2.0)


def load_stdlib_corpus(seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Build strictly zero-overlap file-level train/val byte arrays from Python 3.12 stdlib."""
    files = sorted(glob.glob("/usr/lib/python3.12/**/*.py", recursive=True))
    files = [f for f in files if os.path.isfile(f) and os.path.getsize(f) >= 1024]
    rng = random.Random(seed)
    rng.shuffle(files)
    split = int(0.85 * len(files))
    train_files, val_files = files[:split], files[split:]

    def read_concat(flist: List[str]) -> np.ndarray:
        chunks = []
        for fp in flist:
            try:
                with open(fp, "rb") as f:
                    data = f.read()
                chunks.append(data + b"\n")
            except OSError:
                continue
        return np.frombuffer(b"".join(chunks), dtype=np.uint8)

    train_bytes = read_concat(train_files)
    val_bytes = read_concat(val_files)
    return train_bytes, val_bytes


def sample_batch(data: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator) -> torch.Tensor:
    max_start = len(data) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    arr = np.stack([data[s : s + seq_len] for s in starts], axis=0)
    return torch.from_numpy(arr.copy())


@torch.no_grad()
def eval_bpc(
    model: SpinorLoopLM,
    val_data: np.ndarray,
    seq_len: int,
    n_windows: int = 16,
    R_override: int | None = None,
    collect_rank: bool = False,
    record_probe: bool = False,
) -> Dict:
    model.eval()
    stride = max(seq_len, (len(val_data) - seq_len) // max(n_windows, 1))
    windows = [val_data[i * stride : i * stride + seq_len] for i in range(n_windows)]
    x_all = torch.from_numpy(np.stack(windows, axis=0).copy())  # (N, T)

    total_nats = 0.0
    total_bytes = 0
    stage_buffers: List[List[torch.Tensor]] = []
    max_norm_err = 0.0
    bs = 4 if seq_len <= 512 else 2

    for i in range(0, len(windows), bs):
        xb = x_all[i : i + bs]
        logits, stages = model(
            xb,
            R_override=R_override,
            collect_stages=collect_rank,
            record_probe=(record_probe and i == 0),
        )
        loss = F.cross_entropy(logits.reshape(-1, 256), xb.long().reshape(-1), reduction="sum")
        total_nats += float(loss.item())
        total_bytes += int(xb.numel())
        if collect_rank and stages is not None:
            if not stage_buffers:
                stage_buffers = [[] for _ in range(len(stages))]
            for idx, st in enumerate(stages):
                stage_buffers[idx].append(st)
            if model.is_spinor:
                max_norm_err = max(max_norm_err, max_sphere_norm_error(stages))

    res = {"bpc": (total_nats / total_bytes) / LN2}
    if collect_rank and stage_buffers:
        r_effs, e1s = [], []
        for buf in stage_buffers:
            cat = torch.cat(buf, dim=0)
            re, e1 = spectral_rank_health(cat)
            r_effs.append(round(re, 3))
            e1s.append(round(e1, 2))
        res["stage_r_eff"] = r_effs
        res["stage_e1_pct"] = e1s
        res["final_r_eff"] = r_effs[-1]
        res["final_e1_pct"] = e1s[-1]
        res["max_sphere_norm_err"] = max_norm_err
    if record_probe:
        res["chiral_probe"] = model.collect_chiral_probes()
    return res


def run_arm(
    label: str,
    arm: str,
    opt_kind: str,
    train_data: np.ndarray,
    val_data: np.ndarray,
    steps: int = 220,
    batch_size: int = 8,
    seq_len: int = 256,
    peak_lr: float = 3.0e-3,
    seed: int = 42,
) -> Dict:
    torch.manual_seed(seed)
    random.seed(seed)
    np_rng = np.random.default_rng(seed)

    cfg = ModelConfig(
        arm=arm,
        dim=96,
        n_heads=4,
        d_ff_base=288,
        d_byte=48,
        n_core=3,
        R_train=3,
        huginn=arm.endswith("_huginn"),
        r_pre_max=4,
        r_bptt=2,
        n_nope_heads=2,
    )
    model = SpinorLoopLM(cfg)
    n_params = model.count_parameters()
    opt = MP2SOptimizer(model, lr=peak_lr, c_rms=0.45, wd=0.01) if opt_kind == "mp2s" else AdamWWithSORetraction(model, lr=peak_lr, wd=0.01)

    t0 = time.time()
    train_curve = []
    nan_steps = 0
    model.train()
    for step in range(steps):
        lr_now = wsd_lr(step, steps, peak_lr, min_ratio=0.05)
        opt.set_lr(lr_now)
        xb = sample_batch(train_data, batch_size, seq_len, np_rng)
        opt.zero_grad()
        opt.set_n_tok(xb.numel())
        logits, _ = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, 256), xb.long().reshape(-1))
        if not torch.isfinite(loss):
            nan_steps += 1
            continue
        loss.backward()
        opt.step(grad_clip=1.0)
        if (step + 1) % 40 == 0 or step == steps - 1:
            bpc_tr = float(loss.item()) / LN2
            train_curve.append((step + 1, round(bpc_tr, 4)))

    train_secs = time.time() - t0
    kb_per_s = (steps * batch_size * seq_len / 1024.0) / max(train_secs, 1e-6)
    opt.close()

    # Held-out evaluations
    ev_256 = eval_bpc(model, val_data, seq_len=256, n_windows=16, R_override=3, collect_rank=True, record_probe=("E6" in arm))
    ev_512 = eval_bpc(model, val_data, seq_len=512, n_windows=8, R_override=3)
    ev_1024 = eval_bpc(model, val_data, seq_len=1024, n_windows=4, R_override=3)

    # Test-time loop extrapolation R in {1, 2, 3, 4, 6, 8}
    loop_sweep = {}
    for R_eval in (1, 2, 3, 4, 6, 8):
        loop_sweep[str(R_eval)] = round(eval_bpc(model, val_data, seq_len=256, n_windows=8, R_override=R_eval)["bpc"], 4)

    out = {
        "label": label,
        "arm": arm,
        "opt": opt_kind,
        "params": n_params,
        "steps": steps,
        "train_secs": round(train_secs, 2),
        "kb_per_s": round(kb_per_s, 2),
        "nan_steps": nan_steps,
        "train_curve": train_curve,
        "val_bpc_256": round(ev_256["bpc"], 4),
        "val_bpc_512": round(ev_512["bpc"], 4),
        "val_bpc_1024": round(ev_1024["bpc"], 4),
        "loop_sweep": loop_sweep,
        "final_r_eff": ev_256.get("final_r_eff", 0.0),
        "final_e1_pct": ev_256.get("final_e1_pct", 0.0),
        "stage_r_eff": ev_256.get("stage_r_eff", []),
        "stage_e1_pct": ev_256.get("stage_e1_pct", []),
        "max_sphere_norm_err": ev_256.get("max_sphere_norm_err", 0.0),
        "chiral_probe": ev_256.get("chiral_probe", {}),
    }
    print(
        f"[{label:24s}] params={n_params:>7,d} | {train_secs:5.1f}s ({kb_per_s:5.1f} KB/s) | "
        f"val 256/512/1024 = {out['val_bpc_256']:.4f} / {out['val_bpc_512']:.4f} / {out['val_bpc_1024']:.4f} | "
        f"R3->R4->R6 = {loop_sweep['3']:.3f}->{loop_sweep['4']:.3f}->{loop_sweep['6']:.3f} | "
        f"r_eff={out['final_r_eff']:.2f} (E1={out['final_e1_pct']:.1f}%)",
        flush=True,
    )
    if out["chiral_probe"]:
        cp = out["chiral_probe"]
        print(
            f"    Chiral Probe: |r(hy,hz)|={cp['abs_r_hy_hz']:.4f}, |hy|={cp['mean_abs_hy']:.4f}, "
            f"|Im a12|={cp['mean_abs_im_a12']:.2e}, kx={cp['mean_kappa_x']:+.3f}, ky={cp['mean_kappa_y']:+.3f}, "
            f"povm_err={cp['max_povm_err']:.2e}",
            flush=True,
        )
    return out


def main():
    torch.set_num_threads(4)
    train_data, val_data = load_stdlib_corpus(seed=42)
    print(f"Loaded zero-overlap Python 3.12 stdlib corpus: train={len(train_data)/1e6:.2f} MB, val={len(val_data)/1e6:.2f} MB\n", flush=True)

    # 8 surgical arms isolating every confound & claim
    plan = [
        ("E0 + AdamW", "E0", "adamw", 240),
        ("E0 + MP-2S", "E0", "mp2s", 240),
        ("E0_damped + MP-2S", "E0_damped", "mp2s", 240),
        ("E4_bilin + AdamW", "E4_bilin", "adamw", 240),
        ("E4_bilin + MP-2S", "E4_bilin", "mp2s", 240),
        ("E4_bilin_huginn + MP-2S", "E4_bilin_huginn", "mp2s", 240),
        ("E6_naive (Colinear) + MP-2S", "E6_naive", "mp2s", 160),
        ("E6 (Chiral 2:1) + MP-2S", "E6", "mp2s", 160),
    ]

    results = []
    for label, arm, opt_kind, steps in plan:
        res = run_arm(label, arm, opt_kind, train_data, val_data, steps=steps, batch_size=8, seq_len=256, peak_lr=3.0e-3, seed=42)
        results.append(res)

    out_path = "/home/antigravity/spinor_repro/cpu_bench_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
