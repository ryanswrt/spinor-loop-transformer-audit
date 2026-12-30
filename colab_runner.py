"""Resumable, L4-24GB-tuned GPU audit runner for Spinor Loop Transformer.

Designed for 1-click execution from Spinor_Loop_Transformer_SingleCell_L4.ipynb:
  - Runs independent FP64 math audit (10 suites)
  - Runs all 8 unconfounded arms with exact parameter parity
  - Saves results after EVERY arm and skips already-completed arms on resume
  - Uses BF16/TF32 on NVIDIA L4/A100/H100 (keeping Spinor Mobius, POVM Z^{-1/2},
    and MP-2S coupled Newton-Schulz in strict FP32/FP64)
  - Prints a compact copy-pasteable Verdict Scorecard and saves plots
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.request
import zipfile
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

PRESETS = {
    # Tiny CPU smoke preset (~5s)
    "smoke": dict(
        dim=48, n_heads=4, d_ff_base=144, d_byte=24,
        batch_size=4, grad_accum=1, seq_len=64,
        steps=4, povm_steps=4, peak_lr=2.5e-3,
        eval_lens=(64, 128), eval_bytes=512,
    ),
    # ~10-12 min total on NVIDIA L4 24GB (< 1 CCU)
    "l4_quick": dict(
        dim=256, n_heads=4, d_ff_base=768, d_byte=96,
        batch_size=16, grad_accum=1, seq_len=1024,
        steps=1000, povm_steps=600, peak_lr=2.0e-3,
        eval_lens=(1024, 2048, 4096, 8192), eval_bytes=131_072,
    ),
    # EXACT 9.8M paper architecture: ~35-45 min total on L4 24GB (~2 CCUs)
    "l4_10m": dict(
        dim=384, n_heads=6, d_ff_base=1088, d_byte=128,
        batch_size=8, grad_accum=2, seq_len=2048,
        steps=2048, povm_steps=1024, peak_lr=1.5e-3,
        eval_lens=(2048, 4096, 8192, 16384), eval_bytes=262_144,
    ),
    # EXACT 9.8M paper architecture at full 4K context: ~2.5 hr on L4 24GB (~5 CCUs)
    "l4_10m_deep": dict(
        dim=384, n_heads=6, d_ff_base=1088, d_byte=128,
        batch_size=4, grad_accum=4, seq_len=4096,
        steps=4096, povm_steps=2048, peak_lr=1.5e-3,
        eval_lens=(4096, 8192, 16384, 32768), eval_bytes=262_144,
    ),
}


def load_enwik8(cache_dir: str, synthetic: bool = False):
    if synthetic:
        rng = np.random.default_rng(0)
        return rng.integers(0, 256, size=32_768, dtype=np.uint8), rng.integers(0, 256, size=8_192, dtype=np.uint8)
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "enwik8")
    if not os.path.exists(path):
        zpath = os.path.join(cache_dir, "enwik8.zip")
        print("Downloading enwik8 (36 MB zip -> 100 MB raw bytes)...", flush=True)
        urllib.request.urlretrieve("http://mattmahoney.net/dc/enwik8.zip", zpath)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(cache_dir)
        os.remove(zpath)
    with open(path, "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    return raw[:90_000_000], raw[90_000_000:]


def sample_batch(data: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator, dev: torch.device) -> torch.Tensor:
    starts = rng.integers(0, len(data) - seq_len - 1, size=batch_size)
    arr = np.stack([data[s : s + seq_len] for s in starts], axis=0)
    return torch.from_numpy(arr.copy()).to(dev, non_blocking=True)


@torch.no_grad()
def eval_bpc(
    model: SpinorLoopLM,
    data: np.ndarray,
    seq_len: int,
    eval_bytes: int,
    dev: torch.device,
    use_bf16: bool,
    R_override: int | None = None,
    collect_rank: bool = False,
    record_probe: bool = False,
) -> Dict:
    model.eval()
    n_win = max(4, eval_bytes // seq_len)
    stride = max(seq_len, (len(data) - seq_len) // n_win)
    windows = [data[i * stride : i * stride + seq_len] for i in range(n_win)]
    x_all = torch.from_numpy(np.stack(windows, axis=0).copy())

    total_nats, total_bytes = 0.0, 0
    stage_bufs: List[List[torch.Tensor]] = []
    max_norm_err = 0.0
    bs = 8 if seq_len <= 1024 else (4 if seq_len <= 4096 else (2 if seq_len <= 8192 else 1))
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.amp.autocast("cpu", enabled=False)

    for i in range(0, len(windows), bs):
        xb = x_all[i : i + bs].to(dev)
        with amp_ctx:
            logits, stages = model(
                xb,
                R_override=R_override,
                collect_stages=collect_rank,
                record_probe=(record_probe and i == 0),
            )
        loss = F.cross_entropy(logits.float().reshape(-1, 256), xb.long().reshape(-1), reduction="sum")
        total_nats += float(loss.item())
        total_bytes += int(xb.numel())
        if collect_rank and stages is not None:
            if not stage_bufs:
                stage_bufs = [[] for _ in range(len(stages))]
            for idx, st in enumerate(stages):
                if sum(t.shape[0] * t.shape[1] for t in stage_bufs[idx]) < 4096:
                    stage_bufs[idx].append(st.cpu())
            if model.is_spinor:
                max_norm_err = max(max_norm_err, max_sphere_norm_error(stages))

    res: Dict = {"bpc": (total_nats / total_bytes) / LN2}
    if collect_rank and stage_bufs:
        r_effs, e1s = [], []
        for buf in stage_bufs:
            re, e1 = spectral_rank_health(torch.cat(buf, dim=0))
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
    steps: int,
    cfg: Dict,
    train_data: np.ndarray,
    val_data: np.ndarray,
    dev: torch.device,
    use_bf16: bool,
    seed: int = 42,
) -> Dict:
    torch.manual_seed(seed)
    random.seed(seed)
    np_rng = np.random.default_rng(seed)

    mcfg = ModelConfig(
        arm=arm,
        dim=cfg["dim"],
        n_heads=cfg["n_heads"],
        d_ff_base=cfg["d_ff_base"],
        d_byte=cfg["d_byte"],
        n_core=3,
        R_train=3,
        huginn=arm.endswith("_huginn"),
        r_pre_max=5,
        r_bptt=2,
        n_nope_heads=2,
    )
    model = SpinorLoopLM(mcfg).to(dev)
    n_params = model.count_parameters()
    peak_lr = cfg["peak_lr"]
    opt = (
        MP2SOptimizer(model, lr=peak_lr, c_rms=0.45, wd=0.01)
        if opt_kind == "mp2s"
        else AdamWWithSORetraction(model, lr=peak_lr, wd=0.01)
    )

    B, GA, T = cfg["batch_size"], cfg["grad_accum"], cfg["seq_len"]
    # Dense O(M^2) POVM uses extra activation memory; auto-split microbatch if needed on 24GB L4
    is_povm = arm in ("E1", "E2", "E2_huginn", "E6", "E6_naive")
    if is_povm and T >= 2048 and B > 4:
        GA = GA * (B // 4)
        B = 4
    eff_B = B * GA

    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.amp.autocast("cpu", enabled=False)
    t0 = time.time()
    curve = []
    nan_steps = 0
    model.train()
    log_every = max(1, steps // 5)

    for step in range(steps):
        opt.set_lr(wsd_lr(step, steps, peak_lr, min_ratio=0.05))
        opt.zero_grad()
        opt.set_n_tok(eff_B * T)
        loss_val = 0.0
        bad = False
        for _ in range(GA):
            xb = sample_batch(train_data, B, T, np_rng, dev)
            with amp_ctx:
                logits, _ = model(xb)
                loss = F.cross_entropy(logits.float().reshape(-1, 256), xb.long().reshape(-1)) / float(GA)
            if not torch.isfinite(loss):
                bad = True
                break
            loss.backward()
            loss_val += float(loss.item())
        if bad:
            nan_steps += 1
            continue
        opt.step(grad_clip=1.0)
        if (step + 1) % log_every == 0 or step == steps - 1:
            bpc_tr = loss_val / LN2
            curve.append((step + 1, round(bpc_tr, 4)))
            print(f"  [{label}] step {step+1}/{steps} | train_bpc={bpc_tr:.4f} | {time.time()-t0:.0f}s", flush=True)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_secs = time.time() - t0
    kb_s = (steps * eff_B * T / 1024.0) / max(train_secs, 1e-6)
    opt.close()

    # Context-length evaluation (cap eager O(M^2) POVM at 4096 bytes on 24GB L4)
    ctx_bpc = {}
    base_rank: Dict = {}
    probe_out: Dict = {}
    for L_ev in cfg["eval_lens"]:
        if is_povm and L_ev > min(4096, 4 * T):
            continue
        is_base = (L_ev == T)
        ev = eval_bpc(
            model, val_data, seq_len=L_ev, eval_bytes=cfg["eval_bytes"],
            dev=dev, use_bf16=use_bf16, R_override=3,
            collect_rank=is_base, record_probe=(is_base and is_povm),
        )
        ctx_bpc[str(L_ev)] = round(ev["bpc"], 4)
        if is_base:
            base_rank = ev
            probe_out = ev.get("chiral_probe", {})

    # Loop extrapolation R in {1, 2, 3, 4, 6, 8, 12}
    loop_bpc = {}
    for R_ev in (1, 2, 3, 4, 6, 8, 12):
        ev_r = eval_bpc(
            model, val_data, seq_len=T, eval_bytes=min(cfg["eval_bytes"], 65_536),
            dev=dev, use_bf16=use_bf16, R_override=R_ev,
        )
        loop_bpc[str(R_ev)] = round(ev_r["bpc"], 4)

    res = {
        "label": label, "arm": arm, "opt": opt_kind, "params": n_params,
        "steps": steps, "train_secs": round(train_secs, 1), "kb_per_s": round(kb_s, 1),
        "nan_steps": nan_steps, "train_curve": curve, "ctx_bpc": ctx_bpc, "loop_bpc": loop_bpc,
        "final_r_eff": base_rank.get("final_r_eff", 0.0),
        "final_e1_pct": base_rank.get("final_e1_pct", 0.0),
        "stage_r_eff": base_rank.get("stage_r_eff", []),
        "stage_e1_pct": base_rank.get("stage_e1_pct", []),
        "max_sphere_norm_err": base_rank.get("max_sphere_norm_err", 0.0),
        "chiral_probe": probe_out,
    }
    print(
        f"DONE [{label:24s}] {n_params/1e6:.2f}M | {train_secs:5.1f}s ({kb_s:6.1f} KB/s) | "
        f"val@{T}={ctx_bpc[str(T)]:.4f} | R3/R4/R6={loop_bpc['3']:.3f}/{loop_bpc['4']:.3f}/{loop_bpc['6']:.3f} | "
        f"r_eff={res['final_r_eff']:.2f} (E1={res['final_e1_pct']:.1f}%)",
        flush=True,
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def render_plots_and_scorecard(results: List[Dict], cfg: Dict, preset: str, gpu_name: str, out_dir: str):
    by_label = {r["label"]: r for r in results}
    T_base = str(cfg["seq_len"])

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f"Spinor Loop Transformer — Unconfounded Audit ({preset}, {gpu_name})", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    f_labels = ["E0 + AdamW", "E0 + MP-2S", "E0_damped + MP-2S", "E4_bilin + AdamW", "E4_bilin + MP-2S", "E4_bilin_huginn + MP-2S"]
    f_names = [k for k in f_labels if k in by_label]
    f_vals = [by_label[k]["ctx_bpc"][T_base] for k in f_names]
    bars = ax.barh(f_names, f_vals, color=["#c0392b", "#e67e22", "#f39c12", "#2980b9", "#27ae60", "#16a085"][: len(f_names)])
    ax.invert_yaxis()
    ax.set_xlabel(f"Held-out BPC @ {T_base}B (lower = better)")
    ax.set_title("A. Unconfounded Optimizer × Architecture")
    for bar, v in zip(bars, f_vals):
        ax.text(v + 0.002, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=9)

    ax = axes[0, 1]
    for lbl, st in [("E0 + AdamW", "r--o"), ("E0 + MP-2S", "r-s"), ("E0_damped + MP-2S", "m-^"), ("E4_bilin + MP-2S", "b-o"), ("E4_bilin_huginn + MP-2S", "g-D")]:
        if lbl in by_label:
            cb = by_label[lbl]["ctx_bpc"]
            xs = [int(k) for k in cb]
            ax.plot(xs, [cb[str(x)] for x in xs], st, label=lbl, lw=2)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Context length (bytes)")
    ax.set_ylabel("Held-out BPC")
    ax.set_title("B. Zero-Shot Context Extrapolation")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    for lbl, st in [("E0 + MP-2S", "r--s"), ("E4_bilin + MP-2S", "b--o"), ("E4_bilin_huginn + MP-2S", "g-D")]:
        if lbl in by_label:
            lb = by_label[lbl]["loop_bpc"]
            rs = [int(k) for k in lb]
            ax.plot(rs, [min(lb[str(r)], 4.5) for r in rs], st, label=lbl, lw=2)
    ax.axvline(3, color="gray", ls=":", label="R_train=3")
    ax.set_xlabel("Test-time recurrence cycles R")
    ax.set_ylabel("Held-out BPC (clipped at 4.5)")
    ax.set_title("C. Fixed-R Blow-Up vs. Huginn Cure")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    for lbl, st in [("E0 + AdamW", "r--o"), ("E0 + MP-2S", "r-s"), ("E4_bilin + MP-2S", "b-o"), ("E4_bilin_huginn + MP-2S", "g-D")]:
        if lbl in by_label:
            sr = by_label[lbl]["stage_r_eff"]
            ax.plot(range(len(sr)), sr, st, label=lbl, lw=2)
    ax.set_yscale("log", base=2)
    ax.set_xlabel("Stage (0=pre, 1..9=core, 10=coda)")
    ax.set_ylabel("FP64 Effective Rank r_eff")
    ax.set_title("D. Stage-by-Stage Activation Rank Health")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    png_path = os.path.join(out_dir, f"audit_{preset}.png")
    plt.savefig(png_path, dpi=150)
    plt.close(fig)

    # Compact mobile copy-pasteable scorecard
    lines = [
        "=" * 68,
        f"SPINOR AUDIT SCORECARD ({preset} | {gpu_name})",
        "=" * 68,
    ]
    for r in results:
        lb = r["loop_bpc"]
        ctx_str = "/".join(f"{v:.4f}" for v in r["ctx_bpc"].values())
        lines.append(
            f"{r['label']:24s} | {r['params']/1e6:4.2f}M | {r['kb_per_s']:5.1f}KB/s | "
            f"ctx={ctx_str} | R3/4/6={lb['3']:.3f}/{lb['4']:.3f}/{lb['6']:.3f} | "
            f"reff={r['final_r_eff']:.1f}({r['final_e1_pct']:.0f}%)"
        )
    if all(k in by_label for k in ("E0 + AdamW", "E0 + MP-2S", "E4_bilin + AdamW", "E4_bilin + MP-2S")):
        e0_a = by_label["E0 + AdamW"]["ctx_bpc"][T_base]
        e0_m = by_label["E0 + MP-2S"]["ctx_bpc"][T_base]
        e4_a = by_label["E4_bilin + AdamW"]["ctx_bpc"][T_base]
        e4_m = by_label["E4_bilin + MP-2S"]["ctx_bpc"][T_base]
        lines += [
            "-" * 68,
            f"1. Optimizer effect on E0 (MP-2S - AdamW)  : {e0_m - e0_a:+.4f} bpc",
            f"2. Arch effect under AdamW (E4 - E0)       : {e4_a - e0_a:+.4f} bpc",
            f"3. Arch effect under MP-2S (E4 - E0)       : {e4_m - e0_m:+.4f} bpc",
        ]
    if "E0_damped + MP-2S" in by_label and "E0 + MP-2S" in by_label and "E4_bilin + MP-2S" in by_label:
        L_max = str(max(int(k) for k in by_label["E0 + MP-2S"]["ctx_bpc"]))
        lines.append(
            f"4. Long-ctx @{L_max}: E0={by_label['E0 + MP-2S']['ctx_bpc'][L_max]:.4f} | "
            f"E0_damped={by_label['E0_damped + MP-2S']['ctx_bpc'][L_max]:.4f} | "
            f"E4_bilin={by_label['E4_bilin + MP-2S']['ctx_bpc'][L_max]:.4f}"
        )
    if "E4_bilin_huginn + MP-2S" in by_label and "E4_bilin + MP-2S" in by_label:
        e4r = by_label["E4_bilin + MP-2S"]["loop_bpc"]
        hur = by_label["E4_bilin_huginn + MP-2S"]["loop_bpc"]
        lines.append(f"5. Fixed-R R3->R4: {e4r['4'] - e4r['3']:+.4f} | Huginn R3->R6: {hur['6'] - hur['3']:+.4f}")
    if "E6 (Chiral 2:1 GQA)" in by_label and "E6_naive (Colinear)" in by_label:
        e6n, e6c = by_label["E6_naive (Colinear)"], by_label["E6 (Chiral 2:1 GQA)"]
        pn, pc = e6n["chiral_probe"], e6c["chiral_probe"]
        lines.append(
            f"6. Chiral GQA (E6 - E6_n): {e6c['ctx_bpc'][T_base] - e6n['ctx_bpc'][T_base]:+.4f} bpc | "
            f"|r|: {pn.get('abs_r_hy_hz', 0):.3f}->{pc.get('abs_r_hy_hz', 0):.3f} | "
            f"ky: {pn.get('mean_kappa_y', 0):+.3f}->{pc.get('mean_kappa_y', 0):+.3f}"
        )
    lines.append("=" * 68)
    txt = "\n".join(lines)
    print("\n" + txt, flush=True)
    with open(os.path.join(out_dir, f"scorecard_{preset}.txt"), "w") as f:
        f.write(txt + "\n")
    return png_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="l4_quick", choices=list(PRESETS.keys()))
    ap.add_argument("--out-dir", default="audit_outputs")
    ap.add_argument("--skip-math", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cfg = PRESETS[args.preset]

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        torch.set_float32_matmul_precision("high")
        use_bf16 = torch.cuda.is_bf16_supported()
        print(f"GPU: {gpu_name} ({vram:.1f} GiB VRAM) | BF16={use_bf16} | Preset={args.preset}", flush=True)
    else:
        dev = torch.device("cpu")
        gpu_name = "CPU"
        use_bf16 = False
        print(f"Device: CPU | Preset={args.preset}", flush=True)

    if not args.skip_math:
        print("\n>>> Running 10-suite FP64 math audit...", flush=True)
        subprocess.run([sys.executable, "verify_derivations.py"], check=True)

    train_data, val_data = load_enwik8(args.out_dir, synthetic=(args.preset == "smoke"))

    plan = [
        ("E0 + AdamW",              "E0",              "adamw", cfg["steps"]),
        ("E0 + MP-2S",              "E0",              "mp2s",  cfg["steps"]),
        ("E0_damped + MP-2S",       "E0_damped",       "mp2s",  cfg["steps"]),
        ("E4_bilin + AdamW",        "E4_bilin",        "adamw", cfg["steps"]),
        ("E4_bilin + MP-2S",        "E4_bilin",        "mp2s",  cfg["steps"]),
        ("E4_bilin_huginn + MP-2S", "E4_bilin_huginn", "mp2s",  cfg["steps"]),
        ("E6_naive (Colinear)",     "E6_naive",        "mp2s",  cfg["povm_steps"]),
        ("E6 (Chiral 2:1 GQA)",     "E6",              "mp2s",  cfg["povm_steps"]),
    ]

    json_path = os.path.join(args.out_dir, f"audit_{args.preset}.json")
    results: List[Dict] = []
    done_labels = set()
    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            results = json.load(f)
        done_labels = {r["label"] for r in results}
        print(f"Resuming from {json_path}: skipping {len(done_labels)} completed arms.", flush=True)

    for label, arm, opt_kind, steps in plan:
        if label in done_labels:
            print(f"SKIP (already completed): {label}", flush=True)
            continue
        res = run_arm(label, arm, opt_kind, steps, cfg, train_data, val_data, dev, use_bf16, seed=args.seed)
        results.append(res)
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)

    png_path = render_plots_and_scorecard(results, cfg, args.preset, gpu_name, args.out_dir)
    print(f"Saved JSON -> {json_path}\nSaved Plot -> {png_path}", flush=True)


if __name__ == "__main__":
    main()
