"""Builds the self-contained Google Colab audit notebook:
   Spinor_Loop_Transformer_Audit.ipynb

Embeds the verified FP64 math audit + PyTorch SpinorLoopLM + MP-2S(p=1/2) code
directly inside the notebook so it runs cleanly on Colab L4/A100 GPUs with zero
external private dependencies.
"""

from __future__ import annotations

import json
import os
import nbformat as nbf


def md_cell(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code_cell(code: str):
    return nbf.v4.new_code_cell(code.strip())


def build_notebook(out_path: str, cpu_summary_md: str = ""):
    with open("/home/antigravity/spinor_repro/verify_derivations.py", "r") as f:
        verify_src = f.read()
    with open("/home/antigravity/spinor_repro/spinor_lm.py", "r") as f:
        spinor_src = f.read()

    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "A100"},
    }

    cells = []

    # 1. Title & Audit Plan
    cells.append(md_cell(f"""
# Spinor Loop Transformer — Independent GPU Audit Notebook

**Paper:** *From Non-Local Open Spinor Dynamics to the Looped Transformer* (`evaccorp/spinor_loop_transformer`)

Because the repository currently releases only the 101-page PDF (no code, logs, or checkpoints), this self-contained notebook reproduces the paper's exact architecture and `MP-2S(p=1/2)` optimizer from first principles and runs the **missing unconfounded controls** on a Google Colab GPU (T4 / L4 / A100):

1. **Part 1 — Independent FP64 Math Audit (10 Suites):** Verifies Majorana–$\\mathrm{{Spin}}^+(D,1)$ closure, conformal Möbius boost & Jacobian, Poincaré-ball LLB trapping, $\\varepsilon$-Loxo-Rel + Born–Löwdin SU(2) POVM, Chiral-Pair 2:1 GQA de-crushing, LaSalle collapse + Zeeman cap, MP-2S coupled Newton–Schulz, and Ewald $O(1)$ recurrence.
2. **Part 2 — Unconfounded $2\\times 2$ Factorial (`Architecture × Optimizer`):** Tests `E0` (RoPE + SwiGLU + RMSNorm) with **both `AdamW` and `MP-2S`** against $S^{{D-1}}$ Conformal Möbius + Activation-Free Pure Bilinear (`E4_bilin` / `E2`) with **both `AdamW` and `MP-2S`**. *(In the paper, `E0` only ran with `AdamW` while all Spinor arms used `MP-2S`.)*
3. **Part 3 — Fair Long-Context Control ($T \\to 8T/16T$):** Compares vanilla RoPE (`E0`) vs. a **fair** `E0_damped` baseline (RoPE + passive decay + 2 NoPE heads) vs. Spinor arms.
4. **Part 4 — Fixed-$R$ Ballistic Blow-Up vs. Huginn Fixed-Point Cure ($R = 1 \\dots 12$):** Reproduces Figure 7(b) and tests whether Huginn randomized detached pre-loops turn blow-up into monotonic test-time depth improvement.
5. **Part 5 — Single-Factor Chiral-Pair 2:1 GQA Control (`E6` vs. `E6_naive`):** Isolates $(\\mathbf{{k}}_2, \\mathbf{{v}}_2) = (J\\mathbf{{k}}_1, J\\mathbf{{v}}_1)$ vs. $(\\mathbf{{k}}_1, \\mathbf{{v}}_1)$ at exact parameter parity and runs the post-training empirical de-crushing probe ($|r(h_y, h_z)|$, learned $\\kappa_y$, $|\\mathrm{{Im}}\\,a_{{12}}|$).
6. **Part 6 — Stage-by-Stage FP64 Spectral Rank Health ($r_{{\\text{{eff}}}}, E_1\\%$):** Reproduces Figure 8.

{cpu_summary_md}

> **Colab tip:** Select **Runtime → Change runtime type → A100 GPU** (or **L4 GPU**). Start with `PRESET = "fast_audit"` (~5 min on A100, ~2–5 CCUs), then scale up to `"paper_10m_medium"` or `"paper_10m_full"` if the results hold!
"""))

    # 2. Hardware check & preset config
    cells.append(code_cell("""
import os, sys, math, time, json, random, urllib.request, zipfile
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

print("PyTorch:", torch.__version__)
if torch.cuda.is_available():
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GiB VRAM)")
    torch.set_float32_matmul_precision("high")  # TF32 Tensor Cores like paper
    USE_BF16 = torch.cuda.is_bf16_supported()
else:
    dev = torch.device("cpu")
    gpu_name = "CPU"
    USE_BF16 = False
    print("WARNING: No GPU detected! Switch Runtime -> Change runtime type -> L4/A100 GPU.")

# ============================================================================
# CHOOSE YOUR RUN PRESET HERE
# ============================================================================
#   "fast_audit"       : ~3.0M params (D=256, H=4, dh=64), T=1024, 1000 steps (~5 min on A100, ~12 min on L4)
#   "paper_10m_medium" : EXACT 9.8M params (D=384, H=6, dh=64), T=2048, 2048 steps (~20 min on A100)
#   "paper_10m_full"   : EXACT 9.8M params (D=384, H=6, dh=64), T=4096, 8192 steps (~90 min on A100)
PRESET = "fast_audit"

PRESETS = {
    "fast_audit": dict(
        dim=256, n_heads=4, d_ff_base=768, d_byte=96,
        batch_size=16, seq_len=1024, steps=1000, povm_steps=600,
        peak_lr=2.0e-3, eval_lens=(1024, 2048, 4096, 8192),
    ),
    "paper_10m_medium": dict(
        dim=384, n_heads=6, d_ff_base=1088, d_byte=128,
        batch_size=16, seq_len=2048, steps=2048, povm_steps=1024,
        peak_lr=1.5e-3, eval_lens=(2048, 4096, 8192, 16384),
    ),
    "paper_10m_full": dict(
        dim=384, n_heads=6, d_ff_base=1088, d_byte=128,
        batch_size=16, seq_len=4096, steps=8192, povm_steps=4096,
        peak_lr=1.5e-3, eval_lens=(4096, 8192, 16384, 32768),
    ),
}
CFG = PRESETS[PRESET]
print(f"Active preset: {PRESET} -> {CFG}")
"""))

    # 3. Write embedded verify_derivations.py & run FP64 math audit
    cells.append(md_cell("## Part 1: Independent FP64 Mathematical Verification (10 Suites)"))
    cells.append(code_cell(f"""
verify_code = {verify_src!r}
with open("verify_derivations.py", "w") as f:
    f.write(verify_code)

!python3 verify_derivations.py
"""))

    # 4. Write embedded spinor_lm.py & run causality / parity sanity checks
    cells.append(md_cell("## Part 2: Architecture & `MP-2S(p=1/2)` Implementation + Unit Tests"))
    cells.append(code_cell(f"""
spinor_code = {spinor_src!r}
with open("spinor_lm.py", "w") as f:
    f.write(spinor_code)

import importlib, spinor_lm
importlib.reload(spinor_lm)
from spinor_lm import (
    ModelConfig, SpinorLoopLM, MP2SOptimizer, AdamWWithSORetraction,
    wsd_lr, spectral_rank_health, max_sphere_norm_error,
)

# Verify exact parameter parity & zero causal leakage at chosen preset scale
print("Parameter parity at preset scale:")
for arm in ["E0", "E0_damped", "E4_bilin", "E4_bilin_huginn", "E6_naive", "E6"]:
    m = SpinorLoopLM(ModelConfig(arm=arm, dim=CFG["dim"], n_heads=CFG["n_heads"], d_ff_base=CFG["d_ff_base"], d_byte=CFG["d_byte"]))
    print(f"  {{arm:16s}}: {{m.count_parameters():>10,d}} params")

# Causality check on GPU/CPU
m_chk = SpinorLoopLM(ModelConfig(arm="E6", dim=CFG["dim"], n_heads=CFG["n_heads"], d_ff_base=CFG["d_ff_base"], d_byte=CFG["d_byte"])).to(dev).eval()
x1 = torch.randint(0, 256, (1, 64), device=dev)
x2 = x1.clone(); x2[0, 33] = (x2[0, 33] + 1) % 256
with torch.no_grad():
    y1, st1 = m_chk(x1, collect_stages=True)
    y2, _ = m_chk(x2)
leak = (y1[:, :34, :] - y2[:, :34, :]).abs().max().item()
assert leak == 0.0, f"Future leak detected: {{leak}}"
print(f"[PASS] Zero causal leakage ({{leak:.1e}}) | Max sphere norm error: {{max_sphere_norm_error(st1):.2e}}")
del m_chk
if torch.cuda.is_available():
    torch.cuda.empty_cache()
"""))

    # 5. Download clean byte-level corpus (enwik8 100 MB Wikipedia XML bytes, standard BPC benchmark!)
    cells.append(md_cell("""
## Part 3: Clean Byte-Level Corpus (`enwik8` — 100 MB Standard BPC Benchmark)

We download the classic **enwik8** (100,000,000 raw UTF-8 Wikipedia bytes, standard byte-level LM benchmark) with a strictly zero-overlap split:
- **Train:** first 90 MB (`0 .. 90,000,000`)
- **Validation / Holdout:** last 10 MB (`90,000,000 .. 100,000,000`) — zero overlap with training bytes.
"""))
    cells.append(code_cell("""
ENWIK8_PATH = "enwik8"
if not os.path.exists(ENWIK8_PATH):
    print("Downloading enwik8 (36 MB compressed -> 100 MB raw bytes)...")
    url = "http://mattmahoney.net/dc/enwik8.zip"
    urllib.request.urlretrieve(url, "enwik8.zip")
    with zipfile.ZipFile("enwik8.zip", "r") as zf:
        zf.extractall(".")
    os.remove("enwik8.zip")

with open(ENWIK8_PATH, "rb") as f:
    raw = np.frombuffer(f.read(), dtype=np.uint8)

train_data = raw[:90_000_000]
val_data = raw[90_000_000:]
print(f"Loaded enwik8: train={len(train_data)/1e6:.1f} MB, zero-overlap holdout={len(val_data)/1e6:.1f} MB")
"""))

    # 6. Training & Evaluation Harness
    cells.append(md_cell("## Part 4: Unconfounded Training & Evaluation Harness"))
    cells.append(code_cell("""
LN2 = math.log(2.0)

def sample_batch(data: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator) -> torch.Tensor:
    starts = rng.integers(0, len(data) - seq_len - 1, size=batch_size)
    arr = np.stack([data[s : s + seq_len] for s in starts], axis=0)
    return torch.from_numpy(arr.copy()).to(dev, non_blocking=True)

@torch.no_grad()
def eval_bpc(
    model: SpinorLoopLM,
    data: np.ndarray,
    seq_len: int,
    eval_bytes_budget: int = 262_144,  # 256 KiB exact strided holdout windows
    R_override: int | None = None,
    collect_rank: bool = False,
    record_probe: bool = False,
):
    model.eval()
    n_win = max(4, eval_bytes_budget // seq_len)
    stride = max(seq_len, (len(data) - seq_len) // n_win)
    windows = [data[i * stride : i * stride + seq_len] for i in range(n_win)]
    x_all = torch.from_numpy(np.stack(windows, axis=0).copy())

    total_nats, total_bytes = 0.0, 0
    stage_bufs = []
    max_norm_err = 0.0
    # Adaptive batch size to avoid OOM at 16K-32K
    bs = 8 if seq_len <= 2048 else (4 if seq_len <= 8192 else 1)

    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if USE_BF16 else torch.amp.autocast("cpu", enabled=False)
    for i in range(0, len(windows), bs):
        xb = x_all[i : i + bs].to(dev)
        with amp_ctx:
            logits, stages = model(
                xb, R_override=R_override,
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
                # Keep at most 4096 latent sites per stage for fast FP64 eigendecomp
                if sum(t.shape[0] * t.shape[1] for t in stage_bufs[idx]) < 4096:
                    stage_bufs[idx].append(st.cpu())
            if model.is_spinor:
                max_norm_err = max(max_norm_err, max_sphere_norm_error(stages))

    res = {"bpc": (total_nats / total_bytes) / LN2}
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

def run_experiment(label: str, arm: str, opt_kind: str, steps: int, seed: int = 42):
    torch.manual_seed(seed)
    random.seed(seed)
    np_rng = np.random.default_rng(seed)

    mcfg = ModelConfig(
        arm=arm,
        dim=CFG["dim"],
        n_heads=CFG["n_heads"],
        d_ff_base=CFG["d_ff_base"],
        d_byte=CFG["d_byte"],
        n_core=3,
        R_train=3,
        huginn=arm.endswith("_huginn"),
        r_pre_max=5,
        r_bptt=2,
        n_nope_heads=2,
    )
    model = SpinorLoopLM(mcfg).to(dev)
    n_params = model.count_parameters()
    peak_lr = CFG["peak_lr"]
    opt = (
        MP2SOptimizer(model, lr=peak_lr, c_rms=0.45, wd=0.01)
        if opt_kind == "mp2s"
        else AdamWWithSORetraction(model, lr=peak_lr, wd=0.01)
    )

    B, T = CFG["batch_size"], CFG["seq_len"]
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if USE_BF16 else torch.amp.autocast("cpu", enabled=False)

    t0 = time.time()
    curve = []
    nan_steps = 0
    model.train()
    for step in range(steps):
        opt.set_lr(wsd_lr(step, steps, peak_lr, min_ratio=0.05))
        xb = sample_batch(train_data, B, T, np_rng)
        opt.zero_grad()
        opt.set_n_tok(xb.numel())
        with amp_ctx:
            logits, _ = model(xb)
            loss = F.cross_entropy(logits.float().reshape(-1, 256), xb.long().reshape(-1))
        if not torch.isfinite(loss):
            nan_steps += 1
            continue
        loss.backward()
        opt.step(grad_clip=1.0)
        if (step + 1) % max(1, steps // 10) == 0 or step == steps - 1:
            curve.append((step + 1, round(float(loss.item()) / LN2, 4)))

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_secs = time.time() - t0
    kb_s = (steps * B * T / 1024.0) / max(train_secs, 1e-6)
    opt.close()

    # Evaluate across context lengths (cap POVM arms at 4x training len to avoid O(M^2) OOM in eager PyTorch)
    ctx_bpc = {}
    is_povm = arm in ("E1", "E2", "E2_huginn", "E6", "E6_naive")
    base_rank = None
    probe_out = {}
    for L_ev in CFG["eval_lens"]:
        if is_povm and L_ev > 4 * T:
            continue
        is_base = (L_ev == T)
        ev = eval_bpc(model, val_data, seq_len=L_ev, R_override=3, collect_rank=is_base, record_probe=(is_base and is_povm))
        ctx_bpc[str(L_ev)] = round(ev["bpc"], 4)
        if is_base:
            base_rank = ev
            probe_out = ev.get("chiral_probe", {})

    # Test-time loop extrapolation R in {1, 2, 3, 4, 6, 8, 12}
    loop_bpc = {}
    for R_ev in (1, 2, 3, 4, 6, 8, 12):
        ev_r = eval_bpc(model, val_data, seq_len=T, eval_bytes_budget=131_072, R_override=R_ev)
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
        f"[{label:26s}] {n_params/1e6:.2f}M | {train_secs:5.1f}s ({kb_s:6.1f} KB/s) | "
        f"val@{T}={ctx_bpc[str(T)]:.4f} | ctx={ctx_bpc} | "
        f"R3/R4/R6={loop_bpc['3']:.3f}/{loop_bpc['4']:.3f}/{loop_bpc['6']:.3f} | "
        f"r_eff={res['final_r_eff']:.2f} (E1={res['final_e1_pct']:.1f}%)"
    )
    if probe_out:
        print(f"    Chiral probe: {probe_out}")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res
"""))

    # 7. Run all 8 unconfounded arms
    cells.append(md_cell("## Part 5: Run Full Unconfounded Audit Suite"))
    cells.append(code_cell("""
PLAN = [
    # 2x2 Unconfounded Factorial: {E0, Spinor-Bilinear} x {AdamW, MP-2S}
    ("E0 + AdamW",              "E0",              "adamw", CFG["steps"]),
    ("E0 + MP-2S",              "E0",              "mp2s",  CFG["steps"]),
    ("E0_damped + MP-2S",       "E0_damped",       "mp2s",  CFG["steps"]),
    ("E4_bilin + AdamW",        "E4_bilin",        "adamw", CFG["steps"]),
    ("E4_bilin + MP-2S",        "E4_bilin",        "mp2s",  CFG["steps"]),
    # Huginn Fixed-Point Loop Cure
    ("E4_bilin_huginn + MP-2S", "E4_bilin_huginn", "mp2s",  CFG["steps"]),
    # Single-Factor Chiral-Pair 2:1 GQA Control (E6 vs E6_naive)
    ("E6_naive (Colinear)",     "E6_naive",        "mp2s",  CFG["povm_steps"]),
    ("E6 (Chiral 2:1 GQA)",     "E6",              "mp2s",  CFG["povm_steps"]),
]

RESULTS = []
for label, arm, opt_kind, steps in PLAN:
    RESULTS.append(run_experiment(label, arm, opt_kind, steps=steps, seed=42))

with open(f"colab_audit_{PRESET}.json", "w") as f:
    json.dump(RESULTS, f, indent=2)
print(f"Saved results to colab_audit_{PRESET}.json")
"""))

    # 8. Plots & Automated Verdict Scorecard
    cells.append(md_cell("## Part 6: Plots & Automated Verdict Scorecard"))
    cells.append(code_cell("""
by_label = {r["label"]: r for r in RESULTS}
T_base = str(CFG["seq_len"])

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(f"Spinor Loop Transformer — Unconfounded GPU Audit ({PRESET}, {gpu_name})", fontsize=14, fontweight="bold")

# Panel A: 2x2 Unconfounded Factorial (BPC at T_base, lower is better)
ax = axes[0, 0]
f_labels = ["E0 + AdamW", "E0 + MP-2S", "E0_damped + MP-2S", "E4_bilin + AdamW", "E4_bilin + MP-2S", "E4_bilin_huginn + MP-2S"]
f_vals = [by_label[k]["ctx_bpc"][T_base] for k in f_labels if k in by_label]
f_names = [k for k in f_labels if k in by_label]
colors = ["#c0392b", "#e67e22", "#f39c12", "#2980b9", "#27ae60", "#16a085"][:len(f_names)]
bars = ax.barh(f_names, f_vals, color=colors)
ax.invert_yaxis()
ax.set_xlabel(f"Held-out BPC @ {T_base} bytes (lower = better)")
ax.set_title("A. Unconfounded Optimizer × Architecture Control")
for bar, v in zip(bars, f_vals):
    ax.text(v + 0.002, bar.get_y() + bar.get_height()/2, f"{v:.4f}", va="center", fontsize=9)

# Panel B: Context Extrapolation (T -> 8T)
ax = axes[0, 1]
for lbl, style in [
    ("E0 + AdamW", "r--o"),
    ("E0 + MP-2S", "r-s"),
    ("E0_damped + MP-2S", "m-^"),
    ("E4_bilin + MP-2S", "b-o"),
    ("E4_bilin_huginn + MP-2S", "g-D"),
]:
    if lbl not in by_label:
        continue
    cb = by_label[lbl]["ctx_bpc"]
    xs = [int(k) for k in cb.keys()]
    ys = [cb[str(x)] for x in xs]
    ax.plot(xs, ys, style, label=lbl, linewidth=2)
ax.set_xscale("log", base=2)
ax.set_xlabel("Context length (bytes)")
ax.set_ylabel("Held-out BPC")
ax.set_title("B. Zero-Shot Context Extrapolation (Fair Control Included)")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# Panel C: Test-Time Loop Extrapolation R = 1..12 (Fig 7b)
ax = axes[1, 0]
for lbl, style in [
    ("E0 + MP-2S", "r--s"),
    ("E4_bilin + MP-2S", "b--o"),
    ("E4_bilin_huginn + MP-2S", "g-D"),
]:
    if lbl not in by_label:
        continue
    lb = by_label[lbl]["loop_bpc"]
    rs = [int(k) for k in lb.keys()]
    ys = [min(lb[str(r)], 4.0) for r in rs]  # clip extreme blow-up for readability
    ax.plot(rs, ys, style, label=lbl, linewidth=2)
ax.axvline(3, color="gray", linestyle=":", label="R_train = 3")
ax.set_xlabel("Test-time recurrence cycles R")
ax.set_ylabel("Held-out BPC (clipped at 4.0)")
ax.set_title("C. Fixed-R Ballistic Blow-Up vs. Huginn Cure")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# Panel D: Stage-by-Stage FP64 Effective Rank r_eff (Fig 8a)
ax = axes[1, 1]
for lbl, style in [
    ("E0 + AdamW", "r--o"),
    ("E0 + MP-2S", "r-s"),
    ("E4_bilin + MP-2S", "b-o"),
    ("E4_bilin_huginn + MP-2S", "g-D"),
]:
    if lbl not in by_label:
        continue
    sr = by_label[lbl]["stage_r_eff"]
    ax.plot(range(len(sr)), sr, style, label=lbl, linewidth=2)
ax.set_yscale("log", base=2)
ax.set_xlabel("Stage index (0=prelude, 1..9=core, 10=coda)")
ax.set_ylabel("FP64 Effective Rank r_eff (log2)")
ax.set_title("D. Stage-by-Stage Activation Rank Health")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"colab_audit_{PRESET}.png", dpi=150)
plt.show()

# Automated Scorecard
print("\\n" + "=" * 78)
print("AUTOMATED VERDICT SCORECARD")
print("=" * 78)
e0_a = by_label["E0 + AdamW"]["ctx_bpc"][T_base]
e0_m = by_label["E0 + MP-2S"]["ctx_bpc"][T_base]
e4_a = by_label["E4_bilin + AdamW"]["ctx_bpc"][T_base]
e4_m = by_label["E4_bilin + MP-2S"]["ctx_bpc"][T_base]
print(f"1. Optimizer effect on E0 (MP-2S vs AdamW)       : {e0_m - e0_a:+.4f} bpc  ({e0_a:.4f} -> {e0_m:.4f})")
print(f"2. Pure architecture effect under AdamW (E4 - E0): {e4_a - e0_a:+.4f} bpc  ({e0_a:.4f} -> {e4_a:.4f})")
print(f"3. Pure architecture effect under MP-2S (E4 - E0): {e4_m - e0_m:+.4f} bpc  ({e0_m:.4f} -> {e4_m:.4f})")

L_max = str(max(int(k) for k in by_label["E0 + MP-2S"]["ctx_bpc"]))
print(f"4. Long-context @{L_max}: E0={by_label['E0 + MP-2S']['ctx_bpc'][L_max]:.4f} | "
      f"E0_damped={by_label['E0_damped + MP-2S']['ctx_bpc'][L_max]:.4f} | "
      f"E4_bilin={by_label['E4_bilin + MP-2S']['ctx_bpc'][L_max]:.4f}")

e4_r3, e4_r4 = by_label["E4_bilin + MP-2S"]["loop_bpc"]["3"], by_label["E4_bilin + MP-2S"]["loop_bpc"]["4"]
hu_r3, hu_r6 = by_label["E4_bilin_huginn + MP-2S"]["loop_bpc"]["3"], by_label["E4_bilin_huginn + MP-2S"]["loop_bpc"]["6"]
print(f"5. Fixed-R blow-up (E4 R=3 -> R=4)               : {e4_r4 - e4_r3:+.4f} bpc  ({e4_r3:.4f} -> {e4_r4:.4f})")
print(f"6. Huginn depth scaling (R=3 -> R=6)             : {hu_r6 - hu_r3:+.4f} bpc  ({hu_r3:.4f} -> {hu_r6:.4f})")

e6n = by_label["E6_naive (Colinear)"]
e6c = by_label["E6 (Chiral 2:1 GQA)"]
print(f"7. Chiral-Pair 2:1 GQA vs Colinear (E6 - E6_n)   : {e6c['ctx_bpc'][T_base] - e6n['ctx_bpc'][T_base]:+.4f} bpc "
      f"| |r(hy,hz)|: {e6n['chiral_probe']['abs_r_hy_hz']:.3f} -> {e6c['chiral_probe']['abs_r_hy_hz']:.3f} "
      f"| ky: {e6n['chiral_probe']['mean_kappa_y']:+.3f} -> {e6c['chiral_probe']['mean_kappa_y']:+.3f}")
"""))

    nb.cells = cells
    with open(out_path, "w") as f:
        nbf.write(nb, f)
    print(f"Wrote Colab notebook to {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)")


if __name__ == "__main__":
    build_notebook("/home/antigravity/spinor_repro/Spinor_Loop_Transformer_Audit.ipynb")
