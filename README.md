# Spinor Loop Transformer — Independent Audit & Colab Benchmark

[![Open Single-Cell L4 Notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ryanswrt/spinor-loop-transformer-audit/blob/main/Spinor_Loop_Transformer_SingleCell_L4.ipynb)

Independent first-principles verification and unconfounded PyTorch reproduction of [*From Non-Local Open Spinor Dynamics to the Looped Transformer*](https://github.com/evaccorp/spinor_loop_transformer/blob/main/spinor_loop_transformer.pdf) (`evaccorp/spinor_loop_transformer`).

## What's Included

- **`Spinor_Loop_Transformer_SingleCell_L4.ipynb`** *(recommended for mobile & L4 GPUs)* — **1-cell, 1-tap** resumable Colab notebook with dropdown preset selector (`l4_quick`, `l4_10m`, `l4_10m_deep`) and automatic Google Drive checkpointing after every arm.
- **`colab_runner.py`** — L4-24GB-tuned resumable GPU audit runner backing the single-cell notebook.
- **`Spinor_Loop_Transformer_Audit.ipynb`** — Multi-cell self-contained desktop notebook.
- **`verify_derivations.py`** — Independent FP64 verification suite auditing all 10 theoretical pillars (Majorana–$\mathrm{Spin}^+(D,1)$ closure, conformal Möbius integrator & Jacobian, Post-RMSNorm reduction, Poincaré-ball LLB, $\varepsilon$-Loxo-Rel + Born–Löwdin SU(2) POVM, Chiral-Pair 2:1 GQA de-crushing, LaSalle collapse + Zeeman cap, $(1+\varepsilon)$ Hessian overshoot, `MP-2S(p=1/2)` Newton–Schulz / $\mathrm{SO}(64)$ retraction, and Ewald $O(1)$ recurrence).
- **`spinor_lm.py`** — Clean PyTorch implementation of all benchmark arms (`E0`, `E0_damped`, `E1`, `E2`, `E2_huginn`, `E4_bilin`, `E6`, `E6_naive`) at exact 9.8M parameter parity plus the `MP-2S(p=1/2)` optimizer.
- **`run_cpu_bench.py`** — Unconfounded 8-arm CPU micro-benchmark harness on strictly zero-overlap Python 3.12 stdlib bytes.

## Key Unconfounded Controls Tested

1. **$2\times 2$ Optimizer × Architecture Factorial:** Tests `E0` (RoPE/SwiGLU/RMSNorm) with **both `AdamW` and `MP-2S`** against $S^{D-1}$ Conformal Möbius + Activation-Free Pure Bilinear (`E4_bilin` / `E2`) with **both `AdamW` and `MP-2S`**.
2. **Fair Long-Context Control:** Compares vanilla RoPE (`E0`) vs. `E0_damped` (RoPE + passive decay + 2 NoPE heads) vs. Spinor arms under zero-shot length extrapolation.
3. **Loop Extrapolation ($R = 1 \dots 12$):** Tests fixed-$R$ ballistic blow-up vs. Huginn fixed-point training.
4. **Chiral-Pair 2:1 GQA Control (`E6` vs. `E6_naive`):** Isolates $(\mathbf{k}_2, \mathbf{v}_2) = (J\mathbf{k}_1, J\mathbf{v}_1)$ vs. $(\mathbf{k}_1, \mathbf{v}_1)$ with post-training Pauli de-crushing probes.
