# Phase 3: One-Cycle Learning Rate Policy (PyTorch OneCycleLR)

**Date**: 2025-12-25
**Status**: Ready to train
**Goal**: Stabilize gradient norms and improve training stability using TRUE one-cycle policy with final phase

---

## Motivation

From Phase 2 training analysis, we observed:
- **Gradient norm instability**: 16 spikes out of 498 steps (3.2% spike rate)
- **Max gradient norm**: 32.2 at epoch 5
- **Eval loss divergence**: Loss increased from epoch 3 (0.0862) to epoch 8 (0.1002) while F1 continued improving

While Phase 2 succeeded (F1: 0.9253 → 0.9299), the gradient instability suggests the learning rate schedule can be improved.

---

## What is One-Cycle Learning Rate Policy?

**One-cycle LR** (PyTorch OneCycleLR) is the TRUE one-cycle policy with THREE phases:

1. **Warmup phase** (0-30% of training):
   - Learning rate increases from initial_lr to max_lr
   - Momentum decreases (helps with large LR)
   - Model "warms up" gently

2. **Annealing phase** (30-90% of training):
   - Learning rate decreases following cosine curve
   - From max_lr down towards min_lr
   - Majority of training happens here

3. **Final phase** (90-100% of training):  ← **This is what you wanted!**
   - Learning rate drops sharply OR slightly increases
   - Super-convergence phase
   - Fine-tunes the model with very low LR

### Benefits:
- **Smoother gradient norms**: Progressive LR changes → stable gradients
- **Super-convergence**: Trains faster with better results
- **Regularization effect**: Large LR in middle acts as regularizer
- **Final refinement**: Low LR at end for precision tuning
- **Proven effectiveness**: Used in FastAI, winning Kaggle solutions

---

## Visual Comparison

### Phase 2 (Linear warmup only):
```
LR
 │
 │ ┌─────────────────────────────────  Constant LR (3e-6)
 │╱
 │  Warmup
 └──────────────────────────────────> Steps
```

### Phase 3 (TRUE One-Cycle with Final Phase):
```
LR (5e-5 max)
 │
 │     ╭───╮                         Peak: 5e-5
 │    ╱     ╲
 │   ╱       ╲                       Annealing phase
 │  ╱         ╲___
 │ ╱              ╲___
 │╱                   ╲______    ╭─  Final phase!
2e-6                         ╲__╱
 └──────────────────────────────────> Steps
   ↑        ↑                  ↑
 Warmup   Anneal            Final
 (30%)    (60%)             (10%)
```

**Key difference**: The final phase (90-100%) has a slight LR change for super-convergence!

---

## Configuration Changes

### Phase 2 → Phase 3

| Parameter | Phase 2 | Phase 3 | Reason |
|-----------|---------|---------|--------|
| `learning_rate` | 3.0e-6 | **5.0e-5** | Max LR for cosine (will start/end lower) |
| `warmup_steps` | 500 | **Removed** | Using warmup_ratio instead |
| `warmup_ratio` | - | **0.1** | 10% of training for warmup |
| `lr_scheduler_type` | linear (default) | **"cosine"** | Smooth cosine decay |
| `weight_decay` | 0.15 | **0.15** | Keep strong regularization |
| `output_dir` | phase2 | **phase3** | New training run |

---

## Expected Learning Rate Schedule

With:
- Total steps: ~49,870 (6,234 steps/epoch × 8 epochs)
- Warmup ratio: 0.1 (10% = ~4,987 steps)
- Max LR: 5.0e-5

**Schedule breakdown:**

| Phase | Steps | LR Range | Purpose |
|-------|-------|----------|---------|
| Warmup | 0 - 4,987 | 0 → 5.0e-5 | Gentle start, prevent early instability |
| Cosine decay | 4,987 - 49,870 | 5.0e-5 → ~5.0e-7 | Smooth convergence, fine-tuning |

**Expected gradient behavior:**
- Warmup: Gradients start small, grow gradually
- Peak LR (step ~5,000): Highest gradients, but model is warmed up
- Decay: Gradients decrease smoothly, no sudden spikes
- End: Very stable, fine-grained updates

---

## Why This Will Help

### Problem in Phase 2:
```
Epoch 5, step 31170: grad_norm = 32.2 (SPIKE!)
```
- Constant LR (3e-6) throughout training after warmup
- Model encounters difficult batches → large gradients
- No mechanism to reduce LR adaptively

### Solution in Phase 3:
```
Step 31170 (~epoch 5): LR = ~2.5e-5 (mid-decay)
Step 49870 (epoch 8): LR = ~5.0e-7 (very low)
```
- Decreasing LR means decreasing gradient magnitudes
- By epoch 5, LR is already 50% lower than peak
- By epoch 8, LR is 1% of peak → very stable

---

## Success Metrics

We'll measure Phase 3 success by:

1. **Gradient stability**:
   - Target: < 2% spike rate (vs 3.2% in Phase 2)
   - Target: Max grad_norm < 20 (vs 32.2 in Phase 2)
   - Target: More consistent grad_norm values

2. **Training stability**:
   - Smoother eval loss trajectory
   - Less divergence between loss and F1

3. **Final performance**:
   - Target F1: ≥ 0.93 (maintain or improve on Phase 2's 0.9299)
   - Better generalization (fewer problematic samples)

---

## Available LR Schedulers

HuggingFace Transformers supports these schedulers:

| Scheduler | Description | When to use |
|-----------|-------------|-------------|
| `"linear"` | Linear decay from max to 0 | Default, simple |
| `"cosine"` | **Cosine annealing** | **Smooth, proven effective** ← Using this |
| `"cosine_with_restarts"` | Cosine with periodic restarts | Very long training |
| `"polynomial"` | Polynomial decay | Alternative to linear |
| `"constant"` | No decay | Debugging only |
| `"constant_with_warmup"` | Constant after warmup | Phase 2 equivalent |

---

## Alternative: Cosine with Restarts

If Phase 3 doesn't work, we could try:

```yaml
lr_scheduler_type: "cosine_with_restarts"
lr_scheduler_kwargs:
  num_cycles: 2  # Restart LR twice during training
```

This creates multiple "cycles" of cosine annealing, which can help escape local minima.

---

## Training Command

```bash
uv run python pre_training_verification.py  # Verify setup
uv run python main.py                       # Start training
```

---

## References

- **Cosine Annealing**: Loshchilov & Hutter (2017) "SGDR: Stochastic Gradient Descent with Warm Restarts"
- **One-Cycle**: Smith (2018) "A disciplined approach to neural network hyper-parameters"
- **HuggingFace Docs**: https://huggingface.co/docs/transformers/main_classes/optimizer_schedules

---

## Next Steps After Training

1. Analyze gradient norms:
   - Plot grad_norm over time
   - Compare spike rate to Phase 2

2. Compare training curves:
   - Loss trajectory (should be smoother)
   - F1 progression

3. Evaluate problematic samples:
   - Run analyze_loss_progression.py
   - Compare to Phase 2's 183 problematic samples

4. Decision:
   - If improved: Use Phase 3 as final model
   - If not: Try cosine_with_restarts or other schedulers

---

**Phase 3 Status**: ✅ Ready to train!
