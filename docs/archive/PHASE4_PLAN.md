# Phase 4: Cosine Annealing with Restarts

**Date**: 2025-12-25  
**Status**: ✅ Ready to train  
**Goal**: Escape local minima and learn from hard samples using LR restarts  

---

## Motivation from Phase 3

Phase 3 (OneCycleLR) achieved gradient stability but **plateaued at a local minimum**:

- **Epochs 1-5**: Active learning (F1: 0.8952 → 0.9253)
- **Epochs 6-8**: STOPPED learning (F1: 0.9298 → 0.9282, ± 0.0003)
- **Root cause**: LR dropped too low (~1e-6) → model can't escape local minima
- **Loss behavior**: Increasing (not converging) → stuck, not learning

**User insight**: "Model should generalize and learn from even the hardest samples"

---

## Solution: Cosine Annealing with Restarts (SGDR)

### How It Works

```
LR (1e-4 max)
 │
 │╭──╮         ╭──╮         ╭──╮
 ││  ╲       ╱│  ╲       ╱│  ╲
 ││   ╲     ╱ │   ╲     ╱ │   ╲___
 ││    ╲___╱  │    ╲___╱  │       ╲___
 │╯   Restart╯   Restart╯
 └────────────────────────────────────> Epochs
   Cycle 1    Cycle 2    Cycle 3
  (0-3.3)   (3.3-6.6)  (6.6-10)
```

**Key mechanism**: When LR gets too low and learning stalls → **restart LR back up** → shake model out of local minimum → re-explore loss landscape → find better solutions.

---

## Configuration

```yaml
training:
  output_dir: "nb-bert-norne-wikiann-ner-phase4"
  num_train_epochs: 10
  
  # Phase 4: Escape local minima
  use_onecycle_lr: false
  lr_scheduler_type: "cosine_with_restarts"
  learning_rate: 1.0e-4          # 2x Phase 3 (better exploration)
  warmup_ratio: 0.1              # Quick 10% warmup
  weight_decay: 0.15             # Strong regularization
  
  lr_scheduler_kwargs:
    num_cycles: 2                # 2 restarts = 3 cycles total
  
  early_stopping_patience: 4     # Increased (allow F1 dips after restarts)
```

### Changes from Phase 3

| Parameter | Phase 3 | Phase 4 | Why Changed |
|-----------|---------|---------|-------------|
| `lr_scheduler_type` | OneCycleLR | **cosine_with_restarts** | Add restart mechanism |
| `learning_rate` | 5e-5 | **1e-4** | 2x higher for better exploration |
| `use_onecycle_lr` | true | **false** | Use HF built-in scheduler |
| `warmup_ratio` | 0.3 (30%) | **0.1 (10%)** | Shorter warmup, more learning time |
| `num_cycles` | N/A | **2** | 2 restarts during training |
| `early_stopping_patience` | 3 | **4** | Allow for F1 dips after restarts |

---

## Expected Training Dynamics

### Cycle 1 (Epochs 0-3.3)
- **LR**: 0 → 1e-4 (warmup) → ~1e-5 (cosine decay)
- **Learning**: Initial convergence, reach F1 ~0.920
- **End**: Model starts plateauing

### Restart #1 (~Epoch 3.3)
- **LR jumps**: 1e-5 → 1e-4 (sudden increase)
- **Effect**: Shake model out of first local minimum
- **F1 behavior**: Brief dip (expected), then recover + improve

### Cycle 2 (Epochs 3.3-6.6)
- **LR**: 1e-4 → ~1e-5 (cosine decay)
- **Learning**: Re-explore, learn hard samples Phase 3 missed
- **Target**: Break through F1 0.9298 barrier
- **Expected**: F1 ~0.932

### Restart #2 (~Epoch 6.6)
- **LR jumps**: 1e-5 → 1e-4 (second restart)
- **Effect**: Escape second local minimum
- **F1 behavior**: Brief dip, then final push

### Cycle 3 (Epochs 6.6-10)
- **LR**: 1e-4 → ~1e-5 (final decay)
- **Learning**: Final convergence with hard samples learned
- **Target**: F1 ≥ 0.935
- **Loss**: Should DECREASE (not increase like Phase 3)

---

## Success Criteria

### ✅ Primary Goals
1. **Break F1 plateau**: F1 > 0.9298 (Phase 3's peak)
2. **Learn hard samples**: Loss decreases in final epochs (not increases)
3. **Escape local minima**: F1 recovers higher after each restart
4. **Better generalization**: Improved performance on problematic samples

### 📊 Metrics to Watch

| Metric | Phase 3 | Phase 4 Target |
|--------|---------|----------------|
| Best F1 | 0.9298 | **≥ 0.935** |
| Final loss trend | Increasing | **Decreasing** |
| Learning epochs | 5 (then plateau) | **8-9 (continuous)** |
| Gradient spikes | 5 (1.0%) | **< 5%** (some spikes OK with higher LR) |

### Expected F1 Trajectory

```
F1
0.935 |                               ╭─────── Target!
      |                        ╭─────╯
0.930 |                 ╭─────╯  ↑ Restart helps
      |          ╭─────╯      ↓ dip
0.925 |    ╭────╯     ↓ dip
      | ╭─╯         ↑ Restart
0.920 |╯
      └─────────────────────────────────> Epochs
        1    3.3    6.6              10
             ↑ R1   ↑ R2
```

---

## What to Watch During Training

### 🟢 Good Signs
- F1 dips slightly after restarts (~epoch 3-4, 6-7) then **recovers higher**
- Loss decreases in later epochs (not increases)
- Gradient norms spike briefly after restarts (expected with higher LR)
- Final F1 > 0.9298

### 🔴 Bad Signs
- F1 doesn't recover after restarts
- Gradient spikes > 10% of steps
- Loss keeps increasing in final epochs
- F1 stuck below 0.9298

### If It Fails
- **Too aggressive**: Try Option 2 (exponential decay without restarts)
- **Too many spikes**: Reduce max LR to 5e-5
- **Not escaping**: Increase num_cycles to 3 (more restarts)

---

## Comparison Summary

| Aspect | Phase 2 | Phase 3 | Phase 4 |
|--------|---------|---------|---------|
| **LR Strategy** | Constant | One-cycle | **Cosine w/ restarts** |
| **Max LR** | 3e-6 | 5e-5 | **1e-4** |
| **Gradient stability** | Poor (3.2%) | Good (1.0%) | **Medium (expected)** |
| **Learning duration** | All epochs | 5 epochs | **Target: 8-9 epochs** |
| **F1 plateau** | Epoch 6 | Epoch 6 | **Target: None** |
| **Final F1** | 0.9299 | 0.9298 | **Target: ≥0.935** |
| **Loss behavior** | Slight increase | Large increase | **Target: Decrease** |
| **Hard samples** | Learned early | Plateaued | **Target: Continuous** |

---

## Training Command

```bash
uv run python main.py
```

**Estimated time**: ~5-6 hours

---

## References

- **SGDR Paper**: Loshchilov & Hutter (2017) "SGDR: Stochastic Gradient Descent with Warm Restarts"
- **Motivation**: Smith (2018) "Cyclical Learning Rates" - restarts help escape local minima
- **Phase 3 Analysis**: PHASE3_RESULTS.md - learning plateau diagnosis

---

**Status**: ✅ All configurations verified and ready to train!
