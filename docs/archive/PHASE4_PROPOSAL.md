# Phase 4 Proposal: Escaping Local Minima for Better Generalization

**Date**: 2025-12-25  
**Status**: Proposal  
**Goal**: Help model learn from hard samples instead of plateauing at local minima  

---

## Problem Analysis

### Phase 3 Results Showed:
1. **Epochs 1-5**: Strong learning (F1: 0.8952 → 0.9253, +0.0301)
2. **Epochs 6-8**: PLATEAU (F1: 0.9298 → 0.9282, effectively flat)
3. **LR at epochs 6-8**: ~1e-6 to 5e-9 (extremely low)
4. **Loss behavior**: Increasing (0.101 → 0.125), not converging

**User's Observation**: ✓ CORRECT
> "Loss reduction and F1 flattened when LR hit lowest → hints at local minima"
> "Goal: model should generalize and learn from even the hardest samples"

### Root Cause
- **Too-low learning rate** at end prevents escaping local minima
- Model can't make meaningful updates to learn from difficult samples
- OneCycleLR's final phase (1e-6) is too conservative for this task

---

## Proposed Solutions

### Option 1: **Cosine Annealing with Restarts** ⭐ RECOMMENDED
**Strategy**: Periodic LR increases to escape local minima

```yaml
# config.yaml changes
training:
  use_onecycle_lr: false  # Disable OneCycleLR
  lr_scheduler_type: "cosine_with_restarts"
  learning_rate: 1.0e-4  # Higher max LR for better exploration
  warmup_ratio: 0.1      # Short warmup (10%)
  weight_decay: 0.15     # Keep strong regularization
  
  # Restart configuration
  lr_scheduler_kwargs:
    num_cycles: 2        # 2 restarts = 3 cycles total
    # Cycle 1 (epochs 0-3.3): Explore and converge
    # Cycle 2 (epochs 3.3-6.6): Escape local min, re-explore
    # Cycle 3 (epochs 6.6-10): Final convergence
```

**How it works**:
```
LR (1e-4 max)
 │
 │╭──╮         ╭──╮         ╭──╮
 ││  ╲       ╱│  ╲       ╱│  ╲
 ││   ╲     ╱ │   ╲     ╱ │   ╲___
 ││    ╲___╱  │    ╲___╱  │       ╲___
 │╯           ╯           ╯
 └────────────────────────────────────> Epochs
   Cycle 1    Cycle 2    Cycle 3
  (0-3.3)   (3.3-6.6)  (6.6-10)
```

**Benefits**:
- ✓ LR restarts shake model out of local minima
- ✓ Multiple opportunities to learn hard samples
- ✓ Proven effective for generalization (SGDR paper)
- ✓ Still maintains gradient stability (cosine decay)

**Expected behavior**:
- Cycle 1: Initial learning
- Cycle 2 restart: F1 might dip briefly, then improve beyond previous peak
- Cycle 3 restart: Final push to learn remaining hard samples

---

### Option 2: **Exponential Decay with Higher Initial LR**
**Strategy**: Start high, decay slowly to maintain exploration

```yaml
training:
  use_onecycle_lr: false
  lr_scheduler_type: "polynomial"  # Smoother than linear
  learning_rate: 2.0e-4  # Higher starting LR
  warmup_ratio: 0.1
  weight_decay: 0.20     # Increased to counter higher LR
  
  lr_scheduler_kwargs:
    power: 2.0           # Exponential decay (x^2)
    lr_end: 5.0e-6       # Don't go too low
```

**How it works**:
```
LR (2e-4)
 │╲
 │ ╲___
 │     ╲____
 │          ╲_____
 │                ╲______
 │                       ╲_______(5e-6)
 └────────────────────────────────────> Epochs
```

**Benefits**:
- ✓ Higher initial LR = more exploration
- ✓ Gradual decay maintains learning throughout
- ✓ Never drops below 5e-6 (vs Phase 3's 1e-9)
- ✓ Simpler than restarts

**Concerns**:
- ? Might have more gradient spikes initially
- ? Less aggressive at escaping local minima

---

### Option 3: **OneCycleLR with Modified Parameters**
**Strategy**: Keep OneCycleLR but prevent it from going too low

```yaml
training:
  use_onecycle_lr: true
  learning_rate: 1.0e-4  # Higher max
  warmup_ratio: 0.2      # Shorter warmup (20%)
  div_factor: 10.0       # Higher initial LR (1e-5)
  final_div_factor: 20.0 # Don't go as low (5e-6 final)
  weight_decay: 0.18
```

**Changes from Phase 3**:
| Parameter | Phase 3 | Phase 4 | Effect |
|-----------|---------|---------|--------|
| max_lr | 5e-5 | **1e-4** | 2x higher peak |
| initial_lr | 2e-6 | **1e-5** | 5x higher start |
| final_lr | 5e-9 | **5e-6** | 1000x higher end |
| warmup | 30% | **20%** | More time for learning |

**Benefits**:
- ✓ Keeps OneCycleLR's gradient stability
- ✓ Final LR stays high enough to learn
- ✗ Still single-cycle, no restart mechanism

---

## Recommendation: **Option 1 - Cosine with Restarts** ⭐

### Why This Is Best for Your Goal:

1. **Learns from hard samples**:
   - Restarts provide fresh opportunities to tackle difficult examples
   - Higher LR after restart allows meaningful gradient updates
   
2. **Better generalization**:
   - SGDR (Stochastic Gradient Descent with Warm Restarts) proven to improve generalization
   - Multiple cycles = model explores different parts of loss landscape
   - Each cycle can specialize on different sample types

3. **Addresses the plateau**:
   - Phase 3 plateaued because LR got too low
   - Restarts bring LR back up → model can learn again
   
4. **Maintains stability**:
   - Cosine annealing = smooth gradients (Phase 3's main benefit)
   - Restarts are gradual, not sudden jumps

### Configuration for Phase 4:

```yaml
# Phase 4: Cosine Annealing with Restarts
training:
  output_dir: "nb-bert-norne-wikiann-ner-phase4"
  num_train_epochs: 10
  per_device_train_batch_size: 8
  per_device_eval_batch_size: 8
  
  # Learning rate schedule
  use_onecycle_lr: false
  lr_scheduler_type: "cosine_with_restarts"
  learning_rate: 1.0e-4          # Max LR (2x Phase 3)
  warmup_ratio: 0.1              # Quick warmup
  weight_decay: 0.15             # Strong regularization
  
  # Restart configuration
  lr_scheduler_kwargs:
    num_cycles: 2                # 2 restarts during training
  
  # Rest same as Phase 3
  logging_steps: 100
  eval_strategy: "epoch"
  save_strategy: "epoch"
  load_best_model_at_end: true
  metric_for_best_model: "f1"
  early_stopping_patience: 4     # More patience for restarts
```

### Expected Training Trajectory:

| Epochs | Cycle | What Happens | Expected F1 |
|--------|-------|--------------|-------------|
| 0-3.3 | 1 | Initial learning, reach ~0.92 | 0.920 |
| 3.3 | Restart | LR jumps back up → brief dip | 0.915 |
| 3.3-6.6 | 2 | Re-explore, learn hard samples | 0.932 |
| 6.6 | Restart | LR jumps back up → brief dip | 0.928 |
| 6.6-10 | 3 | Final convergence, generalize | **0.935+** |

### How to Interpret Results:

✓ **Success indicators**:
- F1 improves beyond 0.9298 (Phase 3's peak)
- F1 dips briefly after restarts, then recovers higher
- Loss decreases (not increases) in final epochs
- Model handles hard samples better

✗ **Failure indicators**:
- F1 doesn't recover after restarts
- Too many gradient spikes (>5%)
- → If fails, try Option 2 (exponential decay)

---

## Alternative: If You Want To Test Multiple Approaches

Since training takes ~5 hours, you could:

1. **Test in parallel** (if you have resources):
   - Phase 4a: Cosine with restarts (num_cycles=2)
   - Phase 4b: Exponential decay
   
2. **Test sequentially**:
   - Start with cosine_with_restarts
   - If it doesn't beat Phase 3's 0.9298, try exponential

3. **Quick validation**:
   - Run 3 epochs with cosine_with_restarts
   - Check if first restart (epoch 1→2) shows learning
   - If yes, continue; if no, switch approach

---

## Implementation Steps

1. **Update config.yaml** with Option 1 settings
2. **Run pre-training verification**
3. **Start training, monitor carefully**:
   - Watch for F1 dips at restart points (expected)
   - Ensure F1 recovers higher after each restart
   - Check gradient norms stay reasonable
4. **Compare to Phase 3**:
   - Final F1 > 0.9298?
   - Better on hard samples?
   - Loss trajectory healthier?

---

## Expected Outcome

**If successful**:
- F1: 0.933-0.938 (vs Phase 3's 0.9298)
- Better generalization to hard samples
- Loss converges (decreases) instead of increasing
- Model truly escapes local minimum

**Risk mitigation**:
- Keep Phase 3 model as backup
- Can always fall back if restarts cause instability
- Early stopping will prevent overfitting

---

**Status**: Ready to implement
**Recommended**: Option 1 (Cosine with Restarts)
**Expected improvement**: +0.005 F1 (0.9298 → 0.935)

---

Would you like to proceed with Phase 4 using cosine_with_restarts?
