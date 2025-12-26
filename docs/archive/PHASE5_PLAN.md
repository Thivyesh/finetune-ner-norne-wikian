# Phase 5: Gentle Restarts with Sweet Spot LR

**Date**: 2025-12-25
**Status**: Ready to train
**Goal**: Escape Phase 3 plateau using gentle LR restarts that won't cause catastrophic forgetting

---

## Motivation

### Phase 3 Results (Best so far)
- **F1**: 0.9298 (BEST)
- **Problem**: Plateaued at epochs 6-8 when LR dropped to 2.0e-6
- **Learning stopped**: F1 ±0.0003 for 3 epochs
- **Hypothesis**: Stuck in local minimum, LR too low to escape

### Phase 4 Results (Failed experiment)
- **F1**: 0.9142 (1.7% WORSE than Phase 3)
- **Problem**: LR 1.0e-4 was too aggressive
- **Catastrophic forgetting**: Epoch 6 restart crashed F1 by 5.8%
- **Root cause**: Restart LR (9.7e-5) destroyed learned knowledge

---

## Learning Rate Analysis

From analyzing Phase 3 and Phase 4 trainer logs:

### Phase 3 Sweet Spot
```
Epoch | F1     | LR       | F1 Gain  | Status
------|--------|----------|----------|------------------
1     | 0.8952 | 1.39e-05 | --       | Good learning
3     | 0.8966 | 5.00e-05 | (dip)    | Peak LR
4     | 0.9077 | 3.81e-05 | +0.0111  | ✅ BEST LEARNING
5     | 0.9253 | 1.42e-05 | +0.0176  | ✅ BEST LEARNING
6     | 0.9298 | 2.00e-06 | +0.0045  | Plateau starts
7-8   | ~0.928 | ~1.5e-06 | ±0.0003  | ⚠️  STUCK
```

**Key insight**: Best learning occurred at **1.4e-5 to 5.0e-5** (average: 3.40e-5)

### Phase 4 Failure Point
```
Epoch | F1     | LR       | Notes
------|--------|----------|---------------------------
5     | 0.9142 | 3.15e-06 | Best F1
6     | 0.8607 | 9.70e-05 | ⚠️  RESTART → -5.8% crash
```

**Key insight**: LR 9.7e-5 was **3x higher** than Phase 3's sweet spot → catastrophic

---

## Phase 5 Strategy

### Configuration
```yaml
learning_rate: 3.5e-5        # 70% of Phase 3 max, IN the sweet spot
num_train_epochs: 20         # Double Phase 3/4 for recovery time
lr_scheduler_type: "cosine_with_restarts"
warmup_ratio: 0.05           # 1 epoch warmup (5% of 20)
num_cycles: 4                # 4 restarts = 5 cycles
early_stopping_patience: 6   # Higher for 20 epochs + restarts
```

### Learning Rate Schedule
```
LR
 │
 │  ╭─╮    ╭─╮    ╭─╮    ╭─╮    ╭─╮
 │ ╱   ╲  ╱   ╲  ╱   ╲  ╱   ╲  ╱   ╲
 │╱     ╲╱     ╲╱     ╲╱     ╲╱     ╲
3.5e-5 (max)
 │
2.0e-5 (restart peaks, safe zone)
 │
1.0e-6 (min)
 └────────────────────────────────────> Epochs
   0   4   8   12  16  20
   ↑       ↑       ↑       ↑
 Cycle1  Cycle2  Cycle3  Cycle4
```

### Cycle Breakdown (20 epochs, 5 cycles)
- **Cycle 1**: Epochs 0-4 (warmup + first learning)
- **Cycle 2**: Epochs 4-8 (restart to ~2.0e-5)
- **Cycle 3**: Epochs 8-12 (restart to ~2.0e-5)
- **Cycle 4**: Epochs 12-16 (restart to ~2.0e-5)
- **Cycle 5**: Epochs 16-20 (restart to ~2.0e-5)

Each restart peaks at ~2.0e-5 (60% of max_lr) = **safe nudge**, not shock

---

## Why This Should Work

### ✅ Conservative LR
- Max LR: 3.5e-5 (Phase 3's sweet spot average)
- **2.8x SAFER** than Phase 4's 1.0e-4
- Restart peaks: ~2.0e-5 (Phase 3 productive range)
- **4.8x SAFER** than Phase 4's 9.7e-5 restart

### ✅ Multiple Escape Attempts
- 4 restarts = 5 chances to escape local minima
- Each cycle ~4 epochs = enough time to learn and stabilize
- If stuck, next restart provides fresh momentum

### ✅ Time to Recover
- 20 epochs (vs Phase 4's 10) = 2x time
- Each cycle is 4 epochs (vs Phase 4's 3.3) = 20% more recovery time
- Early stopping patience: 6 epochs (can survive 1-2 bad restarts)

### ✅ Won't Break Learning
- LR never exceeds Phase 3's proven safe range
- Restarts are gentle nudges, not destructive shocks
- Model keeps learned knowledge while exploring

---

## Expected Outcomes

### Best Case
- Model escapes Phase 3's plateau
- F1 improves beyond 0.9298
- Learns hard samples that Phase 3 couldn't
- Finds better global minimum

### Neutral Case
- Model matches Phase 3's F1 (0.9298)
- Confirms plateau is near-optimal for this dataset
- Early stopping triggers around epoch 12-14

### Worst Case
- Model underperforms Phase 3 slightly
- Early stopping triggers around epoch 10-12
- Still better than Phase 4 (0.9142)
- Phase 3 remains best model

---

## Success Criteria

**Minimum acceptable**: F1 ≥ 0.9280 (within 0.2% of Phase 3)

**Success**: F1 ≥ 0.9310 (1.2% improvement over Phase 3)

**Home run**: F1 ≥ 0.9350 (5.6% improvement over Phase 3)

---

## Key Metrics to Monitor

1. **F1 trajectory**: Should show continued improvement past epoch 6
2. **Loss trajectory**: Should continue decreasing (not plateau like Phase 3)
3. **Gradient norms**: Should remain stable (spike rate <2%)
4. **LR schedule**: Verify restarts peak at ~2.0e-5 (not higher)
5. **Post-restart recovery**: F1 should recover within 1-2 epochs

---

## Comparison Table

| Metric | Phase 3 | Phase 4 | Phase 5 |
|--------|---------|---------|---------|
| **Best F1** | 0.9298 ✓ | 0.9142 ✗ | TBD |
| **Epochs** | 10 | 10 | 20 |
| **Max LR** | 5.0e-5 | 1.0e-4 | 3.5e-5 |
| **Scheduler** | OneCycleLR | Cosine+Restarts | Cosine+Restarts |
| **Restarts** | 0 | 2 (too aggressive) | 4 (gentle) |
| **Restart LR** | N/A | ~9.7e-5 ⚠️ | ~2.0e-5 ✓ |
| **Problem** | Plateau at epoch 6 | Catastrophic forgetting | TBD |
| **Grad spikes** | 1.0% ✓ | 0.9% ✓ | TBD |

---

## Next Steps

1. ✅ Configure Phase 5 settings in config.yaml
2. ⏳ Start training (estimated 2-2.5 hours for 20 epochs)
3. ⏳ Monitor F1 progression, especially:
   - Epoch 6-8 (Phase 3 plateau zone)
   - After each restart (epochs 4, 8, 12, 16)
4. ⏳ Compare final results to Phase 3 benchmark
5. ⏳ Decide: Deploy Phase 5 or stick with Phase 3

---

## Risk Mitigation

- **Early stopping** (patience=6) prevents wasting compute if not improving
- **Conservative LR** prevents catastrophic forgetting like Phase 4
- **Load best model** ensures we get the best checkpoint, not final
- **Phase 3 backup**: If Phase 5 fails, we still have Phase 3 (F1: 0.9298)
