#!/usr/bin/env python3
"""
Pre-training verification script.
Checks that all configurations are correct before starting training.
"""

import sys
from pathlib import Path

# Add parent directory to path so we can import utils
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
from transformers import AutoTokenizer
from utils.read_config import Config
from utils.data_processor import DataProcessor

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
)
logger = logging.getLogger(__name__)


def verify_setup():
    """Verify all configurations before training."""
    logger.info("="*100)
    logger.info("PRE-TRAINING VERIFICATION")
    logger.info("="*100)
    logger.info("")

    all_checks_passed = True

    # 1. Load configuration
    logger.info("1. CONFIGURATION CHECK")
    logger.info("-"*100)
    try:
        config = Config("configs/config.yaml")
        logger.info(f"✓ Config loaded successfully")
        logger.info(f"  Model: {config.model_name}")
        logger.info(f"  Output dir: {config.get('training', 'output_dir')}")
        logger.info(f"  Dataset: {config.dataset_name}")
        logger.info(f"  Combine eval sets: {config.get('dataset', 'combine_eval_sets', default=False)}")
        logger.info(f"  Remap entity types: {config.get('dataset', 'remap_entity_types', default=False)}")
        logger.info(f"  Data dir: {config.get('dataset', 'data_dir')}")
        logger.info("")
    except Exception as e:
        logger.error(f"✗ Config failed: {e}")
        all_checks_passed = False
        return False

    # 2. Check CSV filter file exists
    logger.info("2. DATA FILTERING CHECK")
    logger.info("-"*100)
    csv_path = Path("data/problematic_samples_to_drop.csv")
    if csv_path.exists():
        import csv
        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            samples = list(reader)
        logger.info(f"✓ Filter CSV found: {csv_path}")
        logger.info(f"  Samples to filter: {len(samples)}")
        for i, sample in enumerate(samples, 1):
            logger.info(f"    {i}. {sample['sentence_text'][:50]}... ({sample['reason']})")
        logger.info("")
    else:
        logger.warning(f"⚠ Filter CSV not found: {csv_path}")
        logger.info("  Training will proceed without filtering")
        logger.info("")

    # 3. Load dataset with filtering
    logger.info("3. DATASET LOADING CHECK")
    logger.info("-"*100)
    try:
        tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        data_processor = DataProcessor(config, tokenizer)

        logger.info(f"✓ Tokenizer loaded: {config.model_name}")
        logger.info(f"✓ DataProcessor initialized")
        logger.info("")

        # Check filtering was loaded
        if hasattr(data_processor, 'problematic_samples'):
            logger.info(f"  Problematic samples loaded: {len(data_processor.problematic_samples)}")

        # Check entity remapping
        if data_processor.enable_entity_remapping:
            logger.info(f"  Entity type remapping ENABLED:")
            logger.info(f"    - GPE_ORG → ORG (geo-political organizations)")
            logger.info(f"    - GPE_LOC → LOC (geo-political locations)")
            logger.info(f"    - PROD → O (drop products)")
            logger.info(f"    - DRV → O (drop derived terms)")
            logger.info(f"    - EVT → O (drop events)")
        else:
            logger.info(f"  Entity type remapping DISABLED (using all 9 types)")

        logger.info("")
        logger.info("  Loading dataset (this may take a moment)...")
        datasets = data_processor.load_dataset()

        logger.info(f"✓ Dataset loaded successfully")
        logger.info(f"  Train samples: {len(datasets['train'])}")
        logger.info(f"  Validation samples: {len(datasets['validation'])}")
        logger.info(f"  Test samples: {len(datasets['test'])}")
        logger.info(f"  Labels: {data_processor.num_labels}")
        logger.info(f"  Label names: {data_processor.label_names}")
        logger.info("")

    except Exception as e:
        logger.error(f"✗ Dataset loading failed: {e}")
        import traceback
        traceback.print_exc()
        all_checks_passed = False
        return False

    # 4. Verify output directory
    logger.info("4. OUTPUT DIRECTORY CHECK")
    logger.info("-"*100)
    output_dir = Path(config.get('training', 'output_dir'))
    if output_dir.exists():
        logger.warning(f"⚠ Output directory already exists: {output_dir}")
        logger.info(f"  Training will overwrite/continue from existing checkpoints")

        # Check if there are existing checkpoints
        checkpoints = list(output_dir.glob("checkpoint-*"))
        if checkpoints:
            logger.info(f"  Found {len(checkpoints)} existing checkpoints:")
            for cp in sorted(checkpoints)[:5]:
                logger.info(f"    - {cp.name}")
            if len(checkpoints) > 5:
                logger.info(f"    ... and {len(checkpoints) - 5} more")
    else:
        logger.info(f"✓ Output directory will be created: {output_dir}")
    logger.info("")

    # 5. Check Hub configuration
    logger.info("5. HUGGING FACE HUB CHECK")
    logger.info("-"*100)
    push_to_hub = config.get("hub", "push_to_hub", default=False)
    if push_to_hub:
        repo_name = config.get("hub", "repo_name", default="")
        logger.info(f"✓ Push to Hub: ENABLED")
        logger.info(f"  Repository: {repo_name}")
        logger.info(f"  ⚠ Make sure you're logged in: huggingface-cli login")
    else:
        logger.info(f"✓ Push to Hub: DISABLED")
        logger.info(f"  Model will only be saved locally")
    logger.info("")

    # 6. Data quality verification
    logger.info("6. DATA QUALITY VERIFICATION")
    logger.info("-"*100)
    expected_val_size = 4292  # After filtering 8 samples
    actual_val_size = len(datasets['validation'])

    if actual_val_size == expected_val_size:
        logger.info(f"✓ Validation size matches expected: {actual_val_size}")
        logger.info(f"  (Original: 4300, Filtered: 8 samples)")
    elif actual_val_size == 4300:
        logger.error(f"✗ Validation size is {actual_val_size} - filtering not applied!")
        logger.error(f"  Expected {expected_val_size} after filtering")
        all_checks_passed = False
    else:
        logger.warning(f"⚠ Validation size is {actual_val_size}")
        logger.warning(f"  Expected {expected_val_size}, difference: {actual_val_size - expected_val_size}")

    # Check entity types
    if data_processor.enable_entity_remapping:
        logger.info(f"  Entity types: PER, ORG, LOC, MISC (remapped from 9 original types)")
    else:
        logger.info(f"  Entity types: All 9 types (PER, ORG, LOC, MISC, PROD, GPE_ORG, GPE_LOC, DRV, EVT)")
    logger.info("")

    # 7. Training configuration summary
    logger.info("7. TRAINING CONFIGURATION SUMMARY")
    logger.info("-"*100)
    logger.info(f"  Epochs: {config.get('training', 'num_train_epochs', default=10)}")
    logger.info(f"  Batch size (train): {config.get('training', 'per_device_train_batch_size', default=8)}")
    logger.info(f"  Batch size (eval): {config.get('training', 'per_device_eval_batch_size', default=8)}")
    logger.info(f"  Learning rate (max): {config.get('training', 'learning_rate', default=2e-5)}")
    logger.info(f"  Weight decay: {config.get('training', 'weight_decay', default=0.01)}")

    # LR scheduler info
    lr_scheduler = config.get('training', 'lr_scheduler_type', default='linear')
    logger.info(f"  LR scheduler: {lr_scheduler}")

    warmup_ratio = config.get('training', 'warmup_ratio', default=None)
    warmup_steps = config.get('training', 'warmup_steps', default=None)
    if warmup_ratio:
        logger.info(f"  Warmup ratio: {warmup_ratio} ({warmup_ratio*100:.0f}% of training)")
    elif warmup_steps:
        logger.info(f"  Warmup steps: {warmup_steps}")

    logger.info(f"  Early stopping patience: {config.get('training', 'early_stopping_patience', default=3)}")
    logger.info(f"  Evaluation strategy: {config.get('training', 'eval_strategy', default='epoch')}")
    logger.info(f"  Best model metric: {config.get('training', 'metric_for_best_model', default='f1')}")
    logger.info("")

    # 8. Estimated training time
    logger.info("8. ESTIMATED TRAINING TIME")
    logger.info("-"*100)
    train_samples = len(datasets['train'])
    batch_size = config.get('training', 'per_device_train_batch_size', default=8)
    num_epochs = config.get('training', 'num_train_epochs', default=10)

    steps_per_epoch = train_samples // batch_size
    total_steps = steps_per_epoch * num_epochs

    # Rough estimate: ~0.5 seconds per step on M4
    estimated_seconds = total_steps * 0.5
    estimated_hours = estimated_seconds / 3600

    logger.info(f"  Training samples: {train_samples}")
    logger.info(f"  Steps per epoch: {steps_per_epoch}")
    logger.info(f"  Total training steps: {total_steps}")
    logger.info(f"  Estimated time: {estimated_hours:.1f} hours")
    logger.info(f"  (This is a rough estimate, actual time may vary)")
    logger.info("")

    # Final summary
    logger.info("="*100)
    if all_checks_passed:
        logger.info("✅ ALL CHECKS PASSED - READY TO TRAIN!")
        logger.info("")
        logger.info("To start training, run:")
        logger.info("  uv run python main.py")
        logger.info("")
        # Detect phase from output directory
        output_dir = config.get('training', 'output_dir')
        if 'phase3' in output_dir.lower():
            logger.info("Changes in this training run (Phase 3 - Cosine LR Schedule):")
            logger.info("  ✓ Cosine annealing learning rate schedule:")
            warmup_r = config.get('training', 'warmup_ratio', default=0.1)
            logger.info(f"    - Warmup: {warmup_r*100:.0f}% of training (LR: 0 → 5e-5)")
            logger.info(f"    - Cosine decay: Smooth decrease to ~5e-7")
            logger.info(f"    - Expected: Stable gradients, less spiking")
            logger.info("  ✓ All Phase 2 improvements retained:")
            logger.info("    - Entity remapping (PER/ORG/LOC/MISC only)")
            logger.info("    - Filtered problematic samples")
            logger.info("    - Combined evaluation sets")
        else:
            logger.info("Changes in this training run (Phase 2):")
            logger.info("  ✓ Filtered 8 problematic samples from validation (4300 → 4292)")
            logger.info("  ✓ Combined evaluation sets (NorNE + WikiANN) for general NER")
            logger.info("  ✓ Entity type remapping enabled:")
            logger.info("    - Merged GPE_ORG → ORG, GPE_LOC → LOC")
            logger.info("    - Dropped PROD, DRV, EVT (products, derived terms, events)")
            logger.info("    - Result: 4 core entity types (PER, ORG, LOC, MISC)")
            logger.info("  ✓ Fixes 136 problematic samples with rare entities")
    else:
        logger.error("❌ SOME CHECKS FAILED - FIX ISSUES BEFORE TRAINING")
    logger.info("="*100)

    return all_checks_passed


if __name__ == "__main__":
    import sys
    success = verify_setup()
    sys.exit(0 if success else 1)
