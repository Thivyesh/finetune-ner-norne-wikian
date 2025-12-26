#!/usr/bin/env python3
"""
Main training script for NorNE NER fine-tuning.

This script orchestrates the entire training pipeline:
1. Load configuration
2. Initialize tokenizer
3. Load and preprocess dataset
4. Setup model and trainer
5. Train the model
6. Evaluate on test set
7. Run inference on example sentences
"""

import sys
import logging

from transformers import AutoTokenizer
from utils.read_config import Config
from utils.data_processor import DataProcessor
from utils.wikiann_processor import WikiANNProcessor
from utils.combined_processor import CombinedProcessor
from utils.trainer import NERTrainer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def main():
    """Main training pipeline."""
    logger.info("=" * 80)
    logger.info("NorNE NER Fine-tuning Pipeline")
    logger.info("=" * 80)

    # 1. Load configuration
    logger.info("\n>>> Step 1: Loading configuration")
    config = Config("configs/config.yaml")
    logger.info(f"Model: {config.model_name}")
    logger.info(f"Dataset: {config.dataset_config}")
    logger.info(f"Output: {config.output_dir}")

    # 2. Load tokenizer
    logger.info("\n>>> Step 2: Loading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    logger.info(f"Tokenizer loaded - vocab size: {len(tokenizer)}")

    # 3. Load and preprocess dataset
    logger.info("\n>>> Step 3: Loading and preprocessing dataset")

    # Select data processor based on config
    dataset_name = config.get("dataset", "name", default="norne")
    logger.info(f"Dataset type: {dataset_name}")

    if dataset_name == "combined":
        data_processor = CombinedProcessor(config, tokenizer)
    elif dataset_name == "wikiann":
        data_processor = WikiANNProcessor(config, tokenizer)
    else:  # "norne" or "local"
        data_processor = DataProcessor(config, tokenizer)

    logger.info("Loading raw dataset...")
    raw_datasets = data_processor.load_dataset()
    logger.info(f"Loaded {len(raw_datasets['train'])} training examples")
    logger.info(f"Found {data_processor.num_labels} labels: {data_processor.label_names}")

    logger.info("Tokenizing and aligning labels...")
    tokenized_datasets = data_processor.prepare_datasets()
    logger.info("Dataset preprocessing complete")

    # Get data collator
    data_collator = data_processor.get_data_collator()

    # 4. Setup model and trainer
    logger.info("\n>>> Step 4: Setting up model and trainer")
    ner_trainer = NERTrainer(config, tokenizer, data_processor)

    logger.info("Initializing model...")
    ner_trainer.setup_model()

    logger.info("Setting up trainer...")
    ner_trainer.setup_trainer(tokenized_datasets, data_collator)

    # 5. Train the model
    logger.info("\n>>> Step 5: Training model")
    logger.info("-" * 80)
    train_result = ner_trainer.train()
    logger.info("-" * 80)
    logger.info("Training completed successfully!")

    # 6. Evaluate on test set
    logger.info("\n>>> Step 6: Evaluating on test set")
    test_metrics = ner_trainer.evaluate(dataset_split="test")
    logger.info("\nTest Set Results:")
    logger.info(f"  Precision: {test_metrics['eval_precision']:.4f}")
    logger.info(f"  Recall:    {test_metrics['eval_recall']:.4f}")
    logger.info(f"  F1 Score:  {test_metrics['eval_f1']:.4f}")
    logger.info(f"  Accuracy:  {test_metrics['eval_accuracy']:.4f}")

    # 7. Run inference on example sentences
    if config.test_sentences:
        logger.info("\n>>> Step 7: Testing on example sentences")
        logger.info("Running inference on test sentences from config...")
        ner_trainer.print_predictions(config.test_sentences)

    # Final summary
    logger.info("\n" + "=" * 80)
    logger.info("Training Pipeline Completed Successfully!")
    logger.info("=" * 80)
    logger.info(f"Model saved to: {config.output_dir}")
    logger.info(f"Test F1 Score: {test_metrics['eval_f1']:.4f}")
    logger.info("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Training failed with error: {e}", exc_info=True)
        sys.exit(1)
