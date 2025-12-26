#!/usr/bin/env python3
"""
Generalized loss progression analysis tool.
Analyzes which validation samples cause eval loss to increase across training epochs.

Usage:
    python analyze_loss_progression_v2.py --config configs/loss_analysis_config.yaml
"""

import argparse
import sys
import logging
import glob
import os
import json
import csv
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
import torch
import yaml
from collections import defaultdict

# Add parent directory to path so we can import utils
sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoTokenizer, AutoModelForTokenClassification
from utils.read_config import Config
from utils.data_processor import DataProcessor

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)


class LossProgressionAnalyzer:
    """Analyzes loss progression across training checkpoints."""

    def __init__(self, analysis_config_path: str):
        """Initialize analyzer with configuration."""
        self.analysis_config = self._load_analysis_config(analysis_config_path)
        self.training_config = Config("configs/config.yaml")

        # Set logging level
        log_level = self.analysis_config['output'].get('log_level', 'INFO')
        logger.setLevel(getattr(logging, log_level))

        # Initialize storage
        self.checkpoint_losses = {}
        self.tokenized_datasets = None
        self.raw_datasets = None
        self.label_names = None

    def _load_analysis_config(self, config_path: str) -> Dict:
        """Load analysis configuration from YAML."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)

    def discover_checkpoints(self) -> List[str]:
        """Discover checkpoints based on strategy."""
        strategy = self.analysis_config['analysis']['checkpoint_strategy']
        base_dir = self.analysis_config['analysis']['checkpoint_base_dir']

        if strategy == "manual":
            checkpoints = self.analysis_config['analysis']['manual_checkpoints']
            return [os.path.join(base_dir, ckpt) for ckpt in checkpoints]

        elif strategy in ["auto", "all"]:
            pattern = self.analysis_config['analysis']['auto_checkpoint']['pattern']
            checkpoint_pattern = os.path.join(base_dir, pattern)
            checkpoint_dirs = sorted(glob.glob(checkpoint_pattern))

            # Sort by step number
            sort_by = self.analysis_config['analysis']['auto_checkpoint'].get('sort_by', 'step_number')
            if sort_by == "step_number":
                checkpoint_dirs = sorted(
                    checkpoint_dirs,
                    key=lambda x: int(os.path.basename(x).split('-')[-1])
                )

            # Limit if specified
            max_ckpts = self.analysis_config['analysis']['auto_checkpoint'].get('max_checkpoints')
            if max_ckpts:
                checkpoint_dirs = checkpoint_dirs[:max_ckpts]

            return checkpoint_dirs

        else:
            raise ValueError(f"Unknown checkpoint strategy: {strategy}")

    def compute_sample_losses(self, model, tokenized_dataset, device: str) -> Tuple[List[float], List[np.ndarray]]:
        """Compute loss for each sample in the dataset."""
        model.eval()
        model.to(device)

        sample_losses = []
        sample_predictions = []

        logger.info(f"Computing losses for {len(tokenized_dataset)} samples...")

        with torch.no_grad():
            for i, sample in enumerate(tokenized_dataset):
                if (i + 1) % 500 == 0:
                    logger.info(f"  Processed {i + 1}/{len(tokenized_dataset)} samples")

                # Prepare inputs
                input_ids = torch.tensor([sample['input_ids']]).to(device)
                attention_mask = torch.tensor([sample['attention_mask']]).to(device)
                labels = torch.tensor([sample['labels']]).to(device)

                # Forward pass
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

                loss = outputs.loss.item()
                logits = outputs.logits[0].cpu().numpy()
                preds = np.argmax(logits, axis=-1)

                sample_losses.append(loss)
                sample_predictions.append(preds)

        return sample_losses, sample_predictions

    def load_data(self, first_checkpoint: str):
        """Load dataset once using first checkpoint's tokenizer."""
        logger.info("Loading dataset...")
        tokenizer = AutoTokenizer.from_pretrained(first_checkpoint)

        data_processor = DataProcessor(self.training_config, tokenizer)
        self.raw_datasets = data_processor.load_dataset()
        self.tokenized_datasets = data_processor.prepare_datasets()
        self.label_names = data_processor.label_names

        logger.info(f"Validation set size: {len(self.tokenized_datasets['validation'])}")

    def evaluate_checkpoints(self, checkpoint_paths: List[str]):
        """Evaluate all checkpoints and collect sample-level losses."""
        device = self.analysis_config['analysis']['device']
        val_dataset = self.tokenized_datasets['validation']

        for checkpoint_path in checkpoint_paths:
            # Extract epoch/step number from path
            checkpoint_name = os.path.basename(checkpoint_path)
            step_or_epoch = checkpoint_name.split('-')[-1]

            logger.info(f"\n{'='*80}")
            logger.info(f"Evaluating: {checkpoint_name}")
            logger.info(f"{'='*80}")

            # Load model
            model = AutoModelForTokenClassification.from_pretrained(checkpoint_path)

            # Compute losses
            sample_losses, predictions = self.compute_sample_losses(model, val_dataset, device)

            avg_loss = np.mean(sample_losses)
            logger.info(f"Average validation loss: {avg_loss:.6f}")

            self.checkpoint_losses[step_or_epoch] = {
                'checkpoint_path': checkpoint_path,
                'losses': sample_losses,
                'predictions': predictions,
                'avg_loss': avg_loss
            }

            # Free memory
            del model
            if device != "cpu":
                torch.mps.empty_cache() if device == "mps" else torch.cuda.empty_cache()

    def identify_baseline_and_comparison(self) -> Tuple[str, str]:
        """Identify baseline and comparison epochs based on config."""
        epochs = sorted([int(e) for e in self.checkpoint_losses.keys()])
        epoch_strs = [str(e) for e in epochs]

        baseline_cfg = self.analysis_config['analysis']['loss_comparison']['baseline_epoch']
        comparison_cfg = self.analysis_config['analysis']['loss_comparison']['comparison_epoch']

        # Determine baseline epoch
        if baseline_cfg == "lowest_loss":
            avg_losses = [self.checkpoint_losses[str(e)]['avg_loss'] for e in epochs]
            baseline_idx = np.argmin(avg_losses)
            baseline_epoch = epoch_strs[baseline_idx]
        elif baseline_cfg == "first":
            baseline_epoch = epoch_strs[0]
        elif baseline_cfg == "last":
            baseline_epoch = epoch_strs[-1]
        elif isinstance(baseline_cfg, int):
            baseline_epoch = str(epochs[baseline_cfg])
        else:
            baseline_epoch = str(baseline_cfg)

        # Determine comparison epoch
        if comparison_cfg == "last":
            comparison_epoch = epoch_strs[-1]
        elif comparison_cfg == "highest_loss":
            avg_losses = [self.checkpoint_losses[str(e)]['avg_loss'] for e in epochs]
            comparison_idx = np.argmax(avg_losses)
            comparison_epoch = epoch_strs[comparison_idx]
        elif comparison_cfg == "first":
            comparison_epoch = epoch_strs[0]
        elif isinstance(comparison_cfg, int):
            comparison_epoch = str(epochs[comparison_cfg])
        else:
            comparison_epoch = str(comparison_cfg)

        return baseline_epoch, comparison_epoch

    def analyze_loss_changes(self) -> List[Tuple[int, Dict]]:
        """Analyze which samples have increasing loss."""
        logger.info(f"\n{'='*80}")
        logger.info("Loss Change Analysis")
        logger.info(f"{'='*80}")

        epochs = sorted([int(e) for e in self.checkpoint_losses.keys()])
        baseline_epoch, comparison_epoch = self.identify_baseline_and_comparison()

        logger.info(f"Baseline epoch: {baseline_epoch}")
        logger.info(f"Comparison epoch: {comparison_epoch}")

        baseline_losses = self.checkpoint_losses[baseline_epoch]['losses']
        comparison_losses = self.checkpoint_losses[comparison_epoch]['losses']

        min_threshold = self.analysis_config['analysis']['loss_comparison']['min_loss_increase_threshold']

        loss_increases = {}
        val_dataset = self.tokenized_datasets['validation']

        for i in range(len(val_dataset)):
            # Build full trajectory
            trajectory = [self.checkpoint_losses[str(e)]['losses'][i] for e in epochs]

            baseline_loss = baseline_losses[i]
            comparison_loss = comparison_losses[i]

            if comparison_loss > baseline_loss + min_threshold:
                increase = comparison_loss - baseline_loss
                loss_increases[i] = {
                    'trajectory': trajectory,
                    'increase': increase,
                    'baseline_loss': baseline_loss,
                    'comparison_loss': comparison_loss,
                    'baseline_epoch': baseline_epoch,
                    'comparison_epoch': comparison_epoch,
                }

        # Sort by loss increase
        sorted_samples = sorted(
            loss_increases.items(),
            key=lambda x: x[1]['increase'],
            reverse=True
        )

        logger.info(f"\nFound {len(sorted_samples)} samples with increasing loss "
                   f"(threshold: {min_threshold:.4f})")

        return sorted_samples

    def analyze_problematic_samples(self, sorted_samples: List[Tuple[int, Dict]]):
        """Analyze and report on problematic samples."""
        top_n = self.analysis_config['analysis']['loss_comparison']['top_n_samples']
        include_text = self.analysis_config['analysis']['loss_comparison']['include_sample_text']
        include_entities = self.analysis_config['analysis']['loss_comparison']['include_entity_analysis']
        include_trajectory = self.analysis_config['analysis']['loss_comparison']['include_trajectory']

        logger.info(f"\n{'='*80}")
        logger.info(f"Analyzing Top {top_n} Problematic Samples")
        logger.info(f"{'='*80}")

        raw_val = list(self.raw_datasets['validation'])
        epochs = sorted([int(e) for e in self.checkpoint_losses.keys()])

        for rank, (sample_id, info) in enumerate(sorted_samples[:top_n], 1):
            logger.info(f"\n{'='*80}")
            logger.info(f"Rank {rank}: Sample {sample_id}")
            logger.info(f"{'='*80}")

            if include_text:
                raw_sample = raw_val[sample_id]
                tokens = raw_sample['tokens']
                text = ' '.join(tokens[:30]) + ('...' if len(tokens) > 30 else '')
                logger.info(f"Text: {text}")
                logger.info(f"Length: {len(tokens)} tokens")

            logger.info(f"Loss change: {info['baseline_loss']:.6f} (epoch {info['baseline_epoch']}) → "
                       f"{info['comparison_loss']:.6f} (epoch {info['comparison_epoch']}) "
                       f"(+{info['increase']:.6f})")

            if include_trajectory:
                logger.info(f"Loss trajectory:")
                for epoch_idx, epoch in enumerate(epochs):
                    loss = info['trajectory'][epoch_idx]
                    marker = " ⬆️" if loss > info['baseline_loss'] else ""
                    logger.info(f"  Epoch {epoch}: {loss:.6f}{marker}")

            if include_entities:
                raw_sample = raw_val[sample_id]
                tokens = raw_sample['tokens']
                true_labels = raw_sample['ner_tags']

                entities = self._extract_entities(tokens, true_labels)

                if entities:
                    logger.info(f"Entities:")
                    for entity in entities:
                        logger.info(f"  - {' '.join(entity['text'])} ({entity['type']})")
                else:
                    logger.info("No entities in sample")

    def _extract_entities(self, tokens: List[str], label_ids: List[int]) -> List[Dict]:
        """Extract entities from tokens and labels."""
        entities = []
        current_entity = None

        for token, label_id in zip(tokens, label_ids):
            label = self.label_names[label_id]

            if label.startswith('B-'):
                if current_entity:
                    entities.append(current_entity)
                current_entity = {'text': [token], 'type': label[2:]}
            elif label.startswith('I-') and current_entity:
                current_entity['text'].append(token)
            else:
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None

        if current_entity:
            entities.append(current_entity)

        return entities

    def save_results(self, sorted_samples: List[Tuple[int, Dict]]):
        """Save analysis results to files."""
        output_dir = self.analysis_config['analysis']['output_dir']
        phase_name = self.analysis_config['analysis']['phase_name']

        os.makedirs(output_dir, exist_ok=True)

        # Text report
        if self.analysis_config['output']['save_text_report']:
            output_file = os.path.join(output_dir, f"loss_analysis_{phase_name}.txt")
            with open(output_file, 'w') as f:
                f.write(f"Loss Progression Analysis - {phase_name}\n")
                f.write("="*80 + "\n\n")
                f.write(f"Baseline epoch: {sorted_samples[0][1]['baseline_epoch']}\n")
                f.write(f"Comparison epoch: {sorted_samples[0][1]['comparison_epoch']}\n")
                f.write(f"Samples with increasing loss: {len(sorted_samples)}\n\n")

                for sample_id, info in sorted_samples:
                    f.write(f"Sample {sample_id}: {info['baseline_loss']:.6f} → "
                           f"{info['comparison_loss']:.6f} (+{info['increase']:.6f})\n")

            logger.info(f"\nText report saved to: {output_file}")

        # CSV export
        if self.analysis_config['output']['save_csv']:
            csv_file = os.path.join(output_dir, f"loss_analysis_{phase_name}.csv")
            with open(csv_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['sample_id', 'baseline_loss', 'comparison_loss', 'loss_increase', 'text_preview'])

                raw_val = list(self.raw_datasets['validation'])
                for sample_id, info in sorted_samples:
                    raw_sample = raw_val[sample_id]
                    text_preview = ' '.join(raw_sample['tokens'][:20])
                    writer.writerow([
                        sample_id,
                        f"{info['baseline_loss']:.6f}",
                        f"{info['comparison_loss']:.6f}",
                        f"{info['increase']:.6f}",
                        text_preview
                    ])

            logger.info(f"CSV saved to: {csv_file}")

        # JSON export (with full trajectories)
        if self.analysis_config['output']['save_json']:
            json_file = os.path.join(output_dir, f"loss_analysis_{phase_name}.json")
            json_data = {
                'phase_name': phase_name,
                'baseline_epoch': str(sorted_samples[0][1]['baseline_epoch']) if sorted_samples else None,
                'comparison_epoch': str(sorted_samples[0][1]['comparison_epoch']) if sorted_samples else None,
                'total_samples': len(self.tokenized_datasets['validation']),
                'flagged_samples': len(sorted_samples),
                'samples': [
                    {
                        'sample_id': int(sample_id),
                        'baseline_loss': float(info['baseline_loss']),
                        'comparison_loss': float(info['comparison_loss']),
                        'loss_increase': float(info['increase']),
                        'trajectory': [float(x) for x in info['trajectory']],
                    }
                    for sample_id, info in sorted_samples
                ]
            }

            with open(json_file, 'w') as f:
                json.dump(json_data, f, indent=2)

            logger.info(f"JSON saved to: {json_file}")

    def run(self):
        """Run the full analysis pipeline."""
        logger.info("="*80)
        logger.info("Loss Progression Analysis")
        logger.info("="*80)

        # Discover checkpoints
        logger.info("\n1. Discovering checkpoints...")
        checkpoints = self.discover_checkpoints()
        logger.info(f"Found {len(checkpoints)} checkpoints to analyze")

        if not checkpoints:
            logger.error("No checkpoints found!")
            return

        # Load data
        logger.info("\n2. Loading dataset...")
        self.load_data(checkpoints[0])

        # Evaluate checkpoints
        logger.info("\n3. Evaluating checkpoints...")
        self.evaluate_checkpoints(checkpoints)

        # Analyze loss changes
        logger.info("\n4. Analyzing loss changes...")
        sorted_samples = self.analyze_loss_changes()

        if not sorted_samples:
            logger.info("No samples with significant loss increases found.")
            return

        # Analyze problematic samples
        logger.info("\n5. Analyzing problematic samples...")
        self.analyze_problematic_samples(sorted_samples)

        # Save results
        logger.info("\n6. Saving results...")
        self.save_results(sorted_samples)

        # Print summary
        logger.info(f"\n{'='*80}")
        logger.info("Analysis Complete")
        logger.info(f"{'='*80}")
        logger.info(f"Total validation samples: {len(self.tokenized_datasets['validation'])}")
        logger.info(f"Samples with increasing loss: {len(sorted_samples)} "
                   f"({len(sorted_samples)/len(self.tokenized_datasets['validation'])*100:.1f}%)")

        if sorted_samples:
            avg_increase = np.mean([info['increase'] for _, info in sorted_samples])
            median_increase = np.median([info['increase'] for _, info in sorted_samples])
            logger.info(f"Average loss increase: {avg_increase:.6f}")
            logger.info(f"Median loss increase: {median_increase:.6f}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Analyze loss progression across training checkpoints"
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/loss_analysis_config.yaml',
        help='Path to analysis configuration file'
    )

    args = parser.parse_args()

    try:
        analyzer = LossProgressionAnalyzer(args.config)
        analyzer.run()
    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
