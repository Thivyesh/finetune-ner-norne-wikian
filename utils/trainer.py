import logging
import numpy as np
import torch
from transformers import (
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
import evaluate

logger = logging.getLogger(__name__)


class NERTrainer:
    """Handles model training and evaluation for NER tasks."""

    def __init__(self, config, tokenizer, data_processor):
        self.config = config
        self.tokenizer = tokenizer
        self.data_processor = data_processor
        self.model = None
        self.trainer = None
        self.metric = evaluate.load("seqeval")

    def setup_model(self):
        """Initialize the model with proper label configuration."""
        logger.info(f"Loading model: {self.config.model_name}")

        id2label, label2id = self.data_processor.get_label_mappings()

        self.model = AutoModelForTokenClassification.from_pretrained(
            self.config.model_name,
            num_labels=self.data_processor.num_labels,
            id2label=id2label,
            label2id=label2id,
        )

        logger.info(f"Model loaded with {self.data_processor.num_labels} labels")
        return self.model

    def compute_metrics(self, eval_pred):
        """Compute evaluation metrics (precision, recall, F1)."""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=2)

        # Remove ignored index (special tokens)
        true_predictions = [
            [self.data_processor.label_names[p] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        true_labels = [
            [self.data_processor.label_names[l] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]

        results = self.metric.compute(predictions=true_predictions, references=true_labels)

        return {
            "precision": results["overall_precision"],
            "recall": results["overall_recall"],
            "f1": results["overall_f1"],
            "accuracy": results["overall_accuracy"],
        }

    def setup_training_arguments(self):
        """Create training arguments from config."""
        logger.info("Setting up training arguments...")

        # Get LR scheduler configuration
        lr_scheduler_type = self.config.get("training", "lr_scheduler_type", default="linear")
        warmup_ratio = self.config.get("training", "warmup_ratio", default=None)
        warmup_steps = self.config.get("training", "warmup_steps", default=0)
        lr_scheduler_kwargs = self.config.get("training", "lr_scheduler_kwargs", default=None)

        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_train_epochs,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            per_device_eval_batch_size=self.config.per_device_eval_batch_size,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            warmup_ratio=warmup_ratio if warmup_ratio is not None else 0.0,
            warmup_steps=warmup_steps if warmup_ratio is None else 0,
            lr_scheduler_type=lr_scheduler_type,
            lr_scheduler_kwargs=lr_scheduler_kwargs if lr_scheduler_kwargs else {},
            logging_dir=f"{self.config.output_dir}/logs",
            logging_steps=self.config.logging_steps,
            eval_strategy=self.config.eval_strategy,
            save_strategy=self.config.save_strategy,
            load_best_model_at_end=self.config.load_best_model_at_end,
            metric_for_best_model=self.config.metric_for_best_model,
            push_to_hub=self.config.push_to_hub,
            hub_model_id=self.config.hub_repo_name,
            hub_strategy="every_save",  # Push to hub after every save
            report_to="tensorboard",  # Report metrics to TensorBoard
            fp16=self.config.fp16,
            use_mps_device=self.config.use_mps_device,
        )

        logger.info(f"Training for {self.config.num_train_epochs} epochs")
        logger.info(f"Batch size: {self.config.per_device_train_batch_size}")
        logger.info(f"Learning rate (max): {self.config.learning_rate}")
        logger.info(f"LR scheduler: {lr_scheduler_type}")
        if lr_scheduler_kwargs:
            logger.info(f"LR scheduler kwargs: {lr_scheduler_kwargs}")
        if warmup_ratio:
            logger.info(f"Warmup ratio: {warmup_ratio} ({warmup_ratio*100}% of training)")
        elif warmup_steps:
            logger.info(f"Warmup steps: {warmup_steps}")

        if self.config.push_to_hub:
            logger.info(f"Will push to Hub: {self.config.hub_repo_name}")

        return training_args

    def create_onecycle_scheduler(self, optimizer, num_training_steps):
        """
        Create PyTorch OneCycleLR scheduler for true one-cycle policy.

        Args:
            optimizer: PyTorch optimizer
            num_training_steps: Total number of training steps

        Returns:
            OneCycleLR scheduler
        """
        # Get one-cycle parameters from config
        max_lr = self.config.learning_rate
        pct_start = self.config.get("training", "warmup_ratio", default=0.3)
        div_factor = self.config.get("training", "div_factor", default=25.0)  # Initial LR = max_lr/div_factor
        final_div_factor = self.config.get("training", "final_div_factor", default=1e4)  # Final LR = max_lr/final_div_factor

        logger.info(f"Creating OneCycleLR scheduler:")
        logger.info(f"  Max LR: {max_lr}")
        logger.info(f"  Initial LR: {max_lr/div_factor:.2e} (max_lr/{div_factor})")
        logger.info(f"  Final LR: {max_lr/final_div_factor:.2e} (max_lr/{final_div_factor})")
        logger.info(f"  Warmup: {pct_start*100:.0f}% of training")
        logger.info(f"  Total steps: {num_training_steps}")

        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            total_steps=num_training_steps,
            pct_start=pct_start,
            anneal_strategy='cos',
            div_factor=div_factor,
            final_div_factor=final_div_factor,
            three_phase=True,  # Enables the final phase!
        )

        return scheduler

    def setup_trainer(self, tokenized_datasets, data_collator):
        """Create the Trainer instance."""
        logger.info("Setting up trainer...")

        training_args = self.setup_training_arguments()

        # Setup callbacks
        callbacks = []

        # Add early stopping if configured
        early_stopping_patience = self.config.get("training", "early_stopping_patience", default=None)
        if early_stopping_patience is not None:
            early_stopping_threshold = self.config.get("training", "early_stopping_threshold", default=0.0)
            logger.info(f"Early stopping enabled - patience: {early_stopping_patience}, "
                       f"threshold: {early_stopping_threshold}")
            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=early_stopping_patience,
                    early_stopping_threshold=early_stopping_threshold
                )
            )

        # Check if we should use custom OneCycleLR
        use_onecycle = self.config.get("training", "use_onecycle_lr", default=False)

        if use_onecycle:
            logger.info("Using custom PyTorch OneCycleLR scheduler")

            # Create optimizer
            optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )

            # Calculate total training steps
            train_batch_size = self.config.per_device_train_batch_size
            num_train_samples = len(tokenized_datasets["train"])
            num_epochs = self.config.num_train_epochs
            steps_per_epoch = num_train_samples // train_batch_size
            total_steps = steps_per_epoch * num_epochs

            # Create OneCycleLR scheduler
            lr_scheduler = self.create_onecycle_scheduler(optimizer, total_steps)

            # Pass custom optimizer and scheduler to Trainer
            self.trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=tokenized_datasets["train"],
                eval_dataset=tokenized_datasets["validation"],
                tokenizer=self.tokenizer,
                data_collator=data_collator,
                compute_metrics=self.compute_metrics,
                callbacks=callbacks if callbacks else None,
                optimizers=(optimizer, lr_scheduler),  # Custom optimizer + scheduler
            )
        else:
            # Use HuggingFace's built-in schedulers
            self.trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=tokenized_datasets["train"],
                eval_dataset=tokenized_datasets["validation"],
                tokenizer=self.tokenizer,
                data_collator=data_collator,
                compute_metrics=self.compute_metrics,
                callbacks=callbacks if callbacks else None,
            )

        return self.trainer

    def train(self):
        """Run the training loop."""
        logger.info("Starting training...")
        train_result = self.trainer.train()

        logger.info("Training completed!")
        logger.info(f"Training metrics: {train_result.metrics}")

        # Save the final model
        logger.info(f"Saving model to {self.config.output_dir}")
        self.trainer.save_model()
        self.tokenizer.save_pretrained(self.config.output_dir)

        return train_result

    def evaluate(self, dataset_split="test"):
        """Evaluate the model on a specific dataset split."""
        logger.info(f"Evaluating on {dataset_split} set...")

        if dataset_split == "test":
            eval_dataset = self.data_processor.tokenized_datasets["test"]
        elif dataset_split == "validation":
            eval_dataset = self.data_processor.tokenized_datasets["validation"]
        else:
            raise ValueError(f"Unknown dataset split: {dataset_split}")

        metrics = self.trainer.evaluate(eval_dataset=eval_dataset)
        logger.info(f"Evaluation metrics: {metrics}")

        return metrics

    def predict_sentences(self, sentences):
        """Predict NER tags for a list of sentences."""
        logger.info(f"Predicting {len(sentences)} sentences...")

        from transformers import pipeline

        # Create NER pipeline
        ner_pipeline = pipeline(
            "ner",
            model=self.model,
            tokenizer=self.tokenizer,
            aggregation_strategy="simple"
        )

        results = []
        for sentence in sentences:
            predictions = ner_pipeline(sentence)
            results.append({
                "sentence": sentence,
                "entities": predictions
            })

        return results

    def print_predictions(self, sentences):
        """Print NER predictions in a readable format."""
        results = self.predict_sentences(sentences)

        for result in results:
            logger.info("=" * 60)
            logger.info(f"Sentence: {result['sentence']}")
            logger.info("-" * 60)

            if result["entities"]:
                for entity in result["entities"]:
                    logger.info(
                        f"  {entity['word']:20s} -> {entity['entity_group']:10s} "
                        f"(score: {entity['score']:.3f})"
                    )
            else:
                logger.info("  No entities found")

        logger.info("=" * 60)
