import logging
from datasets import Dataset, DatasetDict, concatenate_datasets
from transformers import DataCollatorForTokenClassification
from .data_processor import DataProcessor
from .wikiann_processor import WikiANNProcessor

logger = logging.getLogger(__name__)


class CombinedProcessor:
    """Combines NorNE and WikiANN datasets for NER training."""

    def __init__(self, config, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self.raw_datasets = None
        self.tokenized_datasets = None
        self.label_names = None
        self.num_labels = None

        # Initialize individual processors
        self.norne_processor = DataProcessor(config, tokenizer)
        self.wikiann_processor = WikiANNProcessor(config, tokenizer)

    def load_dataset(self):
        """Load and combine NorNE and WikiANN datasets."""
        logger.info("="*80)
        logger.info("Loading Combined Dataset (NorNE + WikiANN)")
        logger.info("="*80)

        # Step 1: Load NorNE dataset first to get the master label scheme
        logger.info("\n[Step 1/3] Loading NorNE dataset...")
        norne_datasets = self.norne_processor.load_dataset()
        self.label_names = self.norne_processor.label_names
        self.num_labels = self.norne_processor.num_labels

        logger.info(f"NorNE labels ({self.num_labels}): {self.label_names}")

        # Step 2: Load WikiANN dataset and convert to NorNE label scheme
        logger.info("\n[Step 2/3] Loading WikiANN dataset...")
        wikiann_datasets = self.wikiann_processor.load_dataset(target_label_names=self.label_names)

        # Step 3: Combine the datasets
        logger.info("\n[Step 3/3] Combining datasets...")

        # Combine train splits
        combined_train = concatenate_datasets([
            norne_datasets["train"],
            wikiann_datasets["train"]
        ])

        # For validation and test, keep them separate or combine based on config
        # Default: Use NorNE validation/test since they match the target domain better
        use_combined_eval = self.config.get("dataset", "combine_eval_sets", default=False)

        if use_combined_eval:
            logger.info("Combining validation and test sets from both datasets")
            combined_validation = concatenate_datasets([
                norne_datasets["validation"],
                wikiann_datasets["validation"]
            ])
            combined_test = concatenate_datasets([
                norne_datasets["test"],
                wikiann_datasets["test"]
            ])
        else:
            logger.info("Using NorNE validation and test sets only")
            combined_validation = norne_datasets["validation"]
            combined_test = norne_datasets["test"]

        self.raw_datasets = DatasetDict({
            "train": combined_train,
            "validation": combined_validation,
            "test": combined_test
        })

        logger.info("\n" + "="*80)
        logger.info("Dataset Combination Summary:")
        logger.info("="*80)
        logger.info(f"NorNE     - Train: {len(norne_datasets['train']):,}, "
                   f"Val: {len(norne_datasets['validation']):,}, "
                   f"Test: {len(norne_datasets['test']):,}")
        logger.info(f"WikiANN   - Train: {len(wikiann_datasets['train']):,}, "
                   f"Val: {len(wikiann_datasets['validation']):,}, "
                   f"Test: {len(wikiann_datasets['test']):,}")
        logger.info(f"Combined  - Train: {len(combined_train):,}, "
                   f"Val: {len(combined_validation):,}, "
                   f"Test: {len(combined_test):,}")
        logger.info(f"Labels    - {self.num_labels} total: {self.label_names}")
        logger.info("="*80 + "\n")

        return self.raw_datasets

    def tokenize_and_align_labels(self, examples):
        """
        Tokenize the input and align NER labels with tokenized words.

        When a word is split into multiple subword tokens, we:
        - Assign the label to the first subword token
        - Assign -100 to other subword tokens (ignored in loss calculation)
        """
        tokenized_inputs = self.tokenizer(
            examples["tokens"],
            truncation=True,
            is_split_into_words=True,
            max_length=self.config.get("model", "max_length", default=512)
        )

        all_labels = []
        for i, labels in enumerate(examples["ner_tags"]):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            label_ids = []
            previous_word_idx = None

            for word_idx in word_ids:
                # Special tokens get -100
                if word_idx is None:
                    label_ids.append(-100)
                # First token of a word gets the label
                elif word_idx != previous_word_idx:
                    label_ids.append(labels[word_idx])
                # Subsequent tokens of the same word get -100
                else:
                    label_ids.append(-100)

                previous_word_idx = word_idx

            all_labels.append(label_ids)

        tokenized_inputs["labels"] = all_labels
        return tokenized_inputs

    def prepare_datasets(self):
        """Tokenize and prepare datasets for training."""
        if self.raw_datasets is None:
            raise ValueError("Dataset not loaded. Call load_dataset() first.")

        logger.info("Tokenizing and aligning labels for combined dataset...")

        self.tokenized_datasets = self.raw_datasets.map(
            self.tokenize_and_align_labels,
            batched=True,
            remove_columns=self.raw_datasets["train"].column_names,
            desc="Tokenizing and aligning labels"
        )

        logger.info("Combined dataset preparation complete.")
        return self.tokenized_datasets

    def get_data_collator(self):
        """Get the data collator for dynamic padding."""
        return DataCollatorForTokenClassification(
            tokenizer=self.tokenizer,
            padding=True
        )

    def get_label_mappings(self):
        """Get id2label and label2id mappings for the model."""
        if self.label_names is None:
            raise ValueError("Labels not loaded. Call load_dataset() first.")

        id2label = {i: label for i, label in enumerate(self.label_names)}
        label2id = {label: i for i, label in enumerate(self.label_names)}

        return id2label, label2id

    def get_dataset_stats(self):
        """Get statistics about the combined dataset."""
        if self.raw_datasets is None:
            raise ValueError("Dataset not loaded. Call load_dataset() first.")

        stats = {
            "total_train": len(self.raw_datasets["train"]),
            "total_validation": len(self.raw_datasets["validation"]),
            "total_test": len(self.raw_datasets["test"]),
            "num_labels": self.num_labels,
            "labels": self.label_names
        }

        return stats
