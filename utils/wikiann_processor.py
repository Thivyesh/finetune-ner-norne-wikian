import logging
from datasets import load_dataset, Dataset, DatasetDict
from transformers import DataCollatorForTokenClassification

logger = logging.getLogger(__name__)


class WikiANNProcessor:
    """Handles WikiANN dataset loading and preprocessing for NER tasks."""

    def __init__(self, config, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self.raw_datasets = None
        self.tokenized_datasets = None
        self.label_names = None
        self.num_labels = None

        # WikiANN has 7 labels in IOB2 format
        self.wikiann_labels = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
        self.wikiann_id2label = {i: label for i, label in enumerate(self.wikiann_labels)}

    def _convert_wikiann_to_norne_labels(self, examples, target_label2id):
        """
        Convert WikiANN examples to use NorNE label scheme.

        WikiANN has: O, B-PER, I-PER, B-ORG, I-ORG, B-LOC, I-LOC
        NorNE has: O, B-PER, I-PER, B-ORG, I-ORG, B-LOC, I-LOC, B-GPE_LOC, I-GPE_LOC,
                   B-GPE_ORG, I-GPE_ORG, B-PROD, I-PROD, B-EVT, I-EVT, B-DRV, I-DRV, B-MISC, I-MISC

        Strategy: Map WikiANN labels directly since they're a subset of NorNE labels
        """
        converted_examples = []

        for example in examples:
            tokens = example["tokens"]
            ner_tags = example["ner_tags"]

            # Convert numeric labels to string labels using WikiANN scheme
            string_tags = [self.wikiann_id2label[tag] for tag in ner_tags]

            # Convert to target label IDs (NorNE scheme)
            numeric_tags = [target_label2id[tag] for tag in string_tags]

            converted_examples.append({
                "tokens": tokens,
                "ner_tags": numeric_tags
            })

        return converted_examples

    def load_dataset(self, target_label_names=None):
        """
        Load WikiANN Norwegian dataset from Hugging Face.

        Args:
            target_label_names: List of target label names (NorNE scheme).
                               If None, uses WikiANN's own labels.
        """
        logger.info("Loading WikiANN Norwegian dataset from Hugging Face...")

        # Load Norwegian subset
        logger.info("Loading Norwegian (no) split...")
        hf_dataset = load_dataset("unimelb-nlp/wikiann", "no", trust_remote_code=True)

        # Convert to list format for easier processing
        train_examples = list(hf_dataset["train"])
        dev_examples = list(hf_dataset["validation"])
        test_examples = list(hf_dataset["test"])

        logger.info(f"Loaded WikiANN - Train: {len(train_examples)}, "
                   f"Dev: {len(dev_examples)}, Test: {len(test_examples)}")

        # Determine label scheme
        if target_label_names is not None:
            # Convert to target label scheme (NorNE)
            self.label_names = target_label_names
            self.num_labels = len(target_label_names)
            target_label2id = {label: i for i, label in enumerate(target_label_names)}

            logger.info(f"Converting WikiANN labels to target scheme with {self.num_labels} labels")
            train_examples = self._convert_wikiann_to_norne_labels(train_examples, target_label2id)
            dev_examples = self._convert_wikiann_to_norne_labels(dev_examples, target_label2id)
            test_examples = self._convert_wikiann_to_norne_labels(test_examples, target_label2id)
        else:
            # Use WikiANN's own labels
            self.label_names = self.wikiann_labels
            self.num_labels = len(self.wikiann_labels)
            logger.info(f"Using WikiANN labels: {self.label_names}")

        # Create HuggingFace datasets
        train_dataset = Dataset.from_list(train_examples)
        dev_dataset = Dataset.from_list(dev_examples)
        test_dataset = Dataset.from_list(test_examples)

        self.raw_datasets = DatasetDict({
            "train": train_dataset,
            "validation": dev_dataset,
            "test": test_dataset
        })

        logger.info(f"WikiANN dataset loaded with {self.num_labels} labels")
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

        logger.info("Tokenizing and aligning labels...")

        self.tokenized_datasets = self.raw_datasets.map(
            self.tokenize_and_align_labels,
            batched=True,
            remove_columns=self.raw_datasets["train"].column_names,
            desc="Tokenizing and aligning labels"
        )

        logger.info("Dataset preparation complete.")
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
