import logging
import csv
from pathlib import Path
from conllu import parse
from datasets import Dataset, DatasetDict
from transformers import DataCollatorForTokenClassification

logger = logging.getLogger(__name__)


class DataProcessor:
    """Handles dataset loading and preprocessing for NER tasks."""

    def __init__(self, config, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self.raw_datasets = None
        self.tokenized_datasets = None
        self.label_names = None
        self.num_labels = None
        self.problematic_samples = self._load_problematic_samples()

        # Entity type remapping: simplify to core types (PER, ORG, LOC, MISC)
        self.enable_entity_remapping = config.get("dataset", "remap_entity_types", default=False)
        self.entity_type_mapping = {
            # Merge GPE types into ORG/LOC
            "GPE_ORG": "ORG",   # Geo-political organizations → ORG
            "GPE_LOC": "LOC",   # Geo-political locations → LOC
            # Drop rare types (map to O - outside entity)
            "PROD": "O",        # Products → drop
            "DRV": "O",         # Derived terms → drop
            "EVT": "O",         # Events → drop
        }

    def _load_problematic_samples(self):
        """Load list of problematic samples to filter from CSV file."""
        csv_path = Path(__file__).parent.parent / "data" / "problematic_samples_to_drop.csv"

        if not csv_path.exists():
            logger.info("No problematic samples CSV found, skipping filtering")
            return set()

        problematic = set()
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Normalize the sentence text (strip whitespace, normalize spaces)
                sentence_text = ' '.join(row['sentence_text'].split())
                problematic.add(sentence_text)

        logger.info(f"Loaded {len(problematic)} problematic samples to filter")
        return problematic

    def _remap_entity_type(self, ner_tag):
        """
        Remap entity types to core types (PER, ORG, LOC, MISC).

        Maps GPE_ORG → ORG, GPE_LOC → LOC
        Drops PROD, DRV, EVT (maps to O)

        Args:
            ner_tag: NER tag in IOB2 format (e.g., "B-GPE_LOC", "I-PROD", "O")

        Returns:
            Remapped NER tag
        """
        if not self.enable_entity_remapping:
            return ner_tag

        if ner_tag == "O":
            return ner_tag

        # Split into prefix (B-/I-) and entity type
        prefix, entity_type = ner_tag.split("-", 1)

        # Check if this entity type needs remapping
        if entity_type in self.entity_type_mapping:
            new_type = self.entity_type_mapping[entity_type]

            # If mapped to O, return O (drop the entity)
            if new_type == "O":
                return "O"

            # Otherwise, preserve the IOB2 prefix
            return f"{prefix}-{new_type}"

        # No remapping needed
        return ner_tag

    def _parse_conllu_file(self, file_path):
        """Parse a CoNLL-U file and extract tokens and NER tags."""
        with open(file_path, "r", encoding="utf-8") as f:
            data = f.read()

        sentences = parse(data)
        examples = []
        filtered_count = 0

        for sent in sentences:
            tokens = []
            ner_tags = []

            for token in sent:
                # Skip multi-word tokens (lines with range IDs like "1-2")
                if not isinstance(token["id"], int):
                    continue

                tokens.append(token["form"])

                # Extract NER tag from misc field
                misc = token.get("misc")
                if misc and "name" in misc:
                    ner_tag = misc["name"]
                else:
                    ner_tag = "O"

                # Apply entity type remapping if enabled
                ner_tag = self._remap_entity_type(ner_tag)

                ner_tags.append(ner_tag)

            # Filter out problematic samples if they're in the CSV
            sentence_text = ' '.join(tokens)
            if sentence_text in self.problematic_samples:
                logger.debug(f"  Filtered: {sentence_text[:50]}...")
                filtered_count += 1
                continue

            examples.append({"tokens": tokens, "ner_tags": ner_tags})

        if filtered_count > 0:
            logger.info(f"  Filtered {filtered_count} problematic samples from {file_path.name}")

        return examples

    def _get_label_list(self, examples):
        """Extract unique labels from examples."""
        labels = set()
        for example in examples:
            labels.update(example["ner_tags"])

        # Sort labels with "O" first, then B- tags, then I- tags
        label_list = ["O"]
        b_labels = sorted([label for label in labels if label.startswith("B-")])
        i_labels = sorted([label for label in labels if label.startswith("I-")])
        label_list.extend(b_labels)
        label_list.extend(i_labels)

        return label_list

    def _convert_to_numeric_labels(self, examples, label2id):
        """Convert string labels to numeric IDs."""
        for example in examples:
            example["ner_tags"] = [label2id[tag] for tag in example["ner_tags"]]
        return examples

    def load_dataset(self):
        """Load the NorNE dataset from local CoNLL-U files."""
        logger.info("Loading NorNE dataset from local files...")

        # Determine data directory
        data_dir = Path(self.config.get("dataset", "data_dir", default="norne_data")) / "ud"
        logger.info(f"Data directory: {data_dir}")

        # Map config to language directories
        config = self.config.dataset_config or "combined"

        if config == "bokmaal" or config.startswith("bokmaal-"):
            lang_dirs = ["nob"]
        elif config == "nynorsk" or config.startswith("nynorsk-"):
            lang_dirs = ["nno"]
        else:  # combined
            lang_dirs = ["nob", "nno"]

        # Load data splits
        all_train = []
        all_dev = []
        all_test = []

        for lang_dir in lang_dirs:
            lang_path = data_dir / lang_dir

            if lang_dir == "nob":
                train_file = lang_path / "no_bokmaal-ud-train.conllu"
                dev_file = lang_path / "no_bokmaal-ud-dev.conllu"
                test_file = lang_path / "no_bokmaal-ud-test.conllu"
            else:  # nno
                train_file = lang_path / "no_nynorsk-ud-train.conllu"
                dev_file = lang_path / "no_nynorsk-ud-dev.conllu"
                test_file = lang_path / "no_nynorsk-ud-test.conllu"

            logger.info(f"Loading {lang_dir} data...")
            all_train.extend(self._parse_conllu_file(train_file))
            all_dev.extend(self._parse_conllu_file(dev_file))
            all_test.extend(self._parse_conllu_file(test_file))

        # Get label list
        self.label_names = self._get_label_list(all_train + all_dev + all_test)
        self.num_labels = len(self.label_names)
        label2id = {label: i for i, label in enumerate(self.label_names)}

        # Convert string labels to numeric IDs
        all_train = self._convert_to_numeric_labels(all_train, label2id)
        all_dev = self._convert_to_numeric_labels(all_dev, label2id)
        all_test = self._convert_to_numeric_labels(all_test, label2id)

        # Create HuggingFace datasets
        train_dataset = Dataset.from_list(all_train)
        dev_dataset = Dataset.from_list(all_dev)
        test_dataset = Dataset.from_list(all_test)

        self.raw_datasets = DatasetDict({
            "train": train_dataset,
            "validation": dev_dataset,
            "test": test_dataset
        })

        logger.info(f"Dataset loaded with {self.num_labels} labels: {self.label_names}")
        logger.info(f"Train: {len(train_dataset)}, Dev: {len(dev_dataset)}, Test: {len(test_dataset)}")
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
