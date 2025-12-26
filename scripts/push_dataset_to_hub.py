#!/usr/bin/env python3
"""
Push the combined Norwegian NER dataset to HuggingFace Hub.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from datasets import DatasetDict
from huggingface_hub import HfApi
from utils.read_config import Config
from utils.data_processor import DataProcessor
from transformers import AutoTokenizer

def create_dataset_card():
    """Create a comprehensive dataset card."""
    return """---
language:
- "no"
- nb
- nn
task_categories:
- token-classification
task_ids:
- named-entity-recognition
tags:
- norwegian
- ner
- norne
- wikiann
size_categories:
- 10K<n<100K
---

# Norwegian NER Combined Dataset

## Dataset Description

This dataset combines the NorNE (Norwegian Named Entities) dataset and WikiANN Norwegian subset for Named Entity Recognition (NER) in Norwegian (Bokmål and Nynorsk).

### Dataset Summary

- **Languages**: Norwegian Bokmål (nob), Norwegian Nynorsk (nno)
- **Task**: Token Classification / Named Entity Recognition
- **Entity Types**: 4 core types (remapped from original 9)
  - PER (Person)
  - ORG (Organization)  
  - LOC (Location)
  - MISC (Miscellaneous)

### Dataset Sources

1. **NorNE** (Norwegian Named Entities)
   - Bokmål and Nynorsk variants
   - Universal Dependencies format
   - Source: https://github.com/ltgoslo/norne

2. **WikiANN** (Wikipedia-based NER)
   - Norwegian subset
   - Cross-lingual NER dataset
   - Source: HuggingFace Datasets

### Data Quality

- **Filtering Applied**: 12 problematic samples removed
  - 6 single-word samples (no context)
  - 3 annotation errors
  - 3 very short samples with high loss

- **Entity Remapping**: 9 original types → 4 core types
  - GPE_ORG → ORG
  - GPE_LOC → LOC
  - PROD, DRV, EVT → Dropped

## Dataset Structure

### Data Splits

| Split | Samples |
|-------|---------|
| Train | 29,870 |
| Validation | 4,289 |
| Test | 3,450 |

### Data Fields

- `id`: Unique identifier
- `tokens`: List of tokens
- `ner_tags`: List of NER tags (IOB2 format)

### Label Schema (IOB2)

```
0: O
1: B-LOC
2: B-MISC  
3: B-ORG
4: B-PER
5: I-LOC
6: I-MISC
7: I-ORG
8: I-PER
```

## Usage

```python
from datasets import load_dataset

# Load dataset
dataset = load_dataset("Thivyesh/norwegian-ner-combined")

# Example
print(dataset['train'][0])
# {
#   'id': 'train_0',
#   'tokens': ['Oslo', 'er', 'hovedstaden', 'i', 'Norge', '.'],
#   'ner_tags': [1, 0, 0, 0, 1, 0],  # B-LOC, O, O, O, B-LOC, O
# }
```

## Training Results

Model trained on this dataset achieved:
- **F1 Score**: 0.9329
- **Precision**: ~0.93
- **Recall**: ~0.93

Trained Model: Coming soon

Base Model: [NbAiLab/nb-bert-base](https://huggingface.co/NbAiLab/nb-bert-base)

## Citation

### NorNE Dataset

```bibtex
@inproceedings{jorgensen-etal-2020-norne,
    title = "{N}or{NE}: Annotating Named Entities for {N}orwegian",
    author = "J{\\o}rgensen, Fredrik and Aasen, Tobias and
              R{\\o}nningstad, Anne-Katrine and Indreb{\\o}, Kristin Hagen and
              Lyse, Gunn Inger",
    booktitle = "Proceedings of LREC 2020",
    year = "2020",
}
```

### WikiANN Dataset

```bibtex
@inproceedings{pan-etal-2017-cross,
    title = "Cross-lingual Name Tagging and Linking for 282 Languages",
    author = "Pan, Xiaoman and others",
    booktitle = "Proceedings of ACL 2017",
    year = "2017",
}
```

## License

- NorNE: CC-BY 4.0
- WikiANN: CC-BY-SA 3.0
- This combined dataset: Same as constituent datasets
"""

def push_dataset(repo_id, private=False):
    """Create and push dataset to HuggingFace Hub."""

    print("="*80)
    print("Creating Norwegian NER Dataset for HuggingFace Hub")
    print("="*80)

    # Load configuration and data
    config = Config("configs/config.yaml")
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    # Select data processor based on config (same logic as main.py)
    dataset_name = config.get("dataset", "name", default="norne")
    print(f"\nDataset type: {dataset_name}")

    if dataset_name == "combined":
        from utils.combined_processor import CombinedProcessor
        data_processor = CombinedProcessor(config, tokenizer)
    elif dataset_name == "wikiann":
        from utils.wikiann_processor import WikiANNProcessor
        data_processor = WikiANNProcessor(config, tokenizer)
    else:  # "norne" or "local"
        data_processor = DataProcessor(config, tokenizer)

    print("\nLoading dataset...")
    raw_datasets = data_processor.load_dataset()
    
    print(f"\nDataset loaded:")
    print(f"  Train: {len(raw_datasets['train'])} samples")
    print(f"  Validation: {len(raw_datasets['validation'])} samples") 
    print(f"  Test: {len(raw_datasets['test'])} samples")
    print(f"  Labels: {data_processor.label_names}")
    
    # Convert to HuggingFace format with proper features
    from datasets import Dataset, Features, Sequence, ClassLabel, Value
    
    features = Features({
        'id': Value('string'),
        'tokens': Sequence(Value('string')),
        'ner_tags': Sequence(ClassLabel(names=data_processor.label_names)),
    })
    
    def convert_split(split_data, split_name):
        """Convert a split to HuggingFace format."""
        return Dataset.from_dict({
            'id': [f"{split_name}_{i}" for i in range(len(split_data))],
            'tokens': [sample['tokens'] for sample in split_data],
            'ner_tags': [sample['ner_tags'] for sample in split_data],
        }, features=features)
    
    print("\nConverting to HuggingFace Dataset format...")
    dataset_dict = DatasetDict({
        'train': convert_split(raw_datasets['train'], 'train'),
        'validation': convert_split(raw_datasets['validation'], 'validation'),
        'test': convert_split(raw_datasets['test'], 'test'),
    })
    
    print("\nDataset structure:")
    print(dataset_dict)
    
    # Save locally
    output_dir = "norwegian_ner_dataset"
    print(f"\nSaving locally to {output_dir}...")
    dataset_dict.save_to_disk(output_dir)
    print("✓ Saved locally")
    
    # Create dataset card
    card_path = Path(output_dir) / "README.md"
    card_path.write_text(create_dataset_card())
    print("✓ Created dataset card")
    
    print("\n" + "="*80)
    print("Pushing to HuggingFace Hub")
    print("="*80)
    print(f"Repository: {repo_id}")
    print(f"Private: {private}")
    
    try:
        # Push to hub
        print("\n🚀 Uploading dataset...")
        dataset_dict.push_to_hub(
            repo_id,
            private=private,
        )
        print(f"\n✅ Dataset successfully uploaded!")
        print(f"📍 Available at: https://huggingface.co/datasets/{repo_id}")
        
    except Exception as e:
        print(f"\n❌ Error pushing to hub: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure you're logged in: huggingface-cli login")
        print("2. Check your token has 'write' permissions")
        print("3. Try using just the dataset name without username:")
        print(f"   uv run python push_dataset_to_hub.py --repo-id norwegian-ner-combined")
        raise
    
    return dataset_dict

if __name__ == "__main__":
    import argparse
    import sys
    from pathlib import Path

    # Add parent directory to path to import Config
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from utils.read_config import Config

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id",
                       help="Repository ID (e.g., 'username/dataset-name'). If not specified, uses hub_config.yaml")
    parser.add_argument("--private", action="store_true",
                       help="Make dataset private. If not specified, uses hub_config.yaml")
    parser.add_argument("--use-config", action="store_true", default=True,
                       help="Use hub_config.yaml for settings (default: True)")

    args = parser.parse_args()

    # Load from hub config if not specified
    if args.use_config and not args.repo_id:
        try:
            hub_config = Config("configs/hub_config.yaml")
            repo_id = hub_config.get("dataset", "repo_id")
            private = hub_config.get("dataset", "private", default=False)
            print(f"Using settings from hub_config.yaml")
        except:
            print("⚠️  Could not load hub_config.yaml, using defaults")
            repo_id = "norwegian-ner-combined"
            private = False
    else:
        repo_id = args.repo_id or "norwegian-ner-combined"
        private = args.private

    dataset = push_dataset(repo_id, private)
