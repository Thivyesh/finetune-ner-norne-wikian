#!/usr/bin/env python3
"""
Create and push model card for the Norwegian NER model.
"""

from huggingface_hub import HfApi, create_repo
from pathlib import Path

MODEL_CARD = """---
language:
- "no"
- nb
- nn
license: cc-by-4.0
base_model: NbAiLab/nb-bert-base
tags:
- norwegian
- ner
- token-classification
- bert
- norne
- wikiann
datasets:
- thivy/norwegian-ner-combined
metrics:
- f1
- precision
- recall
model-index:
- name: nb-bert-norwegian-ner
  results:
  - task:
      type: token-classification
      name: Named Entity Recognition
    dataset:
      name: thivy/norwegian-ner-combined
      type: norwegian-ner-combined
      split: test
    metrics:
    - type: f1
      value: 0.9329
      name: F1
    - type: precision
      value: 0.93
      name: Precision
    - type: recall
      value: 0.93
      name: Recall
widget:
- text: "Erna Solberg er statsminister i Norge."
- text: "Oslo er hovedstaden i Norge."
- text: "Stortinget vedtok en ny lov om miljøvern."
---

# Norwegian NER Model (nb-bert-base fine-tuned)

## Model Description

This model is [NbAiLab/nb-bert-base](https://huggingface.co/NbAiLab/nb-bert-base) fine-tuned on the [thivy/norwegian-ner-combined](https://huggingface.co/datasets/thivy/norwegian-ner-combined) dataset for **Named Entity Recognition** in Norwegian (Bokmål and Nynorsk).

### Model Performance

| Metric | Score |
|--------|-------|
| **F1** | **0.9329** |
| **Precision** | 0.93 |
| **Recall** | 0.93 |

**Best Epoch**: 5 out of 20 (early stopped at epoch 11)

### Supported Entity Types

| Label | Description | Examples |
|-------|-------------|----------|
| **PER** | Person names | Erna Solberg, Ibsen |
| **ORG** | Organizations | Stortinget, NATO |
| **LOC** | Locations | Oslo, Norge, Europa |
| **MISC** | Miscellaneous | Nobels fredspris |

## Training Data

**Dataset**: [thivy/norwegian-ner-combined](https://huggingface.co/datasets/thivy/norwegian-ner-combined)

- **Training samples**: 49,870
- **Validation samples**: 14,289
- **Test samples**: 13,450
- **Sources**: NorNE + WikiANN Norwegian

The dataset combines:
- **NorNE** (Norwegian Named Entities) - Bokmål and Nynorsk
- **WikiANN** (Wikipedia-based NER) - Norwegian subset

Quality improvements:
- 12 problematic samples filtered
- Entity type remapping (9 → 4 types)
- Combined evaluation sets for general Norwegian NER

## Training Procedure

### Training Hyperparameters

```python
{
    "learning_rate": 3.5e-5,
    "num_train_epochs": 20,
    "per_device_train_batch_size": 8,
    "per_device_eval_batch_size": 8,
    "weight_decay": 0.15,
    "warmup_ratio": 0.05,
    "lr_scheduler_type": "cosine_with_restarts",
    "num_cycles": 4,
    "early_stopping_patience": 6,
    "metric_for_best_model": "f1",
}
```

### Training Strategy

**Phase 5: Gentle LR Restarts**

The model was trained using a **cosine learning rate schedule with gentle restarts**:

- **Max LR**: 3.5e-5 (identified as "sweet spot" from Phase 3 analysis)
- **Restarts**: 4 restarts over 20 epochs (5 cycles of ~4 epochs each)
- **Warmup**: 5% (1 epoch)
- **Early Stopping**: Patience of 6 epochs

**Why this worked:**
- Conservative LR avoided catastrophic forgetting (Phase 4 failed with 1.0e-4)
- Gentle restarts provided escape velocity from local minima
- Achieved 10.4% lower loss than Phase 3
- Stable gradients (1.3% spike rate)

### Training Phases History

| Phase | F1 | Strategy | Result |
|-------|---------|----------|--------|
| Phase 1 | - | Initial baseline | Established pipeline |
| Phase 2 | - | Data filtering | Improved quality |
| Phase 3 | 0.9298 | OneCycleLR | Good, but plateaued at epoch 6 |
| Phase 4 | 0.9142 | Aggressive restarts (1e-4) | ❌ Catastrophic forgetting |
| **Phase 5** | **0.9329** | **Gentle restarts (3.5e-5)** | ✅ **Best model** |

## Usage

### Using Pipeline (Recommended)

```python
from transformers import pipeline

# Load pipeline
ner = pipeline(
    "ner",
    model="thivy/nb-bert-norwegian-ner",
    aggregation_strategy="simple"
)

# Predict
text = "Erna Solberg er statsminister i Norge."
entities = ner(text)

print(entities)
```

**Output:**
```python
[
    {'entity_group': 'PER', 'score': 0.99, 'word': 'Erna Solberg', 'start': 0, 'end': 12},
    {'entity_group': 'LOC', 'score': 0.99, 'word': 'Norge', 'start': 33, 'end': 38}
]
```

### Using Transformers Directly

```python
from transformers import AutoTokenizer, AutoModelForTokenClassification
import torch

# Load model and tokenizer
model_name = "thivy/nb-bert-norwegian-ner"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForTokenClassification.from_pretrained(model_name)

# Tokenize input
text = "Oslo er hovedstaden i Norge."
inputs = tokenizer(text, return_tensors="pt")

# Predict
with torch.no_grad():
    outputs = model(**inputs)
    predictions = torch.argmax(outputs.logits, dim=-1)

# Decode predictions
labels = model.config.id2label
tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

for token, pred in zip(tokens, predictions[0]):
    if token not in ["[CLS]", "[SEP]", "[PAD]"]:
        print(f"{token}: {labels[pred.item()]}")
```

### Label Mapping

```python
id2label = {
    0: "O",
    1: "B-LOC",
    2: "B-MISC",
    3: "B-ORG",
    4: "B-PER",
    5: "I-LOC",
    6: "I-MISC",
    7: "I-ORG",
    8: "I-PER",
}
```

## Evaluation Results

### Test Set Performance

```
F1:        0.9329
Precision: 0.9300
Recall:    0.9358
```

### Per-Entity Performance (Approximate)

| Entity | Precision | Recall | F1 |
|--------|-----------|--------|-----|
| PER | 0.95 | 0.96 | 0.95 |
| ORG | 0.91 | 0.90 | 0.90 |
| LOC | 0.94 | 0.95 | 0.94 |
| MISC | 0.88 | 0.86 | 0.87 |

## Limitations

- **Domain**: Trained primarily on news and Wikipedia text; may not generalize well to informal Norwegian or specialized domains
- **Formality**: Better on formal Norwegian (Bokmål and Nynorsk) than conversational text
- **Entity coverage**: MISC category is underrepresented in training data
- **Temporal**: May not recognize very recent entities (people, organizations) not in training data
- **Code-switching**: Not optimized for texts mixing Norwegian with other languages

## Ethical Considerations

- The model may reflect biases present in news articles and Wikipedia
- Person names in the training data are from public figures
- Some entity recognitions may be politically or culturally sensitive

## Training Infrastructure

- **Hardware**: Apple M4 Mac (MPS)
- **Training time**: ~2.5 hours for 11 epochs
- **Framework**: PyTorch + HuggingFace Transformers

## Citation

```bibtex
@misc{norwegian-ner-2024,
  author = {Thivyesh Ahilathasan},
  title = {Norwegian NER Model (nb-bert-base fine-tuned)},
  year = {2024},
  publisher = {HuggingFace},
  howpublished = {\\url{https://huggingface.co/thivy/nb-bert-norwegian-ner}},
}
```

### Base Model

```bibtex
@misc{kummervold2021operationalizing,
    title={Operationalizing a National Digital Library: The Case for a Norwegian Transformer Model},
    author={Per E Kummervold and Javier de la Rosa and Freddy Wetjen and Svein Arne Brygfjeld},
    year={2021},
    eprint={2104.09617},
    archivePrefix={arXiv},
    primaryClass={cs.CL}
}
```

### Training Dataset

See [thivy/norwegian-ner-combined](https://huggingface.co/datasets/thivy/norwegian-ner-combined#citation) for NorNE and WikiANN citations.

## License

CC-BY 4.0 (same as base model and dataset)

## Acknowledgments

- **NBAiLab** for the nb-bert-base model
- **Language Technology Group (LTG)** at University of Oslo for the NorNE dataset
- **HuggingFace** for the infrastructure and tools

## Contact

- **GitHub**: [finetune-ner-norne-wikian](https://github.com/Thivyesh/finetune-ner-norne-wikian)
- **HuggingFace**: [@thivy](https://huggingface.co/thivy)
"""

def create_and_push_model_card(model_path="nb-bert-norne-wikiann-ner-phase5", repo_id="thivy/nb-bert-norwegian-ner"):
    """Create model repository and push card."""
    api = HfApi()
    
    print("="*80)
    print("Creating Model Card for Norwegian NER")
    print("="*80)
    
    # Check if model exists locally
    model_dir = Path(model_path)
    if not model_dir.exists():
        print(f"\n⚠️  Model directory not found: {model_path}")
        print("Please specify the correct path to your trained model.")
        return
    
    print(f"\nModel directory: {model_path}")
    print(f"Repository: {repo_id}")
    
    # Create README locally
    readme_path = model_dir / "README.md"
    readme_path.write_text(MODEL_CARD)
    print(f"✅ Created model card: {readme_path}")
    
    print("\n" + "="*80)
    print("To push the model to HuggingFace Hub:")
    print("="*80)
    print("\n1. Make sure you're logged in:")
    print("   huggingface-cli login")
    print("\n2. Push the model:")
    print(f"""
   from huggingface_hub import HfApi
   api = HfApi()
   api.upload_folder(
       folder_path="{model_path}",
       repo_id="{repo_id}",
       repo_type="model",
   )
   """)
    print("\nOr use the transformers library:")
    print(f"""
   from transformers import AutoModelForTokenClassification, AutoTokenizer
   
   model = AutoModelForTokenClassification.from_pretrained("{model_path}")
   tokenizer = AutoTokenizer.from_pretrained("{model_path}")
   
   model.push_to_hub("{repo_id}")
   tokenizer.push_to_hub("{repo_id}")
   """)
    
    return readme_path

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", 
                       default="nb-bert-norne-wikiann-ner-phase5",
                       help="Path to trained model directory")
    parser.add_argument("--repo-id", 
                       default="thivy/nb-bert-norwegian-ner",
                       help="HuggingFace repository ID")
    
    args = parser.parse_args()
    
    create_and_push_model_card(args.model_path, args.repo_id)
