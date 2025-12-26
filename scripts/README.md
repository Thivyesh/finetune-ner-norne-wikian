# HuggingFace Hub Scripts

Scripts for publishing datasets and models to HuggingFace Hub.

## Prerequisites

```bash
# Login to HuggingFace (required for pushing)
huggingface-cli login
```

Make sure your token has **write** permissions.

## Configuration

All scripts use `configs/hub_config.yaml` for default settings:

```yaml
dataset:
  repo_id: "thivy/norwegian-ner-combined"
  private: false

model:
  repo_id: "thivy/nb-bert-cleaned-norne-wikiann-ner"
  private: false
```

## Scripts

### 1. Push Dataset to HuggingFace Hub

Combines NorNE + WikiANN datasets and pushes to HuggingFace Hub.

```bash
# Use config defaults
uv run python scripts/push_dataset_to_hub.py

# Override repository ID
uv run python scripts/push_dataset_to_hub.py --repo-id username/my-dataset

# Make private
uv run python scripts/push_dataset_to_hub.py --private
```

**What it does:**
- Loads NorNE + WikiANN using `CombinedProcessor`
- Filters 12 problematic samples
- Converts to HuggingFace Dataset format
- Creates comprehensive dataset card
- Pushes to HuggingFace Hub

**Expected output:**
- Train: 49,870 samples
- Validation: 14,289 samples
- Test: 13,450 samples

### 2. Push Model to HuggingFace Hub

Pushes trained model and tokenizer to HuggingFace Hub.

```bash
# Use config defaults (from configs/config.yaml and hub_config.yaml)
uv run python scripts/push_model_to_hub.py

# Override model path
uv run python scripts/push_model_to_hub.py --model-path nb-bert-norne-wikiann-ner-phase5

# Override repository ID
uv run python scripts/push_model_to_hub.py --repo-id username/my-model
```

**What it does:**
- Loads model and tokenizer from local directory
- Pushes both to HuggingFace Hub
- Uses model card created by `create_model_card.py`

### 3. Create Model Card

Generates comprehensive model card for the trained model.

```bash
uv run python scripts/create_model_card.py
```

**Creates:** `<model_path>/README.md` with:
- Model description and metrics (F1: 0.9329)
- Training hyperparameters
- Usage examples (pipeline and transformers)
- Per-entity performance
- Limitations and citations

### 4. Update Dataset Card

Updates dataset card on HuggingFace Hub with comprehensive information.

```bash
uv run python scripts/update_dataset_card.py
```

**Updates:** Dataset README on HuggingFace with:
- Dataset description and statistics
- Entity types and examples
- Data sources (NorNE + WikiANN)
- Quality improvements (filtering, remapping)
- Usage examples
- Citations

### 5. Test Model Usage

Verifies that model usage examples work correctly.

```bash
uv run python scripts/test_model_usage.py
```

**Tests:**
- Pipeline usage (`pipeline("ner", model=...)`)
- Direct transformers usage
- Label mapping correctness

## Typical Workflow

After training a model:

```bash
# 1. Create model card
uv run python scripts/create_model_card.py

# 2. Test model works
uv run python scripts/test_model_usage.py

# 3. Push dataset to HuggingFace
uv run python scripts/push_dataset_to_hub.py

# 4. Update dataset card
uv run python scripts/update_dataset_card.py

# 5. Push model to HuggingFace
uv run python scripts/push_model_to_hub.py
```

## Published Resources

- **Dataset**: https://huggingface.co/datasets/thivy/norwegian-ner-combined
- **Model**: https://huggingface.co/thivy/nb-bert-cleaned-norne-wikiann-ner

## Notes

- All scripts handle errors gracefully with helpful troubleshooting messages
- Scripts automatically use `CombinedProcessor` when `dataset.name: "combined"` in config
- Dataset includes both NorNE and WikiANN (49,870 train samples total)
- Model achieves F1: 0.9329 on combined evaluation set
