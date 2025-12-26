# Norwegian NER Fine-tuning Project

Fine-tuning [NbAiLab/nb-bert-base](https://huggingface.co/NbAiLab/nb-bert-base) on Norwegian Named Entity Recognition (NER) using the NorNE and WikiANN datasets.

**Best Model**: Phase 5 - F1: 0.9329 (Gentle LR restarts with sweet spot learning rate)

---

## Table of Contents

- [Project Overview](#project-overview)
- [Quick Start](#quick-start)
- [Data Acquisition](#data-acquisition)
- [Repository Structure](#repository-structure)
- [Configuration](#configuration)
- [Training](#training)
- [Analysis Tools](#analysis-tools)
- [Optional: Elasticsearch Setup](#optional-elasticsearch-setup)
- [Results](#results)

---

## Project Overview

This project trains a Norwegian NER model to recognize 4 entity types:
- **PER**: Person names
- **ORG**: Organizations
- **LOC**: Locations
- **MISC**: Miscellaneous entities

### Key Features

- ✅ Combined NorNE (Bokmål + Nynorsk) and WikiANN Norwegian datasets
- ✅ Entity type remapping (9 types → 4 core types)
- ✅ Data quality filtering (12 problematic samples removed)
- ✅ Gentle cosine LR restarts for optimal convergence
- ✅ Comprehensive loss progression analysis tools
- ✅ Pre-training verification checks

---

## Quick Start

### Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) package manager
- Git

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd train_ner

# Install dependencies with uv
uv sync

# Verify installation
uv run python scripts/pre_training_verification.py
```

---

## Data Acquisition

### 1. NorNE Dataset

The NorNE dataset is the main Norwegian NER dataset with Bokmål and Nynorsk variants.

**Download from official source:**

```bash
# Create data directory
mkdir -p norne_data

# Clone NorNE repository
git clone https://github.com/ltgoslo/norne.git temp_norne

# Copy Universal Dependencies format data
cp -r temp_norne/ud norne_data/

# Copy documentation
cp -r temp_norne/documentation norne_data/

# Clean up
rm -rf temp_norne
```

**Expected structure:**
```
norne_data/
├── ud/
│   ├── nob/           # Norwegian Bokmål
│   │   ├── no_bokmaal-ud-train.conllu
│   │   ├── no_bokmaal-ud-dev.conllu
│   │   └── no_bokmaal-ud-test.conllu
│   └── nno/           # Norwegian Nynorsk
│       ├── no_nynorsk-ud-train.conllu
│       ├── no_nynorsk-ud-dev.conllu
│       └── no_nynorsk-ud-test.conllu
└── documentation/
```

### 2. WikiANN Dataset

WikiANN Norwegian data is automatically downloaded from HuggingFace Datasets when training starts.

**Datasets used:**
- `wikiann` - `no` configuration (Norwegian)

No manual download required - handled by `transformers` library.

### 3. Verify Data Setup

```bash
# Run verification script
uv run python scripts/pre_training_verification.py
```

This will check:
- ✓ Configuration is valid
- ✓ Data directories exist
- ✓ Datasets load correctly
- ✓ Filtering is applied
- ✓ Entity remapping works

---

## Repository Structure

```
train_ner/
├── configs/                          # Configuration files
│   ├── config.yaml                   # Main training configuration
│   └── loss_analysis_config.yaml    # Loss progression analysis config
│
├── data/                             # Data files
│   └── problematic_samples_to_drop.csv  # Filtered samples (12 samples)
│
├── scripts/                          # Executable scripts
│   ├── analyze_loss_progression_v2.py   # Loss progression analyzer
│   ├── pre_training_verification.py     # Pre-training checks
│   ├── index_problematic_samples.py     # Elasticsearch indexing
│   └── inspect_from_elastic.py          # Elasticsearch inspection
│
├── utils/                            # Core library code
│   ├── read_config.py                # Configuration parser
│   ├── data_processor.py             # NorNE data processor
│   ├── wikiann_processor.py          # WikiANN data processor
│   ├── combined_processor.py         # Combined dataset processor
│   ├── trainer.py                    # Custom NER trainer
│   ├── test_config.py                # Config tests
│   └── test_data_processor.py        # Data processor tests
│
├── docs/                             # Documentation
│   ├── archive/                      # Historical phase plans
│   └── results/                      # Training results (if any)
│
├── k8s-elk/                          # Elasticsearch/Kibana setup (optional)
│   ├── elasticsearch/
│   ├── kibana/
│   └── README.md
│
├── norne_data/                       # NorNE dataset (acquired separately)
├── nb-bert-norne-wikiann-ner-phase5/ # Best trained model
│
├── main.py                           # Main training script
├── README.md                         # This file
├── pyproject.toml                    # Python project configuration
└── uv.lock                           # Dependency lock file
```

---

## Configuration

### Main Training Config (`configs/config.yaml`)

**Key sections:**

```yaml
# Model
model:
  name: "NbAiLab/nb-bert-base"

# Dataset
dataset:
  name: "combined"                    # Use NorNE + WikiANN
  combine_eval_sets: true             # Combine eval sets for general NER
  remap_entity_types: true            # 9 types → 4 core types
  data_dir: "/path/to/norne_data"

# Training (Phase 5 - Best configuration)
training:
  output_dir: "nb-bert-norne-wikiann-ner-phase5"
  num_train_epochs: 20
  learning_rate: 3.5e-5               # Phase 3 sweet spot
  lr_scheduler_type: "cosine_with_restarts"
  num_cycles: 4                       # Gentle restarts
  warmup_ratio: 0.05
  weight_decay: 0.15
  early_stopping_patience: 6
  metric_for_best_model: "f1"
  load_best_model_at_end: true
```

**Important settings to adjust:**

1. **`data_dir`**: Update to your NorNE data location
2. **`output_dir`**: Change for new training phases
3. **`use_mps_device`**: Set to `true` for Mac M-series, `false` for CUDA/CPU

### Loss Analysis Config (`configs/loss_analysis_config.yaml`)

Configure which training phase to analyze:

```yaml
analysis:
  phase_name: "phase5"
  checkpoint_base_dir: "nb-bert-norne-wikiann-ner-phase5"
  checkpoint_strategy: "auto"         # or "manual"

  auto_checkpoint:
    pattern: "checkpoint-*"
    max_checkpoints: null             # null = analyze all

  loss_comparison:
    baseline_epoch: "lowest_loss"     # Epoch with lowest loss
    comparison_epoch: "last"          # Final epoch
    min_loss_increase_threshold: 0.01
```

---

## Training

### 1. Pre-Training Verification

**Always run verification before training:**

```bash
uv run python scripts/pre_training_verification.py
```

This checks:
- Configuration validity
- Data availability
- Filtering setup (12 samples)
- Entity remapping (9→4 types)
- Estimated training time

**Expected output:**
```
✅ ALL CHECKS PASSED - READY TO TRAIN!

Train samples: 29870
Validation samples: 4289 (filtered from 4300)
Test samples: 3450
Entity types: PER, ORG, LOC, MISC
```

### 2. Start Training

```bash
uv run python main.py
```

**Training process:**
1. Loads configuration
2. Initializes tokenizer (NbAiLab/nb-bert-base)
3. Loads and preprocesses datasets
   - Filters 12 problematic samples
   - Remaps entity types (9→4)
   - Combines NorNE + WikiANN
4. Sets up model and trainer
5. Trains with early stopping
6. Evaluates on test set
7. Saves best model

**Monitoring:**
- Progress bars show training/eval steps
- Logs saved to `training.log` (if configured)
- Checkpoints saved to `output_dir/checkpoint-{step}/`
- Best model automatically loaded at end

### 3. Training Output

```
nb-bert-norne-wikiann-ner-phase5/
├── checkpoint-6234/       # Epoch 1
├── checkpoint-12468/      # Epoch 2
├── ...
├── config.json
├── model.safetensors      # Best model weights
├── tokenizer_config.json
├── vocab.txt
└── trainer_state.json     # Training history
```

### 4. Expected Results (Phase 5)

```
Best F1: 0.9329 (epoch 5)
Precision: ~0.93
Recall: ~0.93
Training time: ~2-2.5 hours (M4 Mac)
```

---

## Analysis Tools

### 1. Loss Progression Analysis

Analyze which samples cause increasing loss across training epochs.

**Configure analysis** (`configs/loss_analysis_config.yaml`):

```yaml
analysis:
  phase_name: "phase5"
  checkpoint_base_dir: "nb-bert-norne-wikiann-ner-phase5"
  device: "mps"  # or "cuda", "cpu"

  checkpoint_strategy: "auto"
  auto_checkpoint:
    pattern: "checkpoint-*"
    max_checkpoints: null  # Analyze all checkpoints

  loss_comparison:
    baseline_epoch: "lowest_loss"
    comparison_epoch: "last"
    min_loss_increase_threshold: 0.01
    top_n_samples: 10
```

**Run analysis:**

```bash
uv run python scripts/analyze_loss_progression_v2.py \
  --config configs/loss_analysis_config.yaml
```

**Output files** (saved to `checkpoint_base_dir`):

```
nb-bert-norne-wikiann-ner-phase5/
├── loss_analysis_phase5.txt      # Human-readable report
├── loss_analysis_phase5.csv      # Sample IDs + loss increases
└── loss_analysis_phase5.json     # Full trajectory data
```

**Example output:**

```
Loss Progression Analysis - phase5
================================================================================

Baseline epoch: 12468 (lowest loss: 0.017691)
Comparison epoch: 31170 (final loss: 0.021630)
Samples with increasing loss: 161 (3.8%)

Top 10 samples with largest loss increases:
Sample 3206: 0.910181 → 4.286047 (+3.375866)
  Text: "Borbet på synfaring"
  Entities: Borbet (ORG)

Sample 1825: 0.864592 → 3.467249 (+2.602657)
  Text: "Jan Mayen lå inntil 1995 under ansvarsområdet..."
  Entities: Jan Mayen (ORG), Sysselmannen for Svalbard (ORG)
```

**Use cases:**
- Identify hard samples for the model
- Find annotation errors
- Guide data augmentation
- Decide which samples to filter

### 2. Checkpoint Strategy Options

**Auto mode** (recommended):
```yaml
checkpoint_strategy: "auto"
auto_checkpoint:
  pattern: "checkpoint-*"
  sort_by: "step_number"
  max_checkpoints: 5  # Test with first 5, null for all
```

**Manual mode** (specific checkpoints):
```yaml
checkpoint_strategy: "manual"
manual_checkpoints:
  - "checkpoint-6234"
  - "checkpoint-12468"
  - "checkpoint-18702"
```

### 3. Baseline/Comparison Epoch Selection

**Flexible epoch selection:**

```yaml
loss_comparison:
  # Baseline options:
  baseline_epoch: "lowest_loss"  # Epoch with best loss
  # OR: "first", "last", 3 (specific epoch number)

  # Comparison options:
  comparison_epoch: "last"       # Final epoch
  # OR: "highest_loss", "first", 5 (specific epoch number)
```

**Common patterns:**

| Use Case | Baseline | Comparison |
|----------|----------|------------|
| Detect overfitting | `lowest_loss` | `last` |
| Compare phases | `first` | `last` |
| Find plateau issues | Specific epoch (e.g., 3) | `last` |
| Analyze restarts | Before restart | After restart |

---

## Optional: Elasticsearch Setup

For advanced analysis, index problematic samples in Elasticsearch for interactive exploration.

### 1. Deploy Elasticsearch + Kibana (Kubernetes)

```bash
cd k8s-elk

# Create namespace
kubectl create namespace ner-analysis

# Deploy Elasticsearch
kubectl apply -f elasticsearch/

# Deploy Kibana
kubectl apply -f kibana/

# Wait for pods to be ready
kubectl get pods -n ner-analysis -w
```

**Get credentials:**

```bash
# Get Elasticsearch password
kubectl get secret elasticsearch-master-credentials \
  -n ner-analysis -o jsonpath='{.data.password}' | base64 -d

# Get NodePort for Elasticsearch
kubectl get svc elasticsearch-master -n ner-analysis
```

### 2. Index Problematic Samples

**First, run loss analysis** to generate sample list:

```bash
uv run python scripts/analyze_loss_progression_v2.py
```

**Then index to Elasticsearch:**

```bash
uv run python scripts/index_problematic_samples.py
```

This will:
- Load problematic samples from analysis output
- Extract entity information
- Calculate severity scores
- Index to `ner-problematic-samples` index

### 3. Inspect Samples

```bash
uv run python scripts/inspect_from_elastic.py
```

**Categorizes samples by:**
- Single-word samples
- Very short samples (<3 tokens)
- Samples with rare entities
- Samples with no entities
- Annotation quality issues

### 4. Kibana Dashboard

Access Kibana:
```bash
kubectl port-forward svc/kibana-kibana -n ner-analysis 5601:5601
```

Open: http://localhost:5601

**Explore:**
- Sample distribution by severity
- Entity type frequencies
- Loss increase patterns
- Token length correlations

---

## Results

### Phase 5 (Best Model) - Gentle LR Restarts

**Performance:**
- **F1 Score**: 0.9329
- **Precision**: ~0.93
- **Recall**: ~0.93
- **Best Epoch**: 5 (out of 20)
- **Training Time**: ~2.5 hours (M4 Mac)

**Configuration:**
- Learning Rate: 3.5e-5 (Phase 3 sweet spot)
- LR Scheduler: Cosine with 4 restarts
- Warmup: 5% (1 epoch)
- Weight Decay: 0.15
- Early Stopping: Patience 6

**Why it succeeded:**
- ✅ Conservative LR avoided catastrophic forgetting
- ✅ Gentle restarts escaped local minima
- ✅ Achieved 10.4% lower loss than Phase 3
- ✅ Stable gradients (1.3% spike rate)

### Training Phases History

| Phase | F1 Score | Strategy | Result |
|-------|----------|----------|--------|
| Phase 1 | - | Initial baseline | Established pipeline |
| Phase 2 | - | Data filtering | Improved quality |
| Phase 3 | 0.9298 | OneCycleLR | Good, but plateaued |
| Phase 4 | 0.9142 | Aggressive restarts (1e-4) | ❌ Catastrophic forgetting |
| **Phase 5** | **0.9329** | **Gentle restarts (3.5e-5)** | ✅ **Best model** |

**Key Insights:**
1. Phase 3 identified optimal LR range (1.4e-5 to 5.0e-5)
2. Phase 4 proved aggressive LR (>5e-5) causes forgetting
3. Phase 5 used Phase 3's sweet spot with restarts → success

### Dataset Statistics

**Training set:** 29,870 samples
- NorNE Bokmål: ~15,000
- NorNE Nynorsk: ~5,000
- WikiANN Norwegian: ~10,000

**Validation set:** 4,289 samples (filtered from 4,300)
- NorNE Bokmål: ~2,300
- NorNE Nynorsk: ~750
- WikiANN Norwegian: ~1,200
- Filtered: 12 problematic samples

**Test set:** 3,450 samples
- NorNE Bokmål: ~1,900
- NorNE Nynorsk: ~600
- WikiANN Norwegian: ~950

**Entity distribution:**
- PER (Person): ~40%
- ORG (Organization): ~30%
- LOC (Location): ~25%
- MISC (Miscellaneous): ~5%

### Filtered Samples

12 samples were filtered due to:
- Single-word samples (6): No context for NER
- Annotation errors (3): Missing or incorrect labels
- Very short samples (3): High loss, no entities

See: [`data/problematic_samples_to_drop.csv`](data/problematic_samples_to_drop.csv)

---

## Troubleshooting

### Common Issues

**1. Module not found error**

```bash
# Scripts must be run from project root
cd /path/to/train_ner
uv run python scripts/pre_training_verification.py
```

**2. Data directory not found**

Update `configs/config.yaml`:
```yaml
dataset:
  data_dir: "/absolute/path/to/norne_data"
```

**3. Out of memory**

Reduce batch size in `configs/config.yaml`:
```yaml
training:
  per_device_train_batch_size: 4  # Reduce from 8
  per_device_eval_batch_size: 4
```

**4. MPS device errors (Mac)**

For M-series Macs:
```yaml
training:
  use_mps_device: true
  fp16: false  # MPS doesn't support fp16
```

For CUDA/CPU:
```yaml
training:
  use_mps_device: false
  fp16: true  # Enable for CUDA
```

**5. Training too slow**

Check device:
```python
import torch
print(torch.backends.mps.is_available())  # Mac M-series
print(torch.cuda.is_available())          # NVIDIA GPU
```

**6. Config validation errors**

Run verification:
```bash
uv run python scripts/pre_training_verification.py
```

---

## Citation

### NorNE Dataset

```bibtex
@inproceedings{jorgensen-etal-2020-norne,
    title = "{N}or{NE}: Annotating Named Entities for {N}orwegian",
    author = "J{\o}rgensen, Fredrik  and
      Aasen, Tobias  and
      Rønningstad, Anne-Katrine  and
      Indrebø, Kristin Hagen  and
      Lyse, Gunn Inger",
    booktitle = "Proceedings of the 12th Language Resources and Evaluation Conference",
    year = "2020",
    address = "Marseille, France",
    publisher = "European Language Resources Association",
    pages = "4547--4556",
}
```

### nb-bert-base Model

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

---

## License

- Code: MIT License
- NorNE Dataset: See [norne_data/LICENSE_NDT.txt](norne_data/LICENSE_NDT.txt)
- nb-bert-base: CC-BY 4.0

---

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Run verification: `uv run python scripts/pre_training_verification.py`
4. Submit a pull request

---

## Acknowledgments

- **Language Technology Group (LTG)** at University of Oslo for NorNE dataset
- **National Library of Norway AI Lab (NBAiLab)** for nb-bert-base model
- **HuggingFace** for Transformers library and WikiANN dataset
