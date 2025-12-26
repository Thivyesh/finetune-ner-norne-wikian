import yaml
from pathlib import Path


class Config:
    """Configuration loader and validator."""

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        self._validate()

    def _validate(self):
        """Validate required config fields"""
        required = ["model", "dataset", "training"]
        for field in required:
            if field not in self.config:
                raise ValueError(f"Missing required config field: {field}")

    def get(self, *keys: str, default=None):
        """Get nested config value with support for multiple keys"""
        value = self.config
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key, default)
            else:
                return default
        return value

    @property
    def model_name(self):
        """Get the model name/identifier"""
        return self.get("model", "name")

    @property
    def max_length(self):
        """Get the maximum sequence length"""
        return self.get("model", "max_length", default=512)

    @property
    def dataset_name(self):
        """Get the dataset name"""
        return self.get("dataset", "name")

    @property
    def dataset_config(self):
        """Get the dataset configuration (e.g., bokmaal, nynorsk, combined)"""
        return self.get("dataset", "config")

    @property
    def data_dir(self):
        """Get the local data directory path"""
        return self.get("dataset", "data_dir")

    @property
    def output_dir(self):
        """Get the training output directory"""
        return self.get("training", "output_dir")

    @property
    def num_train_epochs(self):
        """Get the number of training epochs"""
        return self.get("training", "num_train_epochs", default=3)

    @property
    def per_device_train_batch_size(self):
        """Get the training batch size per device"""
        return self.get("training", "per_device_train_batch_size", default=8)

    @property
    def per_device_eval_batch_size(self):
        """Get the evaluation batch size per device"""
        return self.get("training", "per_device_eval_batch_size", default=8)

    @property
    def learning_rate(self):
        """Get the learning rate"""
        return self.get("training", "learning_rate", default=2e-5)

    @property
    def weight_decay(self):
        """Get the weight decay"""
        return self.get("training", "weight_decay", default=0.01)

    @property
    def warmup_steps(self):
        """Get the number of warmup steps"""
        return self.get("training", "warmup_steps", default=0)

    @property
    def logging_steps(self):
        """Get the logging frequency"""
        return self.get("training", "logging_steps", default=100)

    @property
    def eval_strategy(self):
        """Get the evaluation strategy"""
        return self.get("training", "eval_strategy", default="epoch")

    @property
    def save_strategy(self):
        """Get the save strategy"""
        return self.get("training", "save_strategy", default="epoch")

    @property
    def load_best_model_at_end(self):
        """Whether to load the best model at the end of training"""
        return self.get("training", "load_best_model_at_end", default=True)

    @property
    def metric_for_best_model(self):
        """Get the metric to use for selecting the best model"""
        return self.get("training", "metric_for_best_model", default="f1")

    @property
    def use_mps_device(self):
        """Whether to use MPS device (Mac M-series)"""
        return self.get("training", "use_mps_device", default=False)

    @property
    def fp16(self):
        """Whether to use FP16 training"""
        return self.get("training", "fp16", default=False)

    @property
    def push_to_hub(self):
        """Whether to push the model to HuggingFace Hub"""
        return self.get("hub", "push_to_hub", default=False)

    @property
    def hub_repo_name(self):
        """Get the HuggingFace Hub repository name"""
        return self.get("hub", "repo_name")

    @property
    def test_sentences(self):
        """Get test sentences for evaluation"""
        return self.get("evaluation", "test_sentences", default=[])


