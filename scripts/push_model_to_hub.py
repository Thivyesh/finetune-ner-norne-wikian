#!/usr/bin/env python3
"""
Push the trained model to HuggingFace Hub.
"""

from transformers import AutoModelForTokenClassification, AutoTokenizer
from pathlib import Path

def push_model(model_path="nb-bert-norne-wikiann-ner-phase5", repo_id="thivy/nb-bert-norwegian-ner"):
    """Push model and tokenizer to HuggingFace Hub."""

    print("=" * 80)
    print("Pushing Norwegian NER Model to HuggingFace Hub")
    print("=" * 80)

    # Check if model exists
    model_dir = Path(model_path)
    if not model_dir.exists():
        print(f"\n❌ Model directory not found: {model_path}")
        return

    print(f"\nModel directory: {model_path}")
    print(f"Repository: {repo_id}")

    # Load model and tokenizer
    print("\nLoading model and tokenizer...")
    model = AutoModelForTokenClassification.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    print("✓ Model and tokenizer loaded")

    # Push to hub
    print(f"\n🚀 Pushing to HuggingFace Hub...")
    print("This may take a few minutes...")

    try:
        print("\nPushing tokenizer...")
        tokenizer.push_to_hub(repo_id)
        print("✓ Tokenizer pushed")

        print("\nPushing model...")
        model.push_to_hub(repo_id)
        print("✓ Model pushed")

        print("\n" + "=" * 80)
        print("✅ Model successfully uploaded!")
        print("=" * 80)
        print(f"📍 Available at: https://huggingface.co/{repo_id}")
        print("\nYou can now use it with:")
        print(f'  from transformers import pipeline')
        print(f'  ner = pipeline("ner", model="{repo_id}")')
        print("=" * 80)

    except Exception as e:
        print(f"\n❌ Error pushing to hub: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure you're logged in: huggingface-cli login")
        print("2. Check your token has 'write' permissions")
        print("3. Verify the repository name is correct")
        raise

if __name__ == "__main__":
    import argparse
    import sys
    from pathlib import Path

    # Add parent directory to path to import Config
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from utils.read_config import Config as TrainConfig

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path",
                       help="Path to trained model directory. If not specified, uses config.yaml output_dir")
    parser.add_argument("--repo-id",
                       help="HuggingFace repository ID. If not specified, uses hub_config.yaml")
    parser.add_argument("--use-config", action="store_true", default=True,
                       help="Use hub_config.yaml for settings (default: True)")

    args = parser.parse_args()

    # Load from config files if not specified
    if args.use_config:
        try:
            # Get model path from training config
            if not args.model_path:
                train_config = TrainConfig("configs/config.yaml")
                model_path = train_config.get("training", "output_dir")
            else:
                model_path = args.model_path

            # Get repo_id from hub config
            if not args.repo_id:
                hub_config = TrainConfig("configs/hub_config.yaml")
                repo_id = hub_config.get("model", "repo_id")
            else:
                repo_id = args.repo_id

            print(f"Using settings from config files")
        except Exception as e:
            print(f"⚠️  Could not load config: {e}")
            model_path = args.model_path or "nb-bert-norne-wikiann-ner-phase5"
            repo_id = args.repo_id or "thivy/nb-bert-norwegian-ner"
    else:
        model_path = args.model_path or "nb-bert-norne-wikiann-ner-phase5"
        repo_id = args.repo_id or "thivy/nb-bert-norwegian-ner"

    push_model(model_path, repo_id)
