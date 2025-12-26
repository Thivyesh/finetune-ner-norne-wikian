#!/usr/bin/env python3
"""
Index NER training data and analysis results into Elasticsearch.
"""

import sys
import logging
import json
from pathlib import Path
from datetime import datetime
from elasticsearch import Elasticsearch, helpers
from transformers import AutoTokenizer
from dotenv import load_dotenv
sys.path.append(str(Path(__file__).parent.parent))
from utils.read_config import Config
from utils.data_processor import DataProcessor

# Load environment variables from .env file
load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)


def create_elasticsearch_client(host=None, port=None, username="elastic", password=None):
    """Create Elasticsearch client with HTTPS and authentication."""
    import subprocess
    import os

    # Load from environment variables first
    if host is None:
        host = os.environ.get('ES_HOST')
    if port is None:
        port_str = os.environ.get('ES_PORT')
        if port_str:
            port = int(port_str)

    # Auto-detect host and port if not set via env vars
    if host is None or port is None:
        # Try to detect Kubernetes environment
        try:
            # Check if using Docker Desktop
            result = subprocess.run(
                ['kubectl', 'config', 'current-context'],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0 and 'docker-desktop' in result.stdout:
                if host is None:
                    host = "localhost"
                if port is None:
                    port = 30920
                logger.info(f"Detected Docker Desktop Kubernetes. Using {host}:{port}")
            else:
                # Try minikube
                result = subprocess.run(['minikube', 'ip'], capture_output=True, text=True, timeout=5)
                if result.returncode == 0:
                    if host is None:
                        host = result.stdout.strip()
                    if port is None:
                        port = 30920
                    logger.info(f"Detected Minikube. Using {host}:{port}")
        except:
            pass

    # Default to localhost if not detected
    if host is None:
        host = "localhost"
    if port is None:
        port = 30920  # NodePort

    # Get Elasticsearch password - prioritize .env file over Kubernetes secret
    if password is None:
        password = os.environ.get('ES_PASSWORD', '')
        if password:
            logger.info("Using password from ES_PASSWORD environment variable")

    # Try Kubernetes secret if .env password not found
    if password is None or password == '':
        try:
            result = subprocess.run(
                ['kubectl', 'get', 'secret', 'elasticsearch-master-credentials',
                 '-n', 'ner-analysis', '-o', 'jsonpath={.data.password}'],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0 and result.stdout:
                import base64
                password = base64.b64decode(result.stdout).decode('utf-8')
                logger.info("Retrieved Elasticsearch password from Kubernetes secret")
        except Exception as e:
            logger.warning(f"Could not retrieve password from secret: {e}")

    if password is None or password == '':
        logger.error("No password provided. Please set ES_PASSWORD environment variable or pass password parameter")
        logger.error("Get password with: kubectl get secret elasticsearch-master-credentials -n ner-analysis -o jsonpath='{.data.password}' | base64 -d")
        raise ValueError("Elasticsearch password required")

    # Create client with HTTPS and authentication, disable SSL verification for self-signed certs
    es = Elasticsearch(
        [f"https://{host}:{port}"],
        basic_auth=(username, password),
        verify_certs=False,  # Accept self-signed certificates
        ssl_show_warn=False
    )

    # Wait for Elasticsearch to be ready
    if not es.ping():
        raise ConnectionError(f"Cannot connect to Elasticsearch at {host}:{port}")

    logger.info(f"Connected to Elasticsearch at https://{host}:{port}")
    return es


def create_index_mappings():
    """Define Elasticsearch index mappings."""

    # Mapping for NER samples
    sample_mapping = {
        "mappings": {
            "properties": {
                "sample_id": {"type": "integer"},
                "split": {"type": "keyword"},  # train, validation, test
                "text": {"type": "text", "analyzer": "standard"},
                "tokens": {"type": "keyword"},
                "token_count": {"type": "integer"},
                "ner_tags": {"type": "keyword"},
                "entities": {
                    "type": "nested",
                    "properties": {
                        "text": {"type": "text"},
                        "type": {"type": "keyword"},
                        "start_idx": {"type": "integer"},
                        "end_idx": {"type": "integer"}
                    }
                },
                "entity_count": {"type": "integer"},
                "entity_types": {"type": "keyword"},
                "has_entities": {"type": "boolean"},
                "dataset_source": {"type": "keyword"},  # norne, wikiann
                "indexed_at": {"type": "date"}
            }
        },
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0
        }
    }

    # Mapping for problematic samples
    problematic_mapping = {
        "mappings": {
            "properties": {
                "sample_id": {"type": "integer"},
                "text": {"type": "text"},
                "tokens": {"type": "keyword"},
                "entities": {
                    "type": "nested",
                    "properties": {
                        "text": {"type": "text"},
                        "type": {"type": "keyword"}
                    }
                },
                "entity_types": {"type": "keyword"},
                "loss_trajectory": {
                    "type": "nested",
                    "properties": {
                        "epoch": {"type": "integer"},
                        "loss": {"type": "float"}
                    }
                },
                "epoch4_loss": {"type": "float"},
                "epoch7_loss": {"type": "float"},
                "loss_increase": {"type": "float"},
                "severity": {"type": "keyword"},  # critical, high, medium, low
                "has_rare_entities": {"type": "boolean"},
                "rare_entity_types": {"type": "keyword"},  # GPE_ORG, PROD, etc.
                "is_single_word": {"type": "boolean"},
                "indexed_at": {"type": "date"}
            }
        },
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0
        }
    }

    return sample_mapping, problematic_mapping


def extract_entities(tokens, ner_tags, label_names):
    """Extract entities from tokens and NER tags."""
    entities = []
    current_entity = None

    for idx, (token, label_id) in enumerate(zip(tokens, ner_tags)):
        label = label_names[label_id]

        if label.startswith('B-'):
            # Save previous entity
            if current_entity:
                entities.append(current_entity)

            # Start new entity
            current_entity = {
                'text': token,
                'type': label[2:],  # Remove B- prefix
                'start_idx': idx,
                'end_idx': idx
            }
        elif label.startswith('I-') and current_entity:
            # Continue current entity
            current_entity['text'] += ' ' + token
            current_entity['end_idx'] = idx
        else:
            # Save previous entity if exists
            if current_entity:
                entities.append(current_entity)
                current_entity = None

    # Save last entity
    if current_entity:
        entities.append(current_entity)

    return entities


def index_dataset_split(es, dataset, split_name, label_names, index_name):
    """Index a dataset split into Elasticsearch."""
    logger.info(f"Indexing {split_name} split ({len(dataset)} samples) into {index_name}...")

    actions = []
    for idx, sample in enumerate(dataset):
        tokens = sample['tokens']
        ner_tags = sample['ner_tags']

        # Extract entities
        entities = extract_entities(tokens, ner_tags, label_names)
        entity_types = list(set([e['type'] for e in entities]))

        doc = {
            "_index": index_name,
            "_id": f"{split_name}_{idx}",
            "_source": {
                "sample_id": idx,
                "split": split_name,
                "text": ' '.join(tokens),
                "tokens": tokens,
                "token_count": len(tokens),
                "ner_tags": [label_names[tag_id] for tag_id in ner_tags],
                "entities": entities,
                "entity_count": len(entities),
                "entity_types": entity_types,
                "has_entities": len(entities) > 0,
                "dataset_source": "norne",
                "indexed_at": datetime.now().isoformat()
            }
        }
        actions.append(doc)

    # Bulk index
    success, failed = helpers.bulk(es, actions, raise_on_error=False, stats_only=True)
    logger.info(f"Indexed {success} documents, failed: {failed}")

    return success, failed


def index_problematic_samples(es, loss_analysis_file, dataset, label_names, index_name):
    """Index problematic samples with loss trajectory."""
    logger.info(f"Indexing problematic samples into {index_name}...")

    # Read loss analysis file
    if not Path(loss_analysis_file).exists():
        logger.error(f"Loss analysis file not found: {loss_analysis_file}")
        return 0, 0

    problematic_samples = {}
    with open(loss_analysis_file, 'r') as f:
        for line in f:
            # Skip header, separator lines, and empty lines
            line = line.strip()
            if not line or line.startswith('=') or 'increasing loss' in line.lower():
                continue

            if line.startswith("Sample "):
                # Parse: "Sample 1528: 0.826689 → 2.947434 (+2.120745)"
                parts = line.split(':')
                sample_id = int(parts[0].replace("Sample ", "").strip())
                losses = parts[1].strip().split('→')
                epoch4_loss = float(losses[0].strip())
                rest = losses[1].strip().split('(')
                epoch7_loss = float(rest[0].strip())
                loss_increase = float(rest[1].replace('+', '').replace(')', '').strip())

                problematic_samples[sample_id] = {
                    'epoch4_loss': epoch4_loss,
                    'epoch7_loss': epoch7_loss,
                    'loss_increase': loss_increase
                }

    logger.info(f"Found {len(problematic_samples)} problematic samples")

    # Define rare entity types (those without WikiANN coverage)
    rare_entity_types = {'GPE_ORG', 'GPE_LOC', 'PROD', 'EVT', 'DRV', 'MISC'}

    actions = []
    for sample_id, loss_info in problematic_samples.items():
        if sample_id >= len(dataset):
            continue

        sample = dataset[sample_id]
        tokens = sample['tokens']
        ner_tags = sample['ner_tags']

        # Extract entities
        entities = extract_entities(tokens, ner_tags, label_names)
        entity_types = set([e['type'] for e in entities])

        # Check for rare entities
        rare_entities = entity_types & rare_entity_types

        # Determine severity
        if loss_info['loss_increase'] > 1.0:
            severity = "critical"
        elif loss_info['loss_increase'] > 0.5:
            severity = "high"
        elif loss_info['loss_increase'] > 0.2:
            severity = "medium"
        else:
            severity = "low"

        doc = {
            "_index": index_name,
            "_id": str(sample_id),
            "_source": {
                "sample_id": sample_id,
                "text": ' '.join(tokens),
                "tokens": tokens,
                "entities": [{"text": e['text'], "type": e['type']} for e in entities],
                "entity_types": list(entity_types),
                "loss_trajectory": [
                    {"epoch": 2, "loss": loss_info['epoch4_loss']},  # Simplified
                    {"epoch": 7, "loss": loss_info['epoch7_loss']}
                ],
                "epoch4_loss": loss_info['epoch4_loss'],
                "epoch7_loss": loss_info['epoch7_loss'],
                "loss_increase": loss_info['loss_increase'],
                "severity": severity,
                "has_rare_entities": len(rare_entities) > 0,
                "rare_entity_types": list(rare_entities),
                "is_single_word": len(tokens) == 1,
                "indexed_at": datetime.now().isoformat()
            }
        }
        actions.append(doc)

    # Bulk index
    success, failed = helpers.bulk(es, actions, raise_on_error=False, stats_only=True)
    logger.info(f"Indexed {success} problematic samples, failed: {failed}")

    return success, failed


def main():
    """Main indexing function."""
    logger.info("="*80)
    logger.info("Elasticsearch Indexing for NER Data Analysis")
    logger.info("="*80)

    # Connect to Elasticsearch
    try:
        es = create_elasticsearch_client()
    except ConnectionError as e:
        logger.error(f"Failed to connect to Elasticsearch: {e}")
        logger.error("Make sure Elasticsearch is running and port-forwarded:")
        logger.error("  kubectl port-forward -n ner-analysis svc/elasticsearch-master 9200:9200")
        sys.exit(1)

    # Get cluster info
    info = es.info()
    logger.info(f"Elasticsearch version: {info['version']['number']}")

    # Create index mappings
    sample_mapping, problematic_mapping = create_index_mappings()

    # Delete existing indices if they exist
    indices = [
        "norne-validation",
        "norne-test",
        "norne-train",
        "problematic-samples"
    ]

    for index in indices:
        if es.indices.exists(index=index):
            logger.info(f"Deleting existing index: {index}")
            es.indices.delete(index=index)

    # Create indices
    logger.info("Creating indices...")
    es.indices.create(index="norne-validation", body=sample_mapping)
    es.indices.create(index="norne-test", body=sample_mapping)
    es.indices.create(index="norne-train", body=sample_mapping)
    es.indices.create(index="problematic-samples", body=problematic_mapping)

    # Load NorNE data
    logger.info("\nLoading NorNE dataset...")
    config = Config("config.yaml")
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    data_processor = DataProcessor(config, tokenizer)
    raw_datasets = data_processor.load_dataset()
    label_names = data_processor.label_names

    # Index each split
    logger.info("\n" + "="*80)
    logger.info("Indexing Dataset Splits")
    logger.info("="*80)

    index_dataset_split(es, raw_datasets['train'], 'train', label_names, 'norne-train')
    index_dataset_split(es, raw_datasets['validation'], 'validation', label_names, 'norne-validation')
    index_dataset_split(es, raw_datasets['test'], 'test', label_names, 'norne-test')

    # Index problematic samples
    logger.info("\n" + "="*80)
    logger.info("Indexing Problematic Samples")
    logger.info("="*80)

    loss_file = "nb-bert-norne-wikiann-ner/loss_progression_analysis.txt"
    index_problematic_samples(
        es,
        loss_file,
        list(raw_datasets['validation']),
        label_names,
        'problematic-samples'
    )

    # Summary
    logger.info("\n" + "="*80)
    logger.info("Indexing Complete!")
    logger.info("="*80)

    for index in indices:
        count = es.count(index=index)['count']
        logger.info(f"{index}: {count:,} documents")

    logger.info("\nAccess Kibana at: http://localhost:5601")
    logger.info("(Make sure to port-forward: kubectl port-forward -n ner-analysis svc/kibana-kibana 5601:5601)")
    logger.info("="*80)


if __name__ == "__main__":
    main()
