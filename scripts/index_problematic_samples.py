#!/usr/bin/env python3
"""
Index only problematic samples (those with increasing loss) into Elasticsearch for analysis.
"""

import sys
import logging
import json
from pathlib import Path
from datetime import datetime

# Add parent directory to path so we can import utils
sys.path.insert(0, str(Path(__file__).parent.parent))

from elasticsearch import Elasticsearch, helpers
from transformers import AutoTokenizer
from utils.read_config import Config
from utils.data_processor import DataProcessor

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

    # Auto-detect host and port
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
                host = "localhost"
                if port is None:
                    # Get NodePort from Kubernetes service
                    svc_result = subprocess.run(
                        ['kubectl', 'get', 'svc', 'elasticsearch-master', '-n', 'ner-analysis',
                         '-o', 'jsonpath={.spec.ports[?(@.name=="http")].nodePort}'],
                        capture_output=True,
                        text=True,
                        timeout=5
                    )
                    if svc_result.returncode == 0 and svc_result.stdout:
                        port = int(svc_result.stdout.strip())
                logger.info(f"Detected Docker Desktop Kubernetes. Using {host}:{port}")
            else:
                # Try minikube
                result = subprocess.run(['minikube', 'ip'], capture_output=True, text=True, timeout=5)
                if result.returncode == 0:
                    host = result.stdout.strip()
                    port = 30920
                    logger.info(f"Detected Minikube. Using {host}:{port}")
        except:
            pass

    # Default to localhost if not detected
    if host is None:
        host = "localhost"
    if port is None:
        port = 30920  # NodePort

    # Get Elasticsearch password from Kubernetes secret if not provided
    if password is None:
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

    if password is None:
        password = os.environ.get('ES_PASSWORD', '')
        if password:
            logger.info("Using password from ES_PASSWORD environment variable")
        else:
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


def create_index_mapping():
    """Define Elasticsearch index mapping for problematic samples."""
    return {
        "mappings": {
            "properties": {
                "sample_id": {"type": "integer"},
                "rank": {"type": "integer"},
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
                "has_rare_entities": {"type": "boolean"},
                "rare_entity_types": {"type": "keyword"},
                "is_single_word": {"type": "boolean"},
                "is_single_token": {"type": "boolean"},
                "loss_trajectory": {
                    "type": "nested",
                    "properties": {
                        "epoch": {"type": "keyword"},
                        "loss": {"type": "float"}
                    }
                },
                "epoch3_loss": {"type": "float"},
                "epoch8_loss": {"type": "float"},
                "loss_increase": {"type": "float"},
                "severity": {"type": "keyword"},
                "indexed_at": {"type": "date"}
            }
        },
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0
        }
    }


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


def parse_loss_analysis(loss_file):
    """Parse the loss progression analysis file."""
    problematic_samples = {}

    if not Path(loss_file).exists():
        logger.error(f"Loss analysis file not found: {loss_file}")
        return problematic_samples

    with open(loss_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('=') or line.startswith('Phase 2'):
                continue

            if line.startswith("Sample "):
                # Parse: "Sample 1525: 0.733842 → 3.033352 (+2.299510)"
                parts = line.split(':')
                sample_id = int(parts[0].replace("Sample ", "").strip())
                losses = parts[1].strip().split('→')
                epoch3_loss = float(losses[0].strip())
                rest = losses[1].strip().split('(')
                epoch8_loss = float(rest[0].strip())
                loss_increase = float(rest[1].replace('+', '').replace(')', '').strip())

                problematic_samples[sample_id] = {
                    'epoch3_loss': epoch3_loss,
                    'epoch8_loss': epoch8_loss,
                    'loss_increase': loss_increase
                }

    return problematic_samples


def index_problematic_samples(es, loss_file, output_dir, index_name):
    """Index problematic samples into Elasticsearch."""
    logger.info("="*80)
    logger.info("Indexing Problematic Samples into Elasticsearch")
    logger.info("="*80)

    # Parse loss analysis
    logger.info(f"\nParsing loss analysis from {loss_file}")
    problematic_samples = parse_loss_analysis(loss_file)
    logger.info(f"Found {len(problematic_samples)} problematic samples")

    # Load dataset
    logger.info("\nLoading dataset...")
    config = Config("configs/config.yaml")
    tokenizer = AutoTokenizer.from_pretrained("nb-bert-norne-wikiann-ner-phase2/checkpoint-18702")
    data_processor = DataProcessor(config, tokenizer)
    raw_datasets = data_processor.load_dataset()
    label_names = data_processor.label_names

    raw_val = list(raw_datasets['validation'])

    # Phase 2: Entity remapping is enabled, so we only have PER, ORG, LOC, MISC
    # No rare entity types since GPE_ORG/GPE_LOC were merged and PROD/DRV/EVT were dropped
    # However, MISC could be considered "rare" since WikiANN has minimal MISC examples
    rare_entity_types = {'MISC'}  # MISC has limited WikiANN coverage

    # Create actions for bulk indexing
    actions = []

    # Sort by loss increase to get rank
    sorted_samples = sorted(
        problematic_samples.items(),
        key=lambda x: x[1]['loss_increase'],
        reverse=True
    )

    for rank, (sample_id, loss_info) in enumerate(sorted_samples, 1):
        if sample_id >= len(raw_val):
            continue

        sample = raw_val[sample_id]
        tokens = sample['tokens']
        ner_tags = sample['ner_tags']

        # Extract entities
        entities = extract_entities(tokens, ner_tags, label_names)
        entity_types = set([e['type'] for e in entities])

        # Check for rare entities
        rare_entities = entity_types & rare_entity_types

        # Determine severity based on loss increase
        if loss_info['loss_increase'] > 1.0:
            severity = "critical"
        elif loss_info['loss_increase'] > 0.5:
            severity = "high"
        elif loss_info['loss_increase'] > 0.2:
            severity = "medium"
        else:
            severity = "low"

        # Create document
        doc = {
            "_index": index_name,
            "_id": str(sample_id),
            "_source": {
                "sample_id": sample_id,
                "rank": rank,
                "text": ' '.join(tokens),
                "tokens": tokens,
                "token_count": len(tokens),
                "ner_tags": [label_names[tag_id] for tag_id in ner_tags],
                "entities": entities,
                "entity_count": len(entities),
                "entity_types": list(entity_types),
                "has_entities": len(entities) > 0,
                "has_rare_entities": len(rare_entities) > 0,
                "rare_entity_types": list(rare_entities),
                "is_single_word": len(tokens) == 1,
                "is_single_token": len(tokens) == 1,
                "loss_trajectory": [
                    {"epoch": "3", "loss": loss_info['epoch3_loss']},
                    {"epoch": "8", "loss": loss_info['epoch8_loss']}
                ],
                "epoch3_loss": loss_info['epoch3_loss'],
                "epoch8_loss": loss_info['epoch8_loss'],
                "loss_increase": loss_info['loss_increase'],
                "severity": severity,
                "indexed_at": datetime.now().isoformat()
            }
        }
        actions.append(doc)

    # Bulk index
    logger.info(f"\nIndexing {len(actions)} documents into '{index_name}'...")
    success, failed = helpers.bulk(es, actions, raise_on_error=False, stats_only=True)
    logger.info(f"Indexed {success} documents, failed: {failed}")

    return success, failed


def main():
    """Main indexing function."""
    logger.info("="*80)
    logger.info("Elasticsearch Indexing for Problematic Samples")
    logger.info("="*80)

    # Connect to Elasticsearch
    try:
        es = create_elasticsearch_client()
    except ConnectionError as e:
        logger.error(f"Failed to connect to Elasticsearch: {e}")
        sys.exit(1)

    # Get cluster info
    info = es.info()
    logger.info(f"\nElasticsearch version: {info['version']['number']}")

    # Create index mapping
    index_name = "ner-problematic-samples"
    mapping = create_index_mapping()

    # Delete existing index if it exists
    if es.indices.exists(index=index_name):
        logger.info(f"\nDeleting existing index: {index_name}")
        es.indices.delete(index=index_name)

    # Create index
    logger.info(f"Creating index: {index_name}")
    es.indices.create(index=index_name, body=mapping)

    # Index problematic samples from Phase 2 training
    loss_file = "nb-bert-norne-wikiann-ner-phase2/loss_progression_analysis_phase2.txt"
    output_dir = "nb-bert-norne-wikiann-ner-phase2"

    success, failed = index_problematic_samples(es, loss_file, output_dir, index_name)

    # Summary
    logger.info("\n" + "="*80)
    logger.info("Indexing Complete!")
    logger.info("="*80)

    count = es.count(index=index_name)['count']
    logger.info(f"\n{index_name}: {count:,} documents")

    logger.info("\n" + "="*80)
    logger.info("Next Steps:")
    logger.info("="*80)
    logger.info("1. Access Kibana at: http://localhost:30561")
    logger.info("   Login: elastic / FEGYhoVCosIzJeHu")
    logger.info("")
    logger.info("2. Create Data View in Kibana:")
    logger.info("   - Go to Management > Stack Management > Data Views")
    logger.info("   - Create data view with pattern: ner-problematic-samples")
    logger.info("")
    logger.info("3. Explore in Discover:")
    logger.info("   - Filter by severity: critical, high, medium, low")
    logger.info("   - Filter by rare entities: has_rare_entities:true")
    logger.info("   - Sort by loss_increase to see worst samples")
    logger.info("")
    logger.info("4. Useful KQL queries:")
    logger.info("   - severity:critical")
    logger.info("   - has_rare_entities:true")
    logger.info("   - rare_entity_types:GPE_ORG")
    logger.info("   - is_single_word:true")
    logger.info("   - loss_increase > 1.0")
    logger.info("="*80)


if __name__ == "__main__":
    main()
