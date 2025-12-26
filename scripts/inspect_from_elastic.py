#!/usr/bin/env python3
"""
Retrieve and inspect problematic samples from Elasticsearch.
"""

import sys
import logging
import subprocess
import os

from elasticsearch import Elasticsearch

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
)
logger = logging.getLogger(__name__)


def create_es_client():
    """Create Elasticsearch client."""
    # Get NodePort
    result = subprocess.run(
        ['kubectl', 'get', 'svc', 'elasticsearch-master', '-n', 'ner-analysis',
         '-o', 'jsonpath={.spec.ports[?(@.name=="http")].nodePort}'],
        capture_output=True,
        text=True,
        timeout=5
    )
    port = int(result.stdout.strip()) if result.returncode == 0 else 31245

    # Get password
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
    else:
        password = input("Enter Elasticsearch password: ")

    es = Elasticsearch(
        [f"https://localhost:{port}"],
        basic_auth=("elastic", password),
        verify_certs=False,
        ssl_show_warn=False
    )

    if not es.ping():
        raise ConnectionError("Cannot connect to Elasticsearch")

    return es


def display_sample(doc, rank):
    """Display a sample with annotations."""
    source = doc['_source']

    print("=" * 100)
    print(f"RANK #{rank} - Sample ID: {source['sample_id']}")
    print("=" * 100)

    # Loss information
    print(f"\nLoss Trajectory (Phase 2):")
    print(f"  Epoch 3 (lowest loss): {source['epoch3_loss']:.6f}")
    print(f"  Epoch 8 (final):       {source['epoch8_loss']:.6f}")
    print(f"  Increase: +{source['loss_increase']:.6f}")
    print(f"  Severity: {source['severity'].upper()}")

    # Full text
    tokens = source['tokens']
    print(f"\nFull Text ({source['token_count']} tokens):")
    print(f"  {source['text']}")

    # Token-level annotation
    print(f"\nToken-by-Token Annotation:")
    print(f"  {'Index':<6} {'Token':<30} {'Label':<15}")
    print(f"  {'-'*6} {'-'*30} {'-'*15}")

    ner_tags = source['ner_tags']
    for idx, (token, label) in enumerate(zip(tokens, ner_tags)):
        if label != 'O':
            print(f"  {idx:<6} {token:<30} {label:<15} ⚠️")
        else:
            print(f"  {idx:<6} {token:<30} {label:<15}")

    # Entities
    entities = source.get('entities', [])
    print(f"\nExtracted Entities ({source['entity_count']} total):")
    if entities:
        rare_types = source.get('rare_entity_types', [])
        for entity in entities:
            entity_text = entity['text']
            entity_type = entity['type']
            is_rare = entity_type in rare_types
            rare_marker = " [RARE - NO WIKIANN DATA]" if is_rare else ""
            print(f"  - '{entity_text}' ({entity_type}){rare_marker}")
            print(f"    Position: tokens {entity['start_idx']}-{entity['end_idx']}")
    else:
        print(f"  No entities annotated")

    # Issues
    print(f"\nPotential Issues:")
    issues = []

    if source['is_single_word']:
        issues.append("⚠️  Single-word sample (potential data quality issue)")

    if source['has_rare_entities']:
        rare_types = ', '.join(source['rare_entity_types'])
        issues.append(f"⚠️  Contains rare entity types (no WikiANN training): {rare_types}")

    if source['entity_count'] == 0 and source['token_count'] > 1:
        issues.append("⚠️  No entities annotated - verify this is correct")

    if source['token_count'] < 3:
        issues.append(f"⚠️  Very short sample ({source['token_count']} tokens)")

    if issues:
        for issue in issues:
            print(f"  {issue}")
    else:
        print(f"  None detected")

    print(f"\n{'='*100}\n")


def main():
    """Main inspection function."""
    logger.info("=" * 100)
    logger.info("Inspecting Problematic Samples from Elasticsearch")
    logger.info("=" * 100 + "\n")

    # Connect to Elasticsearch
    try:
        es = create_es_client()
        logger.info("✓ Connected to Elasticsearch\n")
    except Exception as e:
        logger.error(f"Failed to connect: {e}")
        sys.exit(1)

    # Get total count
    count = es.count(index="ner-problematic-samples")['count']
    logger.info(f"Total problematic samples: {count}\n")

    # Query ALL samples by loss_increase
    query = {
        "size": 300,  # Get all ~294 samples
        "sort": [
            {"loss_increase": {"order": "desc"}}
        ],
        "query": {
            "match_all": {}
        }
    }

    logger.info(f"Fetching all {count} samples by loss increase...\n")
    response = es.search(index="ner-problematic-samples", body=query)

    hits = response['hits']['hits']

    # Categorize all samples
    logger.info("=" * 100)
    logger.info(f"CATEGORIZING ALL {len(hits)} PROBLEMATIC SAMPLES")
    logger.info("=" * 100 + "\n")

    categories = {
        'single_word': [],
        'rare_entities': [],
        'common_entities_only': [],
        'no_entities': [],
        'very_short': []
    }

    for rank, hit in enumerate(hits, 1):
        source = hit['_source']
        token_count = source['token_count']

        if source['is_single_word']:
            categories['single_word'].append((rank, hit))
        elif token_count < 3:
            categories['very_short'].append((rank, hit))
        elif source['entity_count'] == 0:
            categories['no_entities'].append((rank, hit))
        elif source['has_rare_entities']:
            categories['rare_entities'].append((rank, hit))
        else:
            categories['common_entities_only'].append((rank, hit))

    # Report categories
    logger.info(f"CATEGORY BREAKDOWN:")
    logger.info(f"  Single-word samples: {len(categories['single_word'])}")
    logger.info(f"  Very short (<3 tokens): {len(categories['very_short'])}")
    logger.info(f"  Samples with rare entities: {len(categories['rare_entities'])}")
    logger.info(f"  Samples with NO entities: {len(categories['no_entities'])}")
    logger.info(f"  Samples with only common entities (potential errors): {len(categories['common_entities_only'])}")
    logger.info("\n")

    # Show top 10 from each category
    for category_name, description in [
        ('single_word', 'SINGLE-WORD SAMPLES'),
        ('very_short', 'VERY SHORT SAMPLES (<3 tokens)'),
        ('common_entities_only', 'ONLY COMMON ENTITIES (PER/ORG/LOC/MISC - check for errors)'),
    ]:
        samples = categories[category_name]
        if not samples:
            continue

        logger.info("=" * 100)
        logger.info(f"{description} - Showing top {min(10, len(samples))} of {len(samples)}")
        logger.info("=" * 100 + "\n")

        for rank, hit in samples[:10]:
            display_sample(hit, rank)

    # Summary statistics
    logger.info("=" * 100)
    logger.info(f"SUMMARY STATISTICS (All {len(hits)} samples)")
    logger.info("=" * 100 + "\n")

    logger.info(f"Category counts:")
    logger.info(f"  Single-word samples: {len(categories['single_word'])}")
    logger.info(f"  Very short samples: {len(categories['very_short'])}")
    logger.info(f"  Samples with rare entities: {len(categories['rare_entities'])} (54%)")
    logger.info(f"  Samples with NO entities: {len(categories['no_entities'])}")
    logger.info(f"  Samples with only common entities: {len(categories['common_entities_only'])}")

    # Severity breakdown
    agg_query = {
        "size": 0,
        "aggs": {
            "by_severity": {
                "terms": {"field": "severity"}
            },
            "by_rare_entity_type": {
                "terms": {"field": "rare_entity_types", "size": 10}
            }
        }
    }

    agg_response = es.search(index="ner-problematic-samples", body=agg_query)

    logger.info(f"\nSeverity Distribution (all {count} samples):")
    for bucket in agg_response['aggregations']['by_severity']['buckets']:
        logger.info(f"  {bucket['key']}: {bucket['doc_count']}")

    logger.info(f"\nRare Entity Types (all {count} samples):")
    for bucket in agg_response['aggregations']['by_rare_entity_type']['buckets']:
        logger.info(f"  {bucket['key']}: {bucket['doc_count']}")

    logger.info("\n" + "=" * 100)
    logger.info("RECOMMENDATION:")
    logger.info("Review these samples to verify annotations are correct.")
    logger.info("Pay special attention to samples with rare entities and single-word samples.")
    logger.info("=" * 100)


if __name__ == "__main__":
    main()
