# ELK Stack on Kubernetes using Helm

This setup uses the official Elastic Helm charts to deploy Elasticsearch and Kibana on Kubernetes for analyzing NER training data.

## Prerequisites

- Kubernetes cluster running (minikube, kind, or cloud provider)
- Helm 3.x installed
- kubectl configured

## Quick Start

### 1. Add Elastic Helm Repository

```bash
helm repo add elastic https://helm.elastic.co
helm repo update
```

### 2. Create Namespace

```bash
kubectl create namespace ner-analysis
```

### 3. Install Elasticsearch

```bash
helm install elasticsearch elastic/elasticsearch \
  --namespace ner-analysis \
  --values elasticsearch/values.yaml
```

### 4. Install Kibana

```bash
helm install kibana elastic/kibana \
  --namespace ner-analysis \
  --values kibana/values.yaml
```

### 5. Wait for Pods to be Ready

```bash
# Watch Elasticsearch pods
kubectl get pods -n ner-analysis -w

# Check Elasticsearch is ready
kubectl wait --for=condition=ready pod -l app=elasticsearch-master -n ner-analysis --timeout=300s

# Check Kibana is ready
kubectl wait --for=condition=ready pod -l app=kibana -n ner-analysis --timeout=300s
```

### 6. Access Kibana

**Port Forward (Local Development):**
```bash
kubectl port-forward -n ner-analysis svc/kibana-kibana 5601:5601
```

Then open: http://localhost:5601

**Or use LoadBalancer (Cloud):**
```bash
kubectl get svc -n ner-analysis kibana-kibana
```

### 7. Access Elasticsearch API

```bash
kubectl port-forward -n ner-analysis svc/elasticsearch-master 9200:9200
```

Test: http://localhost:9200

### 8. Index Your Data

From the project root:

```bash
python k8s-elk/index_data.py
```

## Configuration

- `elasticsearch/values.yaml` - Elasticsearch configuration
- `kibana/values.yaml` - Kibana configuration

## Indices Created

1. `norne-validation` - All NorNE validation samples
2. `norne-test` - All NorNE test samples
3. `norne-train` - All NorNE training samples
4. `problematic-samples` - Samples with increasing loss
5. `entity-analysis` - Entity statistics

## Useful Commands

### Check Status

```bash
# All pods
kubectl get pods -n ner-analysis

# Services
kubectl get svc -n ner-analysis

# Logs
kubectl logs -n ner-analysis -l app=elasticsearch-master
kubectl logs -n ner-analysis -l app=kibana
```

### Access Elasticsearch from Pod

```bash
kubectl run -it --rm debug --image=curlimages/curl --restart=Never -n ner-analysis -- \
  curl http://elasticsearch-master:9200/_cluster/health
```

### Uninstall

```bash
helm uninstall elasticsearch -n ner-analysis
helm uninstall kibana -n ner-analysis
kubectl delete namespace ner-analysis
```

## Alternative: ECK (Elastic Cloud on Kubernetes)

For production environments, consider ECK:

```bash
# Install ECK operator
helm install elastic-operator elastic/eck-operator -n elastic-system --create-namespace

# Install ECK stack (Elasticsearch + Kibana together)
helm install es-kb-quickstart elastic/eck-stack -n ner-analysis --create-namespace
```

## Resources

- [Elastic Helm Charts GitHub](https://github.com/elastic/helm-charts)
- [ECK Documentation](https://www.elastic.co/docs/deploy-manage/deploy/cloud-on-k8s/managing-deployments-using-helm-chart)
- [Kibana Helm Chart](https://artifacthub.io/packages/helm/elastic/kibana)
