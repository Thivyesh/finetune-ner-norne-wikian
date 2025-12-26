#!/bin/bash
# Quick deployment script for ELK stack on Kubernetes

set -e

echo "========================================="
echo "ELK Stack Deployment for NER Analysis"
echo "========================================="

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check prerequisites
echo -e "\n${YELLOW}Checking prerequisites...${NC}"

if ! command -v kubectl &> /dev/null; then
    echo "Error: kubectl not found. Please install kubectl."
    exit 1
fi

if ! command -v helm &> /dev/null; then
    echo "Error: helm not found. Please install Helm 3.x."
    exit 1
fi

# Check kubectl connection
if ! kubectl cluster-info &> /dev/null; then
    echo "Error: Cannot connect to Kubernetes cluster."
    echo "Please ensure kubectl is configured correctly."
    exit 1
fi

echo -e "${GREEN}✓ Prerequisites OK${NC}"

# Add Elastic Helm repo
echo -e "\n${YELLOW}Adding Elastic Helm repository...${NC}"
helm repo add elastic https://helm.elastic.co
helm repo update
echo -e "${GREEN}✓ Helm repo added${NC}"

# Create namespace
echo -e "\n${YELLOW}Creating namespace 'ner-analysis'...${NC}"
kubectl create namespace ner-analysis --dry-run=client -o yaml | kubectl apply -f -
echo -e "${GREEN}✓ Namespace created${NC}"

# Install Elasticsearch
echo -e "\n${YELLOW}Installing Elasticsearch...${NC}"
helm upgrade --install elasticsearch elastic/elasticsearch \
  --namespace ner-analysis \
  --values elasticsearch/values.yaml \
  --wait \
  --timeout 5m
echo -e "${GREEN}✓ Elasticsearch installed${NC}"

# Install Kibana
echo -e "\n${YELLOW}Installing Kibana...${NC}"
helm upgrade --install kibana elastic/kibana \
  --namespace ner-analysis \
  --values kibana/values.yaml \
  --wait \
  --timeout 5m
echo -e "${GREEN}✓ Kibana installed${NC}"

# Wait for pods to be ready
echo -e "\n${YELLOW}Waiting for pods to be ready...${NC}"
kubectl wait --for=condition=ready pod -l app=elasticsearch-master -n ner-analysis --timeout=300s
kubectl wait --for=condition=ready pod -l app=kibana -n ner-analysis --timeout=300s
echo -e "${GREEN}✓ All pods ready${NC}"

# Show status
echo -e "\n${YELLOW}Deployment Status:${NC}"
kubectl get pods -n ner-analysis

echo -e "\n${GREEN}========================================="
echo "ELK Stack Deployed Successfully!"
echo "=========================================${NC}"

# Get node IP
echo -e "\n${YELLOW}Getting access URLs...${NC}"
if command -v minikube &> /dev/null && minikube status &> /dev/null; then
    NODE_IP=$(minikube ip)
    echo -e "${GREEN}Using Minikube IP: $NODE_IP${NC}"
elif kubectl config current-context | grep -q "docker-desktop"; then
    NODE_IP="localhost"
    echo -e "${GREEN}Using Docker Desktop Kubernetes: $NODE_IP${NC}"
elif kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}' &> /dev/null; then
    NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')
    echo -e "${GREEN}Using Node IP: $NODE_IP${NC}"
else
    NODE_IP="<node-ip>"
    echo -e "${YELLOW}Could not detect node IP. Replace <node-ip> with your node's IP address.${NC}"
fi

echo -e "\n${GREEN}Access URLs:${NC}"
echo "  Elasticsearch: https://$NODE_IP:30920"
echo "  Kibana:        http://$NODE_IP:30561"

# Get Elasticsearch credentials
echo -e "\n${YELLOW}Getting Elasticsearch credentials...${NC}"
ES_PASSWORD=$(kubectl get secret elasticsearch-master-credentials -n ner-analysis -o jsonpath='{.data.password}' 2>/dev/null | base64 -d)
if [ -n "$ES_PASSWORD" ]; then
    echo -e "${GREEN}Elasticsearch credentials:${NC}"
    echo "  Username: elastic"
    echo "  Password: $ES_PASSWORD"
else
    echo -e "${YELLOW}Note: Elasticsearch password will be auto-generated on first startup${NC}"
    echo "  Get it later with: kubectl get secret elasticsearch-master-credentials -n ner-analysis -o jsonpath='{.data.password}' | base64 -d"
fi

echo -e "\n${GREEN}Next steps:${NC}"
echo "1. Install Python dependencies:"
echo "   pip install elasticsearch"
echo ""
echo "2. Index your data (password will be auto-detected from Kubernetes):"
echo "   cd .. && python k8s-elk/index_data.py"
echo ""
echo "3. Open Kibana in your browser:"
echo "   http://$NODE_IP:30561"
echo "   Login with username 'elastic' and password shown above"
