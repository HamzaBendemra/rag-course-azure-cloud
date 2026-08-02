#!/usr/bin/env bash
#
# Provision the Azure resources for the RAG course.
#
#   ./setup/provision.sh                 # create everything
#   ./setup/provision.sh --print-env     # just re-print the .env block
#   ./setup/provision.sh --destroy       # delete the resource group
#
# Requires the Azure CLI, logged in:  az login
#
# Cost note: the defaults below are the cheapest configuration that still
# supports every lab. The Azure AI Search "basic" tier is required for the
# semantic ranker (Module 3); the "free" tier works for everything else but
# allows only one service per subscription. Run --destroy when you are done.

set -euo pipefail

# ---------------------------------------------------------------- config
LOCATION="${LOCATION:-eastus}"
RESOURCE_GROUP="${RESOURCE_GROUP:-rg-rag-course}"
SUFFIX="${SUFFIX:-$(printf '%04x' $((RANDOM % 65536)))}"
SEARCH_NAME="${SEARCH_NAME:-srch-ragcourse-${SUFFIX}}"
SEARCH_SKU="${SEARCH_SKU:-basic}"
AI_NAME="${AI_NAME:-aoai-ragcourse-${SUFFIX}}"
CHAT_MODEL="${CHAT_MODEL:-gpt-4o-mini}"
CHAT_MODEL_VERSION="${CHAT_MODEL_VERSION:-2024-07-18}"
EMBED_MODEL="${EMBED_MODEL:-text-embedding-3-small}"
EMBED_MODEL_VERSION="${EMBED_MODEL_VERSION:-1}"
CAPACITY="${CAPACITY:-30}"   # thousands of tokens per minute

ENV_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.env"

# ---------------------------------------------------------------- helpers
info() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[!]\033[0m %s\n' "$*"; }

require_az() {
  command -v az >/dev/null 2>&1 || {
    echo "Azure CLI not found. Install: https://learn.microsoft.com/cli/azure/install-azure-cli"
    exit 1
  }
  az account show >/dev/null 2>&1 || { echo "Not logged in. Run: az login"; exit 1; }
}

# ---------------------------------------------------------------- destroy
if [[ "${1:-}" == "--destroy" ]]; then
  require_az
  warn "Deleting resource group '${RESOURCE_GROUP}' and everything in it."
  read -r -p "Type the resource group name to confirm: " confirm
  [[ "$confirm" == "$RESOURCE_GROUP" ]] || { echo "Aborted."; exit 1; }
  az group delete --name "$RESOURCE_GROUP" --yes --no-wait
  info "Deletion started (running in the background)."
  exit 0
fi

require_az

# ---------------------------------------------------------------- print-env
if [[ "${1:-}" == "--print-env" ]]; then
  SEARCH_NAME=$(az search service list -g "$RESOURCE_GROUP" --query "[0].name" -o tsv)
  AI_NAME=$(az cognitiveservices account list -g "$RESOURCE_GROUP" --query "[0].name" -o tsv)
else
  info "Creating resource group '${RESOURCE_GROUP}' in ${LOCATION}"
  az group create --name "$RESOURCE_GROUP" --location "$LOCATION" --output none

  info "Creating Azure AI Search service '${SEARCH_NAME}' (${SEARCH_SKU})"
  az search service create \
    --name "$SEARCH_NAME" \
    --resource-group "$RESOURCE_GROUP" \
    --location "$LOCATION" \
    --sku "$SEARCH_SKU" \
    --partition-count 1 \
    --replica-count 1 \
    --output none

  if [[ "$SEARCH_SKU" != "free" ]]; then
    info "Enabling the semantic ranker (free tier: 1000 queries/month)"
    az search service update \
      --name "$SEARCH_NAME" --resource-group "$RESOURCE_GROUP" \
      --semantic-search free --output none 2>/dev/null \
      || warn "Could not enable semantic ranking automatically - do it in the portal under Semantic ranker."
  else
    warn "SKU is 'free': the semantic ranker is unavailable. Module 3's reranking lab will fall back to local."
  fi

  info "Creating Azure OpenAI account '${AI_NAME}'"
  az cognitiveservices account create \
    --name "$AI_NAME" \
    --resource-group "$RESOURCE_GROUP" \
    --location "$LOCATION" \
    --kind OpenAI \
    --sku S0 \
    --custom-domain "$AI_NAME" \
    --yes --output none

  info "Deploying chat model '${CHAT_MODEL}'"
  az cognitiveservices account deployment create \
    --name "$AI_NAME" --resource-group "$RESOURCE_GROUP" \
    --deployment-name "$CHAT_MODEL" \
    --model-name "$CHAT_MODEL" --model-version "$CHAT_MODEL_VERSION" \
    --model-format OpenAI \
    --sku-capacity "$CAPACITY" --sku-name "GlobalStandard" \
    --output none || warn "Chat deployment failed - check model availability in ${LOCATION}."

  info "Deploying embedding model '${EMBED_MODEL}'"
  az cognitiveservices account deployment create \
    --name "$AI_NAME" --resource-group "$RESOURCE_GROUP" \
    --deployment-name "$EMBED_MODEL" \
    --model-name "$EMBED_MODEL" --model-version "$EMBED_MODEL_VERSION" \
    --model-format OpenAI \
    --sku-capacity "$CAPACITY" --sku-name "Standard" \
    --output none || warn "Embedding deployment failed - check model availability in ${LOCATION}."
fi

# ---------------------------------------------------------------- outputs
info "Collecting endpoints and keys"
SEARCH_ENDPOINT="https://${SEARCH_NAME}.search.windows.net"
SEARCH_KEY=$(az search admin-key show --service-name "$SEARCH_NAME" -g "$RESOURCE_GROUP" --query primaryKey -o tsv)
AI_ENDPOINT=$(az cognitiveservices account show --name "$AI_NAME" -g "$RESOURCE_GROUP" --query "properties.endpoint" -o tsv)
AI_KEY=$(az cognitiveservices account keys list --name "$AI_NAME" -g "$RESOURCE_GROUP" --query key1 -o tsv)

BLOCK=$(cat <<EOF
AZURE_SEARCH_ENDPOINT=${SEARCH_ENDPOINT}
AZURE_SEARCH_API_KEY=${SEARCH_KEY}
AZURE_SEARCH_INDEX_NAME=rag-course
AZURE_OPENAI_ENDPOINT=${AI_ENDPOINT%/}
AZURE_OPENAI_API_KEY=${AI_KEY}
AZURE_OPENAI_API_VERSION=2024-10-21
AZURE_OPENAI_CHAT_DEPLOYMENT=${CHAT_MODEL}
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=${EMBED_MODEL}
AZURE_OPENAI_EMBEDDING_DIMENSIONS=1536
EOF
)

echo
echo "----------------------------- .env -----------------------------"
echo "$BLOCK"
echo "----------------------------------------------------------------"
echo

if [[ -f "$ENV_FILE" ]]; then
  warn ".env already exists - not overwriting. Copy the block above manually."
else
  printf '%s\n' "$BLOCK" > "$ENV_FILE"
  info "Wrote $ENV_FILE"
fi

info "Done. Verify with: setup/00_environment_setup.ipynb"
warn "Remember to run './setup/provision.sh --destroy' when you finish the course."
