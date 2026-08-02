#!/usr/bin/env bash
#
# Provision the Azure resources for the RAG course.
#
#   ./setup/provision.sh                      # create everything, key auth
#   ./setup/provision.sh --keyless            # create everything, Entra ID + RBAC
#   ./setup/provision.sh --subscription <id>  # target a specific subscription
#   ./setup/provision.sh --print-env          # re-print the .env block
#   ./setup/provision.sh --destroy            # delete the resource group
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

# gpt-5-mini is the cheapest generally available chat model a new subscription
# can deploy. The gpt-4.x models are Deprecated on Azure: still served for
# subscriptions that already had them, closed to everyone else.
CHAT_MODEL="${CHAT_MODEL:-gpt-5-mini}"
CHAT_MODEL_VERSION="${CHAT_MODEL_VERSION:-2025-08-07}"
EMBED_MODEL="${EMBED_MODEL:-text-embedding-3-small}"
EMBED_MODEL_VERSION="${EMBED_MODEL_VERSION:-1}"
CAPACITY="${CAPACITY:-30}"   # thousands of tokens per minute

ENV_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.env"

MODE="create"
KEYLESS="false"
SUBSCRIPTION=""

# ---------------------------------------------------------------- helpers
info() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[!]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[x]\033[0m %s\n' "$*" >&2; exit 1; }

usage() { sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

# ---------------------------------------------------------------- arguments
while [[ $# -gt 0 ]]; do
  case "$1" in
    --destroy)      MODE="destroy" ;;
    --print-env)    MODE="print-env" ;;
    --keyless)      KEYLESS="true" ;;
    --subscription) [[ $# -ge 2 ]] || die "--subscription needs a value"; SUBSCRIPTION="$2"; shift ;;
    -h|--help)      usage; exit 0 ;;
    *)              die "unknown option: $1 (try --help)" ;;
  esac
  shift
done

require_az() {
  command -v az >/dev/null 2>&1 || die \
    "Azure CLI not found. Install: https://learn.microsoft.com/cli/azure/install-azure-cli"
  az account show >/dev/null 2>&1 || die "Not logged in. Run: az login"

  # Provisioning into whichever subscription happened to be current is a good
  # way to bill the wrong cost centre. Be explicit about which one we picked.
  if [[ -n "$SUBSCRIPTION" ]]; then
    az account set --subscription "$SUBSCRIPTION" \
      || die "could not select subscription '$SUBSCRIPTION'"
  fi
  SUB_NAME=$(az account show --query name -o tsv)
  SUB_ID=$(az account show --query id -o tsv)
  info "Subscription: ${SUB_NAME} (${SUB_ID})"
}

# ---------------------------------------------------------------- destroy
if [[ "$MODE" == "destroy" ]]; then
  require_az
  warn "Deleting resource group '${RESOURCE_GROUP}' and everything in it."
  read -r -p "Type the resource group name to confirm: " confirm
  [[ "$confirm" == "$RESOURCE_GROUP" ]] || die "Aborted."
  az group delete --name "$RESOURCE_GROUP" --yes --no-wait
  info "Deletion started (running in the background)."
  exit 0
fi

require_az

# ---------------------------------------------------------------- print-env
if [[ "$MODE" == "print-env" ]]; then
  SEARCH_NAME=$(az search service list -g "$RESOURCE_GROUP" --query "[0].name" -o tsv)
  AI_NAME=$(az cognitiveservices account list -g "$RESOURCE_GROUP" --query "[0].name" -o tsv)
  [[ -n "$SEARCH_NAME" && -n "$AI_NAME" ]] || die "no course resources found in '${RESOURCE_GROUP}'"
else
  info "Creating resource group '${RESOURCE_GROUP}' in ${LOCATION}"
  az group create --name "$RESOURCE_GROUP" --location "$LOCATION" --output none

  # aadOrApiKey keeps both doors open. Keyless mode simply declines to write
  # the key into .env, which is what makes the SDK fall back to Entra ID.
  # Flipping to --disable-local-auth true would close the key door entirely -
  # the right end state for production, and what Module 5 Lab 3 discusses.
  SEARCH_AUTH_ARGS=()
  if [[ "$KEYLESS" == "true" ]]; then
    SEARCH_AUTH_ARGS=(--auth-options aadOrApiKey --aad-auth-failure-mode http401WithBearerChallenge)
  fi

  info "Creating Azure AI Search service '${SEARCH_NAME}' (${SEARCH_SKU})"
  az search service create \
    --name "$SEARCH_NAME" \
    --resource-group "$RESOURCE_GROUP" \
    --location "$LOCATION" \
    --sku "$SEARCH_SKU" \
    --partition-count 1 \
    --replica-count 1 \
    "${SEARCH_AUTH_ARGS[@]}" \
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

  info "Deploying chat model '${CHAT_MODEL}' (version ${CHAT_MODEL_VERSION})"
  az cognitiveservices account deployment create \
    --name "$AI_NAME" --resource-group "$RESOURCE_GROUP" \
    --deployment-name "$CHAT_MODEL" \
    --model-name "$CHAT_MODEL" --model-version "$CHAT_MODEL_VERSION" \
    --model-format OpenAI \
    --sku-capacity "$CAPACITY" --sku-name "GlobalStandard" \
    --output none \
    || warn "Chat deployment failed. Check availability of ${CHAT_MODEL} ${CHAT_MODEL_VERSION} in ${LOCATION}:
       az cognitiveservices account list-models -n ${AI_NAME} -g ${RESOURCE_GROUP} --query \"[].{name:name,version:version}\" -o table"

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
info "Collecting endpoints"
SEARCH_ENDPOINT="https://${SEARCH_NAME}.search.windows.net"
AI_ENDPOINT=$(az cognitiveservices account show --name "$AI_NAME" -g "$RESOURCE_GROUP" \
  --query "properties.endpoint" -o tsv)

if [[ "$KEYLESS" == "true" ]]; then
  # Data-plane roles for the signed-in user. Control-plane ownership of a
  # resource does NOT grant data-plane access on either service - that
  # surprises people, and it is the point Module 5 Lab 3 makes.
  PRINCIPAL_ID=$(az ad signed-in-user show --query id -o tsv 2>/dev/null || true)
  [[ -n "$PRINCIPAL_ID" ]] || die \
    "Could not resolve the signed-in user. Keyless mode needs a user principal (not a service principal)."

  SEARCH_SCOPE="/subscriptions/${SUB_ID}/resourceGroups/${RESOURCE_GROUP}/providers/Microsoft.Search/searchServices/${SEARCH_NAME}"
  AI_SCOPE="/subscriptions/${SUB_ID}/resourceGroups/${RESOURCE_GROUP}/providers/Microsoft.CognitiveServices/accounts/${AI_NAME}"

  assign() {
    info "Granting '$1'"
    az role assignment create --assignee-object-id "$PRINCIPAL_ID" \
      --assignee-principal-type User --role "$1" --scope "$2" --output none 2>/dev/null \
      || warn "Could not assign '$1'. You may lack Owner/User Access Administrator on the scope."
  }
  assign "Search Service Contributor" "$SEARCH_SCOPE"     # create and manage indexes
  assign "Search Index Data Contributor" "$SEARCH_SCOPE"  # upload and query documents
  assign "Cognitive Services OpenAI User" "$AI_SCOPE"     # call chat and embeddings

  warn "Role assignments can take a few minutes to take effect."

  BLOCK=$(cat <<EOF
AZURE_SEARCH_ENDPOINT=${SEARCH_ENDPOINT}
AZURE_SEARCH_INDEX_NAME=rag-course
AZURE_OPENAI_ENDPOINT=${AI_ENDPOINT%/}
AZURE_OPENAI_API_VERSION=2024-10-21
AZURE_OPENAI_CHAT_DEPLOYMENT=${CHAT_MODEL}
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=${EMBED_MODEL}
AZURE_OPENAI_EMBEDDING_DIMENSIONS=1536
EOF
)
else
  SEARCH_KEY=$(az search admin-key show --service-name "$SEARCH_NAME" -g "$RESOURCE_GROUP" --query primaryKey -o tsv)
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
fi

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

if [[ "$KEYLESS" == "true" ]]; then
  info "Keyless: no keys were written. The SDK will use DefaultAzureCredential."
fi
info "Verify with: python setup/azure_smoke_test.py"
warn "Remember to run './setup/provision.sh --destroy' when you finish the course."
