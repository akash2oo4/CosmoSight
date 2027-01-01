#!/usr/bin/env bash
# Deploy CosmoSight FastAPI + ONNX Runtime CPU backend to Google Cloud Run.
# Prepared for late-January launch using monthly GCP credits.
# Does NOT run automatically; pass --project <ID> and optional --dry-run to preview.

set -euo pipefail

PROJECT_ID=""
REGION="us-central1"
SERVICE="cosmosight-api"
REPO="cosmosight"
ARTIFACT_SOURCE="local"
GCS_BUCKET=""
GCS_PREFIX="cosmosight-artifacts/v1.0.0"
HF_REPO=""
ARTIFACT_REV="v1.0.0"
FRONTEND_ORIGIN=""
TAG="v1-$(date -u +%Y%m%d%H%M%S)"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: deploy_backend_cloudrun.sh --project <GCP_PROJECT_ID> [options]

Options:
  --project <id>              Target GCP project ID (required)
  --region <region>           Cloud Run & Artifact Registry region (default: us-central1)
  --service <name>            Cloud Run service name (default: cosmosight-api)
  --repo <name>               Artifact Registry Docker repo name (default: cosmosight)
  --artifact-source <mode>    local | gcs | hf (default: local)
  --gcs-bucket <bucket>       GCS bucket name when --artifact-source gcs
  --gcs-prefix <prefix>       GCS prefix (default: cosmosight-artifacts/v1.0.0)
  --hf-repo <user/dataset>    Hugging Face Dataset repo when --artifact-source hf
  --artifact-rev <rev>        Artifact revision/tag (default: v1.0.0)
  --frontend-origin <url>     Exact Firebase App Hosting origin to allow in CORS
  --tag <tag>                 Container image tag (default: timestamped)
  --dry-run                   Print exact commands without executing them
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project) PROJECT_ID="${2:-}"; shift 2 ;;
    --region) REGION="${2:-}"; shift 2 ;;
    --service) SERVICE="${2:-}"; shift 2 ;;
    --repo) REPO="${2:-}"; shift 2 ;;
    --artifact-source) ARTIFACT_SOURCE="${2:-}"; shift 2 ;;
    --gcs-bucket) GCS_BUCKET="${2:-}"; shift 2 ;;
    --gcs-prefix) GCS_PREFIX="${2:-}"; shift 2 ;;
    --hf-repo) HF_REPO="${2:-}"; shift 2 ;;
    --artifact-rev) ARTIFACT_REV="${2:-}"; shift 2 ;;
    --frontend-origin) FRONTEND_ORIGIN="${2:-}"; shift 2 ;;
    --tag) TAG="${2:-}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown flag: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "$PROJECT_ID" ]]; then
  echo "Error: --project <GCP_PROJECT_ID> is required." >&2
  usage
  exit 1
fi

case "$ARTIFACT_SOURCE" in
  local) ;;
  gcs)
    if [[ -z "$GCS_BUCKET" ]]; then
      echo "Error: --gcs-bucket is required when --artifact-source gcs." >&2
      exit 1
    fi
    ;;
  hf)
    if [[ -z "$HF_REPO" ]]; then
      echo "Error: --hf-repo is required when --artifact-source hf." >&2
      exit 1
    fi
    ;;
  *)
    echo "Error: invalid --artifact-source '$ARTIFACT_SOURCE' (use local, gcs, or hf)." >&2
    exit 1
    ;;
esac

IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${SERVICE}:${TAG}"
CORS_ORIGINS="http://localhost:3000,http://127.0.0.1:3000"
if [[ -n "$FRONTEND_ORIGIN" ]]; then
  CORS_ORIGINS="${CORS_ORIGINS},${FRONTEND_ORIGIN%/}"
fi
ENV_VARS="^@^COSMOSIGHT_ORT_THREADS=2@OMP_NUM_THREADS=2@OPENBLAS_NUM_THREADS=1@MKL_NUM_THREADS=1@COSMOSIGHT_DUCKDB_MEM_MB=128@COSMOSIGHT_RSS_LIMIT_MB=512@COSMOSIGHT_CORS_ORIGINS=${CORS_ORIGINS}"

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run] '
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

echo "Deploying CosmoSight backend image: ${IMAGE}"
echo "Artifact source: ${ARTIFACT_SOURCE} | Project: ${PROJECT_ID} | Region: ${REGION}"

if [[ "$ARTIFACT_SOURCE" == "local" && "$DRY_RUN" -eq 0 ]]; then
  python3 scripts/hydrate_artifacts.py --verify-only
fi

echo ""
echo "Step 1/3: Ensure Artifact Registry Docker repository exists"
if [[ "$DRY_RUN" -eq 1 ]]; then
  run_cmd gcloud artifacts repositories create "$REPO" \
    --repository-format=docker \
    --location="$REGION" \
    --project="$PROJECT_ID" \
    --description="CosmoSight Cloud Run container images" \
    --quiet
else
  if ! gcloud artifacts repositories describe "$REPO" --location="$REGION" --project="$PROJECT_ID" >/dev/null 2>&1; then
    run_cmd gcloud artifacts repositories create "$REPO" \
      --repository-format=docker \
      --location="$REGION" \
      --project="$PROJECT_ID" \
      --description="CosmoSight Cloud Run container images" \
      --quiet
  fi
fi

echo ""
echo "Step 2/3: Build and push image remotely via Cloud Build"
run_cmd gcloud builds submit \
  --config=backend/cloudbuild.yaml \
  --project="$PROJECT_ID" \
  --region="$REGION" \
  --substitutions="_IMAGE=${IMAGE},_ARTIFACT_SOURCE=${ARTIFACT_SOURCE},_GCS_BUCKET=${GCS_BUCKET},_GCS_PREFIX=${GCS_PREFIX},_HF_REPO=${HF_REPO},_ARTIFACT_REV=${ARTIFACT_REV}" \
  --quiet

echo ""
echo "Step 3/3: Deploy scale-to-zero Cloud Run service (credit-safe limits)"
run_cmd gcloud run deploy "$SERVICE" \
  --image="$IMAGE" \
  --project="$PROJECT_ID" \
  --region="$REGION" \
  --port=8080 \
  --cpu=2 \
  --memory=1Gi \
  --min-instances=0 \
  --max-instances=1 \
  --concurrency=20 \
  --timeout=60 \
  --cpu-throttling \
  --cpu-boost \
  --allow-unauthenticated \
  --set-env-vars="$ENV_VARS" \
  --quiet

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo ""
  echo "Dry run complete. Re-run without --dry-run when ready to deploy."
  exit 0
fi

SERVICE_URL="$(gcloud run services describe "$SERVICE" --project="$PROJECT_ID" --region="$REGION" --format='value(status.url)' --quiet)"
echo ""
echo "Cloud Run backend live at: ${SERVICE_URL}"
echo "Next: update NEXT_PUBLIC_API_URL in frontend/apphosting.yaml to '${SERVICE_URL}' and run:"
echo "  npx -y firebase-tools@latest deploy"
