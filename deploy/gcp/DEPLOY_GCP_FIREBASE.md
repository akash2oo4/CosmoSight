# CosmoSight Deployment Guide: Google Cloud Run + Firebase App Hosting

> Status: **Prepared only (not deployed yet).** Everything is pre-wired for a late-January launch using a Google AI Pro **\$10/month GCP credit**.

## 1. Architecture & Credit-Safe Cost Estimate

| Component | Service | Scaling & Compute | Free Tier / Credit Estimate (Portfolio Traffic) |
| :--- | :--- | :--- | :--- |
| **Backend API** (`backend/`) | Google Cloud Run | `2 vCPU`, `1 GiB RAM`, `min=0`, `max=1`, `--cpu-throttling` (request-based billing), `--cpu-boost` | Free tier: 2M requests, 180k vCPU-s, 360k GiB-s / month. Typical portfolio traffic: **\$0.00 to \$1.00 / mo**. |
| **Container Image** (`229 MiB` artifacts + Python 3.12) | Artifact Registry | 1 tagged image (`us-central1`) | Free tier: 0.5 GB storage / month. Set a cleanup policy to keep only the latest 1 to 2 tags: **\$0.00 to \$0.20 / mo**. |
| **Frontend Web App** (`frontend/`) | Firebase App Hosting (Blaze plan) | `1 vCPU`, `512 MiB RAM`, `minInstances=0`, `maxInstances=2` ([apphosting.yaml](../../frontend/apphosting.yaml)) | Scale-to-zero SSR/static hosting (`/` serves `landing.html`, `/app/*` runs Next.js 15). Typical portfolio traffic: **\$0.00 to \$1.00 / mo**. |
| **Optional Artifact Bucket** (only if deploying from Git CI instead of local laptop) | Cloud Storage Standard | `229 MiB` private bucket | Free tier: 5 GB in `us-central1` / month: **\$0.00 / mo**. |

**Estimated total:** roughly **\$0 to \$2 / month** for portfolio/resume demos, leaving large headroom inside the **\$10/month** credit.

## 2. One-Time Guardrails Before First Deploy (Billing & Alerts)

1. In Google Cloud Console, select your Firebase/GCP project (Blaze plan is required for Cloud Run & Firebase App Hosting).
2. Confirm your **\$10/month Google AI Pro developer credit** appears under **Billing -> Credits**.
3. Create a **Budget Alert** under **Billing -> Budgets & alerts**:
   - Monthly budget amount: **\$10**
   - Email threshold rules: **50% (\$5)**, **80% (\$8)**, and **100% (\$10)**.
4. Enable required APIs (once, in Console or via `gcloud services enable` after confirming):
   - Cloud Run Admin API (`run.googleapis.com`)
   - Cloud Build API (`cloudbuild.googleapis.com`)
   - Artifact Registry API (`artifactregistry.googleapis.com`)
   - Firebase App Hosting API (`firebaseapphosting.googleapis.com`)
   - Secret Manager API (`secretmanager.googleapis.com`)

## 3. Deploy Backend to Cloud Run (`deploy_backend_cloudrun.sh`)

> Note: Docker is **not** needed locally. `gcloud builds submit` uploads the compact context defined in [.dockerignore](../../.dockerignore) and builds [backend/Dockerfile](../../backend/Dockerfile) remotely via [backend/cloudbuild.yaml](../../backend/cloudbuild.yaml).

### Path A — Deploy directly from local laptop artifacts (simplest, zero extra bucket)

First preview every command safely:

```bash
chmod +x deploy/gcp/deploy_backend_cloudrun.sh
./deploy/gcp/deploy_backend_cloudrun.sh \
  --project <YOUR_GCP_PROJECT_ID> \
  --region us-central1 \
  --artifact-source local \
  --dry-run
```

When ready to launch:

```bash
./deploy/gcp/deploy_backend_cloudrun.sh \
  --project <YOUR_GCP_PROJECT_ID> \
  --region us-central1 \
  --artifact-source local
```

Copy the printed `https://cosmosight-api-XXXX.run.app` URL.

### Path B — Git-only builds using Google Cloud Storage (optional)

If you want CI/CD builds without uploading `229 MiB` from your laptop each time:

1. Create a bucket (one-time) and upload your verified local artifacts:

```bash
gcloud storage buckets create gs://<YOUR_ARTIFACT_BUCKET> \
  --project=<YOUR_GCP_PROJECT_ID> \
  --location=us-central1 \
  --uniform-bucket-level-access \
  --quiet

gcloud storage cp --recursive data_artifacts/* \
  gs://<YOUR_ARTIFACT_BUCKET>/cosmosight-artifacts/v1.0.0/ \
  --quiet
```

2. Run the deploy script with `--artifact-source gcs --gcs-bucket <YOUR_ARTIFACT_BUCKET>`. Cloud Build automatically fetches and SHA256-verifies all 15 files using [scripts/hydrate_artifacts.py](../../scripts/hydrate_artifacts.py).

## 4. Deploy Frontend to Firebase App Hosting

1. Copy `.firebaserc.example` to `.firebaserc` (keep `.firebaserc` out of git if private) and insert your Firebase/GCP project ID:

```bash
cp .firebaserc.example .firebaserc
```

2. Edit [frontend/apphosting.yaml](../../frontend/apphosting.yaml) and replace `https://<YOUR_CLOUD_RUN_BACKEND_URL>` with your live Cloud Run URL (no trailing slash).

3. Deploy from the repository root (`firebase.json` already sets `"rootDir": "frontend"`):

```bash
npx -y firebase-tools@latest login
npx -y firebase-tools@latest deploy
```

4. Wait for Firebase App Hosting to print your `https://<backend-id>--<project-id>.<region>.hosted.app` URL. [backend/config.py](../../backend/config.py) already allows `*.hosted.app`, `*.web.app`, `*.firebaseapp.com`, and `*.run.app` origins via `cors_origin_regex`.

## 5. Post-Deploy Smoke Tests

```bash
API="https://<YOUR_CLOUD_RUN_BACKEND_URL>"
WEB="https://<YOUR_FIREBASE_HOSTED_APP_URL>"

# 1. Strict health check (confirms all 6 ONNX models + 5 Parquets + 2 NPYs + metrics JSON)
curl -sf "${API}/health?strict=true"

# 2. CORS preflight from Firebase App Hosting origin
curl -si -X OPTIONS "${API}/api/sky/field" \
  -H "Origin: ${WEB}" \
  -H "Access-Control-Request-Method: GET" | head -n 20

# 3. Verify live research metrics & landing page
curl -sf "${API}/api/research/benchmarks" | head -c 300
curl -sI "${WEB}/" | head -n 10
```

## 6. Clean Teardown / Cost Stop (Anytime)

If you ever want to pause hosting completely:

```bash
gcloud run services delete cosmosight-api --region=us-central1 --project=<YOUR_GCP_PROJECT_ID> --quiet
npx -y firebase-tools@latest apphosting:backends:delete cosmosight-web
```
