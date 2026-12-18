# PCB Inspection — Local-First AOI Pipeline with Clean AWS Transition

Automated Optical Inspection (**AOI**) pipeline for Printed Circuit Boards (**PCBs**), built with a **local-first** architecture (**OpenCV + ONNX Runtime CPU + SQLite**) and decoupled storage/inference boundaries for seamless deployment to **AWS (Amazon S3 + Amazon DynamoDB + AWS Lambda / ECS / IoT Greengrass)**.

---

## Architecture

```mermaid
flowchart LR
    subgraph VisionCore["Shared Vision Core (Local & AWS)"]
        A["TemplateAligner (ORB + Lowe 0.75 + RANSAC)"] --> B["extract_rois (Safe Border Clamping)"]
        B --> C["AnomalyScorer (PatchCore ONNX / Heuristic)"]
        C --> D["classify_score & Consolidation (FAIL > REVIEW > PASS)"]
    end

    subgraph Local["Local Mode (src/run_local.py)"]
        L1["data/samples/ + data/golden_pcb.png"] --> A
        D --> L2["LocalInspectionStorage"]
        L2 --> L3["SQLite (outputs/inspections.db)"]
        L2 --> L4["PNG Evidences (outputs/evidences/<serial>/)"]
    end

    subgraph Cloud["AWS Mode (src/lambda_handler.py)"]
        W1["S3 ObjectCreated Event"] --> A
        D --> W2["AwsInspectionStorage"]
        W2 --> W3["Amazon DynamoDB (pcb-inspections)"]
        W2 --> W4["Amazon S3 (s3://evidences/<serial>/)"]
    end
```

---

## Project Structure

```text
pcb-inspection/
├── data/
│   ├── golden_pcb.png          # Reference golden PCB template
│   ├── raw_dataset/            # Raw PCB images + annotations (.txt or .xml)
│   ├── samples/                # Sample boards to inspect locally
│   └── dataset/
│       ├── good/               # Defect-free 256x256 crops (PatchCore training)
│       └── bad/                # Defective 256x256 crops (validation)
├── outputs/
│   ├── evidences/              # Saved ROI crops flagged as REVIEW or FAIL
│   └── model/                  # Exported self-contained PatchCore ONNX model (model.onnx)
├── infra/
│   └── cloudformation.yaml     # Serverless stack (S3 + DynamoDB + IAM + Lambda Image)
├── scripts/
│   ├── prepare_dataset.py      # CLI to slice annotated PCB datasets (TXT / Pascal VOC XML)
│   └── simulate_aws_local.py   # End-to-end AWS simulation on LocalStack + Lambda container
├── src/
│   ├── __init__.py
│   ├── config.py               # Pydantic schemas (RoiSpec, LocalInspectionConfig, AwsInspectionConfig)
│   ├── alignment.py            # ORB + RANSAC homography alignment (TemplateAligner)
│   ├── roi.py                  # Safe border-clamped ROI extraction and threshold classification
│   ├── scorer.py               # HeuristicAnomalyScorer and OnnxAnomalyScorer (CPUExecutionProvider)
│   ├── storage_local.py        # Local persistence adapter (SQLite + filesystem evidences)
│   ├── storage_aws.py          # AWS persistence adapter (Amazon S3 + Amazon DynamoDB)
│   ├── train_patchcore.py      # Anomalib PatchCore training & ExportType.ONNX export
│   ├── evaluate_model.py       # ROC-AUC, PR-AUC, 3-zone triage, threshold calibration & latency benchmark
│   ├── run_local.py            # Local batch inspection runner
│   └── lambda_handler.py       # AWS Lambda entrypoint for S3 ObjectCreated events
├── tests/
│   ├── test_pipeline.py        # Unit and integration tests for vision, dataset, and local storage
│   ├── test_evaluation.py      # Unit tests for ROC/PR curves, threshold calibration, and triage metrics
│   └── test_aws.py             # Offline unit tests for S3, DynamoDB, and Lambda handler
├── Dockerfile                  # Production AWS Lambda Python 3.12 container image
├── docker-compose.yml          # LocalStack (S3 + DynamoDB) + Lambda Runtime Emulator
└── pyproject.toml
```

---

## Installation

### Windows (PowerShell)

```powershell
cd pcb-inspection
uv venv --python 3.12 .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

# Core dependencies (OpenCV, ONNX Runtime CPU, Pydantic, SQLite, Pytest)
uv pip install -e .

# Optional — PatchCore training & ONNX export (Anomalib + PyTorch + ONNX)
uv pip install -e ".[train]"

# Optional — AWS cloud integration (boto3 for S3 & DynamoDB)
uv pip install -e ".[aws]"

# Optional — Local HTTP AWS emulator without Docker (boto3 + Moto server)
uv pip install -e ".[aws-sim]"
```

---

## Usage

### 1. Prepare Dataset (`scripts/prepare_dataset.py`)
Reads raw PCB images from `data/raw_dataset/` paired with either **TXT** (`x1 y1 x2 y2 ...`, e.g., **DeepPCB**) or **Pascal VOC XML** (`xmin/ymin/xmax/ymax`) bounding box annotations, slicing `256x256` crops into `data/dataset/good` and `data/dataset/bad`:

```powershell
python scripts/prepare_dataset.py `
  --raw-dir data/raw_dataset `
  --output-dir data/dataset `
  --patch-size 256 `
  --format auto
```

### 2. Train PatchCore & Export ONNX (`src/train_patchcore.py`)
Fits an Anomalib `Patchcore` model using `anomalib.data.Folder` and `anomalib.engine.Engine`, exporting a self-contained ONNX artifact to `outputs/model/model.onnx`:

```powershell
python -m src.train_patchcore `
  --dataset-dir data/dataset `
  --output-dir outputs/model `
  --backbone resnet18 `
  --image-size 256
```

### 3. Evaluate Exported ONNX Model (`src/evaluate_model.py`)
Evaluates `outputs/model/model.onnx` over a held-out dataset (`<dataset_dir>/good` and `<dataset_dir>/bad`), computing **ROC-AUC**, **PR-AUC**, **Optimal F1 & High-Recall Threshold Calibration**, **3-Zone AOI Triage (`PASS` / `REVIEW` / `FAIL`)**, and **CPU Inference Latency (`mean`, `P50`, `P95`, `patches/sec`)**, while saving charts (`evaluation_curves.png`, `triage_and_confusion.png`, `sample_predictions.png`), `metrics.json`, and `predictions.csv` to `outputs/evaluation/`:

```powershell
python -m src.evaluate_model `
  --dataset-dir data/dataset_test `
  --model-path outputs/model/model.onnx `
  --output-dir outputs/evaluation
```

#### Benchmark & Ablation Results (300 Held-Out Patches — 82 Unseen DeepPCB Boards)

All runs below are evaluated on the exact same zero-leakage test set (`150 good` + `150 bad` patches from 82 held-out boards, with `0%` board overlap against training) using `OnnxAnomalyScorer` (`CPUExecutionProvider`):

| Experiment | Backbone | Train `good` Patches | ROC-AUC | PR-AUC | Best F1 | Accuracy | Specificity @ F1 | CPU Latency (P50) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Heuristic Baseline** | — | — | `0.7429` | `0.6990` | `0.7684` | `70.7%` | `44.0%` | `0.26 ms` |
| **PatchCore v1 (Smoke)** | `resnet18` | `60` (23 boards) | `0.7912` | `0.6991` | `0.7882` | `73.7%` | `49.3%` | `24.3 ms` |
| **PatchCore v2 (SKU Split)** | `resnet18` | `292` (`stride=256`) | `0.8590` | `0.7780` | `0.8276` | `80.0%` | `64.0%` | `37.2 ms` |
| **PatchCore v3 (6 Mixed SKUs)** | `resnet34` | `1,539` (6 PCB groups) | `0.8375` | `0.7871` | `0.8069` | `77.7%` | `62.0%` | `54.0 ms` |
| **PatchCore v4 (Dense SKU-Focused)** | **`wide_resnet50_2`** | **`785` (`stride=64`)** | **`0.8988`** | **`0.8253`** | **`0.8679`** | **`86.0%`** | **`80.0%`** | **`113.8 ms`** |

Key takeaways:
- **SKU-focused normal coverage wins:** Dense overlapping extraction (`stride=64`) on the target PCB family with `wide_resnet50_2` reaches **`0.8988` ROC-AUC**, **`86.0%` accuracy**, and **`100.0%` defect capture (`0` escapes)** at `review_threshold=0.35` (or **`97.3%` defect capture** with **`85.3%` auto-FAIL** and **`66.7%` auto-PASS** at calibrated thresholds `review=0.530, fail=0.621`).
- **Avoid mixing unrelated PCB designs in one k-NN memory bank:** Mixing 5 unrelated PCB families (`v3`) dilutes coreset prototypes compared to dedicating the memory bank to the target board family (`v2`/`v4`).

### 4. Run Local Inspection (`src/run_local.py`)
Aligns and inspects all board images in `data/samples/` against `data/golden_pcb.png`. Automatically uses `OnnxAnomalyScorer` when `outputs/model/model.onnx` exists, or falls back to `HeuristicAnomalyScorer` for initial smoke tests:

```powershell
# Generate 3 synthetic demo boards (PASS, REVIEW, and FAIL) and run inspection:
python -m src.run_local --generate-demo-samples

# Inspect existing PCB images inside data/samples/:
python -m src.run_local
```

Outputs:
- **SQLite database:** `outputs/inspections.db` (`inspections` table containing board serial, alignment flag, consolidated status, max anomaly score, and per-ROI JSON payload).
- **Visual evidences:** `outputs/evidences/<board_serial>/<roi_name>_<status>.png` saved strictly for ROIs classified as `REVIEW` or `FAIL`.

---

## AWS Cloud Deployment (`src/storage_aws.py` & `src/lambda_handler.py`)

The exact same vision core runs inside an **AWS Lambda (Container Image)** function or **ECS / AWS IoT Greengrass** service triggered by `s3:ObjectCreated:*` events.

### Option A — Simulate AWS Locally (No AWS Account Required)

#### 1. Instant Python HTTP AWS Emulator (No Docker Daemon Needed)
Spins up a real local HTTP S3 + DynamoDB emulator (`moto[server]`) and invokes `src.lambda_handler.handler` over `boto3` HTTP endpoints:

```powershell
uv pip install -e ".[aws-sim]"

# Run full S3 -> Lambda -> DynamoDB + S3 Evidences simulation:
python scripts/simulate_aws_local.py --embedded

# Also upload outputs/model/model.onnx to S3 and run OnnxAnomalyScorer inside Lambda:
python scripts/simulate_aws_local.py --embedded --upload-onnx
```

#### 2. Full Container Simulation (Docker Desktop + LocalStack + Lambda RIE)
Using `docker-compose.yml`, you can spin up **LocalStack** (`S3` + `DynamoDB`) alongside the production **`Dockerfile`** (`public.ecr.aws/lambda/python:3.12` with the AWS Lambda Runtime Interface Emulator):

```powershell
# 1. Make sure Docker Desktop is open, then build & start containers
docker compose up -d --build

# 2. Provision S3 buckets & DynamoDB table, upload boards, invoke Lambda container, and inspect results
python scripts/simulate_aws_local.py --upload-onnx

# 3. Stop containers when finished
docker compose down
```

### Option B — Deploy to a Real AWS Account (ECR + CloudFormation)

1. Push `Dockerfile` to an **Amazon ECR** repository (`docker build -t pcb-inspection .` → `docker push <account>.dkr.ecr.<region>.amazonaws.com/pcb-inspection:latest`).
2. Deploy the serverless stack defined in `infra/cloudformation.yaml`:
   ```powershell
   aws cloudformation deploy `
     --template-file infra/cloudformation.yaml `
     --stack-name pcb-inspection-stack `
     --capabilities CAPABILITY_IAM `
     --parameter-overrides LambdaImageUri=<account>.dkr.ecr.<region>.amazonaws.com/pcb-inspection:latest
   ```
3. Upload `data/golden_pcb.png` (to `reference/golden_pcb.png`) and `outputs/model/model.onnx` (to `models/patchcore/model.onnx`) into the created assets bucket, then drop PCB images into the incoming bucket to trigger inspection automatically.

### Environment Variables (`AwsInspectionConfig.from_env()`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AWS_REGION` | `us-east-1` | Target AWS region |
| `AWS_ENDPOINT_URL` | *(None)* | Custom AWS endpoint (e.g., `http://localstack:4566` for LocalStack) |
| `PCB_ASSETS_BUCKET` | `pcb-inspection-assets` | S3 bucket storing the golden template and `model.onnx` |
| `PCB_GOLDEN_S3_KEY` | `reference/golden_pcb.png` | S3 object key for the golden PCB image |
| `PCB_ONNX_S3_KEY` | `models/patchcore/model.onnx` | S3 object key for the exported ONNX model |
| `PCB_EVIDENCES_BUCKET` | `pcb-inspection-evidences` | S3 bucket where `REVIEW`/`FAIL` ROI crops are uploaded |
| `PCB_EVIDENCES_PREFIX` | `evidences` | Key prefix for evidence crops in S3 |
| `PCB_DYNAMODB_TABLE` | `pcb-inspections` | DynamoDB table (`PK: board_serial`, `SK: inspection_id`) |

---

## Running Tests

```powershell
pytest -v
```
