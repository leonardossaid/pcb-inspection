# PCB Inspection — Local-First AOI Pipeline with Clean AWS Transition

End-to-end **Automated Optical Inspection (AOI)** pipeline for Printed Circuit Boards (**PCBs**), engineered with a **local-first** architecture (**OpenCV + ONNX Runtime CPU + SQLite**) and decoupled protocol boundaries (`AnomalyScorer`, `InspectionStorage`) for zero-rewrite deployment to **AWS (Amazon S3 + Amazon DynamoDB + AWS Lambda Container Image)**.

---

## Key Highlights

- **Homography Alignment (`TemplateAligner`):** Aligns camera samples onto a golden reference PCB using **ORB** keypoints, Hamming k-NN matching with **Lowe's ratio test (`0.75`)**, and **RANSAC** perspective warping.
- **One-Class Anomaly Detection (`PatchCore` -> `ONNX`):** Trains on defect-free (`good/`) PCB crops with **Anomalib + PyTorch** (GPU-accelerated) and exports a single self-contained `model.onnx` artifact executed on **CPU** via `onnxruntime` (`CPUExecutionProvider`).
- **Industrial 3-Zone Triage (`PASS` / `REVIEW` / `FAIL`):** Routes clean boards automatically (`PASS`), flags borderline anomalies for operator verification (`REVIEW`), and rejects high-confidence defects (`FAIL`), persisting visual ROI evidence strictly on `REVIEW`/`FAIL`.
- **Clean Local <-> AWS Symmetry:** Swaps `LocalInspectionStorage` (**SQLite + local filesystem**) for `AwsInspectionStorage` (**DynamoDB + S3**) behind a shared `InspectionStorage` protocol—testable locally without an AWS account via **LocalStack + Docker** or an embedded HTTP AWS emulator (`moto[server]`).
- **Rigorous Zero-Leakage Evaluation:** Built-in evaluator (`src/evaluate_model.py`) computing **ROC-AUC (`0.8988`)**, **PR-AUC (`0.8253`)**, **F1 (`0.8679`)**, confusion matrices, calibrated 3-zone thresholds, and CPU latency percentiles.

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
│   ├── golden_pcb.png              # Reference golden PCB template
│   ├── raw_dataset/                # Raw PCB images + annotations (.txt or .xml)
│   ├── samples/                    # Sample boards to inspect locally
│   └── dataset/
│       ├── good/                   # Defect-free 256x256 crops (PatchCore training)
│       └── bad/                    # Defective 256x256 crops (validation)
├── docs/
│   └── assets/                     # Evaluation charts (ROC/PR, triage, predictions)
├── infra/
│   └── cloudformation.yaml         # Serverless stack (S3 + DynamoDB + IAM + Lambda Image)
├── outputs/
│   ├── evaluation/                 # Generated metrics.json, predictions.csv, and plots
│   ├── evidences/                  # Saved ROI crops flagged as REVIEW or FAIL
│   └── model/                      # Exported self-contained PatchCore ONNX model (model.onnx)
├── scripts/
│   ├── prepare_dataset.py          # CLI to slice annotated PCB datasets (TXT / Pascal VOC XML)
│   └── simulate_aws_local.py       # End-to-end AWS simulation (LocalStack or embedded HTTP)
├── src/
│   ├── __init__.py
│   ├── config.py                   # Pydantic schemas (RoiSpec, LocalInspectionConfig, AwsInspectionConfig)
│   ├── alignment.py                # ORB + RANSAC homography alignment (TemplateAligner)
│   ├── roi.py                      # Safe border-clamped ROI extraction and threshold classification
│   ├── scorer.py                   # HeuristicAnomalyScorer and OnnxAnomalyScorer (CPUExecutionProvider)
│   ├── storage_local.py            # Local persistence adapter (SQLite + filesystem evidences)
│   ├── storage_aws.py              # AWS persistence adapter (Amazon S3 + Amazon DynamoDB)
│   ├── train_patchcore.py          # Anomalib PatchCore training & self-contained ExportType.ONNX export
│   ├── evaluate_model.py           # ROC-AUC, PR-AUC, 3-zone triage, threshold calibration & CPU benchmark
│   ├── run_local.py                # Local batch inspection runner
│   └── lambda_handler.py           # AWS Lambda entrypoint for S3 ObjectCreated events
├── tests/
│   ├── test_pipeline.py            # Unit & integration tests for vision, dataset, and local storage
│   ├── test_evaluation.py          # Unit tests for ROC/PR curves, threshold calibration, and triage
│   └── test_aws.py                 # Offline unit tests for S3, DynamoDB, and Lambda handler
├── Dockerfile                      # Production AWS Lambda Python 3.12 container image
├── docker-compose.yml              # LocalStack (S3 + DynamoDB) + Lambda Runtime Interface Emulator
└── pyproject.toml
```

---

## Installation (Windows / PowerShell)

```powershell
cd pcb-inspection
uv venv --python 3.12 .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

# 1. Core runtime dependencies (OpenCV, ONNX Runtime CPU, Pydantic, SQLite, Pytest)
uv pip install -e .

# 2. Optional — PatchCore training & ONNX export (Anomalib + PyTorch + ONNX)
uv pip install -e ".[train]"

# (Optional NVIDIA GPU acceleration for faster PatchCore coreset fitting):
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 --reinstall-package torch --reinstall-package torchvision

# 3. Optional — AWS cloud integration (boto3 for S3 & DynamoDB)
uv pip install -e ".[aws]"

# 4. Optional — Local HTTP AWS emulator without Docker (boto3 + Moto server)
uv pip install -e ".[aws-sim]"
```

---

## End-to-End Workflow

### 1. Prepare Dataset (`scripts/prepare_dataset.py`)
Slices raw PCB images from `data/raw_dataset/` paired with **TXT** (`x1 y1 x2 y2 ...`, e.g., **DeepPCB**) or **Pascal VOC XML** (`xmin/ymin/xmax/ymax`) defect boxes into `256x256` crops under `data/dataset/good` and `data/dataset/bad` (discarding partial defect boundary slivers so `good/` remains 100% defect-free):

```powershell
python scripts/prepare_dataset.py `
  --raw-dir data/raw_dataset `
  --output-dir data/dataset `
  --patch-size 256 `
  --stride 64 `
  --format auto
```

### 2. Train PatchCore & Export Self-Contained ONNX (`src/train_patchcore.py`)
Fits an Anomalib `Patchcore` memory bank on `data/dataset/good` and exports a single self-contained ONNX file (with external tensor weights inlined and ImageNet preprocessing aligned to `OnnxAnomalyScorer`) at `outputs/model/model.onnx`:

```powershell
# Fast lightweight CPU model (resnet18):
python -m src.train_patchcore `
  --dataset-dir data/dataset `
  --output-dir outputs/model `
  --backbone resnet18 `
  --image-size 256

# High-accuracy SKU-focused model trained on GPU -> deployed on CPU ONNX:
python -m src.train_patchcore `
  --dataset-dir data/dataset `
  --output-dir outputs/model `
  --backbone wide_resnet50_2 `
  --layers layer2 layer3 `
  --coreset-sampling-ratio 0.012 `
  --normal-split-ratio 0.05 `
  --train-batch-size 32 `
  --accelerator gpu
```

### 3. Evaluate Model & Calibrate Thresholds (`src/evaluate_model.py`)
Runs quantitative evaluation over a held-out test set (`<dataset_dir>/good` and `<dataset_dir>/bad`), exporting `metrics.json`, `predictions.csv`, and visual diagnostics to `outputs/evaluation/`:

```powershell
python -m src.evaluate_model `
  --dataset-dir data/dataset_test `
  --model-path outputs/model/model.onnx `
  --output-dir outputs/evaluation
```

### 4. Run Local Inspection (`src/run_local.py`)
Aligns and inspects all PCB images in `data/samples/` against `data/golden_pcb.png`. Automatically selects `OnnxAnomalyScorer` when `outputs/model/model.onnx` exists, or falls back to `HeuristicAnomalyScorer`:

```powershell
# Generate 3 synthetic demo boards (PASS, REVIEW, and FAIL) and run inspection:
python -m src.run_local --generate-demo-samples

# Inspect existing PCB images inside data/samples/:
python -m src.run_local
```

Local outputs:
- **SQLite database:** `outputs/inspections.db` (`inspections` table storing `board_serial`, `aligned_ok`, `overall_status`, `max_score`, `scorer_type`, `roi_results_json`, and UTC `created_at`).
- **Evidence crops:** `outputs/evidences/<board_serial>/<roi_name>_<status>.png` saved strictly when status is `REVIEW` or `FAIL`.

---

## Model Evaluation & Ablation Benchmarks (DeepPCB)

All experiments below were evaluated on the **exact same zero-leakage held-out test split** (`300 patches`: `150 good` + `150 bad` extracted from **82 unseen DeepPCB boards**, with `0%` board overlap against training) running purely on **CPU (`ONNX Runtime CPUExecutionProvider`)**:

| Experiment | Backbone | Train `good` Patches | ROC-AUC | PR-AUC | Best F1 | Accuracy | Specificity @ F1 | CPU Latency (P50) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Heuristic Baseline** | — | — | `0.7429` | `0.6990` | `0.7684` | `70.7%` | `44.0%` | `0.26 ms` |
| **PatchCore v1 (Smoke)** | `resnet18` | `60` (23 boards) | `0.7912` | `0.6991` | `0.7882` | `73.7%` | `49.3%` | `24.3 ms` |
| **PatchCore v2 (SKU Split)** | `resnet18` | `292` (`stride=256`) | `0.8590` | `0.7780` | `0.8276` | `80.0%` | `64.0%` | `37.2 ms` |
| **PatchCore v3 (6 Mixed SKUs)** | `resnet34` | `1,539` (6 PCB groups) | `0.8375` | `0.7871` | `0.8069` | `77.7%` | `62.0%` | `54.0 ms` |
| **PatchCore v4 (Dense SKU-Focused)** | **`wide_resnet50_2`** | **`785` (`stride=64`)** | **`0.8988`** | **`0.8253`** | **`0.8679`** | **`86.0%`** | **`80.0%`** | **`113.8 ms`** |

### 3-Zone Industrial AOI Triage (`PatchCore v4`)

| Operating Profile | Thresholds (`Review` / `Fail`) | Defective PCBs Captured (`REVIEW + FAIL`) | Defective Auto-`FAIL` | Defect Escapes (`Bad -> PASS`) | Good Auto-`PASS` | Good Sent to `REVIEW` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-Escape Gate (Default)** | `0.35` / `0.65` | **`100.0%` (`150/150`)** | `67.3%` (`101/150`) | **`0.0%` (`0/150`)** | `40.7%` (`61/150`) | `48.7%` (`73/150`) |
| **Calibrated Production Gate** | `0.530` / `0.621` | **`97.3%` (`146/150`)** | **`85.3%` (`128/150`)** | **`2.7%` (`4/150`)** | **`66.7%` (`100/150`)** | **`18.7%` (`28/150`)** |

### Diagnostic Visualizations

![ROC, PR, and Anomaly Score Distribution](docs/assets/evaluation_curves.png)

![Confusion Matrix and 3-Zone AOI Triage](docs/assets/triage_and_confusion.png)

![Held-Out Test Set Sample Predictions](docs/assets/sample_predictions.png)

---

## AWS Cloud Deployment & Local Simulation

The exact same vision pipeline runs inside an **AWS Lambda (Container Image)** function or **ECS / AWS IoT Greengrass** service triggered by `s3:ObjectCreated:*` events.

### Option A — Simulate AWS Locally (No AWS Account Required)

#### 1. Instant Python HTTP AWS Emulator (No Docker Daemon Needed)
Spins up an in-process HTTP S3 + DynamoDB server (`moto[server]`) and invokes `src.lambda_handler.handler` over real `boto3` HTTP endpoints:

```powershell
uv pip install -e ".[aws-sim]"

# Run full S3 -> Lambda -> DynamoDB + S3 Evidences simulation:
python scripts/simulate_aws_local.py --embedded

# Also upload outputs/model/model.onnx to S3 and run OnnxAnomalyScorer inside Lambda:
python scripts/simulate_aws_local.py --embedded --upload-onnx
```

#### 2. Full Container Simulation (Docker Desktop + LocalStack + Lambda RIE)
Spins up **LocalStack** (`S3` + `DynamoDB` on `localhost:4566`) alongside the production **`Dockerfile`** (`public.ecr.aws/lambda/python:3.12` on `localhost:9000`):

```powershell
# 1. Start LocalStack and build the AWS Lambda container
docker compose up -d --build

# 2. Provision buckets & DynamoDB, upload boards, trigger Lambda via S3 events, and verify outputs
python scripts/simulate_aws_local.py

# 3. Inspect live LocalStack endpoints in your browser:
#    Health JSON : http://localhost:4566/_localstack/health
#    Evidences   : http://localhost:4566/pcb-inspection-evidences
#    Golden PCB  : http://localhost:4566/pcb-inspection-assets/reference/golden_pcb.png

# 4. Manual POST invocation against the Lambda Runtime Interface Emulator:
Invoke-RestMethod -Method Post `
  -Uri "http://localhost:9000/2015-03-31/functions/function/invocations" `
  -ContentType "application/json" `
  -Body '{"bucket":"pcb-inspection-incoming","key":"incoming/PCB_DEMO_003_FAIL.png"}'

# 5. Tear down containers when finished
docker compose down
```

### Option B — Deploy to a Real AWS Account (ECR + CloudFormation)

1. Build and push `Dockerfile` to **Amazon ECR** (`docker build -t pcb-inspection .` -> `docker push <account>.dkr.ecr.<region>.amazonaws.com/pcb-inspection:latest`).
2. Deploy the serverless stack in `infra/cloudformation.yaml`:
   ```powershell
   aws cloudformation deploy `
     --template-file infra/cloudformation.yaml `
     --stack-name pcb-inspection-stack `
     --capabilities CAPABILITY_IAM `
     --parameter-overrides LambdaImageUri=<account>.dkr.ecr.<region>.amazonaws.com/pcb-inspection:latest
   ```
3. Upload `data/golden_pcb.png` (`reference/golden_pcb.png`) and `outputs/model/model.onnx` (`models/patchcore/model.onnx`) to the created assets bucket, then upload PCB photos to the incoming bucket to trigger inspection automatically.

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

## Automated Tests

```powershell
pytest -v
```

Covers **18 unit and integration tests** across:
- `tests/test_pipeline.py`: ORB + RANSAC alignment, border-clamped ROI extraction, threshold classification, `HeuristicAnomalyScorer` & `OnnxAnomalyScorer` NCHW preprocessing, SQLite + evidence storage, and TXT/XML dataset slicing.
- `tests/test_evaluation.py`: ROC-AUC, PR-AUC, optimal F1 & high-recall threshold calibration, 3-zone triage rates, and report artifact generation.
- `tests/test_aws.py`: S3 PNG evidence upload, DynamoDB `Decimal` serialization, custom LocalStack endpoint config, and Lambda `s3:ObjectCreated` event execution.
