# PCB Inspection — Local-First AOI Pipeline com Transição para AWS

Pipeline de **Inspeção Óptica Automatizada (AOI)** para placas de circuito impresso (**PCB**), projetado com arquitetura **local-first** (execução em CPU via **OpenCV + ONNX Runtime + SQLite**) e fronteiras desacopladas para migração direta para **AWS (Amazon S3 + DynamoDB + AWS Lambda / ECS / IoT Greengrass)**.

---

## Arquitetura

```mermaid
flowchart LR
    subgraph VisionCore["Núcleo de Visão (Compartilhado Local & AWS)"]
        A["TemplateAligner (ORB + Lowe 0.75 + RANSAC)"] --> B["extract_rois (Clamping Seguro)"]
        B --> C["AnomalyScorer (PatchCore ONNX / Heurístico)"]
        C --> D["classify_score & Consolidação (FAIL > REVIEW > PASS)"]
    end

    subgraph Local["Modo Local (src/run_local.py)"]
        L1["data/samples/ + data/golden_pcb.png"] --> A
        D --> L2["LocalInspectionStorage"]
        L2 --> L3["SQLite (outputs/inspections.db)"]
        L2 --> L4["Evidências PNG (outputs/evidences/<serial>/)"]
    end

    subgraph Cloud["Modo AWS (src/lambda_handler.py)"]
        W1["S3 ObjectCreated Event"] --> A
        D --> W2["AwsInspectionStorage"]
        W2 --> W3["Amazon DynamoDB (pcb-inspections)"]
        W2 --> W4["Amazon S3 (s3://evidences/<serial>/)"]
    end
```

---

## Estrutura de Pastas

```text
pcb-inspection/
├── data/
│   ├── golden_pcb.png          # Placa de referência (template golden)
│   ├── raw_dataset/            # Imagens brutas + anotações (.txt ou .xml)
│   ├── samples/                # Placas a inspecionar localmente
│   └── dataset/
│       ├── good/               # Recortes 256x256 sem defeito (treino PatchCore)
│       └── bad/                # Recortes 256x256 com defeito (validação)
├── outputs/
│   ├── evidences/              # Recortes salvos quando ROI = REVIEW ou FAIL
│   └── model/                  # Modelo PatchCore exportado (model.onnx)
├── scripts/
│   └── prepare_dataset.py      # CLI para fatiar datasets anotados (TXT / Pascal VOC XML)
├── src/
│   ├── __init__.py
│   ├── config.py               # Modelos Pydantic (RoiSpec, LocalInspectionConfig, AwsInspectionConfig)
│   ├── alignment.py            # Alinhamento homográfico ORB + RANSAC
│   ├── roi.py                  # Extração segura de ROIs e classificação por limiares
│   ├── scorer.py               # HeuristicAnomalyScorer e OnnxAnomalyScorer (CPUExecutionProvider)
│   ├── storage_local.py        # Persistência local (SQLite + sistema de arquivos)
│   ├── storage_aws.py          # Persistência AWS (Amazon S3 + Amazon DynamoDB)
│   ├── train_patchcore.py      # Treino Anomalib PatchCore + exportação ExportType.ONNX
│   ├── run_local.py            # Orquestrador local de inspeção
│   └── lambda_handler.py       # Handler AWS Lambda para eventos S3 ObjectCreated
├── tests/
│   ├── test_pipeline.py        # Testes unitários e de integração locais
│   └── test_aws.py             # Testes offline para S3, DynamoDB e Lambda handler
└── pyproject.toml
```

---

## Instalação (Windows / PowerShell)

```powershell
cd pcb-inspection
uv venv --python 3.12 .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

# Dependências principais (inferência ONNX em CPU, OpenCV, Pydantic, SQLite, Pytest)
uv pip install -e .

# Opcional — Treinamento PatchCore (Anomalib + PyTorch + ONNX exporter)
uv pip install -e ".[train]"

# Opcional — Integração AWS (boto3 para S3 e DynamoDB)
uv pip install -e ".[aws]"
```

---

## Como Executar

### 1. Preparar o Dataset (`scripts/prepare_dataset.py`)
Lê imagens em `data/raw_dataset/` acompanhadas de anotações **TXT** (`x1 y1 x2 y2 ...`, ex.: **DeepPCB**) ou **XML** (**Pascal VOC** `xmin/ymin/xmax/ymax`) e gera recortes `256x256` em `data/dataset/good` e `data/dataset/bad`:

```powershell
python scripts/prepare_dataset.py `
  --raw-dir data/raw_dataset `
  --output-dir data/dataset `
  --patch-size 256 `
  --format auto
```

### 2. Treinar o PatchCore e Exportar para ONNX (`src/train_patchcore.py`)
Treina o modelo `Patchcore` usando `anomalib.data.Folder` e `anomalib.engine.Engine` e exporta o artefato `outputs/model/model.onnx`:

```powershell
python -m src.train_patchcore `
  --dataset-dir data/dataset `
  --output-dir outputs/model `
  --backbone resnet18 `
  --image-size 256
```

### 3. Executar a Inspeção Local (`src/run_local.py`)
Compara todas as placas em `data/samples/` contra `data/golden_pcb.png`. Usa automaticamente `OnnxAnomalyScorer` quando `outputs/model/model.onnx` existe (ou cai para `HeuristicAnomalyScorer` caso contrário):

```powershell
# Gerar 3 amostras sintéticas (PASS, REVIEW e FAIL) e rodar o pipeline:
python -m src.run_local --generate-demo-samples

# Rodar apenas sobre imagens reais colocadas em data/samples/:
python -m src.run_local
```

Resultados gerados:
- **SQLite:** `outputs/inspections.db` (tabela `inspections` com status consolidado, score máximo e JSON por ROI).
- **Evidências visuais:** `outputs/evidences/<board_serial>/<roi_name>_<status>.png` salvas apenas para ROIs classificadas como `REVIEW` ou `FAIL`.

---

## Transição para AWS (`src/storage_aws.py` & `src/lambda_handler.py`)

O mesmo núcleo de visão computacional roda em uma função **AWS Lambda (Container Image)** ou tarefa **ECS / AWS IoT Greengrass** acionada por eventos `s3:ObjectCreated:*`.

### Variáveis de Ambiente Suportadas (`AwsInspectionConfig.from_env()`)

| Variável | Padrão | Descrição |
| :--- | :--- | :--- |
| `AWS_REGION` | `us-east-1` | Região AWS |
| `PCB_ASSETS_BUCKET` | `pcb-inspection-assets` | Bucket S3 com template golden e `model.onnx` |
| `PCB_GOLDEN_S3_KEY` | `reference/golden_pcb.png` | Chave S3 da imagem de referência |
| `PCB_ONNX_S3_KEY` | `models/patchcore/model.onnx` | Chave S3 do modelo ONNX |
| `PCB_EVIDENCES_BUCKET` | `pcb-inspection-evidences` | Bucket S3 para recortes `REVIEW`/`FAIL` |
| `PCB_EVIDENCES_PREFIX` | `evidences` | Prefixo S3 das evidências |
| `PCB_DYNAMODB_TABLE` | `pcb-inspections` | Tabela DynamoDB (`PK: board_serial`, `SK: inspection_id`) |

---

## Testes Automatizados

```powershell
pytest -v
```
