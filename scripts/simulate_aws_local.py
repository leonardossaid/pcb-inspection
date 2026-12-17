"""Provision LocalStack (S3 + DynamoDB) and invoke the local AWS Lambda container end-to-end."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import tempfile
import time
import urllib.request
from contextlib import contextmanager
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import boto3
import cv2
from botocore.config import Config as BotocoreConfig
from botocore.exceptions import ClientError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.lambda_handler as lambda_mod
from src.run_local import generate_demo_samples


@contextmanager
def _embedded_aws_server(port: int = 0) -> Iterator[str]:
    """Spin up an in-process HTTP AWS emulator (S3 + DynamoDB) via Moto when Docker is closed."""
    try:
        from moto.server import ThreadedMotoServer
    except ImportError as exc:
        raise RuntimeError(
            'Moto server is not installed. Install with: uv pip install -e ".[aws-sim]"'
        ) from exc

    server = ThreadedMotoServer(ip_address="127.0.0.1", port=port, verbose=False)
    server.start()
    try:
        host, bound_port = server.get_host_and_port()
        yield f"http://{host}:{bound_port}"
    finally:
        server.stop()


def _wait_for_services(localstack_url: str, lambda_host: str, lambda_port: int, timeout_s: int = 45) -> None:
    deadline = time.time() + timeout_s
    health_url = f"{localstack_url.rstrip('/')}/_localstack/health"

    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(1)
    else:
        raise TimeoutError(f"LocalStack did not become ready at {health_url}. Run `docker compose up -d`.")

    while time.time() < deadline:
        try:
            with socket.create_connection((lambda_host, lambda_port), timeout=2):
                return
        except OSError:
            time.sleep(1)
    raise TimeoutError(f"Lambda container did not open {lambda_host}:{lambda_port}.")


def _ensure_bucket(s3_client: Any, bucket_name: str) -> None:
    try:
        s3_client.head_bucket(Bucket=bucket_name)
    except ClientError:
        s3_client.create_bucket(Bucket=bucket_name)
        print(f"[s3] Created bucket: s3://{bucket_name}")


def _ensure_dynamodb_table(ddb_client: Any, table_name: str) -> None:
    existing = ddb_client.list_tables().get("TableNames", [])
    if table_name in existing:
        return

    ddb_client.create_table(
        TableName=table_name,
        AttributeDefinitions=[
            {"AttributeName": "board_serial", "AttributeType": "S"},
            {"AttributeName": "inspection_id", "AttributeType": "S"},
        ],
        KeySchema=[
            {"AttributeName": "board_serial", "KeyType": "HASH"},
            {"AttributeName": "inspection_id", "KeyType": "RANGE"},
        ],
        BillingMode="PAY_PER_REQUEST",
    )
    waiter = ddb_client.get_waiter("table_exists")
    waiter.wait(TableName=table_name)
    print(f"[dynamodb] Created table: {table_name}")


def _invoke_lambda_rie(lambda_url: str, s3_bucket: str, s3_key: str) -> dict[str, Any]:
    s3_event = {
        "Records": [
            {
                "eventSource": "aws:s3",
                "eventName": "ObjectCreated:Put",
                "s3": {
                    "bucket": {"name": s3_bucket},
                    "object": {"key": s3_key},
                },
            }
        ]
    }
    req = urllib.request.Request(
        lambda_url,
        data=json.dumps(s3_event).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if "errorMessage" in payload:
        raise RuntimeError(f"Lambda invocation error: {payload}")
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Simulate full AWS PCB inspection pipeline locally via LocalStack + Lambda container."
    )
    parser.add_argument("--endpoint-url", default="http://localhost:4566", help="LocalStack endpoint")
    parser.add_argument(
        "--lambda-url",
        default="http://localhost:9000/2015-03-31/functions/function/invocations",
        help="Lambda Runtime Interface Emulator invocation URL",
    )
    parser.add_argument(
        "--upload-onnx",
        action="store_true",
        help="Upload outputs/model/model.onnx to S3 so Lambda uses OnnxAnomalyScorer",
    )
    parser.add_argument(
        "--golden",
        type=Path,
        default=PROJECT_ROOT / "data" / "golden_pcb.png",
        help="Local golden reference image to upload to S3",
    )
    parser.add_argument(
        "--embedded",
        action="store_true",
        help="Run using an embedded local HTTP AWS emulator (S3 + DynamoDB + Lambda handler) without Docker",
    )
    return parser


def _run_simulation(endpoint_url: str, lambda_url: str | None, golden_path: Path, upload_onnx: bool) -> None:
    session = boto3.Session(
        aws_access_key_id="test",
        aws_secret_access_key="test",
        region_name="us-east-1",
    )
    s3 = session.client(
        "s3",
        endpoint_url=endpoint_url,
        config=BotocoreConfig(s3={"addressing_style": "path"}),
    )
    ddb_client = session.client("dynamodb", endpoint_url=endpoint_url)
    ddb_res = session.resource("dynamodb", endpoint_url=endpoint_url)

    assets_bucket = "pcb-inspection-assets"
    incoming_bucket = "pcb-inspection-incoming"
    evidences_bucket = "pcb-inspection-evidences"
    table_name = "pcb-inspections"

    for b in (assets_bucket, incoming_bucket, evidences_bucket):
        _ensure_bucket(s3, b)
    _ensure_dynamodb_table(ddb_client, table_name)

    # 1. Upload golden PCB reference (and optional ONNX model)
    s3.upload_file(str(golden_path), assets_bucket, "reference/golden_pcb.png")
    print(f"[s3] Uploaded golden reference -> s3://{assets_bucket}/reference/golden_pcb.png")

    onnx_local = PROJECT_ROOT / "outputs" / "model" / "model.onnx"
    if upload_onnx and onnx_local.is_file():
        s3.upload_file(str(onnx_local), assets_bucket, "models/patchcore/model.onnx")
        print(f"[s3] Uploaded ONNX model -> s3://{assets_bucket}/models/patchcore/model.onnx")

    # 2. Generate demo boards and upload them to incoming S3 bucket
    golden_bgr = cv2.imread(str(golden_path), cv2.IMREAD_COLOR)
    if golden_bgr is None:
        raise FileNotFoundError(f"Golden image unreadable: {golden_path}")
    demo_files = generate_demo_samples(golden_bgr, PROJECT_ROOT / "data" / "samples")

    if lambda_url is None:
        # Configure environment for direct Lambda handler execution against local HTTP S3/DynamoDB
        lambda_tmp = tempfile.mkdtemp(prefix="pcb_lambda_cache_")
        os.environ["AWS_REGION"] = "us-east-1"
        os.environ["AWS_ACCESS_KEY_ID"] = "test"
        os.environ["AWS_SECRET_ACCESS_KEY"] = "test"
        os.environ["AWS_ENDPOINT_URL"] = endpoint_url
        os.environ["PCB_CACHE_DIR"] = lambda_tmp
        os.environ["PCB_ASSETS_BUCKET"] = assets_bucket
        os.environ["PCB_GOLDEN_S3_KEY"] = "reference/golden_pcb.png"
        os.environ["PCB_ONNX_S3_KEY"] = "models/patchcore/model.onnx"
        os.environ["PCB_EVIDENCES_BUCKET"] = evidences_bucket
        os.environ["PCB_EVIDENCES_PREFIX"] = "evidences"
        os.environ["PCB_DYNAMODB_TABLE"] = table_name
        lambda_mod._RUNTIME_SINGLETON = None

    mode_label = "Lambda Docker Container" if lambda_url else "Embedded Lambda Handler"
    print(f"\n--- Triggering {mode_label} via S3 ObjectCreated events ---")
    for sample_path in demo_files:
        s3_key = f"incoming/{sample_path.name}"
        s3.upload_file(str(sample_path), incoming_bucket, s3_key)
        if lambda_url is not None:
            response = _invoke_lambda_rie(lambda_url, incoming_bucket, s3_key)
        else:
            s3_event = {
                "Records": [
                    {
                        "eventSource": "aws:s3",
                        "eventName": "ObjectCreated:Put",
                        "s3": {
                            "bucket": {"name": incoming_bucket},
                            "object": {"key": s3_key},
                        },
                    }
                ]
            }
            response = lambda_mod.handler(s3_event, context=None)

        for item in response.get("inspections", []):
            print(
                f"[lambda] board={item['board_serial']} scorer={item['scorer_type']} "
                f"aligned={item['aligned_ok']} overall={item['overall_status']} "
                f"id={item['inspection_id']}"
            )

    # 3. Verify persisted records in DynamoDB and evidences in S3
    table = ddb_res.Table(table_name)
    ddb_items = table.scan().get("Items", [])
    print(f"\n[dynamodb] Total inspection records in '{table_name}': {len(ddb_items)}")

    ev_objects = s3.list_objects_v2(Bucket=evidences_bucket).get("Contents", [])
    print(f"[s3] Total evidence images in 's3://{evidences_bucket}': {len(ev_objects)}")
    for obj in ev_objects:
        print(f"  - s3://{evidences_bucket}/{obj['Key']} ({obj['Size']} bytes)")


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.embedded:
        with _embedded_aws_server() as embedded_endpoint:
            print(f"[aws-sim] Started embedded HTTP AWS emulator at {embedded_endpoint}")
            _run_simulation(
                endpoint_url=embedded_endpoint,
                lambda_url=None,
                golden_path=args.golden,
                upload_onnx=args.upload_onnx,
            )
        return 0

    _wait_for_services(args.endpoint_url, "localhost", 9000)
    _run_simulation(
        endpoint_url=args.endpoint_url,
        lambda_url=args.lambda_url,
        golden_path=args.golden,
        upload_onnx=args.upload_onnx,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
