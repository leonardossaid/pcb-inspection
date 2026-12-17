FROM public.ecr.aws/lambda/python:3.12

# Copy minimal package metadata and runtime source code
COPY pyproject.toml ${LAMBDA_TASK_ROOT}/
COPY src/ ${LAMBDA_TASK_ROOT}/src/

# Install inference + AWS dependencies only (no PyTorch / Anomalib training overhead)
RUN pip install --no-cache-dir "${LAMBDA_TASK_ROOT}[aws]"

CMD ["src.lambda_handler.handler"]
