FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /opt/fairderm_eval

COPY pyproject.toml requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY configs ./configs
COPY tests ./tests
COPY README.md LICENSE ./

RUN pip install --no-cache-dir -e . --no-deps

ENTRYPOINT ["python", "-m", "fairderm_eval"]
CMD ["--help"]
