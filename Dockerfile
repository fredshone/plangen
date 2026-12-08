# CPU-only inference image: plangen + serve extra, CPU torch from the PyTorch CPU
# index (via the lock file's `cpu` group). No lightning or wandb.
#
#   docker build -t plangen-serve .
#   docker run --rm -p 8000:8000 -v "$PWD/bundle:/bundle:ro" plangen-serve
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.8.12 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PYTHONUNBUFFERED=1

WORKDIR /app

# dependencies first (cached unless the lock file changes)
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups --group cpu --extra serve --no-install-project

COPY src ./src
RUN uv sync --frozen --no-default-groups --group cpu --extra serve --no-editable

RUN useradd --create-home --uid 1000 plangen
USER plangen

ENV PATH=/opt/venv/bin:$PATH \
    PLANGEN_BUNDLE=/bundle
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "plangen.serve:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
