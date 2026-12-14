# CPU image for the local service and the Azure ML command job (multi-arch base, pinned by digest)
FROM python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv MPLBACKEND=Agg
RUN pip install --no-cache-dir uv==0.13.15
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --extra cpu --no-install-project && rm -rf /root/.cache
COPY inspectline ./inspectline
EXPOSE 8000
CMD ["/app/.venv/bin/python", "-m", "inspectline", "serve"]
