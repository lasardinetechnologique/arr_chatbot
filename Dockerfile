FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install . && useradd --system --uid 10001 --no-create-home bot && install -d -o bot -m 700 /data

USER bot
# Python as PID 1 ignores SIGTERM; SIGINT gives a clean disconnection from Discord
STOPSIGNAL SIGINT
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s CMD ["arr-chatbot", "--healthcheck"]
CMD ["arr-chatbot"]
