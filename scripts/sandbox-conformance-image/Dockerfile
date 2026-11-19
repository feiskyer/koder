# Conformance clients for Docker: Python urllib, curl and Node fetch
# (NODE_USE_ENV_PROXY needs Node 24.0+ or 22.21+), plus the iptables control
# layout that a direct ForcedProxy route requires.
FROM node:24-trixie-slim AS node

FROM python:3.13-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends iptables curl git libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=node /usr/local/bin/node /usr/local/bin/node

LABEL io.koder.control-image-version="1"
