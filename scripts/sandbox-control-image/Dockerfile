FROM python:3.13-slim

# This image is selected explicitly. Koder mounts it read-only and performs
# privileged firewall setup before attaching any external network interface.
RUN apt-get update \
    && apt-get install -y --no-install-recommends iptables curl git \
    && rm -rf /var/lib/apt/lists/*

LABEL io.koder.control-image-version="1"
