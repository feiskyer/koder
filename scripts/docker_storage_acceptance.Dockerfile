FROM koder-sandbox-acceptance:local

RUN apt-get update \
    && apt-get install -y --no-install-recommends rclone fuse3 \
    && rm -rf /var/lib/apt/lists/*

# Synthetic credentials only, for the disposable local Garage service's file-authority case.
RUN printf '%s\n' '[fixture]' 'type = s3' 'provider = Other' 'env_auth = false' \
    'access_key_id = GK00000000000000000000000000000000' \
    'secret_access_key = 0000000000000000000000000000000000000000000000000000000000000000' \
    > /etc/koder-storage-fixture.conf \
    && chmod 0600 /etc/koder-storage-fixture.conf
