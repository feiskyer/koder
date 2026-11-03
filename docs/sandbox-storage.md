# Sandbox files and storage

Remote storage is optional. You can import a local project, work in E2B or Docker,
export results, and keep local snapshots without a separate storage account.

| Data | Default location | How you use it |
|---|---|---|
| Imported project and generated files | The sandbox workspace | Inspect with `/sandbox workspace`; copy selected results to the host with `/sandbox export`. |
| Workspace snapshots | Koder's local sandbox data directory | Save with `/sandbox snapshot`; select a saved ID with `/sandbox recover <id>`. |
| Mounted input and output files | The storage service you configure | Read or write through the mount directory; the service keeps the data after the sandbox closes. |

Mounts do not upload your project automatically. Their contents are excluded from
workspace snapshots and reattached on recovery. Deleting or overwriting a mounted
file can affect the remote service immediately, subject to its filesystem semantics.
Use a read-only mount for inputs.

## Add local files or a Git repository

The default import copies the current project to `repo`. To add task inputs,
merge an entry into `sandbox.manifest.entries` in `.koder/settings.local.json`:

```json
{
  "sandbox": {
    "manifest": {
      "entries": {
        "data": {"type": "local_dir", "src": "~/datasets/current-task"},
        "brief.md": {"type": "local_file", "src": "brief.md"},
        "output": {"type": "dir"}
      }
    }
  }
}
```

Local sources are copied after host read authorization. Later sandbox edits do
not change those source files. `src` accepts project-relative, absolute, and `~`
paths. With the default working directory `repo`, commands reach `data` as
`../data`; include that path in your task instructions.

To clone a repository instead, set `importProject: false`, `cwd: "repo"`, and
`networkAccess: true`. Set `manifest.entries.repo` to
`{"type": "git_repo", "repo": "octocat/Hello-World", "ref": "master"}`.
`host` defaults to `github.com`; `ref` can name a branch, tag, or commit.
The image needs Git and CA certificates. A `file` entry with `content` supplies
inline text. Mark an input `ephemeral: true` when recovery should rebuild it
instead of keeping edits to it.

## Save and reuse snapshots

Snapshots are local by default. To store them in S3 or an S3-compatible service:

```json
{
  "sandbox": {
    "enabled": true,
    "backend": "docker",
    "snapshotStore": {
      "type": "s3",
      "bucket": "my-agent-workspaces",
      "prefix": "koder/snapshots",
      "region": "us-east-1"
    }
  }
}
```

Koder connects to snapshot storage from the host, using an AWS profile or the
standard AWS credential chain. Those credentials are not added to the sandbox
environment. Optional `profile` and `endpoint_url` select a profile or an
S3-compatible service.

Snapshots preserve workspace contents, not running processes or process handles.
Some provider-native snapshots contain provider-specific references and cannot move
between providers. Keep the local conversation and recovery metadata when moving
Koder to another machine; the S3 snapshot alone does not restore the conversation.

Use `sandbox.snapshot` with `{"path": "~/backups/workspace.tar"}` to seed from a local
file, or `{"id": "saved-id"}` to copy a snapshot from the configured store. Relative
file paths resolve from the project; `~` resolves from your home directory. Koder
requests host read authorization before opening a local source. `/sandbox fresh`
applies the new source without overwriting it. Use `/sandbox snapshots` to see IDs.

Snapshot credentials stay in Koder's host process. Give that identity object read
and write access only to the selected bucket prefix, plus the bucket listing access
needed to distinguish missing objects. Configure the provider's own retention or
lifecycle policy for old snapshots; `/sandbox fresh` retains them.

## Mount task files

Create the storage resource and its credentials first. The examples below use
network access and an image with `rclone` and FUSE installed; the default slim
Python image lacks those helpers. Use your own prepared image in `clientOptions`.
With the default `cwd: "repo"`, a mount at `data` is reached as `../data` from
commands in the imported project.

Manifest entries support `s3_mount`, `gcs_mount`, `r2_mount`, `azure_blob_mount`,
`box_mount` and `s3_files_mount`. Each entry selects a provider-supported
`mount_strategy`; the SDK checks its schema and backend compatibility.

A helper running inside compute can read its mount credentials. Koder leaves
that exposure disabled until trusted sandbox settings acknowledge exact mount
paths. For example, an S3 mount using rclone can be configured as follows:

```json
{
  "sandbox": {
    "enabled": true,
    "backend": "docker",
    "networkAccess": true,
    "clientOptions": {"image": "your-image-with-rclone-and-fuse:latest"},
    "mountCredentialExposure": {"mountScoped": ["data"]},
    "manifest": {
      "entries": {
        "data": {
          "type": "s3_mount",
          "bucket": "dedicated-agent-inputs",
          "prefix": "project-a",
          "region": "us-east-1",
          "read_only": true,
          "access_key_id": {"$env": "AGENT_STORAGE_ACCESS_KEY"},
          "secret_access_key": {"$env": "AGENT_STORAGE_SECRET_KEY"},
          "mount_strategy": {
            "type": "in_container",
            "pattern": {"type": "rclone"}
          }
        }
      }
    }
  }
}
```

`mountScoped` acknowledges the SDK's mount credential fields. It does not narrow
the credential's cloud permissions: restrict those permissions to the required
bucket, prefix and operations at the provider. A read-only mount prevents writes
through that filesystem; it does not remove write authority from a credential
that an agent could use directly.

`broad` is a separate array for paths whose helper uses an external credential
file, managed identity or workload identity. Some configurations need both arrays.
Use it only when that broader authority is intended. Paths are relative to the
workspace root and must identify configured mounts; wildcards, parent paths and
blanket root acknowledgements are rejected. Provider-native and external volume
strategies can keep credentials outside compute where supported.

The SDK rejects credential files embedded as Manifest entries, including
ephemeral file entries. Provision an external credential file through the compute
environment instead. For a declared `broad` mount, Koder grants read-only access
to its exact external `config_file_path`, `service_account_file` or
`box_config_file`. Remote grants do not bind host files into the container.
Unix-local access still requires the host read authorization. Recovery accepts
only grants re-derived from current trusted settings.

Koder applies these settings through the SDK's public trusted-Manifest APIs.
The SDK state does not serialize the runtime acknowledgement. Recovery reloads
current credentials and path acknowledgements from trusted settings. In-container
Docker FUSE mounts require the helper tools in the image; the SDK supplies
`/dev/fuse` and `SYS_ADMIN` for that strategy.

## Configure another storage family

The examples below replace `manifest.entries.data` in the configuration above.
They use the SDK's in-container helpers; the selected backend must support that
strategy and the image must contain its helper. They do not create buckets,
accounts, Box folders, or S3 Files infrastructure.

For GCS with a service account's HMAC credentials:

```json
{
  "type": "gcs_mount",
  "bucket": "agent-inputs",
  "read_only": true,
  "access_id": {"$env": "AGENT_GCS_ACCESS_ID"},
  "secret_access_key": {"$env": "AGENT_GCS_SECRET_KEY"},
  "mount_strategy": {"type": "in_container", "pattern": {"type": "rclone"}}
}
```

For Cloudflare R2, use an S3 API access key restricted to the selected bucket:

```json
{
  "type": "r2_mount",
  "bucket": "agent-inputs",
  "account_id": "your-cloudflare-account-id",
  "read_only": true,
  "access_key_id": {"$env": "AGENT_R2_ACCESS_KEY"},
  "secret_access_key": {"$env": "AGENT_R2_SECRET_KEY"},
  "mount_strategy": {"type": "in_container", "pattern": {"type": "rclone"}}
}
```

For Azure Blob, an account key grants access beyond one container. Use a dedicated
storage account for this example. A supported managed identity can instead use
`identity_client_id`, with `mountCredentialExposure.broad` acknowledging `data`.

```json
{
  "type": "azure_blob_mount",
  "account": "agentstorage",
  "container": "inputs",
  "read_only": true,
  "account_key": {"$env": "AGENT_AZURE_ACCOUNT_KEY"},
  "mount_strategy": {"type": "in_container", "pattern": {"type": "rclone"}}
}
```

For Box, supply an already minted access token. `root_folder_id` chooses the mounted
folder; restrict the token's access separately. A client ID and secret alone do not
complete interactive login or mint a token.

```json
{
  "type": "box_mount",
  "root_folder_id": "your-folder-id",
  "read_only": true,
  "access_token": {"$env": "AGENT_BOX_ACCESS_TOKEN"},
  "mount_strategy": {"type": "in_container", "pattern": {"type": "rclone"}}
}
```

S3 Files is a separate AWS filesystem service, not an S3 bucket mounted with rclone.
It needs an existing filesystem and mount target, network access to its VPC, and a
Linux image with the `mount -t s3files` helper. Replace `mountCredentialExposure` with
`{"broad": ["data"]}` when using the helper's external AWS identity.

```json
{
  "type": "s3_files_mount",
  "file_system_id": "your-s3-files-filesystem-id",
  "region": "us-east-1",
  "read_only": true,
  "mount_strategy": {"type": "in_container", "pattern": {"type": "s3files"}}
}
```

Configuration parsing and credential handling are covered by local tests. Actual
cloud access, provider mount support, network reachability, and cloud permissions
still need service-specific validation. See [storage validation](sandbox-validation.md).
