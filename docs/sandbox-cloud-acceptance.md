# 云沙箱验收：账号、权限与本地配置

这份说明对应 Koder 当前使用的 Agents SDK 0.24.0。官方资料核对日期为
2026-10-31。账号准备完成后仍需运行真实验收；依赖安装、密钥存在和客户端初始化
都不能代替实际创建、执行、恢复及删除沙箱。

先准备 E2B 即可，其余服务可逐个配置。所有测试使用专用资源和合成数据。
配置好后提供配置文件路径、测试资源名称与区域，不要把密钥发到聊天中。

## 配置文件放在哪里

每个服务使用仓库外的独立文件，例如：

```text
~/.config/koder/sandbox-acceptance/e2b.env
~/.config/koder/sandbox-acceptance/modal.env
~/.config/koder/sandbox-acceptance/vercel.env
~/.config/koder/sandbox-acceptance/blaxel.env
~/.config/koder/sandbox-acceptance/daytona.env
~/.config/koder/sandbox-acceptance/cloudflare.env
```

目录权限设为 `700`，文件权限设为 `600`。内容使用 `KEY=value`，只放对应服务
需要的变量，不写 shell 命令。下面的值都是占位符。依赖安装方式见
[沙箱说明](sandbox.md)，Blaxel 和 Daytona 使用文中单独的兼容依赖环境。

Koder 不会自动读取这个验收目录。日常使用时，在启动 Koder 前将对应文件加载到
进程环境，例如从项目目录运行：

```bash
uv run --no-project --env-file "$HOME/.config/koder/sandbox-acceptance/e2b.env" koder
```

此命令需要 `koder` 已安装并位于 PATH。文件中的密钥供宿主端连接服务使用，
不要通过 `/env` 设置控制端 API key，后者会把值提供给沙箱内命令。
启动后运行 `/sandbox enable e2b`；换服务时替换文件名和后端名称。

## E2B

1. 在 [E2B Console](https://console.e2b.dev) 注册，使用专用测试 team。
2. 在该 team 中创建名为 `koder-acceptance` 的 API key。
3. 保存到 `e2b.env`：

```dotenv
E2B_API_KEY=replace-in-local-editor
```

基础验收需要创建、连接、运行命令、读写文件和关闭沙箱。当前
[官方 API key 说明](https://e2b.dev/docs/api-key)没有给出可核实的细粒度 scope
列表，因此这里采用独立测试 team 作为资源边界。无需为本次无模型验收提供
OpenAI、GitHub 或 AWS 密钥。

默认使用 Code Interpreter 类型；需要核心 E2B 类型时可另外设置
`KODER_SANDBOX_E2B_TYPE=e2b`。先使用默认模板，不需要预先制作自定义镜像。

## Modal

1. 使用独立测试 workspace，创建测试 Environment，例如 `koder-acceptance`。
2. 如果已有 Team / Enterprise 计划，创建 Service User，并且只给这个
   Environment 的 `Contributor` 角色。`Viewer` 不具备创建沙箱所需的权限。
3. 如果使用个人环境，使用该专用 workspace 的个人 token。Service User 是
   付费计划功能，基础验收不要求为此升级套餐。
4. 保存到 `modal.env`：

```dotenv
MODAL_TOKEN_ID=replace-in-local-editor
MODAL_TOKEN_SECRET=replace-in-local-editor
MODAL_ENVIRONMENT=koder-acceptance
KODER_SANDBOX_MODAL_APP_NAME=koder-acceptance
```

Service User 默认对所有 Environment 都没有权限，必须显式授予角色。
`MODAL_ENVIRONMENT` 选择测试环境，App 名称只用于定位应用，不提供权限隔离。

来源：[Service Users](https://modal.com/docs/guide/service-users)、
[Environments](https://modal.com/docs/guide/environments)。

## Vercel

1. 创建专用测试项目，记录它的 project ID 和所属 team ID。
2. 到个人账号的 Tokens 页面创建 token。在 `Scope` 中先选 team，再选这个
   测试项目；设置到期时间。项目级 token 限制到单个项目。
3. 保存到 `vercel.env`：

```dotenv
VERCEL_TOKEN=replace-in-local-editor
KODER_SANDBOX_VERCEL_PROJECT_ID=prj_replace
KODER_SANDBOX_VERCEL_TEAM_ID=team_replace
```

Vercel 官方也推荐 OIDC：在专用项目目录运行 `vercel link` 和
`vercel env pull`，取得 `VERCEL_OIDC_TOKEN`。本地开发 token 的有效期为
12 小时，过期需要重新获取。测试项目保持为空，避免下载其他应用的环境配置。

使用 access token 时必须提供 project/team ID。Koder 优先使用上面的
`KODER_SANDBOX_` 变量，也接受官方的 `VERCEL_PROJECT_ID` / `VERCEL_TEAM_ID`。
使用 OIDC 时，SDK 可从 token 解析 project/team；只需将 `VERCEL_OIDC_TOKEN`
保存到 `vercel.env` 并加载。可用性检查只解析本地配置，不验证 token 是否过期
或账号是否有权创建沙箱。

来源：[Sandbox Authentication](https://vercel.com/docs/sandbox/concepts/authentication)、
[Access Token scopes](https://vercel.com/kb/guide/how-do-i-use-a-vercel-api-access-token)。

## Blaxel

1. 在 [Blaxel Console](https://app.blaxel.ai) 创建专用测试 workspace。
2. 创建 Service Account，角色选 **member**。官方创建流程默认是 `admin`，
   需要主动改选；`viewer` 不能创建、运行或删除沙箱。
3. 为该 Service Account 创建 API key，设置有效期。
4. 保存到 `blaxel.env`：

```dotenv
BL_API_KEY=replace-in-local-editor
BL_WORKSPACE=actual-workspace-name
```

`BL_WORKSPACE` 使用 workspace 的不可变 `name`，不是可编辑的显示名称。
`member` 已覆盖沙箱、进程、文件系统、预览和快照操作；管理用户、服务账号及其
API key 的 `admin` 权限不需要交给 Koder。工作区共享账号的额度和余额。

来源：[Service accounts](https://docs.blaxel.ai/Security/Service-accounts)、
[Workspace roles](https://docs.blaxel.ai/Security/Workspace-access-control)。

## Daytona

1. 创建独立测试 organization，在其中放置验收沙箱。
2. 在 [API Keys](https://app.daytona.io/dashboard/keys) 创建有到期时间的 key，
   基础验收选 `write:sandboxes` 和 `delete:sandboxes`。
3. 保存到 `daytona.env`：

```dotenv
DAYTONA_API_KEY=replace-in-local-editor
```

使用自建或专用 API 地址时再增加 `DAYTONA_API_URL`。Koder 默认的工作区 tar
快照不需要授予 Daytona 的快照创建权限。如果后续验收专门创建组织级原生快照，
还需为清理这些快照增加 `delete:snapshots`。

Daytona 的 scope 控制资源管理；组织中任何有效 API key 都能通过 toolbox
访问该组织运行中的沙箱，包括执行进程、文件和终端。创建沙箱权限也可以挂载
该组织的 secrets。因此独立测试 organization 是这里的运行时隔离边界，不能
仅凭勾选两个 scope 就把生产组织中的其他资源视为隔离。

来源：[API Keys 与 Permissions](https://www.daytona.io/docs/en/api-keys/)。

## Cloudflare

当前 Python 集成需要 **Sandbox SDK 0.x 的 Sandbox Bridge**，不是新教程里的
单个 `/execute` 演示端点。官方教程和模板保留在 `v0` 分支：

```bash
npm create cloudflare@latest -- sandbox-bridge '--template=cloudflare/sandbox-sdk/bridge/worker#v0'
```

1. 注册 Cloudflare 账号，并确认 Containers / Sandbox 功能已开通。
2. 在独立目录准备这个 bridge 模板，使用 Wrangler 登录选择测试账号。
   部署身份用于创建 Worker、Container 和 Durable Object 资源。
3. 首次部署前设置 Worker 的 `SANDBOX_API_KEY` secret；所有沙箱请求都用这个
   bearer 密钥验证。运行时不需要把 Cloudflare 账号 API token 交给 Koder。
4. 记录 Worker URL，将同一个 secret 保存到 `cloudflare.env`：

```dotenv
CLOUDFLARE_SANDBOX_WORKER_URL=https://your-test-worker.workers.dev
CLOUDFLARE_SANDBOX_API_KEY=replace-in-local-editor
```

部署前检查模板的实际 `wrangler.jsonc`：选择 `lite` 实例，保持
`WARM_POOL_TARGET=0`，移除不需要的 cron，关闭验收不需要的 observability / traces。
核对 `max_instances` 与实际并行测试数量。此次读取的配置文件使用 `standard-1`，
与 README 对默认 `lite` 的描述不同，应以配置为准。基础 tar 传输不需要启用
可选的 `BACKUP_BUCKET` R2 binding。

先提供账号开通情况和期望的 Worker 名称即可。部署用 token 的资源权限需要
结合最终 Worker 配置确认；运行时 key 的权限则由这个 Worker 的接口限定。
`/health` 成功只证明存活，验收还会验证带认证的创建、执行、文件、PTY 和删除。

来源：[OpenAI Agents SDK 0.x 教程](https://docs.cloudflare.com/sandbox/tutorials/openai-agents/)、
[v0 Bridge 模板](https://github.com/cloudflare/sandbox-sdk/tree/v0/bridge/worker)。

## 接通后如何验收与清理

验收会记录服务、资源 ID、SDK/运行时版本、通过项、失败项和清理结果。先验证
创建—读写—执行—删除，再验证适用的持久会话、超时、预览、快照和恢复能力。
只处理本次创建的资源；失败时先核对资源是否仍存活，再决定重试或清理。

结束后在控制台核对记录中的临时沙箱、快照和预览是否已清理。测试专用 token
可撤销或等待到期；保留用于日常 Koder 的配置时，继续维持专用资源与所需权限。
真实服务尚未运行的项目保持“未验证”，不记作通过。
