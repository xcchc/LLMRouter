# LLM Router

LLM Router 是一个本地 OpenAI 兼容路由网关。Codex++ 只需要连接一个本地地址，Router 再按模型名把请求转发到不同上游，并在 OpenAI Responses API 与 Chat Completions API 之间转换协议。

默认监听地址：`http://127.0.0.1:8765/v1`

## 主要能力

- 按模型名选择供应商：模型名统一写成 `<供应商>/<模型名>`，同名模型不会互相混淆。
- 聚合上游模型列表，并支持手动补充或隐藏模型。
- 同时接收 `/v1/responses`、`/v1/chat/completions`、`/v1/images/generations` 和 `/v1/images/edits` 请求。
- 在 Responses 与 Chat 协议之间转换文本、推理内容、用量统计、图片输入和 JSON Schema 输出格式。
- 支持为纯文本模型配置图片省略（strip）或视觉模型描述辅助（VLM）。
- 桥接 function、custom、namespace 和 tool search 工具调用，并尽量还原 Codex 的过程折叠、文件修改卡和 diff 展示。
- 在响应开始前对网络错误、429 和临时上游 5xx 做有限重试。
- 提供本地管理界面，用于维护供应商、模型路由、价格与运行统计。

## 兼容性说明

Router 的目标是让 DeepSeek 和其他 Chat 协议模型在 Codex 中尽可能接近原生 GPT 模型的体验，但最终效果仍取决于上游模型和供应商是否正确支持工具调用、流式输出、推理字段及结构化输出。

已经通过真实 DeepSeek Chat 上游验证的路径包括：reasoning、commentary/final phase、function、custom `apply_patch`、namespace、延迟 `tool_search`、工具续轮、文件修改卡、JSON Schema 回退和临时 5xx / 429 重试。

以下能力不能仅靠协议转换完整复刻：

- Codex MultiAgent V2 会把子代理任务放进 `agent_message.encrypted_content`。真实 DeepSeek 抓包中该字段就是任务明文，因此 Router 把 `agent_message` 转成普通 user 消息，并把 `encrypted_content` 解包为 `input_text`；新版 Codex 也可能直接以 `message + author/recipient` 形式出现，Router 会一并移除这些路由字段。只有遇到确实无法解包的 OpenAI 私有密文时才替换为占位说明。这段清洗现在按上游身份自动生效：原生 OpenAI 原样透传，其余 Responses 上游一律清洗（原来的 `openai_sanitize` 开关已移除）。
- `web_search` 等由 OpenAI 服务端执行的托管工具，需要额外接入真实的搜索或工具后端。Router 只会向上游说明能力限制，不会伪造成功结果。
- 某些 Chat 上游不接受强制 `tool_choice`，或会返回非标准工具调用字段。这类差异需要由具体供应商适配。
- 图片会映射为 Chat `image_url`。Router 支持按模型配置三种处理模式：`send-as-is` 原样发送、`strip` 替换为文本占位、`vlm` 先交给视觉辅助供应商生成描述再注入请求。仅接受文本的模型应使用 `strip` 或 `vlm`。
- MiniMax M3 的 Responses 子集只接受 `message` / `function_call` / `function_call_output` / `reasoning` 和标准 `function` 工具。Router 按上游域名自动识别 MiniMax（`api.minimaxi.com` / `api.minimax.io`），把 Codex 历史里的 `tool_search_call`、`tool_search_output`、`custom_tool_call`、`custom_tool_call_output`、`agent_message` 降级为标准 Responses；M3 仍默认发送图片，只有收到 `1026 image is sensitive` 内容安全错误时才单次替换问题图片后重试。原来的 `responses_compat` 字段已移除（老配置里残留的值仍然生效）。
- 提示词缓存：`prompt_cache_key` 对 OpenAI 兼容模型通用；`prompt_cache_retention`、`prompt_cache_options` 和内容块 `prompt_cache_breakpoint` 只对 GPT 系模型保留（显式断点要求 GPT-5.6+）。这些字段会在 Responses/Chat 协议转换中保留；上游明确报「不支持该参数」时逐项剥掉并重发一次，Router 按「供应商 + 上游地址 + 协议 + 上游模型 + 凭证指纹」记住一段时间，不会因为同一供应商下另一个模型/分组拒收就影响全部请求。客户端没带会话标识时，Router 会按会话头、`metadata.user_id` 或对话开头派生 `prompt_cache_key`。上下文压缩会改写对话开头，派生的键和上游前缀缓存都会发生变化；长会话建议客户端发送稳定会话 id，并按需请求长缓存保留（例如 DSH 的 `cacheRetention: long` / `compat.promptCacheKeyMode`）。缓存属于上游渠道/账号，切换渠道不会共享。
- OpenCode（`opencode.ai`）要求 `x-opencode-session`，否则直接回 `400 MissingSessionID`。Router 会按顺序取：客户端自带的会话头（`session-id` / `session_id` / `thread-id` / `x-session-affinity` / `x-session-id` / `x-opencode-session`）或 `metadata.user_id` 里的会话 id → `prompt_cache_key` → 对话开头第一条真实用户消息的指纹。像 DSH 这种既不传会话头也不传缓存键的客户端，因此也能稳定落在同一个上游会话上。
- Responses 的内嵌文件和音频没有通用的 Chat 等价格式，目前不能保证保真转换。Codex 读取本地文件时应优先使用客户端文件工具。
- Chat 流没有原生 `phase`。Router 需要等到文本结束或出现工具调用后，才能可靠区分 commentary 与 final answer，因此首段文本的显示时机无法做到与原生 Responses 完全一致。
- 上游在流式响应开始后中断时，Router 不能透明重试整次生成，否则可能产生重复文本或重复工具调用。
- 上游流式响应中断或缺少 Responses 终止事件时，Router 会记录失败并尽量补发 `response.failed` / Chat 错误事件；已开始的输出仍不会自动重试。

## 手动启动

Router 不注册 Windows 开机自启动，进程退出后也不会自动拉起。需要使用时由用户手动启动。

### 从源码运行

当前维护和测试环境使用 Windows 与 Python 3.12。

1. 双击 `start.bat`。
2. 首次运行会创建 `.venv` 并安装 `requirements.txt`。
3. 浏览器模式下访问 `http://127.0.0.1:8765/`；桌面模式会直接打开管理窗口。

桌面窗口关闭后通常会隐藏到系统托盘。要完全停止 Router，请在托盘菜单中选择“退出软件”。

### 运行发布版

如果从 Releases 下载了 `LLMRouter.exe`，双击该文件即可手动启动。运行数据会保存在 EXE 同目录。仓库本身不依赖 `dist\LLMRouter.exe`，构建产物不应提交到源码仓库。

## macOS 版

Releases 里提供两个 macOS 包，按自己的芯片选一个：

| 文件 | 适用机型 |
| --- | --- |
| `LLMRouter-macos-arm64.zip` | Apple Silicon（M1/M2/M3/M4…） |
| `LLMRouter-macos-x64.zip` | Intel 芯片 |

不确定的话，点左上角  →「关于本机」，看「芯片」一栏写的是 Apple M 系列还是 Intel。

### 安装

1. 下载对应架构的 zip，双击解压得到 `LLMRouter.app`。
2. 把 `LLMRouter.app` 拖到「应用程序」文件夹（也可以直接放在任意目录，但放进 `/Applications` 最省事）。
3. 首次打开请**右键点图标 →「打开」**，在弹窗里再点一次「打开」。

如果提示「无法打开，因为 Apple 无法验证」，在终端执行一次：

```bash
xattr -dr com.apple.quarantine /Applications/LLMRouter.app
```

这个包没有做 Apple 开发者签名和公证（需要付费账号），所以每次重新下载都要走一次上面的放行步骤。程序本身只监听 `127.0.0.1`，不对外开端口。

### 数据存在哪

macOS 版把配置和统计放在用户目录，而不是 `.app` 里面——`.app` 通常在 `/Applications`，普通用户没有写权限，而且往 bundle 里写文件会破坏代码签名：

```
~/Library/Application Support/LLMRouter/
├── config.json     # 供应商、API Key、端口等
├── stats.jsonl     # 请求统计
├── router-error.log
└── crash.log
```

想备份或迁移，复制这个目录即可。Windows 版仍然是 exe 同目录（绿色免安装，整个文件夹可以随便挪）。

### 更新

macOS 版**不支持**在界面里点「更新并重启」自动替换程序（macOS 上替换正在运行的 `.app` 不可靠）。有新版本时重新下载 zip，解压后把新的 `LLMRouter.app` 拖到 `/Applications` 覆盖即可，`~/Library/Application Support/LLMRouter` 里的数据不受影响。

### 自己构建

`.app` 只能在 macOS 上打包（PyInstaller 不支持交叉编译），Windows 上没法出 mac 包。

本地构建：

```bash
cd router
./build-macos.sh          # 产出 dist/LLMRouter.app
./build-macos.sh --zip    # 顺便打出 LLMRouter-macos-<arch>.zip
```

脚本会建虚拟环境、装依赖、跑单元测试、打包，然后用无界面模式启动一次打包产物并请求 `/api/health`，确认真的能跑起来。

不装 macOS 也可以：仓库自带 GitHub Actions 工作流（`.github/workflows/build-macos.yml`），在 Actions 页面点「Run workflow」就会同时构建 Apple Silicon 和 Intel 两个包，产物在对应 run 的 Artifacts 里下载。

## 首次配置

首次启动会自动创建空的 `config.json`。也可以在启动前复制公开模板：

```powershell
Copy-Item config.example.json config.json
```

然后通过管理界面或本地 `config.json` 配置供应商。`config.json` 包含 API Key，已加入 `.gitignore`，不得提交或公开。

常用字段：

- `port`：本地监听端口，默认 `8765`。
- `open_browser`：是否使用浏览器模式。
- `suppliers`：供应商列表，包含名称、接口地址、API Key、上游协议和可选模型列表。
- `wire_api`：上游协议，可选 `responses` 或 `chat`。
- `prompt_cache_key` / `prompt_cache_retention` / `prompt_cache_options`：`prompt_cache_key` 对所有 OpenAI 兼容模型透传；后两项仅对 GPT 系模型保留。上游明确报「不支持该参数」时 Router 会逐项剥掉后重发一次，并按目标（供应商 + 上游地址 + 协议 + 模型 + 凭证指纹）记住一段时间。客户端没带会话标识时会派生一个会话级 `prompt_cache_key`。已移除的客户端专用字段：`openai_sanitize`（清洗改为按上游身份自动判断）、`responses_compat`（改为按域名识别 MiniMax）、`forward_prompt_cache_key`（改为始终透传）——老配置里残留的值会被忽略。
- `image_handling`：供应商内按模型名配置图片处理模式，取值为 `send-as-is`、`strip` 或 `vlm`；缺省为 `send-as-is`。
- `vlm_supplier`：`vlm` 模式使用的视觉辅助供应商名称，复用其 `base_url` 和 `api_key`。
- `vlm_model`：视觉辅助供应商使用的视觉模型名，例如 `gpt-5.6-luna`。
- `model_map`：公开模型名到供应商名的显式映射，键就是 `<供应商>/<模型名>`（值只作标注，选路只看键）。
- `default_supplier`：已废弃。Router 不再按默认供应商兜底，模型名必须带供应商前缀。
- `model_blacklist`：不在合并模型列表中展示的模型。
- `agent_profiles`：Agent 接入预设。`default_model` 仅当客户端未指定模型时填入（客户端选的模型原样使用）；`reasoning_effort` 仅当请求未显式携带档位时生效。

除监听端口外，配置会在请求时重新读取。修改端口后，请完全退出 Router，再手动启动。

## 模型命名：`<供应商>/<模型名>`

多个渠道可能提供同名模型（例如 `deepseek-v4.1-flash`），因此 `/v1/models` 对外返回的 `id` 统一是 `<供应商>/<模型名>`，`owned_by` 是对应供应商：

- 模型名自带 `/` 时原样保留，只在最前面加供应商：`xkiro` 渠道的 `z-ai/glm-5.3` 显示为 `xkiro/z-ai/glm-5.3`；
- 解析时只在**第一个** `/` 处切分，第一段必须是已配置的供应商名，剩下的部分作为上游模型名转发；没有别名表，也没有默认供应商兜底；
- 统计、`model_prices`、`model_max_output_tokens`、`agent_profiles.*.default_model` 都按公开模型名记账，Router 启动时会把旧配置里的裸模型名自动补成 `<供应商>/<模型名>`（只迁移一次并写回 `config.json`）；
- `image_handling`、`model_blacklist` 仍按供应商内的上游真实模型名配置。

同名模型挂到多个供应商时，公开名带供应商前缀，所以会得到 `pixel/deepseek-v4.1-flash`、`xkiro/deepseek-v4.1-flash` 两个互不冲突的名字；在模型路由页选择供应商后重复添加即可。

## 接入 Codex++

在 Codex++ 中新增一个 OpenAI Responses 兼容供应商：

- 接口地址：`http://127.0.0.1:8765/v1`
- API Key：任意非空占位值
- 协议：Responses

Codex++ 始终连接这个本地供应商。切换模型时，Router 只在第一个 `/` 处切分模型名：前半段必须是已配置的供应商，后半段原样转发给上游；模型名请使用 `/v1/models` 返回的 `<供应商>/<模型名>`。

## 图片生成代理

`new-imagegen` 这类生图 Skill 不需要直接读取上游供应商地址。只需：

- 在 Router 供应商列表中添加图片供应商，填写它的 `base_url`、`api_key` 和 `models`。
- 在 `model_map` 中把生图模型映射到该供应商，例如 `"pixel-ds-img/gpt-image-2": "pixel-ds-img"`。
- 让 Skill 调用 `http://127.0.0.1:8765`，Router 会按模型名转发到供应商的 `/v1/images/generations` 或 `/v1/images/edits`。

Router 不会把供应商的 `api_key` 返回给 Skill，也不会要求 Skill 知道供应商的真实地址。

## 图片处理模式

非多模态上游（例如 DeepSeek）收到图片时可能直接报错。在供应商编辑弹窗中，每个模型都有一行“图片处理模式”下拉选择，可选：

- `send-as-is`：原样发送图片（默认），适合真正支持多模态的上游。
- `strip`：把图片块替换为 `[图片已省略]`，纯文本模型仍可继续回答。
- `vlm`：把图片分批发送给视觉辅助供应商，生成描述后替换为 `[图片描述] ...`，再交给原上游。

选择 `vlm` 后还需在下拉框中选择“视觉辅助供应商”，并从该供应商已获取的模型中选择“视觉模型”。视觉辅助供应商复用现有供应商的 `base_url` 和 `api_key`，不需要单独保存 VLM Key；描述结果有 24 小时内存缓存。视觉服务失败时请求会以明确占位文本继续，不会整单失败。

## 开发与测试

安装运行依赖后执行测试：

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests
```

重新打包：

```powershell
.\build.bat
```

`build.bat` 会安装构建依赖、运行测试，并把临时产物写入 `build\` 和 `dist\`。发布二进制前应先退出正在运行的 Router；构建完成后由维护者手动验证和发布，脚本不会替换或启动根目录的运行版。

若根目录已有正在运行的旧版，可先把新产物命名为 `LLMRouter.new.exe`，再到设置页“更新”卡片点击“检查更新”和“更新并重启”。EXE 版会自动替换旧 EXE 并启动新版；源码模式仍使用 `apply-update.bat` 作为手动兜底。

从 2026.08.10 起，`build.bat` 会在测试和打包后自动生成 `LLMRouter.new.exe`，可直接用于设置页内置更新：

1. 构建完成后不要关闭运行中的旧版 Router。
2. 打开管理界面，进入“设置”->“更新”->“检查更新”。
3. 页面显示已发现 `LLMRouter.new.exe` 后点击“更新并重启”。


## 目录说明

- `app.py`：桌面窗口、系统托盘与本地服务启动器。
- `router.py`：路由、协议转换和管理 API。
- `stats.py`：本地统计模块。
- `vision.py`：按模型处理图片（`send-as-is` / `strip` / `vlm`）。
- `dashboard.html`：管理界面。
- `config.example.json`：可公开的配置模板。
- `config.json`：本地真实配置，含 API Key，不提交。
- `stats.jsonl`：本地运行统计，不提交。
- `tests/`：协议转换与流式事件测试。
- `LLMRouter.spec`：PyInstaller 构建配置。
- `start.bat`：源码版手动启动入口。
- `build.bat`：测试和打包入口。
- `apply-update.bat`：手动替换 EXE 的兜底脚本；EXE 版可在设置页使用一键“更新并重启”。

## 开源前安全检查

提交或发布前至少确认：

- `config.json`、`.env`、日志、统计文件、数据库和备份目录没有进入版本控制。
- API Key、Authorization 头、个人绝对路径和私有供应商名称没有出现在源码、文档、测试输出或打包资源中。
- `.venv/`、`build/`、`dist/`、缓存和本地 EXE 没有进入源码提交。
- 发布包中只包含运行所需文件，不附带本机 `config.json`、`stats.jsonl` 或 `crash.log`。

## 常见问题

**模型没有可用上游**

检查模型名是不是 `<供应商>/<模型名>`，且前半段与供应商配置里的 `name` 完全一致；也可以先在控制台「模型路由」里添加该模型，再复制 `/v1/models` 返回的 `id` 使用。

**某个模型报错，其他模型正常**

检查该供应商的 `wire_api`、接口地址、API Key，以及上游是否支持当前请求中的工具或结构化输出。

**模型列表为空**

部分上游不允许查询 `/v1/models`。可在供应商配置中手动填写模型名。

**窗口关闭后端口仍在监听**

桌面窗口关闭后可能只是隐藏到托盘。请从托盘菜单完全退出。

**启动后立即退出**

Windows 版检查同目录 `crash.log`；macOS 版检查 `~/Library/Application Support/LLMRouter/crash.log`。源码版还可以在终端运行 `start.bat`（Windows）或 `python app.py`（macOS）查看错误信息。

**macOS 上双击没反应 / 一闪而过**

先确认下载的架构和机器对得上（Apple Silicon 用 `arm64` 包，Intel 用 `x64` 包）。然后在终端直接运行打包后的可执行文件，报错会打印在终端里：

```bash
/Applications/LLMRouter.app/Contents/MacOS/LLMRouter
```

**macOS 上托盘图标不见了**

菜单栏图标太多时会被系统隐藏（尤其带刘海的机型）。实在找不到，先在「活动监视器」里结束 `LLMRouter` 进程，再重新打开 `LLMRouter.app`。

注意：网关没退出时重新打开程序会提示端口被占用，这是正常的——说明它还在后台跑。
