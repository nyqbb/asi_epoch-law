# 架构说明

本仓库是“超级智能”的可运行实现。总体设计规范见 [超级智能.md](超级智能.md)，主页说明见根目录 [README.md](../README.md) 与 [目录说明.md](../目录说明.md)，规范辅助说明见 [超级智能说明.md](超级智能说明.md)。本文件说明整体设计、目录边界和各语言入口。

## 一、整体设计

系统按“语言 → 时空”的主链路组织：

1. **消息与任务**：请求进入队列，任务引擎负责提交、领取、重试、恢复和回执。
2. **运行前准备**：校验上下文、预算、知识引用与规则版本，缺失项进入补全回路。
3. **分词与规则**：先做确定性分词，再执行声明式规则层；第 1～3 层为基线，第 4～7 层需要版本化规则。
4. **时空计算**：六槽位、分层相交、逐步渗透、入侵式合并、扩大/缩小与碰撞轨迹视图。
5. **文本与模态映射**：把文本、图像、音频、视频映射到统一的轴、方向与时空槽位。
6. **存储与视图**：JSONL 为权威记录，索引可重建；`.inode` 是派生加速结构；视图只做只读投影。

设计约束：

- 确定性：不依赖系统时钟、随机源、网络或第三方包。
- 精确数值：整数或十进制字符串，禁止浮点判定。
- 稳定错误：业务失败返回稳定错误码，不产生占位结果。
- 证据只读：`shared/acceptance/` 是历史验收证据，普通开发不重写。

## 二、文件架构

```
asi/
├─ LICENSE                    # 开源授权协议（AGPL-3.0）
├─ README.md                 # 项目主页、能力边界与快速入口
├─ 目录说明.md                # 编号目录树、逐文件职责、空间、配置与端口说明
├─ docs/                     # 文档与历史规范
│  ├─ 超级智能.md             # 总体架构规范全文（2026-12-09 由根目录迁入，内容未变）
│  ├─ 超级智能说明.md         # 规范配套说明（用户提供）
│  ├─ ARCHITECTURE.md        # 本文件
│  ├─ 数据任务清单.md
│  ├─ python-design.md
│  └─ zig-design.md
├─ data/                     # 共享数据根目录：5 组 × (主文件.json + .inc 增量 + .inode 索引)
│  ├─ 数据.json/.inc/.inode   # 行1=__模板__；词条 3,629,132 条（层级集成在词语属性）；.inc 缓存缺失词「林」；索引全行覆盖 3,629,135 条
│  ├─ 规则.json/.inc/.inode   # 七层 layers + symbols + hierarchies + directions + policies
│  ├─ 逻辑.json/.inc/.inode   # 6 条：3 条 logic.record + 外部模型配置 + §5.4.2 提示词注册表 + §5.4.3 十六份提示词正文
│  ├─ 记忆.json/.inc/.inode   # 运行结果原格式追加（§7.6.2）
│  └─ 日志.json/.inc/.inode   # 每次输入的提交事实（§8）
├─ config/                   # model.json 上游模型配置；构建、数据维护脚本和 package-*.ps1
├─ web/                      # HTML 客户端 + stdlib/Sanic 宿主 + start-epoch-law.bat 统一启动（core/web/sanic）
├─ other/                    # 原始语料：词语.json（407MB 词典）+ 分词器.py + 数据处理器.py + 执行引擎提示词.md（平铺存放）
├─ tests/                    # 测试根目录，按语言划分
│  ├─ testdata.md            # 测试数据字段与执行约定（测试目录归属）
│  ├─ python/                # Python 测试（unittest discover -s tests/python）
│  └─ zig/                   # Zig 冒烟请求样例
├─ shared/                   # 共享规范与测试数据
│  ├─ spec/                  # 命令、错误、依赖边界、补充规范、功能源码映射
│  ├─ schemas/               # JSON Schema
│  ├─ vectors/               # 共享测试向量
│  ├─ prompts/               # 提示词注册内容
│  ├─ logic/                 # 逻辑策略
│  ├─ acceptance/            # 历史验收证据（只读）
│  ├─ words.json             # 共享测试词语
│  ├─ templates.json         # 共享测试模板
│  └─ task_inventory.json    # 任务清单
├─ python/                   # Python 程序源码
│  └─ superintelligence/     # 主程序源码（含 openai_service.py：epoch-law OpenAI/Ollama 兼容服务，ThreadingHTTPServer 多线程）
├─ zig/                      # Zig 程序源码与构建入口
│  ├─ src/                   # 主程序源码
│  └─ build.zig              # Zig 构建入口
├─ state/                    # 任务队列运行时存储（服务/CLI 生成，不属于 data/ 15 文件布局）
└─ tools/                    # 平台工具（Linux Python 3.15.2、Zig 0.17.1；不进入发布包；Windows 实测解释器见 python-design.md）
```

规则：

- 权威发布布局以根目录 `source/`（完整源码副本）和 `bin/`（PYZ、EXE、CMD、运行资源及 SHA256SUMS）为准；`python/dist/`、`zig/dist/` 不再是发布目录。
- 语言目录只保留程序/源码、测试、构建入口；不放配置、数据、文档。
- 知识数据集中在 `data/`；配置、测试数据、文档集中在 `shared/`，由所有语言直接共享。
- 构建缓存（如 `zig/.zig-cache/`、`zig/zig-out/`）可随时清理，不进入 source/bin 交付清单。

## 三、两语言分工

| 语言 | 入口 | 测试 | 设计文档 |
|---|---|---|---|
| Python | `python -m superintelligence` | `tests/python/` | [python-design.md](docs/python-design.md) |
| Zig | `zig build run -- [request.json | JSON]` | `zig/src` 内联测试 + `tests/zig/` 样例 | [zig-design.md](docs/zig-design.md) |

Python 是完整实现，覆盖 13 项补充规范；Zig 是基线子集，尚未实现这 13 项扩展。

## 四、运行与测试

```powershell
# Python（在仓库根目录执行）
$env:PYTHONPATH="$PWD\python"
'{"schema_version":"1.0.0","id":"demo","command":"ping","payload":{}}' | python -m superintelligence
python -m unittest discover -s tests\python -p "test_*.py" -v

# Zig
cd ..\zig
zig build
zig build run -- tests/smoke_request.json
zig build test
```

## 五、打包

```powershell
# 在仓库根目录执行；--skip-zig 表示复用 bin/ 中已有 Zig EXE
python config/build_release.py
python config/build_release.py --skip-zig
```

`source/` 保存 Python/Zig/Web/测试/配置/共享规范及小型规则、逻辑数据；`bin/` 保存 `superintelligence.pyz`、`client.pyz`、`superintelligence-zig.exe`、CMD、运行资源和 `SHA256SUMS.txt`。构建同时扫描实际输入、`source/` 与 `bin/` 的高置信秘密。旧 `package-python.ps1`、`package-zig.ps1` 仅为兼容入口，不是当前发布布局的权威说明。

## 六、数据说明

- [数据任务清单.md](docs/数据任务清单.md)：数据目录、模板、填充、规则与验收任务。
- `data/数据.json`：统一数据文件（3,629,134 行，只读语料）。第一行 `__模板__` 内嵌 4.2 `dictionary.entry` 模板；3,629,132 条待校验词条（顶层 `status=pending_validation`，无 ID，ID 由任务/消息队列分配；层级属性集成在 木/森 词条）；末行 `__时空__`（1D～3D 六元素）。语料缺失词「林」按 4.0 存于 `数据.inc`。
- `data/规则.json`：统一规则文件，4.3 七层 `layers` + A.8 `symbols` + `hierarchies` + `directions` + `policies` 6 组执行策略。
- `shared/words.json`：10 类测试词语。
- `shared/templates.json`：36 个测试模板、128 个用例。
- [testdata.md](../tests/testdata.md)：测试数据字段与执行约定（tests/ 目录归属）。
- [feature_source_map.json](shared/spec/feature_source_map.json)：功能 → 源码文件 → 函数 → 测试 → 文档。

## 七、epoch-law（EL）OpenAI 兼容服务

智能体（AI 体）名为 **epoch-law**，缩写 **EL**。服务是规范 §6 划归宿主的适配层：HTTP 端点、完整 Chat Completions 参数面、SSE 流式与 OpenAI 错误信封都在 [openai_service.py](python/superintelligence/openai_service.py)。默认使用本地确定性回复，`model_called=false`；显式启用文件模型后，外部回复程序被视为一次本地模型效果调用，响应标记 `model_called=true`、`model_provider=file`。这不是公网模型调用。

- **模型（双语言变体）**：`epoch-law(python)` 与 `epoch-law(zig)`；默认运行时为 python（写 `epoch-law`/`EL` 等价于 `epoch-law(python)`）。`epoch-law(zig)` 已登记编目，但 Zig 运行时基线尚未提供 HTTP 服务形态，调用返回稳定 503 `MODEL_RUNTIME_UNAVAILABLE`（可重试）。其他模型名返回 404 `MODEL_NOT_SUPPORTED`。
- **端点（OpenAI 兼容）**：`GET /health`、`GET /v1/models`（两个语言变体）、`GET /v1/models/{model}`、`POST /v1/chat/completions`。
- **端点（Ollama 兼容）**：`GET /api/version`、`GET /api/tags`（两个 `:latest` 变体）、`POST /api/show`、`POST /api/chat`、`POST /api/generate`（NDJSON 流式）。本项目启动器默认监听 **11433**（Ollama 官方默认端口 11434 减 1）；协议合同中的 `ollama.default_port=11434` 表示官方兼容事实，不是本项目监听默认值。
- **参数**：temperature/top_p/n/stream/stream_options/stop/max_tokens/max_completion_tokens/presence_penalty/frequency_penalty/logit_bias/logprobs/top_logprobs/response_format/seed/tools/tool_choice/parallel_tool_calls/user/service_tier/metadata/store/request_id 全部登记并校验（见 `openai_protocol_contract()` 的 `parameters` 表）。
- **消息队列**：每个请求经 `openai_to_task` 变成标准消息进入消息队列 → worker drain → 宿主回执折叠确定性应答；`request_id` 幂等（§4.3），链路 `request_id ↔ task_id ↔ message_id ↔ effect_id` 全程可追溯。
- **一键启动（三选一，不是全部同时启动）**：

```powershell
# 常用网页：HTML + dispatch + 内部同一个真实协议核心，默认 11433
.\web\start-epoch-law.bat web

# 可选 Sanic 网页宿主：HTML + dispatch + 内部同一个真实协议核心，默认 11433
.\web\start-epoch-law.bat sanic

# 只要 OpenAI/Ollama API：不提供 HTML，默认 11433
.\web\start-epoch-law.bat core
```

`web`/`sanic` 已在各自进程内启动协议核心并通过 loopback 代理，**不需要再另开 `core`**。三者当前默认端口均为 11433，同一时刻只能运行一个；需要并行时显式指定不同端口。各进程持有独立 state 根/队列，并非组成集群；一般只选一种。这里的“模型核心”默认使用本地确定性回复，不会自动启动 Ollama 应用或公网大模型；显式使用 `http` 模式时才由独立回复器访问配置的 OpenAI 兼容上游。启动器优先选择 `%LOCALAPPDATA%\Programs\Python\Python315\python.exe`，然后尝试 `py -3.15` 与 PATH `python`；`EL_PYTHON` 可覆盖解释器。

- **省内存硬盘模式**：服务不一次性加载数据文件；任务状态经 RecordStore 坐标读 + 有界页缓存访问，请求体上限 8MB，SSE 逐块写出；响应 `created` 使用确定性逻辑时间，不读系统时钟。文件回复轮询使用 `time.monotonic/sleep` 仅计算真实等待 deadline，属于已登记的宿主例外，不参与任务 ID、逻辑时间或内容哈希。

### 7.1 Web 目录与统一入口

`web/` 是 HTML 和 Web 宿主的唯一权威目录：

- `server.py`：仅标准库的 HTML/catalog/dispatch 宿主，内部启动真实 `openai_service` 核心并代理 `/health`、`/v1/*`、`/api/*`，默认端口 11433。
- `sanic_bridge.py`：可选 Sanic 25 宿主，职责与 stdlib 的网页、catalog、dispatch 和协议代理一致，默认端口 11433；不是另一套 OpenAI/Ollama 协议实现。
- `index.html`：七色循环条纹客户端，HTTP(S) 下锁定当前 origin；`file://` 直开时回退到 `127.0.0.1:11433`，完整浏览器验收仍未完成。
- `start-epoch-law.bat`：`core`、`web`、`sanic` 三种模式，默认均为 11433；只传一个端口号时兼容原 Ollama 启动方式，进入 `core`；`web http`/`sanic http` 启用 HTTP 上游回复器。
- `file_model_reply.py`：独立文件回复器，不导入 TaskEngine、不提交 receipt；默认确定性模拟，`--http-config` 可调用 OpenAI 兼容上游，`--check-config` 只校验配置与环境变量 Key。
- `config/model.json`：HTTP 上游配置模板。`enabled=false` 默认关闭；密钥只从 `api_key_env` 指定的环境变量读取，非回环地址强制 HTTPS。详见根目录 [目录说明.md](../目录说明.md) 第三章。

### 7.2 文件模型请求/回复协议

文件通道默认关闭。只有显式传入 `--file-model` 或向 `serve()/run_chat_completion()` 注入启用配置时才创建以下目录：

```text
<file-model-root>/
  requests/fm-<sha256(task_id + NUL + effect_id)[:32]>.json
  replies/fm-<同一身份>.json
  archive/requests/...   # 成功 receipt 折叠后归档
  archive/replies/...
```

请求 JSON 的字段：

| 字段 | 含义 |
|---|---|
| `schema_version` / `protocol` | `1.0.0` / `file-model-request-reply` |
| `request_id` | task/effect 派生的文件身份，不是原始用户文本 |
| `task_id` / `effect_id` / `receipt_id` | 与既有任务、待处理 effect 和预期回执绑定 |
| `model` / `messages` / `params` | 模型名、消息和已过滤参数；递归拒绝秘密字段 |
| `created_logical_time` | 任务创建序号，不使用墙钟 |
| `reply_to` | 相对 file-model root 的回复路径，禁止绝对路径、`..` 和符号链接 |

回复必须原样回传 `request_id`、`task_id`、`effect_id`、`receipt_id`，且 `status` 必填。成功时 `status` 为 `success`/`succeeded`/`completed`，`result` 至少包含非空字符串 `content`；建议同时给 `role=assistant`。失败时使用 `failed`/`error`/`timeout`/`rate_limited` 等状态和 `error` 对象。服务把 `result.producer` 统一为 `file-model`，外部回复器自己的名称保留在 `responder`。

回复由 `openai_service` 转换为现有 `TaskEngine.receipt`，因此仍经过 effect 绑定、receipt 去重、幂等冲突、任务状态和结果持久化。相同 request_id 的 HTTP 重放返回原任务；已完成任务的 provider 来源从持久化结果恢复。失败回执不会被当成成功，任务可能按既有重试策略回到 `queued`，应以 `task.view` 为准。

默认限制：等待 30 秒、轮询 0.2 秒、单文件 4MiB、请求/回复总预算 16MiB。可通过 CLI 的 `--file-model-timeout` 调整等待；嵌入宿主可注入 `FileModelConfig` 调整全部边界。允许的 timeout 为 0.05–3600 秒，单文件上限 1KiB–16MiB，总预算最高 256MiB。Web 代理超时为 `max(120 秒, 文件等待 + 30 秒)`，因此较长文件等待不会先被代理以 502 截断；临时 JSON 使用 O_EXCL 独占创建，请求、回复、临时文件和归档目标均检查相对路径及父目录链接；Windows 通过 `lstat().st_file_attributes` 识别 Junction 和其他 reparse point，不能仅依赖 `is_symlink()`，root 自身及逐级父目录同样拒绝。

主要错误：`FILE_MODEL_TIMEOUT`→504；`FILE_MODEL_REPLY_MISMATCH`、`FILE_MODEL_REQUEST_EXISTS` 和 receipt 冲突→409；配置/根目录/路径错误→400；非法或超大回复、I/O、上游失败→502。所有错误码均登记在 `shared/spec/error_catalog.json`，具体 HTTP 映射以 `openai_service._status_for` 为准。

独立回复器示例：

```powershell
python web/server.py --port 11433 --file-model --file-model-root state/file-model
python web/file_model_reply.py --root state/file-model --limit 1
# 发布 PYZ：python bin/client.pyz reply --root state/file-model --limit 1
```

`--once` 处理一个请求，`--limit N` 处理有限批次，`--watch` 持续轮询至 Ctrl+C；`--content` 可指定固定回复文本。不带 `--http-config` 时只做确定性模拟，不代表真实大模型质量。带 `--http-config config/model.json` 时调用 OpenAI 兼容 `chat/completions`；`--check-config` 可省略 `--root`，只检查配置和 Key。上游失败会形成失败回执，不伪造成功内容。

## 八、当前边界

- Zig 未实现 13 项补充规范，跨语言对等实现待补。
- 部分普通回归会重建 `shared/acceptance/` 证据；串行测试后须按事前哈希清单核对并恢复，不能把测试产物当成本轮人工验收结论。
- Python `ping` 的 `runtime_version` 固定声明为 3.15（协议常量，不是解释器自报版本）；Windows 已实测 Python 3.13.17 与 3.15.3，最低兼容基线仍为 3.11+。
