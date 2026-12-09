# 测试数据与测试清单说明

测试数据放在共享目录 `shared/`，由 Python 与 Zig 共用；测试代码位于 `tests/python/`（50 个模块）与 `tests/zig/`。本文件随目录结构与测试结果同步更新（2026-12-09）。

## 1. 测试数据文件

- [shared/words.json](../shared/words.json)：10 个类别、53 个测试词语，覆盖词典词、未登录词、符号、混合书写、数字单位、方向层级、程度价值情感、句子、边界异常、步骤序列。
- [shared/templates.json](../shared/templates.json)：36 个测试模板、128 个用例，覆盖 13 项补充规范。
- [shared/spec/feature_source_map.json](../shared/spec/feature_source_map.json)：功能 → 源码文件 → 函数 → 测试 → 文档映射。
- [shared/vectors/](../shared/vectors/)：跨语言核心向量（34 个，Python/Zig 逐字段对照）。
- [tests/zig/smoke_request.json](zig/smoke_request.json)：Zig CLI `segment` 冒烟请求。
- [shared/acceptance/](../shared/acceptance/)：历史验收证据基线。部分验收测试会重建这些 JSON；测试后必须按事前清单核对哈希，或从已校验备份恢复，不能把测试重写当作本轮文档/实现变更。

`shared/words.json` 字段：

- `categories[]`：类别，含 `id`、`name`、`purpose`、`items`。
- `items[]`：`id`、`text`、`tags`、`expected`。
- `expected` 是人工审阅观察点，不是完整机器断言。

`shared/templates.json` 字段：

```json
{
  "id": "SEG-01",
  "requirement": "SUP-30-06",
  "area": "segmentation",
  "title": "第4层短语标注不改变分词",
  "entrypoint": {"kind": "python_function", "module": "superintelligence.segmentation", "function": "segment"},
  "cases": [
    {"name": "phrase_mark", "input": {"text": "人工智能"}, "expect": {"phrases": [{"span": {"start": 0, "end": 4}}]}}
  ]
}
```

- `entrypoint.kind` 目前为 `python_function`。
- 特殊输入形态：
  - `six_add_subtract` / `six_scale` / `expand_shrink`：`{payload, op}`。
  - `segment_stream`：`{payload, chunks}`。
  - `execute_operation`：`{operation, payload}`。
- `expect`：子集匹配；对象按键、数组按下标，未列出的字段不比较。
- `expect_error`：必须抛出对应 `StableError.code`，与 `expect` 二选一。

## 2. 测试模块清单（50 个）

| 领域 | 模块 |
|---|---|
| 存储/索引 | `test_storage_p0`、`test_storage_20_acceptance`、`test_batch_read_20_08`、`test_compaction_p0`、`test_bounded_cache`、`test_inode_codec`、`test_json_numeric_tree`、`test_resource_context_p0` |
| 分词/规则 | `test_segmentation_p0`、`test_segmentation_sup_v1`、`test_segmentation_30_acceptance`、`test_segment_stream_p0`、`test_segment_storage_spacetime`、`test_text_normalization_10_02`、`test_supplement_rules` |
| 时空/多模态 | `test_spacetime_sup_v1`、`test_spacetime_40_acceptance`、`test_adapters_p0`、`test_adapters_sup_v1`、`test_multimodal_70_acceptance` |
| 任务/队列/恢复 | `test_task_50_acceptance`、`test_task_recovery_p0`、`test_task_prompts_adapters_cli`、`test_queue_worker_p0`、`test_recovery_idempotency`、`test_retry_control_p0`、`test_identity_recovery_context`、`test_effect_semantics_final` |
| 逻辑/提示词/模型 | `test_logic_prompts_p0`、`test_logic_task_p0`、`test_openai_service`、`test_file_model`、`test_new_commands_p0`、`test_preparation_p0`、`test_preparation_25_acceptance` |
| 契约/规范/发布工具 | `test_contract_catalogs`、`test_spec_registry`、`test_validation_p0`、`test_command_schema_runtime`、`test_foundation_acceptance`、`test_composition_60_acceptance`、`test_view_90_acceptance`、`test_client_release` |
| 端到端 | `test_e2e_acceptance`、`test_e2e_lineage_final`、`test_e2e_scene_final`、`test_e2e_storage_final`、`test_e2e_task_final`、`test_cross_language`、`test_testdata_catalog` |

## 3. 已测试条目（当前结果）

| 项目 | 结果 |
|---|---|
| Python 统一全量 | **3.15.3：共 804 项，803 项通过，1 项跳过，0 失败，382.498s**（2026-12-09 升级后串行重跑；跳过项为 `test_resource_context_p0` 的 Unix-only RSS 断言）。**3.13.17 基线同为 804 项、803 通过、1 跳过、0 失败，417.342s**（R3 Junction 修复后）。`test_file_model` 现有 18 项；3.15 首轮 45 项定向测试中 `/api/generate` 曾出现一次 8 秒文件回复超时，单独用例 1.045s、整模块 18/18（3.445s）及全量均通过，未据此宣称该偶发已被根因定位。错误目录已登记 12 个 `FILE_MODEL_*` 码；此前轮次的失败/修复历史保留在规格与实施登记中 |
| 启动器三模式（3.15.3） | `core`：health/真实聊天 200、`/` 为 404；`web`：HTML 200、OpenAI 聊天 200、`task.view.payload.state=succeeded`；`sanic`：Sanic 25.12.1 下同样通过。三者均自动包含协议核心，不另开 `core`；`EL_STATE_ROOT` 隔离状态与 `EL_PYTHON` 强制 3.13 均实测有效。Sanic 在 3.15 有 `asyncio.get_event_loop_policy` 等弃用警告（Python 3.16 前需复核），当前无功能失败 |
| 逐模块独立进程运行 | **50/50 通过**（防止模块间状态或导入路径掩盖问题；R3 修复后本轮 415.999s） |
| 98 项未完整验证父任务遍历 | 475 个测试引用，去重后 **341/341 节点通过**，0 失败、0 跳过；只证明登记测试可执行且通过，**未批量改为 `tested`** |
| EX-SEG 非 tested 项遍历 | 24 项 `implemented_unverified` + 6 项 `blocked_spec`，去重后 **33/33 节点通过**；状态不升级，规范阻塞不解除 |
| 真实浏览器客户端 | `web/index.html` + `web/server.py`；页面自测 **9/9 PASS**；手工非流式/SSE 对话、7 个命令示例、逻辑/规则读取通过，控制台无错误、无外部资源请求 |
| 独立真实 HTTP 客户端（历史轮次） | 当时经 `127.0.0.1:8088` 完成 **30/30 检查**：OpenAI/Ollama、SSE/NDJSON、幂等重放/409、密钥/参数/模型/运行时错误、真实命令分发及 `data/` 写保护；当前默认端口已统一为 11433 |
| 无第三方包启动 | `python -S web/server.py` 且不设置 `PYTHONPATH`，目录与真实分词请求通过；仅标准库和本仓库 `python/superintelligence` |
| Zig 单元测试 | **24/24 通过**（`zig build test`） |
| 跨语言向量 | **34/34 通过**（Python 预期、Zig 预期、逐字段一致） |
| 提示词 | PR-01～PR-16 共 16 份：注册表、变量、正文与 `docs/超级智能.md` §5.4.2/§5.4.3 逐字一致 |
| 端到端 | E2E-01～E2E-24 全部通过，167/167 覆盖检查 |
| 业务数据 | `data/数据.json` 可逐行流式读取；「林」等词条可按词键/状态/坐标查询；`data/` 写入被拒绝 |
| 外部模型配置 | `openai-default-v1` 可按 `api_config_ref` 解析非敏感参数，密钥仅保留引用 |
| 补充规范 | 13/13 已实现并登记（`shared/spec/implementation_checklist.md`） |
| 发布分离（2026-12-09 上一轮） | `source/` 为生成的完整源码发布副本，`bin/` 为 PYZ/Zig EXE/启动脚本/小型资源；当时 68/68 SHA-256 匹配。Python PYZ、Zig EXE、`el-cli.cmd`、客户端 PYZ 和独立临时副本均实际运行；本轮新增模型配置后以 `bin/build-info.json` 和新的哈希清单数量为准 |
| 最终扩展 API 冒烟 | stdlib、Sanic、`bin/client.pyz`、`source/`、脱离工作区的独立复制 bin **各 20/20 PASS**。覆盖 health、OpenAI models/model detail/chat/SSE、Ollama version/tags/show/chat/generate、命令分发、逻辑二次读取、16 份提示词、chat/generate task.view 回查、幂等重放/409、未知模型、Zig 503、秘密字段 400、未知模型/路由 404、405 JSON、HEAD 空响应体、自定义方法、未知 POST/`Transfer-Encoding: chunked` 后连接复用、代理与 `/api/dispatch` 双入口真实 8MiB+1 请求体 413；Sanic 与 stdlib 使用一致 JSON 错误信封 |
| 文件模型真实闭环 | `test_file_model` **18/18**（R3 增加两类 Windows Junction 回归后）；file-stdlib、file-sanic、file-bin、file-isolated 各 **4/4**。独立 `web/file_model_reply.py` 进程真实读写 JSON，不经 mock receipt；覆盖 OpenAI 非流式/SSE、Ollama chat/generate、task.view、幂等重放及重放 provider 一致性；负向覆盖 504、Web 代理 504、失败回执不标记成功、缺 status、坏 JSON、错关联、重复冲突、不可读/超大文件、路径穿越、回复/临时/归档符号链接、预建 archive 目录 symlink/Junction 及写请求前 Junction |
| 密钥审计 | 开发实际输入、`source/`、`bin/` 共 0 个高置信阻断；扫描所有文件（含 PYZ/EXE 原始字节、ZIP/PYZ 及嵌套归档成员、UTF-8/UTF-16），报告不含秘密值。现有 `openai-default-v1` 仅含 `api_key_ref`/`base_url_ref`，常见 OpenAI 环境变量未设置。未做外部模型调用验证 |

## 4. 未测试/未覆盖条目（不得宣称完成）

| 条目 | 状态 |
|---|---|
| 真实外部模型生成质量、联网搜索 | 未测试；默认仍为本地确定性回复，HTTP 上游仅用本地假 OpenAI 兼容服务验证 |
| 外部真实模型/提供商 HTTP、公网鉴权、SDK、回调与限流传输 | 未调用真实公网模型；本地 loopback OpenAI 兼容上游的 Bearer 鉴权、请求模型和成功回复已实测，OpenAI/Ollama 协议、浏览器、SSE/NDJSON、幂等与错误分支已由 `web/` 实测；不能外推到具体云厂商、公网宿主或限流计费边界 |
| 媒体解码（图像/音频/视频原始格式） | 未测试；仅多模态字段与坐标契约 |
| 跨主机/跨进程协调与分布式锁 | 未测试；仅本机文件锁与单机队列 |
| Zig 全功能对等实现 | 部分完成；24 项单元测试与 34 向量通过，业务算法对等仍待补 |
| 超大规模性能、内存与耗时证明 | 未测试 |
| 未定义的高维时空公式 | 规范未定义，不实现 |
| 98 项 `implemented_unverified` 父任务 | 本轮已遍历并通过全部登记测试，但备注所列完整验收、规模、Zig 或外部环境缺口未完成，故状态不变 |
| 24 项 EX-SEG `implemented_unverified` | 登记节点已遍历通过；完整 Schema/样例、黄金语料、双语言操作符、排序公式、审核与规模证据仍按原备注待补 |
| 词条状态升级（`pending_validation` → 生效） | 未进行；3,629,132 条词条仍不进入默认生效视图 |
| 父任务 `blocked_spec` | 当前 0 项；EX-SEG 专项仍有 6 项 `blocked_spec`（比较映射/图评分/最终校准公式未定义） |
| `data/数据.json` 按键查询性能 | 当前业务读取为流式扫描；显式词键也可能读完 2.38GB 主文件，不能把 `.inode` 存在误报为已用于该查询路径 |
| `file://` 双击直开完整业务 | HTML 提供本机 API 回退，`Origin:null` CORS 预检/响应头已实测；但自动化浏览器禁止 file URL，Edge 无头未产出可用 DOM/CDP 证据，因此未宣称完整验收 |
| 一键清空工具实际执行 | 已写 `other/clear_data.py`，但按用户要求本轮未执行真实或临时清空；备份/模板保护仅经源码与计划检查，实际恢复演练未做 |
| 公网外部大模型接入 | 未调用真实外部模型；默认 deterministic。显式使用 `--http-config` 时由独立回复器访问 OpenAI 兼容 chat/completions，密钥仅从 `api_key_env` 指定的环境变量读取；非回环地址强制 HTTPS。密钥不得进入浏览器、任务请求、文件请求、model.json 或发布包 |

## 5. 执行顺序与命令

```powershell
# 全量（仓库根目录）
$env:PYTHONPATH=(Get-Location).Path+'\python'
python -m unittest discover -s tests\python -p "test_*.py" -q

# 单个模块独立运行
$env:PYTHONPATH=(Get-Location).Path+'\python;'+(Get-Location).Path+'\tests\python'
python -m unittest test_logic_prompts_p0 -q

# Zig
zig build test --summary all   # 在 zig/ 下执行

# 跨语言向量（包含在 Python 全量中）
python -m unittest test_cross_language -q

# 真实本地客户端（标准库宿主仅使用标准库与本仓库 Python）
python web/server.py --host 127.0.0.1 --port 11433
# 浏览器打开 http://127.0.0.1:11433/ ，在“真实链路自测”页运行全部检查。
```

客户端默认把任务/队列等运行状态写入 `state/client/`；`data/` 始终只读。可用 `--state-root` 指向其他临时目录，`--no-browser` 禁止自动打开浏览器。`python -S web/server.py` 可验证不加载 site-packages 的启动路径（仍需本机 Python 3.11+ 解释器）。

可选 Sanic 桥（需宿主机已安装 Sanic，不属于核心依赖）：

```powershell
python web/sanic_bridge.py --host 127.0.0.1 --port 11433 --no-browser
python tests/smoke_client_release.py --url http://127.0.0.1:11433 --label sanic

# 通用扩展冒烟：对已经运行的任意宿主执行 20 个检查步骤
python tests/smoke_client_release.py --url http://127.0.0.1:11433 --label stdlib

# 文件模型：先以文件模式启动宿主，再在另一个终端运行回复器/冒烟
python web/server.py --port 11433 --file-model --file-model-root state/file-model
python web/file_model_reply.py --root state/file-model --limit 1
python tests/smoke_file_model.py --url http://127.0.0.1:11433 --root . --file-root state/file-model --state-root state/client
```

发布构建与分离运行：

```powershell
python config/build_release.py          # 生成 source/ 与 bin/，并扫描高置信密钥
bin\el-cli.cmd --file request.json
bin\el-client.cmd                       # http://127.0.0.1:11433/
```

`EL_HOME`、`EL_SHARED_ROOT`、`EL_DATA_ROOT`、`EL_STATE_ROOT` 可显式指定资源根。`source/` 是由开发树单向生成的源码副本，`bin/` 是可执行发布区；不要分别手工编辑两份源码。`bin/data/` 与 `source/data/` 仅含规则、逻辑和索引，不含 2.38GB 词典、记忆或日志；完整开发/交付包根目录的 `data/` 仍保留全部 15 个权威文件。

当前 `tools/`、`trae/`、`.screenshots/` 中，前两者为普通目录，截图目录使用点前缀；`tools/` 是本机随附的 Linux 运行时/工具（不进入 `source/`/`bin/`），`trae/specs/` 是历史需求、任务与独立复核记录。根目录 `目录说明.md` 是最新目录与配置入口，两份中文规范现位于 `docs/`。

清空工具只编写、本轮未执行。其真实使用方式为 `python other/clear_data.py --dry-run` 先查看计划，再不带 `--dry-run` 交互确认；自动化必须显式 `--yes`。默认仅保留 `数据.json` 的 `__模板__` 行并清空其他组，`--keep-config` 可保留规则/逻辑。**data/ 下所有原文件均保留，只清空/截断内容，不删除 `.inode` 或其他文件**；执行前会完整备份到 data 目录旁，实际清空和备份恢复仍需用户在明确时间自行验证。

1. `tests/python/test_testdata_catalog.py`：校验两个共享 JSON 的结构、ID 唯一性与引用完整性。
2. `test_segmentation_sup_v1.py`、`test_spacetime_sup_v1.py`、`test_adapters_sup_v1.py`、`test_inode_codec.py`：执行实际行为。
3. 需要两阶段的模板（PEN-02、MRG-02）应把上一阶段实际输出回填到下一阶段输入。

## 6. 约束

- 数值只用整数或十进制字符串，禁止浮点判定。
- 需要存储根时使用显式临时目录；测试不得写仓库 `data/` 或真实用户目录。
- 不改写 `shared/acceptance/` 历史证据。
- 2026-12-09 客户端/遍历核查：`data/` 保持 15 个文件；5 个 JSON 与小型索引的 SHA-256 未变，261,297,812 字节的 `数据.inode` 大小和修改时间未变（未对该大文件重算全量 SHA-256）。
- 测试中的 `python/tests/...` 字样是历史证据节点标识（与只读验收 JSON 对应），不是当前文件系统路径；当前代码路径统一为 `tests/python/`。
