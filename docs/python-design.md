# Python 语言设计文档

## 设计要点

- 分层：命令入口 → 契约/错误 → 存储/索引 → 任务编排 → 分词/时空/适配领域算法。
- 13 项补充规范均由独立公开函数承载，函数与测试的对应关系见 `shared/spec/feature_source_map.json`。
- 确定性实现：只用标准库、整数/十进制字符串和稳定错误码；不读系统时钟、随机源或网络。

## 环境

- 兼容基线：Python 3.11+；2026-12-09 已在 Windows 实测 3.13.17 与 3.15.3。
- 本机 3.15.3：`%LOCALAPPDATA%\Programs\Python\Python315\python.exe`；原 3.13.17 保留，默认 PATH 未改。
- `tools/python-3.15.2` 是随附的 Linux 运行时，不能当作 Windows `python.exe`；其 3.15 分支最新维护版已核实为 3.15.3，但该 Linux 工具目录本轮未替换、未在 Windows 上运行。
- `python/superintelligence` 仅使用标准库；标准库 Web 宿主同理。可选 `web/sanic_bridge.py` 使用 Sanic，3.15 独立环境已安装并验证 **25.12.1**；原始数据工具 `other/数据处理器.py` 可懒加载 **tqdm 4.70.1**。二者都不是核心依赖。
- 工作目录：`python/`（直接运行模块时）；全仓测试与 Web 启动在仓库根目录执行。

## 入口

```powershell
cd python
'{"schema_version":"1.0.0","id":"demo","command":"ping","payload":{}}' | python -m superintelligence
python -m superintelligence --file request.json
python -m superintelligence '{"schema_version":"1.0.0","id":"demo","command":"segment","payload":{"text":"人工智能"}}'
```

- 成功：退出码 0，输出一行 JSON 信封。
- 业务错误：退出码 1，输出稳定错误信封。

## 模块与功能

| 文件 | 职责 | 关键公开函数 |
|---|---|---|
| [superintelligence/cli.py](../../python/superintelligence/cli.py) | 命令分发、信封与错误处理 | `dispatch`, `handle_request`, `main` |
| [superintelligence/contracts.py](../../python/superintelligence/contracts.py) | 错误码、规范化 JSON、哈希、整数/码点 | `StableError`, `canonical_json`, `content_hash`, `integer`, `codepoint_offsets` |
| [superintelligence/segmentation.py](../../python/superintelligence/segmentation.py) | 分词 1～3 层基线、4～7 层扩展、单元关联、层级比较 | `segment`, `segment_stream`, `text_offsets`, `compare_space_hierarchy`, `compare_degree`, `compare_range`, `compare_value`, `compare_emotion` |
| [superintelligence/spacetime.py](../../python/superintelligence/spacetime.py) | 六槽位、扩缩、分层相交、渗透、合并、轨迹视图 | `six_add_subtract`, `six_scale`, `expand_shrink`, `intersect_layers`, `penetrate_steps`, `merge_intrusion`, `collision_trajectory_view`, `execute_operation` |
| [superintelligence/adapters.py](../../python/superintelligence/adapters.py) | 文本/模态到时空与轴映射 | `map_language_scene`, `map_axis_profile`, `multimodal_map`, `task_view` |
| [superintelligence/storage.py](../../python/superintelligence/storage.py) | JSONL 权威记录、索引、快照、压缩 | `RecordStore`, `merge_frequency_updates` |
| [superintelligence/inode.py](../../python/superintelligence/inode.py) | `.inode` 派生索引编解码 | `encode_inode_index`, `decode_inode_index` |
| [superintelligence/task_engine.py](../../python/superintelligence/task_engine.py) | 任务、队列、worker、重试、恢复 | `TaskEngine`, `openai_to_task` |
| [superintelligence/preparation.py](../../python/superintelligence/preparation.py) | 运行前准备与上下文 | 准备/上下文函数 |
| [superintelligence/prompts.py](../../python/superintelligence/prompts.py) | 提示词注册、渲染、候选校验 | `prompt.registry` 等 |
| [superintelligence/logic_registry.py](../../python/superintelligence/logic_registry.py) | 逻辑注册、调用、校验 | `LogicRegistry` |
| [superintelligence/file_lock.py](../../python/superintelligence/file_lock.py) | 跨进程文件锁 | 锁实现 |
| [superintelligence/identifiers.py](../../python/superintelligence/identifiers.py) | 标识符生成/校验 | 标识符函数 |
| [superintelligence/resource_report.py](../../python/superintelligence/resource_report.py) | 资源报告 | 报告函数 |
| [superintelligence/validation.py](../../python/superintelligence/validation.py) | 请求校验辅助 | 校验函数 |
| [superintelligence/util.py](../../python/superintelligence/util.py) | 参数读取与通用工具 | `require_*`, `int_or_string` |

13 项补充规范与函数的精确对应关系见 [../shared/spec/feature_source_map.json](../spec/feature_source_map.json)。

## 命令路由

`cli.py` 的 `ALL_COMMANDS` 汇总三类命令：

- `SUPPORTED_COMMANDS`：主命令集（segment、storage、spacetime、task、queue 等）。
- `FOUNDATION_V2_COMMANDS`：数值/树/配置/存储补充命令。
- `CONTEXT_TASK_COMMANDS`：`context.describe`、`task.events`、`task.replay`。

SUP 扩展能力主要通过 `segment`（rules/return_options）、`spacetime.operate`（operation + input）、`spacetime.intersect`、`spacetime.penetrate`、`spacetime.merge` 及 Python 公开函数访问。

## 测试

```powershell
cd python

# 13 项 SUP 定向测试
python -m unittest tests.test_segmentation_sup_v1 tests.test_spacetime_sup_v1 tests.test_adapters_sup_v1 tests.test_inode_codec -v

# 数据文件与功能映射校验
python -m unittest tests.test_testdata_catalog -v

# 既有 P0 回归（示例）
python -m unittest tests.test_segmentation_p0 tests.test_segment_stream_p0 tests.test_storage_p0 -v
```

注意：`tests.test_*_acceptance` 中的部分用例会重写 `shared/acceptance` 证据，普通回归不要全量运行。

## 打包

```powershell
# 在仓库根目录执行
powershell -ExecutionPolicy Bypass -File .\config\package-python.ps1
```

产出 `python/dist/superintelligence.pyz`，并执行一次 `ping` 冒烟。运行方式：

```powershell
python dist/superintelligence.pyz '{"schema_version":"1.0.0","id":"demo","command":"ping","payload":{}}'
```

说明：zipapp 不是原生二进制，目标机仍需 Python 解释器；若需要单文件原生可执行程序，需另行引入 PyInstaller 等第三方工具（当前未使用）。
