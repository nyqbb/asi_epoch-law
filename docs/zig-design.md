# Zig 语言设计文档

## 设计要点

- 定位：Python 命令集的跨语言基线子集，使用同一套一行 JSON 信封。
- 结构：`main.zig` 读请求，`commands.zig` 路由，领域逻辑拆到 `text`、`segment`、`spacetime`、`frequency`、`prompt`。
- 测试：单元测试内联在 `src/*.zig`，由 `zig build test` 执行；`tests/` 放请求样例。
- 边界：13 项 SUP 扩展尚未在 Zig 侧实现，不伪造与 Python 对等的结果。

## 环境

- Zig 0.17.1（`zig version` 已验证）。
- 无第三方包依赖。
- 工作目录：`zig/`。

## 构建、运行、测试

```powershell
cd zig

zig build                       # 构建并安装到 zig-out/bin/
zig build run -- ../../tests/zig/smoke_request.json
zig build run -- '{"schema_version":"1.0.0","id":"demo","command":"ping","payload":{}}'
zig build test                  # Zig 单元测试
```

`zig-out/bin/superintelligence-zig`、`superintelligence-zig.exe` 与 `.pdb` 为构建产物。

## 支持的请求

Zig CLI 是 Python 命令集的子集：

| 命令 | 说明 |
|---|---|
| `ping` | 版本与支持命令 |
| `text.offsets` | 码点/UTF-8 偏移 |
| `frequency.add` | 频次加法与上限策略 |
| `segment` / `segmentation` | 分词基线（degraded 模式） |
| `spacetime.guard` | 六槽位/维度校验 |
| `direction.transform` | 方向变换 |
| `six.validate` | 六槽位结构校验 |
| `prompt.render` | 提示词渲染 |
| `test.run` | 内置测试向量 |

请求格式与 Python 一致：一行 JSON 信封，`command` + `payload`。请求样例见 [smoke_request.json](../../tests/zig/smoke_request.json)。

## 源码结构

| 文件 | 职责 |
|---|---|
| [src/main.zig](../../zig/src/main.zig) | CLI 入口、请求读取与信封输出 |
| [src/commands.zig](../../zig/src/commands.zig) | 命令路由与 `supported_commands` |
| [src/segment.zig](../../zig/src/segment.zig) | 分词基线 |
| [src/spacetime.zig](../../zig/src/spacetime.zig) | 六槽位、守卫、方向变换 |
| [src/text.zig](../../zig/src/text.zig) | 文本与码点/UTF-8 偏移 |
| [src/frequency.zig](../../zig/src/frequency.zig) | 频次运算与溢出策略 |
| [src/jsonutil.zig](../../zig/src/jsonutil.zig) | JSON 读写工具 |
| [src/prompt.zig](../../zig/src/prompt.zig) | 提示词注册/渲染 |
| [src/test_runner.zig](../../zig/src/test_runner.zig) | 内置测试向量执行 |

13 项补充规范（SUP-00-06、30-06、40-06～40-09、70-02、70-07、80-07 等）目前未在 Zig 侧实现；跨语言对照待补。对应状态记录在 [../shared/spec/feature_source_map.json](../spec/feature_source_map.json)。

## 打包

```powershell
# 在仓库根目录执行
powershell -ExecutionPolicy Bypass -File .\config\package-zig.ps1
```

脚本执行 `zig build -Doptimize=ReleaseSafe`，并把 `zig-out/bin/` 下的二进制复制到 `zig/dist/`，同时输出 SHA-256。
