#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================
JSONL 原始数据处理器（两遍扫描架构 + 内存优化）
================================================================

◆ 如何调用 / 参数说明（重点）
----------------------------------------------------------------
  【命令行方式】（必须指定文件名，否则显示帮助）

      python3 jsonl_processor.py <JSONL 文件路径>

      例:
          python3 jsonl_processor.py data.jsonl
          → 处理 data.jsonl，生成 data.inode 索引文件
          → 原文件被原地修改为紧凑有序的 JSONL

  【模块导入方式】（被 import 时不触发任何安装/执行操作）

      from jsonl_processor import proc_jsonl

      # 完整处理流程（显示进度条）
      result = proc_jsonl("data.jsonl")

      # 完整处理流程（不显示进度条，适合被其他程序调用）
      result = proc_jsonl("data.jsonl", proc_show_progress=False)

  【参数说明】

      proc_jsonl(proc_file_path, proc_show_progress=True)
          proc_file_path     : str  — 要处理的 JSONL 文件路径
          proc_show_progress : bool — 是否显示进度条（默认 True）
                                      被 import 调用时可设为 False

  【返回值】

      proc_jsonl() 返回 dict:
          {
              "file_path":   str,  — 处理后的数据文件路径（原地修改）
              "inode_path":  str,  — 生成的 .inode 索引文件路径
              "entry_count": int,  — 唯一 key 数量
              "log_path":    str   — 日志文件路径
          }

  【输出文件】

      data.jsonl — 原文件被原地修改为紧凑有序的 JSONL
      data.inode — 索引文件（trie 树 DFS 结构，JSONL 格式）
                   第一行（root）：所有首字的 type=1 跳转条目（key=单字符）
                   后续行：DFS 先深后浅排列，每行含 type=0 词叶子和 type=1 字符跳转
                   type=0: key=""（空字符串），[0, "0x...", "0x..."] → 指向 .jsonl 数据文件偏移
                   type=1: key=单字符，[1, "0x...", "0x..."] → 指向子节点头部行在 .inode 文件中的偏移

◆ 功能概述
----------------------------------------------------------------
  对 JSONL 格式的原始数据进行清理、排序、重组，并构建 inode 索引。
  处理后生成两个文件：
      .jsonl  — 紧凑有序的数据源（每行一个 JSON 对象）
      .inode  — 索引文件（trie 树 DFS 结构，JSONL 格式）
                第一行为 root（总入口），后续行按 DFS 先深后浅排列
                每行含 type=0 词叶子（key=""）和 type=1 字符跳转（key=单字符）

  设计原则一：能用递归就用递归，不能用递归才用循环。
  设计原则二：内存中用 pickle 二进制 JSON（Python 自带），
              偏移量以整数形式存储（替代十六进制字符串），
              可配合 array.array 等紧凑容器提升内存效率；
              数据处理时反序列化为原生 dict/list，用完立即销毁释放内存。
              文件输出时才序列化为标准 JSON 文本。
  设计原则三：命名分类统一——所有函数/变量的第一个单词为分类前缀。
  运行方式：支持命令行直接运行，也支持 import 后函数调用。

  【pickle 二进制 JSON 原则】
      Python 自带的 pickle 模块是原生二进制序列化格式，
      比 JSON 文本更紧凑、加载更快，相当于"二进制 JSON"。
      本模块用 pickle 做中转存储，避免大 dict/list 常驻内存：
        1. 扫描结果 → pickle.dump 到 .pkl 中转文件 → del 内存变量
        2. 需要时 pickle.load 读回 → 用完立即 del + gc.collect()
        3. 最终输出文件仍为标准 JSON 文本（.jsonl/.inode）
      仅在以下边界处发生格式转换：
        - JSON 文本文件 ↔ json.loads/dumps ↔ 内存 dict/list
        - 内存 dict/list ↔ pickle.loads/dump ↔ .pkl 二进制中转文件

  【整数偏移量原则】
      索引中的偏移量以 Python 整数形式存储（替代十六进制字符串），
      整数比字符串更省内存，且可放入 array.array 等紧凑容器。
      仅在生成 .inode 文件输出时，才通过 util_format_offset 转为
      十六进制字符串写入文件。

  【内存回收原则】
      每个处理步骤结束后，手动销毁该步骤产生的所有临时变量，
      并调用 gc.collect() 强制垃圾回收，确保内存不累积。
      遵循"谁创建、谁销毁"的原则，函数内部变量在返回前清理。

  【命名分类原则】
      所有函数、变量、类的第一个单词为分类前缀，一眼可知归属：
        util_  — 工具函数（偏移格式化等）
        mem_   — 内存管理（pickle 中转、垃圾回收）
        trie_  — Trie 树构建（构建、偏移计算、DFS 写入）
        scan_  — 扫描阶段
        clear_ — 清理阶段
        sort_  — 排序阶段
        move_  — 移动阶段
        inode_ — Inode 索引相关
        swap_  — 中转文件相关
        proc_  — 主处理流程
        cli_   — 命令行/交互入口
        prog_  — 进度条相关
        log_   — 日志记录相关
        dep_   — 依赖管理

◆ 处理原理（两遍扫描 + 七步流程）
----------------------------------------------------------------
  第一遍扫描（数据整理）：
      获取当前目录 → 清除重复数据 → 移动数据到末尾 →
      移动数据到头部 → 截断尾部。

  步骤一：扫描文件 (scan_jsonl)
      从头到尾逐行读取 JSONL 文本 → json.loads 解析为原生 dict → 提取 key。
      同一 key 多次出现时以后者覆盖前者（保留最后一条，即清除重复数据）。
      空行、纯空白行、格式错误的行直接跳过。
      索引中的偏移量以整数元组形式存储（(起始偏移, 结束偏移)）。
      结果通过 pickle 存入 .pkl 中转文件，内存变量立即回收。

  步骤二：清除无效区域 (clear_invalid_regions)
      从 .pkl 加载索引 → 直接在原文件上操作，把不在索引中的区域用空格填充。
      包括：空行、前导空格、重复数据、末尾垃圾数据。
      有效数据的内容和位置保持不变。
      用完索引后立即 del + gc.collect()。

  步骤三：索引排序 (sort_index_by_swap)
      从 .pkl 加载索引 → 内存中排序（长度降序 + 同长度字符升序 a→z）。
      排序后写回 .pkl，内存变量立即回收。

  步骤四：移动数据到末尾 (move_data_to_end)
      从 .pkl 加载索引 → 将所有有效数据从原位置移动到文件末尾，逆向紧密排列。
      为什么先移到末尾而不是直接移到开头？
          避免读写区域重叠导致数据被覆盖。
      无内存缓冲版：逐条读取 → 清洗（去前后空白、补换行）
           → 从文件末尾向前逆向写入 → 原位置用空格填充。
      每条数据处理后立即 del，不缓存全部行。
      更新后的索引写回 .pkl，内存变量立即回收。

  步骤五：移动数据到开头 (move_data_to_start)
      从 .pkl 加载索引 → 将末尾的有效数据逐条移动到文件开头，正向紧密排列。
      无内存缓冲版：逐条从末尾区域读取 → 写入开头位置 → 更新索引。
      最后截断文件，去掉末尾多余的空白部分（尾部切断）。
      此时原文件变为紧凑有序的 JSONL。
      更新后的索引写回 .pkl，内存变量立即回收。

  第二遍扫描（索引构建）：
      文件截断后重新逐行扫描，构建 trie 树并按 DFS 写入 inode。

  步骤六：构建 trie 索引 (inode_build_trie)
      文件截断后重新逐行扫描，收集所有 (word, start, end)，
      构建 trie 树，按 DFS 先深后浅顺序写入 .inode 文件。
      inode 第一行为 root（总入口），包含所有首字的 type=1 跳转（key=单字符）。
      后续行按 DFS 排列，每行含 type=0 词叶子（key=""）和 type=1 字符跳转（key=单字符）。
      type=0 指向 .jsonl 数据文件偏移，type=1 指向子节点头部行在 .inode 中的偏移。
      分词器只需加载 root 行，按需 seek 到子树偏移读取，不全量加载。

  步骤七：清理 (swap_remove_all)
      删除处理过程中产生的所有 .pkl 和 .swap 临时文件。

◆ 函数清单（按功能分组，前缀即分类）
----------------------------------------------------------------
  依赖管理（dep_）：
      dep_ensure_tqdm()                    — 懒加载 tqdm（未安装时自动安装）
      dep_ensure()                         — 检查并自动安装缺失依赖

  进度条（prog_）：
      prog_display_width(prog_text)        — 计算字符串终端显示宽度
      prog_pad_label(prog_text, prog_width) — 填充字符串到指定显示宽度
      prog_tracker                         — 进度跟踪器类
      prog_noop_bar                        — 进度条占位对象（禁用时用）

  日志记录（log_）：
      log_open()                           — 打开日志文件（追加模式）
      log_write(log_value, log_time=None)  — 写入一行 JSONL（时间为 key）
      log_close()                          — 关闭日志文件

  工具类（util_）：
      util_format_offset(util_value)       — 数值转十六进制偏移字符串
      util_parse_offset(util_text)         — 十六进制偏移字符串转数值

  内存管理类（mem_）：
      mem_pkl_save(mem_obj, mem_pkl_path)  — pickle 保存对象到二进制文件
      mem_pkl_load(mem_pkl_path)           — pickle 从二进制文件加载对象
      mem_cleanup(*mem_var_names, **mem_kwargs) — 手动销毁变量 + 强制垃圾回收

  数据处理（步骤 1~5）：
      scan_jsonl(scan_file_path, prog_tracker=None)
          — 步骤一：扫描文件
          — 返回 (idx_pkl_path, size_max_line, count_entry)

      clear_invalid_regions(clear_file_path, clear_idx_pkl_path, prog_tracker=None)
          — 步骤二：清除无效区域

      sort_index_by_swap(sort_idx_pkl_path, sort_file_path, prog_tracker=None)
          — 步骤三：排序索引
          — 返回 idx_pkl_path

      move_data_to_end(move_file_path, move_idx_pkl_path, move_size_reserved, prog_tracker=None)
          — 步骤四：移到末尾
          — 返回 idx_pkl_path

      move_data_to_start(move_file_path, move_idx_pkl_path, prog_tracker=None)
          — 步骤五：移到开头
          — 返回 idx_pkl_path

  Inode 索引相关（步骤六）：
      inode_build_trie(inode_file_path, prog_tracker=None)
          — 重新扫描构建 trie 树索引，按 DFS 先深后浅写入 .inode 文件
          — 返回 (inode_path, inode_count)

  Trie 树构建（trie_）：
      trie_build(trie_words)                    — 从词列表构建 trie 树
      trie_max_depth(trie_node)                 — 计算节点最大深度（递归）
      trie_sorted_children(trie_node)           — 排序子节点（先长后短+字符升序）
      trie_calc_header_bytes(trie_node, trie_prefix) — 计算头部行字节数
      trie_calc_offsets(trie_node, trie_prefix, trie_start, trie_offsets) — 递归计算偏移量
      trie_write_dfs(trie_node, trie_prefix, trie_offsets, trie_f) — DFS 写入 inode 文件

  收尾：
      swap_remove_all(swap_file_path)      — 删除所有临时文件

  主入口：
      proc_jsonl(proc_file_path, proc_show_progress=True)
          — 完整处理流程（两遍扫描架构）
          — 返回 dict: {file_path, inode_path, entry_count, log_path}

  命令行（cli_）：
      cli_print_banner()                   — 打印标题横幅
      cli_print_usage()                    — 打印使用帮助
      cli_pause(cli_prompt)                — 暂停等待按键
      cli_run_interactive()                — 交互式运行模式（需手动调用）
      cli_bootstrap()                      — 启动引导（依赖检查+参数判断+错误处理）
      cli_run()                            — 命令行入口点
"""

import gc
import json
import os
import sys
import pickle
import subprocess
import unicodedata

# tqdm 进度条库 —— 懒加载，不在模块顶层导入
# 被 import 时不触发任何安装操作，仅在真正使用进度条时才加载


# ==============================================================================
#  依赖管理（dep_）
# ==============================================================================

# 可选依赖列表：{包名: 导入名}
# 目前程序只用标准库 + tqdm（懒加载）。
# 以后如果加了第三方库，在这里加一行即可自动安装。
DEP_OPTIONAL = {
    "tqdm": "tqdm",      # 进度条库
}

# tqdm 类缓存（懒加载，首次调用 dep_ensure_tqdm() 时初始化）
_dep_tqdm = None


def dep_ensure_tqdm():
    """
    懒加载 tqdm 进度条库，未安装时自动安装。

    首次调用时尝试导入 tqdm，若未安装则通过 pip 自动安装后重试。
    后续调用直接返回缓存的全局实例。
    被 import 时不触发任何安装操作，仅在真正使用进度条时才加载。

    Returns:
        tqdm 类 或 None（安装失败时）
    """
    global _dep_tqdm
    if _dep_tqdm is not None:
        return _dep_tqdm
    try:
        from tqdm import tqdm as dep_tqdm_cls
        _dep_tqdm = dep_tqdm_cls
    except ImportError:
        print("[依赖] 检测到 tqdm 未安装，正在自动安装...")
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "tqdm", "-q"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            from tqdm import tqdm as dep_tqdm_cls
            _dep_tqdm = dep_tqdm_cls
            print("[依赖] tqdm 安装成功")
        except Exception:
            _dep_tqdm = None
            print("[依赖] tqdm 安装失败，进度条功能不可用")
    return _dep_tqdm


def dep_ensure():
    """
    检查并自动安装缺失的可选依赖。

    遍历可选依赖列表（DEP_OPTIONAL），逐个检查是否已安装。
    未安装的通过 pip 自动安装，安装失败不影响主程序运行。
    此函数仅在 cli_bootstrap() 中调用（即直接运行脚本时），
    被 import 时不触发。

    Returns:
        dict: {包名: 是否可用}
    """
    dep_available = {}

    for dep_pkg_name, dep_import_name in DEP_OPTIONAL.items():
        try:
            __import__(dep_import_name)
            dep_available[dep_pkg_name] = True
        except ImportError:
            print(f"[依赖] 检测到 {dep_pkg_name} 未安装，正在自动安装...")
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", dep_pkg_name, "-q"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
                __import__(dep_import_name)
                dep_available[dep_pkg_name] = True
                print(f"[依赖] {dep_pkg_name} 安装成功")
            except (subprocess.CalledProcessError, ImportError):
                print(f"[依赖] {dep_pkg_name} 安装失败，将使用内置实现")
                dep_available[dep_pkg_name] = False

    return dep_available


# ==============================================================================
#  常量配置
# ==============================================================================

# 十六进制偏移量格式宽度（0x + 8位十六进制 = 10个字符）
UTIL_OFFSET_FMT_WIDTH = 8

# 最长行预留空间倍数（用于移动数据时的安全预留）
SCAN_RESERVED_SPACE_MULTIPLIER = 2

# 日志文件路径（与 Python 脚本同名，.log 结尾）
LOG_FILE_PATH = os.path.splitext(os.path.abspath(__file__))[0] + ".log"


# ==============================================================================
#  常量：处理步骤定义（提前定义，供进度条计算对齐宽度）
# ==============================================================================

PROC_TOTAL_STEPS = 7  # 总步骤数

PROC_STEP_NAMES = [
    "扫描文件",
    "清除无效数据",
    "索引排序重构",
    "移动数据到末尾",
    "移动数据到开头",
    "构建trie索引",
    "收尾清理",
]


# ==============================================================================
#  进度条系统（prog_）
# ==============================================================================

def prog_display_width(prog_text):
    """
    计算字符串的终端显示宽度。

    中日韩全角字符占 2 列，其余占 1 列。
    用于进度条标签对齐。

    Args:
        prog_text: 字符串

    Returns:
        int: 显示宽度
    """
    prog_w = 0
    for prog_ch in prog_text:
        if unicodedata.east_asian_width(prog_ch) in ("W", "F"):
            prog_w += 2
        else:
            prog_w += 1
    return prog_w


def prog_pad_label(prog_text, prog_width):
    """
    将字符串填充到指定显示宽度（右侧补空格）。

    Args:
        prog_text: 原始字符串
        prog_width: 目标显示宽度

    Returns:
        str: 填充后的字符串
    """
    prog_pad = prog_width - prog_display_width(prog_text)
    return prog_text + " " * max(0, prog_pad)


# 预计算所有步骤描述的最大显示宽度，用于对齐
PROG_DESC_WIDTH = max(
    prog_display_width(f"[{prog_i + 1}/{PROC_TOTAL_STEPS}] {prog_name}")
    for prog_i, prog_name in enumerate(PROC_STEP_NAMES)
)

class prog_tracker:
    """
    进度跟踪器 —— ollama / docker 风格，每个步骤一行进度条。

    prog_step(prog_total, prog_label)  返回一个 tqdm 进度条，desc 自动带 [n/总] 步骤名
    prog_step_done(prog_label)    瞬时步骤，直接打印 [n/总] 步骤名 ✓

    用法：
        prog_trk = prog_tracker(prog_total_steps=7, prog_enabled=True)
        prog_bar = prog_trk.prog_step(prog_total=807, prog_label="扫描文件")
        for ...:
            prog_bar.update(1)
        prog_bar.close()

        prog_trk.prog_step_done("收尾清理")
    """

    def __init__(self, prog_total_steps, prog_enabled=True):
        """
        初始化进度跟踪器。

        Args:
            prog_total_steps: 总步骤数
            prog_enabled: 是否启用进度输出（被调用时可设为 False）
        """
        self._prog_total = prog_total_steps
        self._prog_current = 0
        self._prog_enabled = prog_enabled

    def prog_step(self, prog_total, prog_label, prog_unit="", prog_unit_scale=False):
        """
        进入下一步并返回一个 tqdm 进度条。

        每步一行：[n/总] 步骤名: 100%|████████| n/total
        desc 自动填充到 PROG_DESC_WIDTH，保证百分比对齐。
        禁用或 prog_total<=0 时返回一个无操作的占位对象。

        Args:
            prog_total: 该步骤的总量
            prog_label: 步骤名称
            prog_unit: 计量单位（字节类步骤用 "B"）
            prog_unit_scale: 是否按 SI 前缀缩放（字节类步骤用 True，显示 5.22M 等）

        Returns:
            tqdm 实例 或 prog_noop_bar 占位对象（都有 update/close 方法）
        """
        self._prog_current += 1
        prog_prefix = prog_pad_label(
            f"[{self._prog_current}/{self._prog_total}] {prog_label}",
            PROG_DESC_WIDTH
        )
        dep_tqdm_cls = dep_ensure_tqdm()
        if not self._prog_enabled or dep_tqdm_cls is None or prog_total <= 0:
            return prog_noop_bar()
        return dep_tqdm_cls(
            total=prog_total,
            desc=prog_prefix,
            leave=True,
            unit=prog_unit,
            unit_scale=prog_unit_scale,
            bar_format="{desc}: {percentage:3.0f}%|{bar:20}| {n_fmt}/{total_fmt}"
        )

    def prog_step_done(self, prog_label):
        """瞬时步骤，直接打印完成行（无进度条，同样对齐）。"""
        self._prog_current += 1
        if self._prog_enabled:
            prog_prefix = prog_pad_label(
                f"[{self._prog_current}/{self._prog_total}] {prog_label}",
                PROG_DESC_WIDTH
            )
            print(f"{prog_prefix} ✓")


class prog_noop_bar:
    """进度条占位对象 —— 禁用时使用，update/close 为空操作。"""

    def update(self, prog_n=1):
        pass

    def close(self):
        pass


# ==============================================================================
#  日志系统（log_）
# ==============================================================================

_log_file = None  # 全局日志文件句柄


def log_open():
    """
    打开日志文件（追加模式）。

    日志文件路径为 LOG_FILE_PATH（与 Python 脚本同名，.log 结尾）。
    使用追加模式，多次运行不会覆盖历史记录。

    Returns:
        bool: 是否成功打开
    """
    global _log_file
    try:
        _log_file = open(LOG_FILE_PATH, "a", encoding="utf-8")
        return True
    except Exception:
        _log_file = None
        return False


def log_write(log_value, log_time=None):
    """
    向日志文件写入一行 JSONL：{"时间字符串": "结果内容"}。

    以时间为 key、结果为 value 的 JSONL 形式存储。
    每次调用后立即 flush，保证实时写入磁盘。

    Args:
        log_value: 要记录的结果内容（字符串）
        log_time: 指定时间字符串，为 None 时取当前时间
    """
    global _log_file
    if _log_file is not None:
        import datetime
        if log_time is None:
            log_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _log_file.write(
            json.dumps({log_time: log_value}, ensure_ascii=False) + "\n"
        )
        _log_file.flush()


def log_close():
    """关闭日志文件。"""
    global _log_file
    if _log_file is not None:
        _log_file.close()
        _log_file = None


# ==============================================================================
#  工具函数（util_）
# ==============================================================================

def util_format_offset(util_value):
    """
    将数值偏移量格式化为十六进制字符串。

    Args:
        util_value: 整数偏移量

    Returns:
        形如 "0x00000000" 的字符串
    """
    return "0x" + format(util_value, f"0{UTIL_OFFSET_FMT_WIDTH}x")


def util_parse_offset(util_text):
    """
    将十六进制偏移字符串解析为整数。

    Args:
        util_text: 形如 "0x00000000" 的字符串

    Returns:
        整数偏移量
    """
    return int(util_text, 16)


# ==============================================================================
#  内存管理（mem_）—— pickle 二进制 JSON + 手动回收
# ==============================================================================

def mem_pkl_save(mem_obj, mem_pkl_path):
    """
    将对象以 pickle 二进制格式保存到文件（二进制 JSON）。

    pickle 是 Python 自带的二进制序列化协议，比 JSON 文本更紧凑、加载更快。
    用于中转存储大 dict/list，避免常驻内存。

    Args:
        mem_obj: 要保存的 Python 对象（dict/list/类实例等）
        mem_pkl_path: .pkl 文件路径
    """
    with open(mem_pkl_path, "wb") as mem_f:
        pickle.dump(mem_obj, mem_f, protocol=pickle.HIGHEST_PROTOCOL)


def mem_pkl_load(mem_pkl_path):
    """
    从 pickle 二进制文件加载对象（二进制 JSON → 内存原生对象）。

    Args:
        mem_pkl_path: .pkl 文件路径

    Returns:
        加载后的 Python 对象
    """
    with open(mem_pkl_path, "rb") as mem_f:
        return pickle.load(mem_f)


def mem_cleanup(*mem_var_names, **mem_kwargs):
    """
    手动清理变量并强制垃圾回收。

    用法：mem_cleanup('var1', 'var2', locals=locals())
    从调用者的局部作用域中删除指定变量，然后 gc.collect()。

    Args:
        *mem_var_names: 要删除的变量名（字符串）
        **mem_kwargs: 必须包含 locals=locals() 以获取调用方作用域
    """
    mem_locals = mem_kwargs.get("locals", {})
    for mem_name in mem_var_names:
        if mem_name in mem_locals:
            del mem_locals[mem_name]
    gc.collect()


# ==============================================================================
#  Trie 树构建（trie_）—— 用于生成 trie 结构的 inode 索引
# ==============================================================================

def trie_build(trie_words):
    """
    从排序后的词列表构建 trie 树。

    数据格式：(word, jsonl_start, jsonl_end) 元组列表 → trie 树 dict。
    trie 树节点结构：
        {"data": None 或 (jsonl_start, jsonl_end),
         "children": {字符: 子节点, ...}}

    Args:
        trie_words: (word, jsonl_start, jsonl_end) 元组列表
                    已按长度降序+字符升序排序

    Returns:
        dict: trie 树根节点
    """
    trie_root = {"data": None, "children": {}}
    for trie_word, trie_js, trie_je in trie_words:
        trie_node = trie_root
        for trie_ch in trie_word:
            if trie_ch not in trie_node["children"]:
                trie_node["children"][trie_ch] = {"data": None, "children": {}}
            trie_node = trie_node["children"][trie_ch]
        trie_node["data"] = (trie_js, trie_je)
    return trie_root


def trie_max_depth(trie_node):
    """
    递归计算 trie 节点的最大深度。

    用于子节点排序：先长后短（深度大的优先处理）。

    Args:
        trie_node: trie 树节点 dict

    Returns:
        int: 最大深度（叶子节点为 1）
    """
    if not trie_node["children"]:
        return 1
    return 1 + max(trie_max_depth(trie_child) for trie_child in trie_node["children"].values())


def trie_sorted_children(trie_node):
    """
    获取排序后的子节点字符列表。

    排序规则：先按子树最大深度降序（先长后短），再按字符升序（a→z）。

    Args:
        trie_node: trie 树节点 dict

    Returns:
        list[str]: 排序后的子节点字符列表
    """
    trie_children = trie_node["children"]
    return sorted(trie_children.keys(),
                  key=lambda trie_ch: (-trie_max_depth(trie_children[trie_ch]), trie_ch))


def trie_calc_header_bytes(trie_node, trie_prefix):
    """
    计算 trie 节点头部行的字节数。

    头部行包含 type=0 词叶子（如果该前缀是词）和 type=1 字符跳转条目。
    type=0 的 key 为空字符串 ""（表示当前节点本身是词），
    type=1 的 key 为单个子字符（指向子节点头部行偏移）。
    使用占位偏移量计算大小，因为偏移量格式固定（"0x" + 8位十六进制 = 10字符）。

    Args:
        trie_node: trie 树节点 dict
        trie_prefix: 当前节点对应的完整前缀字符串

    Returns:
        int: 头部行的字节数（含换行符）
    """
    trie_header = {}
    if trie_node["data"] is not None:
        trie_header[""] = [0, "0x00000000", "0x00000000"]
    for trie_ch in trie_node["children"]:
        trie_header[trie_ch] = [1, "0x00000000", "0x00000000"]
    trie_line = json.dumps(trie_header, ensure_ascii=False) + "\n"
    return len(trie_line.encode("utf-8"))


def trie_calc_offsets(trie_node, trie_prefix, trie_start, trie_offsets):
    """
    递归计算每个节点头部行的字节偏移量（DFS 先深后浅）。

    遍历 trie 树，为每个节点计算其头部行在 .inode 文件中的字节范围。
    子节点按最大深度降序+字符升序排列，确保先长后短。

    Args:
        trie_node: trie 树节点 dict
        trie_prefix: 当前节点对应的完整前缀字符串
        trie_start: 当前节点的起始字节偏移
        trie_offsets: dict，存储 {prefix: (start, end)} 偏移量

    Returns:
        int: 子树结束后的下一个可写字节偏移
    """
    trie_header_size = trie_calc_header_bytes(trie_node, trie_prefix)
    trie_offsets[trie_prefix] = (trie_start, trie_start + trie_header_size)

    trie_child_offset = trie_start + trie_header_size
    for trie_ch in trie_sorted_children(trie_node):
        trie_child_node = trie_node["children"][trie_ch]
        trie_child_offset = trie_calc_offsets(
            trie_child_node, trie_prefix + trie_ch,
            trie_child_offset, trie_offsets)

    return trie_child_offset


def trie_write_dfs(trie_node, trie_prefix, trie_offsets, trie_f):
    """
    递归写入 inode 文件（DFS 先深后浅顺序）。

    每个节点写入一行 JSON，包含：
        - type=0 词叶子条目（如果该前缀是词）→ key=""（空字符串），指向 .jsonl 数据文件偏移
        - type=1 字符跳转条目（每个子字符）→ key=单个子字符，指向子节点头部行偏移

    type=0 使用空字符串 "" 作为 key（表示当前节点本身是词），
    type=1 使用单个子字符作为 key，两者不会冲突。

    Args:
        trie_node: trie 树节点 dict
        trie_prefix: 当前节点对应的完整前缀字符串
        trie_offsets: dict，{prefix: (start, end)} 偏移量
        trie_f: 已打开的 inode 文件句柄（二进制写入模式）
    """
    trie_header = {}

    # type=0 词叶子（key = "" 空字符串）
    if trie_node["data"] is not None:
        trie_header[""] = [
            0,
            util_format_offset(trie_node["data"][0]),
            util_format_offset(trie_node["data"][1])
        ]

    # type=1 字符跳转（key = 单个子字符）
    for trie_ch in trie_sorted_children(trie_node):
        trie_child_prefix = trie_prefix + trie_ch
        trie_child_start, trie_child_end = trie_offsets[trie_child_prefix]
        trie_header[trie_ch] = [
            1,
            util_format_offset(trie_child_start),
            util_format_offset(trie_child_end)
        ]

    # 写入头部行
    trie_line = json.dumps(trie_header, ensure_ascii=False) + "\n"
    trie_f.write(trie_line.encode("utf-8"))

    # 递归写入子节点（DFS 先深后浅）
    for trie_ch in trie_sorted_children(trie_node):
        trie_child_node = trie_node["children"][trie_ch]
        trie_write_dfs(trie_child_node, trie_prefix + trie_ch,
                       trie_offsets, trie_f)


# ==============================================================================
#  步骤一：扫描文件（scan_）
# ==============================================================================

def scan_jsonl(scan_file_path, prog_tracker=None):
    """
    扫描 JSONL 文件，记录每个 key 最后出现的位置。

    数据格式：文件 JSON 文本 → json.loads → 内存原生 dict。
    索引中的偏移量以整数元组形式存储（(起始偏移, 结束偏移)），比列表省内存。
    扫描完成后，结果通过 pickle 保存到 .pkl 中转文件，内存变量立即回收。
    同一 key 出现多次时，以最后一次为准（后者覆盖前者）。
    空行和纯空白行会被跳过。

    Args:
        scan_file_path: JSONL 文件路径
        prog_tracker: 进度跟踪器（prog_tracker 实例，为 None 时不显示进度条）

    Returns:
        tuple: (idx_pkl_path, size_max_line, count_entry)
            - idx_pkl_path: 索引 pickle 文件路径（二进制 JSON 中转）
            - size_max_line: 最长行的字节数（含换行，按紧凑后计算）
            - count_entry: 唯一 key 数量
    """
    scan_idx = {}
    scan_size_max = 0
    scan_file_bytes = os.path.getsize(scan_file_path)

    if scan_file_bytes == 0:
        # 空文件也生成空的 pkl
        scan_pkl_path = scan_file_path + ".idx.pkl"
        mem_pkl_save(scan_idx, scan_pkl_path)
        mem_cleanup("scan_idx", "scan_size_max", "scan_file_bytes", locals=locals())
        return scan_pkl_path, 0, 0

    with open(scan_file_path, "rb") as scan_f:
        scan_pos = 0
        scan_pbar = prog_tracker.prog_step(prog_total=scan_file_bytes, prog_label="扫描文件", prog_unit="B", prog_unit_scale=True) if prog_tracker else prog_noop_bar()
        while True:
            scan_line = scan_f.readline()
            if not scan_line:
                break
            scan_line_len = len(scan_line)
            scan_pbar.update(scan_line_len)
            scan_start = scan_pos
            scan_end = scan_pos + scan_line_len

            scan_stripped = scan_line.strip()
            if not scan_stripped:
                scan_pos = scan_end
                continue

            # 计算紧凑后的行长度（去掉前后空白，补一个换行）
            scan_compact_bytes = len(scan_stripped) + 1  # +1 for \n
            if scan_compact_bytes > scan_size_max:
                scan_size_max = scan_compact_bytes

            # 转换点：JSON 文本 → 内存原生 dict
            try:
                scan_obj = json.loads(scan_stripped.decode("utf-8"))
                if isinstance(scan_obj, dict) and len(scan_obj) == 1:
                    scan_key = list(scan_obj.keys())[0]
                    scan_idx[scan_key] = (scan_start, scan_end)
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass

            scan_pos = scan_end
        scan_pbar.close()

    # 预留多倍空间
    scan_size_max *= SCAN_RESERVED_SPACE_MULTIPLIER
    scan_count = len(scan_idx)

    # 保存到 pickle 中转文件（二进制 JSON）
    scan_pkl_path = scan_file_path + ".idx.pkl"
    mem_pkl_save(scan_idx, scan_pkl_path)

    # 手动清理所有局部变量，释放内存
    mem_cleanup(
        "scan_idx", "scan_size_max", "scan_file_bytes",
        "scan_line", "scan_stripped", "scan_obj",
        "scan_key", "scan_start", "scan_end",
        "scan_line_len", "scan_compact_bytes",
        "scan_pos", "scan_count", "scan_f", "scan_pbar",
        locals=locals()
    )

    return scan_pkl_path, scan_size_max, scan_count


# ==============================================================================
#  步骤二：清除无效数据（clear_）
# ==============================================================================

def clear_invalid_regions(clear_file_path, clear_idx_pkl_path, prog_tracker=None):
    """
    直接操作原始文件，将不在索引中的区域用空格填充。

    从 pickle 中转文件加载索引（二进制 JSON → 内存 dict），
    用完后立即销毁变量，释放内存。
    索引中的有效数据保持不变，无效区域（空行、重复数据等）被空白覆盖。

    Args:
        clear_file_path: JSONL 文件路径
        clear_idx_pkl_path: 索引 pickle 文件路径
        prog_tracker: 进度跟踪器（prog_tracker 实例，为 None 时不显示进度条）
    """
    # 转换点：pickle 二进制 → 内存原生 dict
    clear_idx = mem_pkl_load(clear_idx_pkl_path)

    # 收集所有有效区间并排序
    clear_valid_ranges = []
    for clear_start, clear_end in clear_idx.values():
        clear_valid_ranges.append((clear_start, clear_end))

    clear_valid_ranges.sort(key=lambda clear_range: clear_range[0])

    clear_file_bytes = os.path.getsize(clear_file_path)
    if clear_file_bytes == 0:
        mem_cleanup("clear_idx", "clear_valid_ranges", "clear_file_bytes", locals=locals())
        return

    with open(clear_file_path, "r+b") as clear_f:
        clear_prev_end = 0
        clear_pbar = prog_tracker.prog_step(prog_total=len(clear_valid_ranges), prog_label="清除无效数据") if prog_tracker else prog_noop_bar()
        for clear_start, clear_end in clear_valid_ranges:
            if clear_start > clear_prev_end:
                clear_f.seek(clear_prev_end)
                clear_f.write(b" " * (clear_start - clear_prev_end))
            clear_prev_end = clear_end
            clear_pbar.update(1)

        # 文件末尾的无效区域
        if clear_prev_end < clear_file_bytes:
            clear_f.seek(clear_prev_end)
            clear_f.write(b" " * (clear_file_bytes - clear_prev_end))
        clear_pbar.close()

    # 手动清理所有局部变量
    mem_cleanup(
        "clear_idx", "clear_valid_ranges", "clear_file_bytes",
        "clear_start", "clear_end", "clear_prev_end",
        "clear_f", "clear_pbar", locals=locals()
    )


# ==============================================================================
#  步骤三：索引排序与重构（sort_）
# ==============================================================================

def sort_index_by_swap(sort_idx_pkl_path, sort_file_path, prog_tracker=None):
    """
    对索引进行排序，通过 pickle 中转文件实现内存回收。

    数据格式：pickle 二进制 → 内存原生 dict → 排序 → pickle 二进制。
    全程在内存中操作，排序后立即写回 pkl 并销毁内存变量。

    排序规则：
        1. 按 key 长度从长到短（最长的词排第一）
        2. 相同长度按字符从小到大（字典序升序 a→z）

    Args:
        sort_idx_pkl_path: 索引 pickle 文件路径
        sort_file_path: 原文件路径（用于生成 swap 文件名，保留兼容性）
        prog_tracker: 进度跟踪器（prog_tracker 实例，为 None 时不显示进度条）

    Returns:
        str: 排序后的 pickle 文件路径（覆盖原文件）
    """
    # 转换点：pickle 二进制 → 内存原生 dict
    sort_idx = mem_pkl_load(sort_idx_pkl_path)

    # 排序：长度降序，同长度字符升序（a→z）
    sort_sorted_keys = sorted(
        sort_idx.keys(),
        key=lambda sort_k: (-len(sort_k), [ord(sort_ch) for sort_ch in sort_k])
    )

    # 构建有序的新 dict
    sort_new_idx = {}
    sort_pbar = prog_tracker.prog_step(prog_total=len(sort_sorted_keys), prog_label="索引排序重构") if prog_tracker else prog_noop_bar()
    for sort_key in sort_sorted_keys:
        sort_new_idx[sort_key] = sort_idx[sort_key]
        del sort_idx[sort_key]
        sort_pbar.update(1)
    sort_pbar.close()

    # 转换点：内存原生 dict → pickle 二进制（覆盖原 pkl 文件）
    mem_pkl_save(sort_new_idx, sort_idx_pkl_path)

    # 手动清理所有局部变量
    mem_cleanup(
        "sort_idx", "sort_sorted_keys", "sort_new_idx",
        "sort_key", "sort_pbar", locals=locals()
    )

    return sort_idx_pkl_path


# ==============================================================================
#  步骤四：移动数据到文件末尾（move_）
# ==============================================================================

def move_data_to_end(move_file_path, move_idx_pkl_path, move_size_reserved, prog_tracker=None):
    """
    将有效数据移动到文件末尾，逆向紧密填充（无内存缓冲版）。

    从 pickle 加载索引（二进制 JSON → 内存 dict），
    处理完成后更新索引写回 pickle，内存变量立即回收。

    直接读写文件，不使用内存缓冲区存储所有行，适合大文件处理（400万行+）。
    逐条读取 → 清洗 → 写入新位置 → 原位置填充空白 → 立即 del 数据。

    读取顺序与写入方向相反：
        - 按索引正向顺序读取
        - 从文件末尾向头部方向逆向写入
        - 保证数据区不与原区域重叠

    Args:
        move_file_path: JSONL 文件路径
        move_idx_pkl_path: 索引 pickle 文件路径
        move_size_reserved: 单条记录预留字节数
        prog_tracker: 进度跟踪器（prog_tracker 实例，为 None 时不显示进度条）

    Returns:
        str: 更新后的索引 pickle 文件路径
    """
    # 转换点：pickle 二进制 → 内存原生 dict
    move_idx = mem_pkl_load(move_idx_pkl_path)
    move_sorted_keys = list(move_idx.keys())  # 已经排好序
    move_count = len(move_sorted_keys)

    # 子步骤一：计算总数据量（逐条读取，不缓存）
    move_total_data_bytes = 0
    with open(move_file_path, "rb") as move_f:
        for move_key in move_sorted_keys:
            move_start, move_end = move_idx[move_key]
            move_f.seek(move_start)
            move_raw = move_f.read(move_end - move_start)
            move_stripped_len = len(move_raw.strip())
            if move_stripped_len > 0:
                move_total_data_bytes += move_stripped_len + 1  # +1 for \n
            del move_raw

    move_original_bytes = os.path.getsize(move_file_path)

    # 子步骤二：扩展文件，预留足够空间
    move_extra_space = max(move_size_reserved, move_total_data_bytes)
    with open(move_file_path, "ab") as move_f:
        move_f.write(b" " * move_extra_space)

    move_file_bytes = os.path.getsize(move_file_path)

    # 子步骤三：逐条读取并逆向写入到文件末尾（无内存缓冲）
    move_new_idx = {}
    move_write_pos = move_file_bytes  # 从末尾往前写
    move_pbar = prog_tracker.prog_step(prog_total=move_count, prog_label="移动数据到末尾") if prog_tracker else prog_noop_bar()

    with open(move_file_path, "r+b") as move_f:
        for move_key in move_sorted_keys:
            # 读取原始数据
            move_start, move_end = move_idx[move_key]
            move_f.seek(move_start)
            move_raw = move_f.read(move_end - move_start)
            move_stripped = move_raw.strip()
            move_cleaned = move_stripped + b"\n" if move_stripped else b""
            del move_raw, move_stripped

            # 写入到新位置（从末尾逆向）
            move_data_len = len(move_cleaned)
            move_start_pos = move_write_pos - move_data_len
            move_f.seek(move_start_pos)
            move_f.write(move_cleaned)
            move_new_idx[move_key] = (move_start_pos, move_write_pos)  # tuple 省内存
            move_write_pos = move_start_pos
            del move_cleaned, move_data_len, move_start_pos

            # 原位置填充空格（只填原文件范围内）
            if move_start < move_original_bytes:
                move_fill_end = min(move_end, move_original_bytes)
                move_f.seek(move_start)
                move_f.write(b" " * (move_fill_end - move_start))

            move_pbar.update(1)
    move_pbar.close()

    # 转换点：内存原生 dict → pickle 二进制（覆盖原 pkl）
    mem_pkl_save(move_new_idx, move_idx_pkl_path)

    # 手动清理所有局部变量
    mem_cleanup(
        "move_idx", "move_sorted_keys", "move_count",
        "move_total_data_bytes", "move_original_bytes",
        "move_extra_space", "move_file_bytes", "move_new_idx",
        "move_write_pos", "move_key", "move_start",
        "move_end", "move_fill_end", "move_f", "move_pbar",
        locals=locals()
    )

    return move_idx_pkl_path


# ==============================================================================
#  步骤五：移动数据到文件开头（move_）
# ==============================================================================

def move_data_to_start(move_file_path, move_idx_pkl_path, prog_tracker=None):
    """
    将所有有效数据从末尾移动到文件开头，正向紧密排列（无内存缓冲版）。

    从 pickle 加载索引（二进制 JSON → 内存 dict），
    处理完成后更新索引写回 pickle，内存变量立即回收。

    直接读写文件，不使用内存缓冲区存储所有行，适合大文件处理（400万行+）。
    逐条从末尾区域读取 → 写入开头位置 → 更新索引 → 立即 del 数据。
    最后截断文件末尾多余的空白部分（尾部切断）。

    数据区在文件末尾，写入区在文件开头，两者不重叠：
        - 读取位置：文件末尾的数据区（高地址）
        - 写入位置：文件开头（低地址）
        - 保证读写不冲突

    Args:
        move_file_path: JSONL 文件路径
        move_idx_pkl_path: 索引 pickle 文件路径
        prog_tracker: 进度跟踪器（prog_tracker 实例，为 None 时不显示进度条）

    Returns:
        str: 更新后的索引 pickle 文件路径
    """
    # 转换点：pickle 二进制 → 内存原生 dict
    move_idx = mem_pkl_load(move_idx_pkl_path)
    move_sorted_keys = list(move_idx.keys())
    move_count = len(move_sorted_keys)

    # 逐条读取并写入文件开头（无内存缓冲）
    move_new_idx = {}
    move_write_pos = 0
    move_pbar = prog_tracker.prog_step(prog_total=move_count, prog_label="移动数据到开头") if prog_tracker else prog_noop_bar()

    with open(move_file_path, "r+b") as move_f:
        for move_key in move_sorted_keys:
            # 从当前位置（末尾区域）读取数据
            move_start, move_end = move_idx[move_key]
            move_f.seek(move_start)
            move_raw = move_f.read(move_end - move_start)
            move_stripped = move_raw.strip()
            move_cleaned = move_stripped + b"\n" if move_stripped else b""
            del move_raw, move_stripped

            # 写入文件开头
            move_data_len = len(move_cleaned)
            move_f.seek(move_write_pos)
            move_f.write(move_cleaned)
            move_new_idx[move_key] = (move_write_pos, move_write_pos + move_data_len)  # tuple 省内存
            move_write_pos += move_data_len
            del move_cleaned, move_data_len

            move_pbar.update(1)

        # 截断到实际数据长度（尾部切断）
        move_f.truncate(move_write_pos)
    move_pbar.close()

    # 转换点：内存原生 dict → pickle 二进制（覆盖原 pkl）
    mem_pkl_save(move_new_idx, move_idx_pkl_path)

    # 手动清理所有局部变量
    mem_cleanup(
        "move_idx", "move_sorted_keys", "move_count",
        "move_new_idx", "move_write_pos", "move_key",
        "move_start", "move_end", "move_f", "move_pbar",
        locals=locals()
    )

    return move_idx_pkl_path


# ==============================================================================
#  步骤六：重新扫描构建索引（inode_）
# ==============================================================================

def inode_build_trie(inode_file_path, prog_tracker=None):
    """
    重新扫描处理后的文件，构建 trie 树结构的 inode 索引文件。

    第二遍扫描：文件截断后重新逐行扫描，收集所有 (word, start, end)，
    构建 trie 树，然后按 DFS 先深后浅顺序写入 .inode 文件。

    inode 文件格式（trie 树 DFS 排列）：
        第一行（root）：所有首字的 type=1 跳转条目
            {"首字1": [1, "0x...", "0x..."], "首字2": [1, "0x...", "0x..."], ...}
            → 每个 type=1 指向子节点头部行在 .inode 文件中的字节偏移

        后续行（DFS 先深后浅，先长后短）：
            每行一个 JSON 对象，包含：
            - type=0 词叶子（如果该前缀是词）：{"": [0, "0x...", "0x..."]}
              → key=""（空字符串），指向 .jsonl 数据文件偏移
            - type=1 字符跳转（每个子字符）：{"子字符": [1, "0x...", "0x..."]}
              → key=单个子字符，指向子节点头部行在 .inode 文件中的偏移

    内存优化：
        - 扫描时逐行读取，收集 (word, start, end) 元组列表
        - 构建 trie 树后立即用于写入，写完即销毁
        - 偏移量计算使用固定长度占位符，大小一致

    Args:
        inode_file_path: 处理后的 JSONL 文件路径
        prog_tracker: 进度跟踪器（prog_tracker 实例，为 None 时不显示进度条）

    Returns:
        tuple: (inode_path, inode_count)
            inode_path — .inode 文件路径
            inode_count — 索引条目数量（词叶子数量）
    """
    inode_path = os.path.splitext(inode_file_path)[0] + ".inode"
    inode_file_bytes = os.path.getsize(inode_file_path)

    # ---- 子步骤一：扫描收集所有 (word, start, end) ----
    inode_words = []
    with open(inode_file_path, "rb") as inode_f:
        inode_pos = 0
        inode_pbar = prog_tracker.prog_step(
            prog_total=inode_file_bytes,
            prog_label="构建trie索引",
            prog_unit="B", prog_unit_scale=True
        ) if prog_tracker else prog_noop_bar()

        while True:
            inode_line = inode_f.readline()
            if not inode_line:
                break
            inode_line_len = len(inode_line)
            inode_pbar.update(inode_line_len)
            inode_start = inode_pos
            inode_end = inode_pos + inode_line_len

            try:
                inode_obj = json.loads(inode_line.decode("utf-8"))
                if isinstance(inode_obj, dict) and len(inode_obj) == 1:
                    inode_key = list(inode_obj.keys())[0]
                    inode_words.append((inode_key, inode_start, inode_end))
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass

            inode_pos = inode_end
        inode_pbar.close()

    inode_count = len(inode_words)
    log_write(f"[构建trie索引] 扫描完成: {inode_count} 个词")

    # ---- 子步骤二：构建 trie 树 ----
    trie_root = trie_build(inode_words)
    del inode_words
    gc.collect()

    # ---- 子步骤三：计算偏移量 ----
    trie_offsets = {}
    trie_calc_offsets(trie_root, "", 0, trie_offsets)

    # ---- 子步骤四：写入 inode 文件（DFS 先深后浅）----
    with open(inode_path, "wb") as inode_out_f:
        trie_write_dfs(trie_root, "", trie_offsets, inode_out_f)

    # 清理 trie 树和偏移表
    del trie_root, trie_offsets
    gc.collect()

    log_write(f"[构建trie索引] 生成 {inode_path}，{inode_count} 个词")

    mem_cleanup(
        "inode_f", "inode_out_f", "inode_pos",
        "inode_line", "inode_line_len",
        "inode_start", "inode_end",
        "inode_pbar", "inode_file_bytes",
        locals=locals()
    )

    return inode_path, inode_count


# ==============================================================================
#  步骤七：收尾清理（swap_）
# ==============================================================================

def swap_remove_all(swap_file_path):
    """
    清理所有临时文件（.idx.pkl / .swap，如果存在）。

    Args:
        swap_file_path: 原文件路径（临时文件在同目录）
    """
    swap_files = [
        swap_file_path + ".idx.pkl",
        swap_file_path + ".swap",
    ]
    for swap_path in swap_files:
        if os.path.exists(swap_path):
            os.remove(swap_path)


# ==============================================================================
#  主处理流程（proc_）
# ==============================================================================
# （PROC_TOTAL_STEPS 和 PROC_STEP_NAMES 已移至常量配置区）


def proc_jsonl(proc_file_path, proc_show_progress=True):
    """
    完整的 JSONL 数据处理流程（两遍扫描架构）。

    第一遍扫描：清理、排序、移动数据，处理后原文件变为紧凑有序的 JSONL。
    第二遍扫描：重新扫描确认字节偏移，直接写入 .inode 索引文件。

    核心设计一：pickle 二进制 JSON 中转，避免大对象常驻内存。
    核心设计二：每步结束后手动 del + gc.collect()，确保内存不累积。
    核心设计三：偏移量用 tuple 存储，移动数据无内存缓冲，适合 400 万行+。
    核心设计四：命名分类统一，第一个单词即功能分类前缀。

    Args:
        proc_file_path: 要处理的 JSONL 文件路径
        proc_show_progress: 是否显示进度条（被其他程序调用时可设为 False）

    Returns:
        dict: 处理结果信息（内存原生 dict）
            - file_path: 处理后的文件路径
            - inode_path: .inode 文件路径
            - entry_count: 唯一 key 数量
            - log_path: 日志文件路径
    """
    proc_tracker = prog_tracker(PROC_TOTAL_STEPS, prog_enabled=proc_show_progress)

    # ---- 打开日志，记录处理头 ----
    import datetime
    proc_start_time = datetime.datetime.now()
    proc_start_str = proc_start_time.strftime("%Y-%m-%d %H:%M:%S")
    log_open()
    log_write(f"开始处理: {proc_file_path} ({os.path.getsize(proc_file_path)} 字节)", log_time=proc_start_str)

    # ---------- 步骤一：扫描 ----------
    proc_idx_pkl, proc_size_max_line, proc_count_entry = scan_jsonl(proc_file_path, prog_tracker=proc_tracker)
    log_write(f"步骤 1/7 扫描文件: {proc_count_entry} 个唯一 key, 最长行 {proc_size_max_line} 字节")

    # ---------- 步骤二：清除 ----------
    clear_invalid_regions(proc_file_path, proc_idx_pkl, prog_tracker=proc_tracker)
    log_write("步骤 2/7 清除无效数据: 完成")

    # ---------- 步骤三：排序 ----------
    proc_idx_pkl = sort_index_by_swap(proc_idx_pkl, proc_file_path, prog_tracker=proc_tracker)
    log_write("步骤 3/7 索引排序重构: 完成")

    # ---------- 步骤四：移到末尾 ----------
    proc_idx_pkl = move_data_to_end(proc_file_path, proc_idx_pkl, proc_size_max_line, prog_tracker=proc_tracker)
    log_write("步骤 4/7 移动数据到末尾: 完成")

    # ---------- 步骤五：移到开头 ----------
    proc_idx_pkl = move_data_to_start(proc_file_path, proc_idx_pkl, prog_tracker=proc_tracker)
    log_write("步骤 5/7 移动数据到开头: 完成")

    # ---------- 步骤六：构建 trie 索引 ----------
    proc_inode_path, proc_inode_count = inode_build_trie(proc_file_path, prog_tracker=proc_tracker)
    log_write(f"步骤 6/7 构建trie索引: 生成 {proc_inode_path} ({proc_inode_count} 个词)")

    # ---------- 步骤七：清理 ----------
    swap_remove_all(proc_file_path)
    proc_tracker.prog_step_done(PROC_STEP_NAMES[6])
    log_write("步骤 7/7 收尾清理: 完成")

    # ---- 日志收尾：最终结果 ----
    proc_end_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_write(
        f"处理完成: 共 {proc_count_entry} 条数据 | 输出: {proc_file_path}, {proc_inode_path} ({proc_inode_count} 行)",
        log_time=proc_end_str
    )
    log_close()

    # ---- CLI 最终结果（进度条之后显示）----
    if proc_show_progress:
        print(f"\n✓ 处理完成！共 {proc_count_entry} 条数据")
        print(f"  数据文件: {proc_file_path}")
        print(f"  Inode 文件: {proc_inode_path}（{proc_inode_count} 行）")
        print(f"  日志文件: {LOG_FILE_PATH}")

    proc_result = {
        "file_path": proc_file_path,
        "inode_path": proc_inode_path,
        "entry_count": proc_count_entry,
        "log_path": LOG_FILE_PATH,
    }

    # 清理主流程变量（结果保留在 proc_result 中返回）
    mem_cleanup(
        "proc_tracker", "proc_idx_pkl", "proc_size_max_line",
        "proc_inode_path", "proc_inode_count",
        "datetime", "proc_start_time", "proc_start_str", "proc_end_str",
        locals=locals()
    )

    return proc_result


# ==============================================================================
#  命令行入口（cli_）
# ==============================================================================

def cli_print_banner():
    """打印程序标题横幅"""
    print("=" * 50)
    print("  JSONL 原始数据处理器")
    print("=" * 50)
    print("")


def cli_print_usage():
    """打印使用帮助"""
    cli_print_banner()
    print("功能（两遍扫描架构）:")
    print("  第一遍扫描（数据整理）:")
    print("    1. 扫描 JSONL 文件，按 key 去重（保留最后出现的）")
    print("    2. 清除无效数据（空行、重复数据）")
    print("    3. 按词长度从长到短排序")
    print("    4. 数据移动到文件末尾（逆向填充，无内存缓冲）")
    print("    5. 数据移动到文件开头（正向排列，截断尾部）")
    print("  第二遍扫描（索引构建）:")
    print("    6. 重新扫描构建 trie 树索引，按 DFS 先深后浅写入 .inode")
    print("    7. 清理临时文件")
    print("")
    print("内存优化:")
    print("  - pickle 二进制 JSON 中转，避免大对象常驻内存")
    print("  - 偏移量用 tuple 存储，比 list 省内存")
    print("  - 每步结束后 del + gc.collect()，适合 400 万行+")
    print("")
    print("输出:")
    print("  - 处理后的原文件（紧凑有序 JSONL）")
    print("  - .inode 索引文件（trie 树 DFS 结构，第一行为 root 总入口）")
    print("")
    print("用法:")
    print("  命令行: python jsonl_processor.py <文件路径>")
    print("  双击运行: 按提示输入文件路径即可")
    print("")


def cli_pause(cli_prompt="按回车键退出..."):
    """暂停等待用户按键（双击运行时防止窗口一闪而过）"""
    try:
        input(cli_prompt)
    except EOFError:
        pass


def cli_run_interactive():
    """
    交互式运行模式。

    显示帮助信息，提示用户输入文件路径，处理完成后暂停显示结果。
    注意：当前 cli_bootstrap() 不再默认调用此函数（改为无参数时直接显示帮助）。
    如需交互式模式，可手动调用此函数。
    """
    cli_print_usage()

    while True:
        cli_file_path = input("请输入要处理的文件路径（直接回车退出）: ").strip()
        if not cli_file_path:
            return

        # 去掉可能的引号（用户从资源管理器拖入文件时带的引号）
        if cli_file_path.startswith('"') and cli_file_path.endswith('"'):
            cli_file_path = cli_file_path[1:-1]

        if not os.path.exists(cli_file_path):
            print(f"  错误：文件不存在 —— {cli_file_path}")
            print("")
            continue

        print("")
        try:
            cli_result = proc_jsonl(cli_file_path, proc_show_progress=True)
            print("")
        except Exception as cli_e:
            print("")
            print(f"处理失败：{cli_e}")
            print("")

        cli_again = input("是否继续处理其他文件？(y/n): ").strip().lower()
        print("")
        if cli_again != 'y' and cli_again != 'yes':
            break


def cli_bootstrap():
    """
    启动引导函数 —— 封装所有额外功能。

    负责：
        1. 检查并自动安装缺失的依赖
        2. 判断命令行参数：有文件名则处理，无文件名则显示帮助
        3. 运行中遇 ImportError 自动安装对应库
        4. 统一的错误处理和退出

    这是程序直接运行时的总入口；
    被 import 调用时直接用 proc_jsonl() 即可，不会触发此函数。
    """
    # 第一步：检查依赖
    cli_deps = dep_ensure()

    # 第二步：判断运行模式
    if len(sys.argv) >= 2:
        # --- 命令行模式：指定了文件名 ---
        cli_file_path = sys.argv[1]

        if not os.path.exists(cli_file_path):
            cli_print_banner()
            print(f"错误：文件不存在 —— {cli_file_path}")
            print("")
            cli_pause()
            sys.exit(1)

        try:
            proc_jsonl(cli_file_path, proc_show_progress=True)
        except ImportError as cli_ie:
            # 运行中缺少库，根据报错自动安装
            cli_missing = getattr(cli_ie, 'name', None) or str(cli_ie)
            print(f"[依赖] 运行中缺少库 {cli_missing}，正在自动安装...")
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", cli_missing, "-q"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
                print(f"[依赖] {cli_missing} 安装成功，请重新运行")
            except Exception:
                print(f"[依赖] {cli_missing} 安装失败")
            cli_pause()
            sys.exit(1)
        except Exception as cli_e:
            cli_print_banner()
            print(f"错误：{cli_e}")
            print("")
            cli_pause()
            sys.exit(1)

        # 命令行模式下处理成功直接退出（不暂停，方便脚本调用）
        sys.exit(0)
    else:
        # --- 未指定文件名，显示帮助 ---
        cli_print_usage()
        cli_pause()


def cli_run():
    """
    命令行入口点。

    只是 cli_bootstrap() 的一个别名，保持命名清晰。
    当脚本被直接运行时调用；当脚本被 import 时不执行。
    """
    cli_bootstrap()


if __name__ == "__main__":
    cli_run()
