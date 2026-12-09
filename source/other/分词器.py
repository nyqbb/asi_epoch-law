#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================
seek_segmenter — 基于 inode trie 索引的寻道分词器（N+1 模式）
================================================================

◆ 如何调用 / 参数说明（重点）
----------------------------------------------------------------
  【命令行方式】（必须指定文件名，否则显示帮助）

      python3 trie_seek_segmenter.py <数据文件路径>

      例:
          python3 trie_seek_segmenter.py data.jsonl
          → 自动加载 data.inode（索引），进入交互分词
          → 输入文本按回车分词，输入 exit 退出

  【模块导入方式】（被 import 时不触发任何副作用）

      from trie_seek_segmenter import seg_seek

      # 1. 初始化分词器
      #    只需传 .jsonl 路径，.inode 路径自动推导为同名不同后缀
      #    初始化时只加载 inode 的 root 行（第一行），不全量加载
      seg = seg_seek("data.jsonl")

      # 2. 分词（默认 N+1 模式）
      result, new_words, details = seg.seg_segment("待分词文本")

      # 3. 分词（指定普通模式）
      result, new_words, details = seg.seg_segment("待分词文本", seg_mode="normal")

      # 4. 释放资源（不再使用时调用）
      seg.seg_close()

  【参数说明】

      seg_seek(seg_file_path)
          seg_file_path : str — 数据文件路径（.jsonl）
              .inode 路径自动推导为同名不同后缀
              例: 传入 "data.jsonl" → 自动加载 "data.inode"
              初始化时只加载 inode 第一行（root），不全量加载

      seg_segment(seg_input, seg_mode="n_plus_one")
          seg_input : str — 原始输入文本字符串
          seg_mode  : str — 分词模式，可选值：
              "n_plus_one"（默认）— N+1 模式
                  单字重合合并 + 最后段确保≥2字
              "normal" — 普通模式
                  标准前向最长匹配，无特殊处理

      seg_close()
          无参数，关闭 inode 和 data 文件句柄，释放资源

  【返回值】

      seg_segment() 返回三元组 (seg_result, seg_new, seg_detail):

          seg_result : list[str] — 分词结果列表
              例: ["计算机", "科学"]

          seg_new : list[str] — 本次分词发现的新词列表

          seg_detail : list[dict] — 每个词的详细信息，元素为 dict:
              {
                  "word": str,                          # 词文本
                  "source": "inode"|"new_word"|"isolated",  # 来源
                  "offset_info": [0, "0x...", "0x..."],     # 偏移或 None
                  "attribute_data": dict/str                 # 属性或 None
              }

◆ N+1 模式说明（默认模式）
----------------------------------------------------------------
  N+1 模式是默认分词模式，两条规则：

  规则一：单字扩展（N+1）
      当匹配到的词为单字（N=1）时，向后看一位（+1）：
      - 如果 +1 位置能匹配到一个词，则将单字与该词合并（N + 词）
        例: "科"(单字) + "学家"(词) → "科学家"
      - 如果 +1 位置不能匹配到词，但有字符存在，则将单字与下一字合并（N + 字）
        例: "科"(单字) + "学"(字) → "科学"
      - 即：单字不单独成段，必须向后扩展至少一个字或一个词
      - 多字词（N≥2）正常匹配，不受 N+1 影响

  规则二：最后段确保≥2字
      分词结束后，若最后一个段仍为单字，且前面有其他段，
      则将最后单字向前合并到上一个词，确保最终结果不含单字段。
      例: 结果 ["计算机", "A"] → 合并为 ["计算机A"]

  普通模式（seg_mode="normal"）不执行上述特殊处理，仅做标准前向最长匹配。

◆ 功能概述
----------------------------------------------------------------
  基于 .inode trie 索引文件实现前向最长匹配分词。

  内存优化核心：通过 trie 树结构解决内存问题，不全量加载索引。
      1. 初始化时只加载 inode 第一行（root 行）——极小内存
      2. 分词时按需 seek 到子树偏移，读取单个头部行——按需加载
      3. 不使用 mmap 映射整个文件
      4. 数据文件也通过 seek 按需读取，不全量加载

  inode 文件是 trie 树的 DFS 线性化存储：
      - root 行（第一行）包含所有首字的 type=1 跳转条目
      - 每个 type=1 条目指向子节点头部行在 inode 文件中的字节偏移
      - 分词器从 root 开始，逐字 seek 到子树，直到找到最长匹配

  核心特点：
    - 只加载 root 行常驻内存，子树按需 seek 读取
    - 不使用 mmap，通过 trie 结构本身解决内存问题
    - .jsonl 数据文件通过 seek 按需读取
    - 默认 N+1 模式，单字重合合并 + 最后段≥2字
    - 新词不做累积，每次调用 seg_segment() 自动清空内部新词存储

◆ 文件命名规则
----------------------------------------------------------------
  索引与数据共用基础文件名，仅后缀不同：
      data.jsonl — 数据文件（紧凑有序的 JSONL）
      data.inode — 索引文件（trie 树 DFS 结构，JSONL 格式）
      注: .trie 文件为预留文件，本程序不加载使用

◆ inode 文件格式（trie 树 DFS 排列）
----------------------------------------------------------------
  JSONL 格式，第一行为 root（总入口），后续行按 DFS 先深后浅排列。

  第一行（root）：
      {"首字1": [1, "0x...", "0x..."], "首字2": [1, "0x...", "0x..."], ...}
      → 每个 type=1 条目指向子节点头部行在 .inode 文件中的字节偏移

  后续行（DFS 先深后浅，先长后短）：
      每行一个 JSON 对象，包含：
      - type=0 词叶子（如果该前缀是词）：
          {"": [0, "0x...", "0x..."]}
          → key=""（空字符串），指向 .jsonl 数据文件的字节偏移
      - type=1 字符跳转（每个子字符）：
          {"子字符": [1, "0x...", "0x..."]}
          → key=单个子字符，指向子节点头部行在 .inode 文件中的字节偏移

  type=0 用空字符串 "" 作 key（表示当前节点是词），
  type=1 用单字符作 key，两者不会冲突。

◆ 分词原理（trie seek 遍历）
----------------------------------------------------------------
  1. 从 root 行查找首字 → 获取子树偏移 [start, end]
  2. seek 到偏移，读取头部行 → 检查当前前缀是否为词（type=0）
  3. 检查下一个字符是否有子节点（type=1）→ seek 到子树
  4. 重复直到无更多匹配，取最长匹配结果
  5. 匹配优先级：inode trie 索引 > 新词内存 Trie > 孤立字收集

◆ 数据文件访问
----------------------------------------------------------------
  .jsonl 文件通过 seek 按需读取，不全量加载。
  读取词语属性时，seek 到偏移，读取指定范围，解码后解析 JSON。

◆ 命名分类原则
----------------------------------------------------------------
  所有函数、变量、类的第一个单词为分类前缀：
      log_   — 日志记录
      util_  — 工具函数（偏移解析、字符过滤等）
      inode_ — Inode 索引操作（加载 root、seek 读取子树）
      data_  — 数据文件操作（seek 读取词语属性）
      seg_   — 分词器类及分词逻辑
      cli_   — 命令行入口

◆ 日志
----------------------------------------------------------------
  以时间为 key 的 JSONL 格式，追加写入与程序同名的 .log 文件。
  每行格式：{"YYYY-MM-DD HH:MM:SS": "[LEVEL] message"}
"""

import json
import os
import sys
import subprocess
import traceback
from datetime import datetime


# ==============================================================================
#  常量配置
# ==============================================================================

# 日志文件路径（与 Python 脚本同名，.log 结尾）
LOG_FILE_PATH = os.path.splitext(os.path.abspath(__file__))[0] + ".log"


# ==============================================================================
#  日志系统（log_）—— JSONL 格式，时间为 key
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


def log_write(log_level, log_message, log_time=None):
    """
    向日志文件写入一行 JSONL：{"时间字符串": "[级别] 内容"}。

    以时间为 key、"[级别] 内容" 为 value 的 JSONL 形式存储。
    每次调用后立即 flush，保证实时写入磁盘。
    同时在控制台输出（INFO → stdout，ERROR → stderr）。

    Args:
        log_level: 日志级别字符串，如 "INFO"、"ERROR"
        log_message: 日志内容文本
        log_time: 指定时间字符串，为 None 时取当前时间
    """
    global _log_file
    if log_time is None:
        log_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    log_value = f"[{log_level}] {log_message}"

    if log_level == "ERROR":
        print(f"[{log_time}] {log_value}", file=sys.stderr)
    else:
        print(f"[{log_time}] {log_value}")

    if _log_file is not None:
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

def util_parse_offset(util_hex):
    """
    将十六进制偏移字符串解析为整数。

    Args:
        util_hex: 形如 "0x00000009" 的十六进制字符串

    Returns:
        int: 整数偏移量
    """
    return int(util_hex, 16)


def util_is_retainable(util_char):
    """
    判断字符是否保留（汉字、字母、数字、顿号）。

    Args:
        util_char: 待判断的单个字符

    Returns:
        bool: 该字符是否应被保留（True 保留，False 过滤）
    """
    return ('\u4e00' <= util_char <= '\u9fff') or \
           ('a' <= util_char <= 'z') or ('A' <= util_char <= 'Z') or \
           ('0' <= util_char <= '9') or (util_char == '、')


def util_filter_text(util_text):
    """
    过滤标点符号，只保留汉字、字母、数字和顿号。

    Args:
        util_text: 原始输入文本字符串

    Returns:
        str: 过滤后的文本字符串
    """
    return ''.join(
        util_ch for util_ch in util_text if util_is_retainable(util_ch)
    )


# ==============================================================================
#  Inode 索引操作（inode_）—— 只加载 root 行，按需 seek 读取子树
# ==============================================================================

def inode_load_root(inode_file_path):
    """
    加载 .inode 索引文件的第一行（root 行）。

    只读取文件第一行并解析为 JSON dict，不全量加载整个文件。
    root 行包含所有首字的 type=1 跳转条目，是 trie 树的总入口。
    内存占用极小——仅一个 dict（首字 → [1, start_hex, end_hex]）。

    Args:
        inode_file_path: .inode 索引文件路径

    Returns:
        dict: root 字典，{首字: [1, start_hex, end_hex], ...}

    Raises:
        FileNotFoundError: 索引文件不存在时抛出
        ValueError: 索引文件为空时抛出
    """
    if not os.path.exists(inode_file_path):
        log_write("ERROR", f"[加载root] 失败: 索引文件不存在 {inode_file_path}")
        raise FileNotFoundError(
            f"索引文件 {inode_file_path} 不存在，"
            f"请先运行 jsonl_processor.py 生成"
        )

    with open(inode_file_path, 'r', encoding='utf-8') as inode_f:
        inode_line = inode_f.readline()

    if not inode_line or not inode_line.strip():
        log_write("ERROR", f"[加载root] 失败: 索引文件为空 {inode_file_path}")
        raise ValueError(f"索引文件 {inode_file_path} 为空")

    inode_root = json.loads(inode_line.strip())
    log_write("INFO",
              f"[加载root] 成功: {inode_file_path}, "
              f"{len(inode_root)} 个首字入口")
    return inode_root


def inode_seek_line(inode_fd, inode_start, inode_end):
    """
    从 inode 文件按字节偏移 seek 读取一行（子树头部行）。

    不全量加载文件，只读取指定字节范围的数据并解析为 JSON。
    每次调用只读取一个头部行，用完即可丢弃，内存占用极小。

    Args:
        inode_fd: 已打开的 inode 文件句柄（二进制读取模式）
        inode_start: 头部行的起始字节偏移（int）
        inode_end: 头部行的结束字节偏移（int）

    Returns:
        dict: 头部行 JSON 对象，包含 type=0 词叶子和 type=1 字符跳转条目

    Raises:
        json.JSONDecodeError: 解析失败时抛出
    """
    inode_fd.seek(inode_start)
    inode_raw = inode_fd.read(inode_end - inode_start)
    inode_line = inode_raw.decode('utf-8', errors='replace').strip()
    return json.loads(inode_line)


# ==============================================================================
#  数据文件操作（data_）—— seek 按需读取，不使用 mmap
# ==============================================================================

def data_open(data_file_path):
    """
    以二进制读取模式打开 .jsonl 数据文件。

    不使用 mmap，通过 seek 按需读取指定范围的数据。
    适合大文件的随机偏移读取，不全量加载到内存。

    Args:
        data_file_path: .jsonl 数据文件路径

    Returns:
        file: 已打开的文件对象（二进制读取模式），空文件时仍返回文件对象

    Raises:
        FileNotFoundError: 文件不存在时抛出
    """
    if not os.path.exists(data_file_path):
        raise FileNotFoundError(f"数据文件 {data_file_path} 不存在")

    data_fd = open(data_file_path, 'rb')
    data_size = os.path.getsize(data_file_path)

    if data_size == 0:
        log_write("WARN", f"[打开数据文件] 文件为空: {data_file_path}")
    else:
        log_write("INFO",
                  f"[打开数据文件] 成功: {data_file_path}, "
                  f"{data_size} 字节, seek 模式")
    return data_fd


def data_read_word(data_fd, data_start, data_end):
    """
    从数据文件按字节偏移 seek 读取词语属性。

    通过 seek 到起始偏移，读取指定范围的数据，
    解码为 UTF-8 字符串后解析为 JSON。
    如果 JSON 为 dict，返回第一个 value（词语属性）。

    Args:
        data_fd: 文件对象（由 data_open 返回）
        data_start: 起始字节偏移（int）
        data_end: 结束字节偏移（int）

    Returns:
        词语属性值（dict / str / 其他 JSON 类型），失败返回 None
    """
    if data_fd is None:
        return None

    try:
        data_fd.seek(data_start)
        data_raw = data_fd.read(data_end - data_start)
        data_line = data_raw.decode('utf-8', errors='replace').strip()

        if not data_line:
            log_write("ERROR",
                      f"[读取词语属性] 失败: start=0x{data_start:08x} 空行")
            return None

        data_record = json.loads(data_line)

        if isinstance(data_record, dict):
            for data_key, data_val in data_record.items():
                log_write("INFO",
                          f"[读取词语属性] start=0x{data_start:08x} "
                          f"word={data_key}")
                return data_val
        return data_record

    except json.JSONDecodeError:
        log_write("ERROR",
                  f"[读取词语属性] 失败: start=0x{data_start:08x} "
                  f"JSON解析错误")
        return None
    except Exception as data_exc:
        log_write("ERROR",
                  f"[读取词语属性] 异常: start=0x{data_start:08x} "
                  f"{data_exc}\n{traceback.format_exc()}")
        return None


def data_close(data_fd):
    """
    关闭数据文件句柄，释放资源。

    Args:
        data_fd: 文件对象，可为 None
    """
    if data_fd is not None:
        data_fd.close()
    log_write("INFO", "[关闭数据文件] 文件句柄已释放")


# ==============================================================================
#  分词器类（seg_）—— trie seek 遍历，支持 N+1 模式
# ==============================================================================

class seg_seek:
    """
    基于 inode trie 索引的前向最长匹配分词器（支持 N+1 模式）。

    内存优化核心：
        - 初始化时只加载 inode 第一行（root 行），不全量加载索引
        - 分词时按需 seek 到子树偏移，读取单个头部行
        - 不使用 mmap，通过 trie 结构本身解决内存问题
        - .jsonl 数据文件通过 seek 按需读取

    调用方式：
        seg = seg_seek("data.jsonl")
        result, new_words, details = seg.seg_segment("文本", seg_mode="n_plus_one")
        seg.seg_close()

    Attributes:
        seg_inode_path: .inode 索引文件路径（自动推导）
        seg_data_path: .jsonl 数据文件路径
        seg_root: root 字典（inode 第一行），{首字: [1, start_hex, end_hex]}
        seg_first_chars: 首字集合 set(str)，从 root keys 推导
        seg_inode_fd: .inode 文件句柄（保持打开用于 seek）
        seg_data_fd: .jsonl 文件句柄（保持打开用于 seek）
        seg_new_words: 已发现的新词列表（每次调用 seg_segment() 后自动清空）
        seg_new_trie: 新词内存 Trie（dict 结构，用于动态扩展）（每次调用 seg_segment() 后自动清空）
    """

    def __init__(self, seg_file_path):
        """
        初始化分词器。

        只需传入数据文件路径（.jsonl），.inode 路径自动推导为
        同名不同后缀。只加载 inode 第一行（root），不全量加载。
        打开 inode 和 data 文件句柄用于后续 seek 读取。

        Args:
            seg_file_path: 数据文件路径（.jsonl）
                .inode 路径自动推导为同名不同后缀
                例: "data.jsonl" → 自动加载 "data.inode"

        Raises:
            FileNotFoundError: .inode 或 .jsonl 文件不存在
            ValueError: .inode 文件为空
        """
        seg_base = os.path.splitext(seg_file_path)[0]
        self.seg_inode_path = seg_base + ".inode"
        self.seg_data_path = seg_file_path

        # 只加载 root 行（第一行），不全量加载
        self.seg_root = inode_load_root(self.seg_inode_path)

        # 首字集合从 root keys 推导
        self.seg_first_chars = set(self.seg_root.keys())

        # 打开 inode 文件句柄（保持打开用于 seek）
        self.seg_inode_fd = open(self.seg_inode_path, 'rb')

        # 打开数据文件句柄（seek 模式，不使用 mmap）
        self.seg_data_fd = data_open(self.seg_data_path)

        # 新词内存 Trie（小量动态数据，使用原生 dict）
        self.seg_new_words = []
        self.seg_new_trie = {}

    def seg_close(self):
        """
        关闭 inode 和 data 文件句柄，释放资源。

        分词器不再使用时应调用此方法，避免文件句柄泄漏。

        调用方式：
            seg.seg_close()
        """
        if self.seg_inode_fd is not None:
            self.seg_inode_fd.close()
            self.seg_inode_fd = None
        data_close(self.seg_data_fd)
        self.seg_data_fd = None

    # ---------- trie seek 遍历匹配 ----------

    def _seg_match_index(self, seg_text, seg_start):
        """
        从 seg_start 位置通过 trie seek 遍历查找最长匹配词。

        遍历过程：
            1. 从 root 行查找首字 → 获取子树偏移 [start, end]
            2. seek 到偏移读取头部行 → 检查 key="" 是否存在（type=0 词叶子）
            3. 检查下一个字符是否在头部行中（type=1 子节点跳转）→ seek 到子树
            4. 重复直到无更多匹配，取最长匹配结果

        头部行格式：
            {"": [0, start_hex, end_hex], "字": [1, start_hex, end_hex], ...}
            "" 表示当前节点是词（type=0），单字符 key 表示子节点跳转（type=1）

        每步只读取一个头部行，用完即丢弃，内存占用极小。

        Args:
            seg_text: 待匹配文本字符串
            seg_start: 在 seg_text 中的起始匹配位置（0-based）

        Returns:
            tuple: (seg_word, seg_end, seg_attr, seg_offset)
                seg_word  — 匹配到的最长词，无匹配时为 None
                seg_end   — 匹配结束位置（在 seg_text 中的索引）
                seg_attr  — 从 .jsonl 读取的词语属性，无匹配时为 None
                seg_offset — 词叶子偏移量 [0, start_hex, end_hex]，
                             无匹配时为 None
        """
        if seg_start >= len(seg_text):
            return None, seg_start, None, None

        seg_first = seg_text[seg_start]
        if seg_first not in self.seg_root:
            return None, seg_start, None, None

        # 从 root 获取首字的子树偏移
        seg_entry = self.seg_root[seg_first]
        if seg_entry[0] != 1:
            return None, seg_start, None, None

        seg_sub_start = util_parse_offset(seg_entry[1])
        seg_sub_end = util_parse_offset(seg_entry[2])

        # seek 读取首字的头部行
        seg_header = inode_seek_line(self.seg_inode_fd, seg_sub_start, seg_sub_end)

        seg_prefix = seg_first
        seg_pos = seg_start + 1
        seg_best_word = None
        seg_best_end = seg_start + 1
        seg_best_attr = None
        seg_best_offset = None

        # 检查首字本身是否为词（type=0，key=""）
        if "" in seg_header and seg_header[""][0] == 0:
            seg_info = seg_header[""]
            seg_best_word = seg_prefix
            seg_best_end = seg_start + 1
            seg_best_offset = list(seg_info)
            seg_best_attr = data_read_word(
                self.seg_data_fd,
                util_parse_offset(seg_info[1]),
                util_parse_offset(seg_info[2]))

        # 继续向更深层匹配
        while seg_pos < len(seg_text):
            seg_next_char = seg_text[seg_pos]

            if seg_next_char not in seg_header:
                break

            seg_entry = seg_header[seg_next_char]
            if seg_entry[0] != 1:
                break

            # seek 到子节点头部行
            seg_child_start = util_parse_offset(seg_entry[1])
            seg_child_end = util_parse_offset(seg_entry[2])
            seg_header = inode_seek_line(
                self.seg_inode_fd, seg_child_start, seg_child_end)
            seg_prefix += seg_next_char
            seg_pos += 1

            # 检查当前前缀是否为词（type=0，key=""）
            if "" in seg_header and seg_header[""][0] == 0:
                seg_info = seg_header[""]
                seg_best_word = seg_prefix
                seg_best_end = seg_pos
                seg_best_offset = list(seg_info)
                seg_best_attr = data_read_word(
                    self.seg_data_fd,
                    util_parse_offset(seg_info[1]),
                    util_parse_offset(seg_info[2]))

        if seg_best_word is not None:
            return seg_best_word, seg_best_end, seg_best_attr, seg_best_offset
        return None, seg_start, None, None

    # ---------- 新词管理（内存 Trie） ----------

    def _seg_add_new_word(self, seg_word):
        """
        将新词加入内存 Trie。

        新词 Trie 使用原生 dict（小量动态数据），递归构建前缀树
        节点。若路径上已有列表值则将其转换为 dict 并保留旧值。

        Args:
            seg_word: 新词文本字符串
        """
        if seg_word in self.seg_new_words:
            return

        def _seg_recursive_add(seg_node, seg_chars, seg_prefix):
            """
            递归向 Trie 节点中添加新词路径。

            Args:
                seg_node: 当前 Trie 节点（dict）
                seg_chars: 剩余待添加的字符列表
                seg_prefix: 当前已构建的前缀字符串
            """
            if not seg_chars:
                seg_node[seg_word] = [0, "0x0", "0x0"]
                return

            seg_ch = seg_chars[0]
            if seg_ch not in seg_node:
                seg_node[seg_ch] = {}

            if isinstance(seg_node[seg_ch], list):
                seg_old = seg_node[seg_ch]
                seg_full = seg_prefix + seg_ch
                seg_node[seg_ch] = {seg_full: seg_old}

            _seg_recursive_add(seg_node[seg_ch], seg_chars[1:],
                               seg_prefix + seg_ch)

        _seg_recursive_add(self.seg_new_trie, list(seg_word), "")
        self.seg_new_words.append(seg_word)

    def _seg_match_new_trie(self, seg_text, seg_start):
        """
        在新词内存 Trie 中查找最长匹配。

        Args:
            seg_text: 待匹配文本字符串
            seg_start: 在 seg_text 中的起始位置（0-based）

        Returns:
            tuple: (seg_word, seg_end)
                seg_word — 匹配到的新词，无匹配时为 None
                seg_end — 匹配结束位置
        """
        seg_node = self.seg_new_trie
        seg_word = None
        seg_end = seg_start
        seg_idx = seg_start

        while (seg_idx < len(seg_text) and
               seg_text[seg_idx] in seg_node):
            seg_node = seg_node[seg_text[seg_idx]]
            seg_idx += 1

            if isinstance(seg_node, list):
                seg_word = seg_text[seg_start:seg_idx]
                seg_end = seg_idx
                break
            elif isinstance(seg_node, dict):
                seg_curr = seg_text[seg_start:seg_idx]
                if (seg_curr in seg_node and
                        isinstance(seg_node[seg_curr], list)):
                    seg_word = seg_curr
                    seg_end = seg_idx

        return seg_word, seg_end

    # ---------- 孤立字收集 ----------

    def _seg_is_known_char(self, seg_char):
        """
        判断字符是否为已知首字或在新词 Trie 根中。

        Args:
            seg_char: 待判断的单个字符

        Returns:
            bool: 该字符是否为已知入口字符
        """
        # 检查首字集合（从 root 推导）
        if seg_char in self.seg_first_chars:
            return True
        # 检查新词 Trie 根层
        if seg_char in self.seg_new_trie:
            return True
        return False

    def _seg_collect_isolated(self, seg_text, seg_start):
        """
        收集连续孤立字，直到遇到顿号或已知入口字符。

        Args:
            seg_text: 待匹配文本字符串
            seg_start: 在 seg_text 中的起始位置（0-based）

        Returns:
            tuple: (seg_isolated, seg_next)
                seg_isolated — 收集到的孤立字字符串
                seg_next — 下一个待处理位置
        """
        seg_isolated = ""
        seg_pos = seg_start

        while seg_pos < len(seg_text):
            seg_char = seg_text[seg_pos]
            if seg_char == '、':
                return seg_isolated, seg_pos + 1
            if self._seg_is_known_char(seg_char):
                return seg_isolated, seg_pos
            seg_isolated += seg_char
            seg_pos += 1

        return seg_isolated, seg_pos

    # ---------- 主分词（支持 N+1 模式） ----------

    def seg_segment(self, seg_input, seg_mode="n_plus_one"):
        """
        对输入文本执行分词，支持普通模式和 N+1 模式。

        匹配优先级：
            1. inode trie 索引 — 通过 trie seek 遍历查找最长匹配
            2. 新词内存 Trie — 在已发现的动态新词中查找最长匹配
            3. 孤立字收集 — 收集连续孤立字，长度≥2 时自动加入新词库

        N+1 模式规则（seg_mode="n_plus_one"，默认）：
            规则一：单字扩展（N+1）
                当匹配到的词为单字（N=1）时，向后看一位（+1）：
                - 如果 +1 位置能匹配到一个词，则将单字与该词合并（N + 词）
                - 如果 +1 位置不能匹配到词，但有字符存在，则将单字与下一字合并（N + 字）
                - 单字不单独成段，必须向后扩展至少一个字或一个词
                - 多字词（N≥2）正常匹配，不受 N+1 影响
            规则二：最后段确保≥2字
                分词结束后，若最后一个段仍为单字，且前面有其他段，
                则将最后单字向前合并到上一个词，确保最终结果不含单字段。

        Args:
            seg_input: 原始输入文本字符串
            seg_mode: 分词模式
                "n_plus_one"（默认）— N+1 模式
                "normal" — 普通模式，标准前向最长匹配

        Returns:
            tuple: (seg_result, seg_new, seg_detail)

            seg_result — 分词结果列表，如 ["计算机", "科学"]
            seg_new — 本次分词发现的新词列表
            seg_detail — 每个词的详细信息列表，元素为 dict：
                {
                    "word": str,
                    "source": "inode" | "new_word" | "isolated",
                    "offset_info": [0, "0x...", "0x..."] 或 None,
                    "attribute_data": dict/str 或 None
                }

        调用示例：
            # N+1 模式（默认）
            result, new_words, details = seg.seg_segment("计算机科学")

            # 普通模式
            result, new_words, details = seg.seg_segment("计算机科学", seg_mode="normal")
        """
        # 每次调用重置新词列表和 Trie，确保新词不做累积（单次输入不撑爆内存）
        self.seg_new_words = []
        self.seg_new_trie = {}

        seg_text = util_filter_text(seg_input)
        if not seg_text:
            log_write("INFO", "[分词] 输入为空（过滤标点后）")
            return [], [], []

        log_write("INFO",
                  f"[分词] 开始: 原始='{seg_input}' 过滤后='{seg_text}' "
                  f"模式={seg_mode}")

        seg_result = []
        seg_new = []
        seg_detail = []
        seg_pos = 0
        seg_len = len(seg_text)

        while seg_pos < seg_len:
            if seg_text[seg_pos] == '、':
                seg_pos += 1
                continue

            # 1. 先在 inode trie 索引中匹配最长词（seek 遍历）
            seg_word, seg_end, seg_attr, seg_offset = \
                self._seg_match_index(seg_text, seg_pos)

            if seg_word is not None:
                # N+1 模式：单字扩展（N=1 时向后看 +1）
                if seg_mode == "n_plus_one" and len(seg_word) == 1:
                    # 尝试从下一个位置匹配词（+1 可以是词或字）
                    seg_next_word, seg_next_end, _, _ = \
                        self._seg_match_index(seg_text, seg_end)

                    if seg_next_word is not None:
                        # +1 是一个词：合并 N + 词
                        seg_combined = seg_text[seg_pos:seg_next_end]
                        seg_result.append(seg_combined)
                        seg_detail.append({
                            "word": seg_combined,
                            "source": "inode",
                            "offset_info": seg_offset,
                            "attribute_data": seg_attr,
                        })
                        log_write("INFO",
                                  f"  N+1模式: '{seg_word}'+词'{seg_next_word}'"
                                  f"='{seg_combined}' "
                                  f"pos={seg_pos}->{seg_next_end}")
                        seg_pos = seg_next_end
                        continue
                    elif seg_end < seg_len:
                        # +1 是一个字：合并 N + 字
                        seg_combined = seg_text[seg_pos:seg_end + 1]
                        seg_result.append(seg_combined)
                        seg_detail.append({
                            "word": seg_combined,
                            "source": "inode",
                            "offset_info": seg_offset,
                            "attribute_data": seg_attr,
                        })
                        log_write("INFO",
                                  f"  N+1模式: '{seg_word}'+字'{seg_text[seg_end]}'"
                                  f"='{seg_combined}' "
                                  f"pos={seg_pos}->{seg_end + 1}")
                        seg_pos = seg_end + 1
                        continue

                seg_result.append(seg_word)
                seg_detail.append({
                    "word": seg_word,
                    "source": "inode",
                    "offset_info": seg_offset,
                    "attribute_data": seg_attr,
                })
                log_write("INFO",
                          f"  匹配[inode]: '{seg_word}' "
                          f"pos={seg_pos}->{seg_end}")
                seg_pos = seg_end
                continue

            # 2. 再在新词内存 Trie 中匹配
            seg_word, seg_end = \
                self._seg_match_new_trie(seg_text, seg_pos)

            if seg_word is not None:
                # N+1 模式：单字扩展（N=1 时向后看 +1）
                if seg_mode == "n_plus_one" and len(seg_word) == 1:
                    if seg_end < seg_len:
                        # +1 是一个字：合并 N + 字
                        seg_combined = seg_text[seg_pos:seg_end + 1]
                        seg_result.append(seg_combined)
                        seg_detail.append({
                            "word": seg_combined,
                            "source": "new_word",
                            "offset_info": None,
                            "attribute_data": None,
                        })
                        log_write("INFO",
                                  f"  N+1模式: 新词'{seg_word}'+字"
                                  f"'{seg_text[seg_end]}'='{seg_combined}' "
                                  f"pos={seg_pos}->{seg_end + 1}")
                        seg_pos = seg_end + 1
                        continue

                seg_result.append(seg_word)
                seg_detail.append({
                    "word": seg_word,
                    "source": "new_word",
                    "offset_info": None,
                    "attribute_data": None,
                })
                log_write("INFO",
                          f"  匹配[新词]: '{seg_word}' "
                          f"pos={seg_pos}->{seg_end}")
                seg_pos = seg_end
                continue

            # 3. 收集连续孤立字
            seg_isolated, seg_next = \
                self._seg_collect_isolated(seg_text, seg_pos)

            if seg_isolated:
                if len(seg_isolated) > 1:
                    self._seg_add_new_word(seg_isolated)
                    seg_new.append(seg_isolated)
                    log_write("INFO",
                              f"  新词加入: '{seg_isolated}' "
                              f"pos={seg_pos}")
                seg_result.append(seg_isolated)
                seg_detail.append({
                    "word": seg_isolated,
                    "source": "isolated",
                    "offset_info": None,
                    "attribute_data": None,
                })
                seg_pos += len(seg_isolated)
            else:
                seg_result.append(seg_text[seg_pos])
                seg_detail.append({
                    "word": seg_text[seg_pos],
                    "source": "isolated",
                    "offset_info": None,
                    "attribute_data": None,
                })
                seg_pos += 1

        # N+1 模式规则三：最后段确保≥2字
        if seg_mode == "n_plus_one" and len(seg_result) >= 2:
            seg_last = seg_result[-1]
            if len(seg_last) == 1:
                seg_prev = seg_result[-2]
                seg_merged = seg_prev + seg_last
                seg_result[-2] = seg_merged
                seg_result.pop()

                seg_prev_detail = seg_detail[-2]
                seg_detail[-2] = {
                    "word": seg_merged,
                    "source": seg_prev_detail["source"],
                    "offset_info": seg_prev_detail["offset_info"],
                    "attribute_data": seg_prev_detail["attribute_data"],
                }
                seg_detail.pop()
                log_write("INFO",
                          f"  N+1模式: 合并最后单字 "
                          f"'{seg_prev}'+'{seg_last}'='{seg_merged}'")

        log_write("INFO",
                  f"[分词] 完成: 分词={seg_result}, 新词={seg_new}")

        # 清空内部新词存储，确保不做累积
        self.seg_new_words = []
        self.seg_new_trie = {}

        return seg_result, seg_new, seg_detail


# ==============================================================================
#  命令行入口（cli_）
# ==============================================================================

def cli_print_banner():
    """打印程序标题横幅。"""
    print("=" * 50)
    print("  Seek Segmenter — 寻道分词器（N+1 模式 / trie seek）")
    print("=" * 50)
    print("")


def cli_print_usage():
    """
    打印使用帮助。

    包含功能说明、文件命名规则、命令行用法、模块导入示例。
    无参数运行时自动调用。
    """
    cli_print_banner()
    print("功能:")
    print("  基于 inode trie 索引实现前向最长匹配分词")
    print("  只加载 root 行常驻内存，子树按需 seek 读取（不全量加载）")
    print("  不使用 mmap，通过 trie 结构本身解决内存问题")
    print("  默认 N+1 模式：单字重合合并 + 最后段确保≥2字")
    print("")
    print("内存优化:")
    print("  - 只加载 inode 第一行（root），不全量加载索引")
    print("  - 分词时按需 seek 到子树偏移，读取单个头部行")
    print("  - .jsonl 数据文件通过 seek 按需读取")
    print("")
    print("文件命名规则:")
    print("  data.jsonl — 数据文件")
    print("  data.inode — trie 树 DFS 索引（第一行为 root 总入口）")
    print("  （两者共用基础文件名，仅后缀不同）")
    print("  注: .trie 为预留文件，本程序不加载使用")
    print("")
    print("N+1 模式规则（默认）:")
    print("  1. 单字扩展: 单字匹配后向后看+1（词或字），合并扩展")
    print("  2. 最后段≥2字: 末尾单字向前合并到上一个词")
    print("")
    print("用法:")
    print("  命令行（必须指定文件名，否则显示帮助）:")
    print("    python3 trie_seek_segmenter.py <数据文件路径>")
    print("    例: python3 trie_seek_segmenter.py data.jsonl")
    print("    → 自动加载 data.inode（索引），进入交互分词")
    print("")
    print("  无参数时显示本帮助信息")
    print("")
    print("模块导入（被 import 时不触发任何副作用）:")
    print("  from trie_seek_segmenter import seg_seek")
    print("  seg = seg_seek('data.jsonl')")
    print("  # N+1 模式（默认）")
    print("  result, new_words, details = seg.seg_segment('文本')")
    print("  # 普通模式")
    print("  result, new_words, details = seg.seg_segment('文本', seg_mode='normal')")
    print("  seg.seg_close()")
    print("")
    print("参数说明:")
    print("  seg_seek(seg_file_path)")
    print("    seg_file_path: 数据文件路径（.jsonl），.inode 自动推导")
    print("  seg_segment(seg_input, seg_mode='n_plus_one')")
    print("    seg_input: 原始输入文本")
    print("    seg_mode: 'n_plus_one'（默认）或 'normal'")
    print("  seg_close()")
    print("    无参数，释放资源")
    print("")


def cli_pause(cli_prompt="按回车键退出..."):
    """
    暂停等待用户按键。

    Args:
        cli_prompt: 提示文本
    """
    try:
        input(cli_prompt)
    except EOFError:
        pass


def cli_bootstrap():
    """
    启动引导函数 —— 命令行总入口。

    负责：
        1. 判断命令行参数：有文件名则进入交互分词，无文件名则显示帮助
        2. 自动推导索引文件路径（同名 .inode）
        3. 运行中遇 ImportError 自动安装对应库
        4. 统一的错误处理

    这是程序直接运行时的总入口；
    被 import 调用时不会触发此函数。
    """
    if len(sys.argv) < 2:
        # --- 未指定文件名，显示帮助 ---
        cli_print_usage()
        cli_pause()
        return

    # --- 命令行模式：指定了文件名 ---
    cli_data_path = sys.argv[1]

    if not os.path.exists(cli_data_path):
        cli_print_banner()
        print(f"错误：文件不存在 —— {cli_data_path}")
        print("")
        cli_pause()
        sys.exit(1)

    # 自动推导索引文件路径
    cli_base = os.path.splitext(cli_data_path)[0]
    cli_inode_path = cli_base + ".inode"

    # 检查索引文件是否存在
    if not os.path.exists(cli_inode_path):
        cli_print_banner()
        print(f"错误：索引文件不存在 —— {cli_inode_path}")
        print(f"请先运行 jsonl_processor.py 生成索引文件")
        print("")
        cli_pause()
        sys.exit(1)

    # 初始化日志
    log_open()
    log_write("INFO", "=" * 60)
    log_write("INFO", "寻道分词器启动（N+1 模式 / trie seek 索引）")
    log_write("INFO", f"数据文件: {cli_data_path}")
    log_write("INFO", f"索引文件: {cli_inode_path}")

    print("寻道分词器（N+1 模式 / trie seek 索引 + seek 数据读取）")
    print(f"数据文件: {os.path.basename(cli_data_path)}")
    print(f"索引文件: {os.path.basename(cli_inode_path)}")
    print("输入文本，按回车分词，输入 'exit' 退出")

    # 创建分词器实例（只加载 root 行，打开文件句柄）
    try:
        cli_seg = seg_seek(cli_data_path)
        print(f"root 加载成功：{len(cli_seg.seg_first_chars)} 个首字入口")
    except (FileNotFoundError, ValueError) as cli_exc:
        print(f"错误：{cli_exc}")
        log_write("ERROR", f"[主函数] 初始化失败: {cli_exc}")
        log_close()
        cli_pause()
        sys.exit(1)
    except ImportError as cli_ie:
        cli_missing = getattr(cli_ie, 'name', None) or str(cli_ie)
        print(f"[依赖] 运行中缺少库 {cli_missing}，正在自动安装...")
        log_write("ERROR", f"[依赖] 缺少库: {cli_missing}")
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", cli_missing, "-q"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            print(f"[依赖] {cli_missing} 安装成功，请重新运行")
            log_write("INFO", f"[依赖] {cli_missing} 安装成功")
        except Exception:
            print(f"[依赖] {cli_missing} 安装失败")
            log_write("ERROR", f"[依赖] {cli_missing} 安装失败")
        log_close()
        cli_pause()
        sys.exit(1)
    except Exception as cli_exc:
        print(f"未知错误：{cli_exc}")
        log_write("ERROR", f"[主函数] 未知错误: {cli_exc}")
        log_close()
        cli_pause()
        sys.exit(1)

    # 交互循环
    while True:
        try:
            cli_input = input("\n>> ").strip()
        except EOFError:
            log_write("INFO", "[主函数] 输入流结束（EOF），退出")
            break

        try:
            if cli_input.lower() == 'exit':
                log_write("INFO", "[主函数] 用户退出")
                break
            if not cli_input:
                continue

            # 分词只负责返回数据（默认 N+1 模式）
            cli_result, cli_new, cli_detail = cli_seg.seg_segment(cli_input)

            # 主函数负责输出打印
            print("分词结果:", " / ".join(cli_result))
            print("详细数据:")

            for cli_item in cli_detail:
                cli_word = cli_item["word"]
                cli_source = cli_item["source"]
                cli_offset = cli_item["offset_info"]
                cli_attr = cli_item["attribute_data"]

                if cli_offset is not None:
                    cli_type, cli_start, cli_end = cli_offset
                    print(f"  {cli_word} [{cli_source}]")
                    print(f"    偏移: type={cli_type} "
                          f"起始={cli_start} 结束={cli_end}")
                    if cli_attr is not None:
                        print(f"    数据: {cli_attr}")
                    else:
                        print(f"    数据: (读取失败)")
                else:
                    print(f"  {cli_word} [{cli_source}]")
                    print(f"    偏移: (空)")
                    print(f"    数据: (无)")

            if cli_new:
                print("新词列表:", cli_new)

        except ImportError as cli_ie:
            cli_missing = getattr(cli_ie, 'name', None) or str(cli_ie)
            print(f"[依赖] 运行中缺少库 {cli_missing}，正在自动安装...")
            log_write("ERROR", f"[依赖] 缺少库: {cli_missing}")
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", cli_missing, "-q"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
                print(f"[依赖] {cli_missing} 安装成功，请重新运行")
                log_write("INFO", f"[依赖] {cli_missing} 安装成功")
            except Exception:
                print(f"[依赖] {cli_missing} 安装失败")
                log_write("ERROR", f"[依赖] {cli_missing} 安装失败")
            break
        except Exception as cli_exc:
            log_write("ERROR",
                      f"[主函数] 异常: 输入='{cli_input}' "
                      f"{cli_exc}\n{traceback.format_exc()}")
            print(f"处理异常：{cli_exc}（已写入日志）")

    # 释放资源
    cli_seg.seg_close()
    log_write("INFO", "=" * 60)
    log_write("INFO", "寻道分词器退出")
    log_close()


def cli_run():
    """
    命令行入口点。

    只是 cli_bootstrap() 的一个别名，保持命名清晰。
    当脚本被直接运行时调用；当脚本被 import 时不执行。
    """
    cli_bootstrap()


if __name__ == "__main__":
    cli_run()
