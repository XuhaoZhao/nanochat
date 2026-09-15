"""
BPE 分词器原理详解 & 测试用例

这个文件用最小的例子，一步一步演示 BPE (Byte Pair Encoding) 分词器的完整流程：
1. 文本预处理（正则分割）
2. 字节级初始化（256 个单字节 token）
3. 逐步合并最高频字节对
4. 编码（推理时使用学到的合并规则）
5. 解码（token id -> 字节 -> 字符串）
"""

import pytest
import collections


# =============================================================================
# 第一步：理解 Pre-tokenization（预分词）
# =============================================================================
# BPE 的第一步不是直接在字符/字节上操作，而是先用正则表达式把文本切成"词"（word）。
# 这样做的原因：
#   - BPE 合并只发生在同一个"词"内部，不会跨词合并
#   - 避免把不相关的字符拼在一起（比如避免把词尾和词首的字节合并）
#   - GPT-4 使用的正则模式是一种"贪心"匹配模式

def test_pretokenization_concept():
    """
    演示预分词的概念。

    假设输入文本是 "Hello world! I'm learning."
    GPT-4 风格的正则会把它切成多个"词"片段：
    """
    import regex  # GPT-4 模式需要 regex 库（支持 Unicode 类别）

    pattern = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

    text = "Hello world! I'm learning."
    pieces = regex.findall(pattern, text)

    # 正则把文本切成了这些片段（每一个片段是 BPE 的独立工作单元）
    assert pieces == ["Hello", " world", "!", " I", "'m", " learning", "."]

    print("\n=== 预分词结果 ===")
    print("输入: %r" % text)
    for i, piece in enumerate(pieces):
        print("  片段 %d: %r  (长度=%d, UTF-8 字节数=%d)" % (
            i, piece, len(piece), len(piece.encode('utf-8'))))


def test_pretokenization_rules_breakdown():
    """
    逐条解释 GPT-4 正则模式的每个分支匹配了什么。

    完整模式由 6 个分支组成（用 | 连接），从左到右依次尝试匹配：
    """
    import regex

    pattern = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

    # 缩写测试：英文缩写的撇号部分单独成 token
    assert regex.findall(pattern, "I'm you're they'll we've") == \
        ["I", "'m", " you", "'re", " they", "'ll", " we", "'ve"]

    # 数字测试：nanochat 用 \p{N}{1,2} 而非 GPT-4 的 \p{N}{1,3}
    # 连续数字会被切成 2 个一组
    assert regex.findall(pattern, "1234567") == ["12", "34", "56", "7"]

    # 标点符号测试
    assert regex.findall(pattern, "hello, world!") == ["hello", ",", " world", "!"]

    # 混合文本
    text = "Price: $42.50 for 2 items!"
    pieces = regex.findall(pattern, text)
    print("\n混合文本分词: %r -> %s" % (text, pieces))


# =============================================================================
# 第二步：理解字节级初始化
# =============================================================================
# BPE 从 256 个单字节 token 开始（覆盖所有可能的字节值 0x00-0xFF）。
# 每个字节就是一个基础 token。这是"字节级 BPE"的核心思想：
#   - 不依赖特定语言或字符集
#   - 任何 Unicode 字符（包括中文、emoji）都能被编码
#   - 一个 UTF-8 字符可能占 1-4 个字节，初始时会被拆成多个 token

def test_byte_level_basics():
    """
    演示字节级 BPE 的基础：初始时每个字节是一个 token。
    """
    # ASCII 字符 "a" 在 UTF-8 中只有 1 个字节
    assert "a".encode("utf-8") == b"\x61"  # 一个 token

    # 中文字符 "你" 在 UTF-8 中占 3 个字节
    you_bytes = "你".encode("utf-8")
    assert you_bytes == b"\xe4\xbd\xa0"  # 初始时需要 3 个 token

    # Emoji "🌍" 在 UTF-8 中占 4 个字节
    earth_bytes = "🌍".encode("utf-8")
    assert earth_bytes == b"\xf0\x9f\x8c\x8d"  # 初始时需要 4 个 token

    print("\n=== 字节级基础 ===")
    print("'a'      -> %s  (1 个字节, 1 个初始 token)" % list('a'.encode('utf-8')))
    print("'你'     -> %s  (3 个字节, 3 个初始 token)" % list('你'.encode('utf-8')))
    print("'🌍'     -> %s  (4 个字节, 4 个初始 token)" % list('🌍'.encode('utf-8')))


# =============================================================================
# 第三步：手动模拟 BPE 训练过程
# =============================================================================
# BPE 训练的核心算法非常简单：
#   1. 统计所有相邻 token 对的出现频率
#   2. 找到频率最高的 token 对
#   3. 将该 token 对合并为一个新 token
#   4. 重复步骤 1-3，直到达到目标词表大小

class MiniBPETokenizer:
    """
    教学用的极简 BPE 分词器实现。

    展示 BPE 训练和编码的完整过程，不依赖任何外部库。

    跟 nanochat 中 rustbpe + tiktoken 的区别：
      - 本实现：纯 Python，用于教学
      - nanochat：Rust 训练 + C 推理，追求极致性能
      - 核心算法完全一致
    """

    def __init__(self):
        self.id_to_bytes = {}  # token_id -> bytes
        self.merges = []       # 合并规则 [(id_a, id_b), ...]
        for i in range(256):
            self.id_to_bytes[i] = bytes([i])

    @property
    def vocab_size(self):
        return len(self.id_to_bytes)

    def _get_bytes(self, token_id):
        """获取 token id 对应的字节串。"""
        return self.id_to_bytes[token_id]

    def train(self, text, num_merges):
        """
        BPE 训练：在给定文本上学习合并规则。

        参数:
            text: 训练文本
            num_merges: 要学习的合并次数

        训练过程：
          1. 文本 -> 字节序列（每个字节初始为一个 token）
          2. 循环 num_merges 次：
             a. 统计所有相邻 (token_id, token_id) 对的频率
             b. 找到最高频的对 (id_a, id_b)
             c. 创建新 token id = id_a 的字节 + id_b 的字节
             d. 在序列中把所有 (id_a, id_b) 替换为新 id
        """
        tokens = list(text.encode("utf-8"))
        next_id = 256

        for step in range(num_merges):
            # 步骤 a: 统计相邻 token 对频率
            pairs = collections.Counter()
            for i in range(len(tokens) - 1):
                pairs[(tokens[i], tokens[i + 1])] += 1

            if not pairs:
                print("  合并 %2d: (无更多可合并的 token 对，提前停止)" % (step + 1))
                break

            # 步骤 b: 找最高频对
            (id_a, id_b), count = pairs.most_common(1)[0]

            # 步骤 c: 创建新 token
            new_bytes = self.id_to_bytes[id_a] + self.id_to_bytes[id_b]
            self.id_to_bytes[next_id] = new_bytes
            self.merges.append((id_a, id_b))

            a_str = self.id_to_bytes[id_a].decode("utf-8", errors="replace")
            b_str = self.id_to_bytes[id_b].decode("utf-8", errors="replace")
            new_str = new_bytes.decode("utf-8", errors="replace")
            print("  合并 %2d: id=%d(%r) + id=%d(%r) -> id=%d(%r)  (出现次数=%d)" % (
                step + 1, id_a, a_str, id_b, b_str, next_id, new_str, count))

            # 步骤 d: 在序列中替换
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and tokens[i] == id_a and tokens[i + 1] == id_b:
                    new_tokens.append(next_id)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
            next_id += 1

        return tokens

    def encode(self, text):
        """
        BPE 编码：用学到的合并规则将文本转为 token id 序列。

        编码过程（贪心）：
          1. 文本 -> 字节序列
          2. 按合并规则顺序（先学到的先应用），依次尝试合并相邻 token
          3. 无法再合并时停止，返回 token id 列表
        """
        tokens = list(text.encode("utf-8"))

        for step, (id_a, id_b) in enumerate(self.merges):
            new_id = 256 + step  # 这次合并产生的新 token id
            new_tokens = []
            i = 0
            merged = False
            while i < len(tokens):
                if i < len(tokens) - 1 and tokens[i] == id_a and tokens[i + 1] == id_b:
                    new_tokens.append(new_id)
                    i += 2
                    merged = True
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            if merged:
                tokens = new_tokens
                a_str = self.id_to_bytes[id_a].decode("utf-8", errors="replace")
                b_str = self.id_to_bytes[id_b].decode("utf-8", errors="replace")
                new_str = self.id_to_bytes[new_id].decode("utf-8", errors="replace")
                print("    应用规则 %d: %r + %r -> %r  => tokens: %s" % (
                    step + 1, a_str, b_str, new_str, tokens))

        return tokens

    def decode(self, token_ids):
        """
        BPE 解码：token id 序列 -> 字节 -> 字符串。

        解码极其简单：把每个 token id 对应的字节串拼接起来，再按 UTF-8 解码。
        这就是字节级 BPE 的优雅之处——编码和解码都是确定性的。
        """
        result = b""
        for tid in token_ids:
            result += self.id_to_bytes[tid]
        return result.decode("utf-8", errors="replace")


def test_bpe_training_manual():
    """
    用极简语料手动演示 BPE 训练的完整过程。

    输入: "low lower low" — "lo" 出现 3 次，"ow" 出现 3 次，是最常见的字节对
    """
    print("\n" + "=" * 70)
    print("BPE 训练手动演示")
    print("输入文本: 'low lower low'")
    print("=" * 70)

    text = "low lower low"
    byte_list = list(text.encode('utf-8'))
    hex_repr = lambda b: chr(b) if 32 <= b < 127 else '\\x%02x' % b
    char_repr = [hex_repr(b) for b in byte_list]

    print("\n初始字节序列 (%d 个字节):" % len(byte_list))
    print("  %s" % byte_list)
    print("  对应字符: %s" % char_repr)

    print("\n--- 执行 8 次 BPE 合并 ---")
    tok = MiniBPETokenizer()
    final_tokens = tok.train(text, 8)

    print("\n训练完成后:")
    print("  词表大小: %d (256 基础 + %d 合并)" % (tok.vocab_size, len(tok.merges)))
    print("  最终 token 序列长度: %d (从 %d 个字节压缩而来)" % (
        len(final_tokens), len(text.encode('utf-8'))))

    # 验证解码能还原原文
    decoded = tok.decode(final_tokens)
    assert decoded == text, "解码结果不匹配: %r != %r" % (decoded, text)
    print("  解码验证: %r -> %r (正确!)" % (final_tokens, decoded))


def test_bpe_training_meaningful_corpus():
    """
    用一个更有意义的迷你语料演示 BPE 如何逐步构建词表。

    语料: "the cat sat on the mat and the cat ate the rat"
    观察哪些字节对最先被合并（高频对优先）。
    """
    print("\n" + "=" * 70)
    print("BPE 训练演示 — 有意义的语料")
    print("输入: 'the cat sat on the mat and the cat ate the rat'")
    print("=" * 70)

    text = "the cat sat on the mat and the cat ate the rat"
    num_merges = 20
    initial_len = len(text.encode("utf-8"))

    print("\n初始: %d 个字节 = %d 个 token" % (initial_len, initial_len))
    print("\n--- 执行 %d 次 BPE 合并 ---" % num_merges)

    tok = MiniBPETokenizer()
    final_tokens = tok.train(text, num_merges)

    print("\n最终: %d 个 token" % len(final_tokens))
    print("压缩率: %.2fx" % (initial_len / len(final_tokens)))

    # "at" 在 cat, sat, mat, ate, rat 中都出现，频率最高，应最先被合并
    # 接着 "th" 或 "he" 等高频对会被合并


# =============================================================================
# 第四步：演示编码和解码的往返一致性
# =============================================================================

def test_bpe_encode_decode_roundtrip():
    """
    演示 BPE 编码 -> 解码的往返一致性。

    这是字节级 BPE 的核心保证：encode(decode(text)) == text，永远成立。
    """
    print("\n" + "=" * 70)
    print("BPE 编码 <-> 解码 往返一致性")
    print("=" * 70)

    # 在一个语料上训练
    train_text = "the cat sat on the mat and the cat ate the rat"
    tok = MiniBPETokenizer()
    tok.train(train_text, 20)

    # 用学到的规则编码一个新文本
    test_text = "the cat"
    print("\n编码文本: %r" % test_text)
    print("编码过程:")
    token_ids = tok.encode(test_text)

    print("\n解码:")
    decoded = tok.decode(token_ids)
    print("  token_ids: %s" % token_ids)
    print("  解码结果: %r" % decoded)

    # 验证往返一致性
    assert decoded == test_text, "往返编码失败!"
    print("  往返一致性验证: 通过!")


# =============================================================================
# 第五步：理解为什么需要预分词
# =============================================================================

def test_why_pretokenization_matters():
    """
    演示预分词的重要性。

    没有预分词时，BPE 可能学到跨"词"的合并。
    例如 "low lower" 中 "w" 和空格 " " 总是相邻，可能被合并为 "w "。
    但 "w " 作为一个 token 没有语义意义——它只是碰巧相邻。

    预分词把 "low" 和 " lower" 分成不同片段，避免这种问题。
    """
    print("\n" + "=" * 70)
    print("预分词的重要性")
    print("=" * 70)

    # 没有预分词：直接在整个文本上训练 BPE
    text = "ab cd ab cd"
    print("\n输入: %r (无预分词，直接在字节上训练)" % text)

    tok = MiniBPETokenizer()
    tok.train(text, 5)

    print("\n学到的合并规则:")
    for i, (id_a, id_b) in enumerate(tok.merges):
        a_str = tok.id_to_bytes[id_a].decode("utf-8", errors="replace")
        b_str = tok.id_to_bytes[id_b].decode("utf-8", errors="replace")
        print("  %d. id=%d(%r) + id=%d(%r)" % (i + 1, id_a, a_str, id_b, b_str))


def test_bpe_merge_priority():
    """
    演示 BPE 合并的优先级概念。

    频率最高的字节对最先被合并。
    合并后，新的 token 可以参与更高层的合并。

    例：语料 "aab abb"
      字节: a a b   a b b
      对:  aa=1, ab=2, b_=1, _a=1, bb=1
      首次合并: ab (频率=2，最高)
      合并后: a [ab]   [ab] b
      对:  a[ab]=1, [ab]b=1, b_=1, _a=1  (注意 aa 已被消耗)
    """
    print("\n" + "=" * 70)
    print("BPE 合并优先级")
    print("=" * 70)

    text = "aab abb"
    print("输入: %r" % text)

    # 先手动统计初始字节对频率
    text_bytes = list(text.encode("utf-8"))
    pairs = collections.Counter()
    for i in range(len(text_bytes) - 1):
        pair = (chr(text_bytes[i]), chr(text_bytes[i + 1]))
        pairs[pair] += 1

    print("\n初始字节对频率:")
    for pair, count in pairs.most_common():
        print("  %r: 频率=%d" % (pair, count))

    print("\n--- 训练 3 次合并 ---")
    tok = MiniBPETokenizer()
    tokens = tok.train(text, 3)

    # 验证第一次合并是 (a, b) 因为频率最高
    id_a, id_b = tok.merges[0]
    a_byte = tok.id_to_bytes[id_a]
    b_byte = tok.id_to_bytes[id_b]
    assert a_byte == b"a" and b_byte == b"b", \
        "首次合并应该是 (a, b)，实际是 (%r, %r)" % (a_byte, b_byte)
    print("\n验证通过: 首次合并确实是 (a, b)，因为频率=2 是最高的")


# =============================================================================
# 第六步：测试 nanochat 的实际分词器（如可用）
# =============================================================================

def test_tokenizer_encode_decode():
    """
    测试 GPT-4 风格分词器的编码/解码（使用 tiktoken 的 cl100k_base）。
    """
    pytest.importorskip("tiktoken")

    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
    except Exception:
        pytest.skip("tiktoken cl100k_base encoding not available")

    test_cases = [
        "Hello world!",
        "你好世界",
        "Numbers: 123, 4567, 89",
        "I'm learning BPE tokenization.",
        "Price: $42.50",
        "def hello():\n    print('hi')\n",
        "🤖 🌍",
    ]

    print("\n=== GPT-4 风格分词器演示 (cl100k_base) ===")
    for text in test_cases:
        ids = enc.encode(text, allowed_special=set())
        decoded = enc.decode(ids)
        assert decoded == text, "往返编码失败: %r -> %s -> %r" % (text, ids, decoded)

        tokens_info = []
        for token_id in ids:
            token_bytes_str = enc.decode([token_id])
            tokens_info.append("%r(id=%d)" % (token_bytes_str, token_id))

        original_bytes = len(text.encode("utf-8"))
        print("\n  输入 (%d 字节): %r" % (original_bytes, text))
        print("  编码为 %d 个 token:" % len(ids))
        for info in tokens_info:
            print("    %s" % info)
        print("  压缩率: %.2f 字节/token" % (original_bytes / len(ids)))


# =============================================================================
# 第七步：BPE 核心概念总结
# =============================================================================

def test_bpe_concept_summary():
    """
    BPE 算法的核心概念总结（教学用，无实际断言）。
    """
    print("\n" + "=" * 70)
    print("BPE 分词器 — 核心概念总结")
    print("=" * 70)

    summary = """
    1. 字节级初始化
       - 词表从 256 个 token 开始，每个 token 对应一个字节值 (0x00-0xFF)
       - 任何 UTF-8 文本都能被编码，不会出现 unknown token

    2. 预分词 (Pre-tokenization)
       - 用正则表达式把文本切成片段（如单词、数字、标点）
       - BPE 合并只在片段内部进行，不会跨片段
       - 避免不自然的合并（如词尾字节+词首字节）

    3. BPE 训练（合并）
       - 统计所有相邻 token 对的频率
       - 将最高频的 token 对合并为一个新 token，加入词表
       - 重复直到词表达到目标大小（如 32768 = 32K）

    4. BPE 编码（推理）
       - 输入文本 -> 字节序列 -> 按合并规则顺序贪心合并
       - 最终的 token 序列就是编码结果
       - 合并规则是训练时学到的，按优先级顺序应用

    5. 解码
       - 每个 token id 对应一串字节
       - 将所有字节拼接起来，按 UTF-8 解码得到原始文本
       - 编码和解码是可逆的（往返一致）

    6. nanochat 的实现
       - 训练时用 rustbpe（Rust 实现，快速）
       - 推理时用 tiktoken（C 实现，极快）
       - GPT-4 风格的正则预分词模式（数字切成 1-2 位）
       - 特殊 token（BOS, user_start 等）在训练后追加到词表末尾
    """
    print(summary)
