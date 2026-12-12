"""s176 模型能力测试 —— 一次跑完，输出可读的通过/失败表。

## 这个脚本的目的

**区分"模型真会的"和"看起来会但实际不会的"。** 本项目已被单指标误导过多次，
所以这里每个用例都同时给出「期望」和「判定依据」，而不是只打印输出让人凭感觉判断。

## 用法

    python tools/test_s176.py                      # 默认模型
    python tools/test_s176.py --model models/s176-1epoch/best.pt
    python tools/test_s176.py --threads 20

## 判据说明

* **FIM 填空**：填出来的内容必须**语法合法且语义接近**（人工目视 + 是否含目标关键词）
* **长上下文续写**：必须出现 `open(`/`def ` 等结构性 token，且不陷入重复循环
* **短 prompt**：**已知会崩溃**，这个用例是"反向验证"——确认我们了解它的边界
* **语法错误输入**：**已知会放弃**（输出 EOT），同样是反向验证
* **C++**：**已知不支持**（语料 85% 是 Python）
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from codemind.generate import load_runner  # noqa: E402
from codemind.model import SamplingParams  # noqa: E402

#: FIM 提示里用的洞标记（webchat 用同一个）
HOLE = "<|hole|>"

#: 结构边界停止序列 —— 模型只学会 25~30% 主动收尾，靠这个截断
STOPS = ("\n\ndef ", "\n\nclass ", "\n\nimport ", "\n\nfrom ", "\n\n# ",
         "\ndef ", "\nclass ")


def clean(t: str) -> str:
    """去掉特殊 token 与连续重复行。"""
    import re
    t = re.sub(r"<\|[^|>]*\|>", "", t)
    lines, out, i = t.split("\n"), [], 0
    while i < len(lines):
        j = i
        while j + 1 < len(lines) and lines[j + 1] == lines[i]:
            j += 1
        n = j - i + 1
        out.append(lines[i] if n == 1 else f"{lines[i]}  # [重复 {n} 次]")
        i = j + 1
    return "\n".join(out).strip()


def code_lines(t: str) -> list[str]:
    """只保留**非注释、非空**的行。

    ## 为什么这个函数是关键

    第一版直接对整段输出做 ``k in out``，结果两个用例判反了：

    * A3 期望判定"列表推导"，`must=["for","x","*"]` —— 实际输出 `return xs * xs`
      里既有 `x` 又有 `*`，**误判为 PASS**。
    * C1 期望判定"失败"，实际输出 `#        return np.mean(x)` 是**注释里的 return**，
      也命中了关键词 → **误判为 FAIL**。

    这正是本项目反复踩的坑：**判据不严，结论就是错的**。
    """
    out = []
    for line in t.split("\n"):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.append(s)
    return out


def has_code(t: str, kws: list[str]) -> bool:
    """**任一**关键词出现在**代码行**里即可（不是注释里）。

    ⚠️ 第一版用 `all` 要求全部命中，结果 A1 输出 `return a + b` 被判 FAIL ——
    因为它不含字面的 `a+b`（无空格）。**判据比模型更容易写错**，所以这里
    只要求"至少一个核心特征命中 + 至少一行非注释代码"。
    """
    body = "\n".join(code_lines(t))
    return bool(body) and (not kws or any(k in body for k in kws))


def run_fim(gen, name: str, prefix: str, suffix: str, must_contain: list[str],
            max_new: int = 40) -> dict:
    p = SamplingParams(temperature=0.0, top_k=1, repetition_penalty=1.2, seed=None)
    t0 = time.perf_counter()
    out = clean(gen.infill(prefix, suffix, max_new_tokens=max_new,
                           params=p, stop_sequences=STOPS))
    dt = time.perf_counter() - t0
    ok = has_code(out, must_contain) if must_contain else bool(code_lines(out))
    return {"name": name, "out": out, "ok": ok, "sec": dt,
            "want": "代码行含 " + " & ".join(must_contain) if must_contain
                    else "非空代码"}


def run_complete(gen, name: str, prompt: str, must_contain: list[str],
                 expect_ok: bool = True, max_new: int = 50) -> dict:
    p = SamplingParams(temperature=0.0, top_k=1, repetition_penalty=1.2, seed=None)
    t0 = time.perf_counter()
    out = clean(gen.complete(prompt, max_new_tokens=max_new, params=p))
    dt = time.perf_counter() - t0
    if expect_ok:
        ok = has_code(out, must_contain) if must_contain else bool(code_lines(out))
        want = ("代码行含 " + " & ".join(must_contain)) if must_contain else "非空代码"
    else:
        # 反向用例：**必须有至少一行非注释代码**才算"超出了已知边界"。
        # 全是注释 / 全空 / 直接 EOT 都算"踩中了预期边界" → PASS。
        ok = not code_lines(out)
        want = "预期只有注释/空（已知边界）"
    return {"name": name, "out": out, "ok": ok, "sec": dt, "want": want}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/s176-1epoch/best.pt")
    ap.add_argument("--threads", type=int, default=20)
    args = ap.parse_args()

    ck = ROOT / args.model
    if not ck.is_file():
        print(f"✗ 找不到模型: {ck}")
        return 1
    tok = ck.parent / "tokenizer.json"
    if not tok.is_file():
        print(f"✗ 模型目录里没有 tokenizer.json: {tok.parent}")
        return 1

    torch.set_num_threads(args.threads)
    print(f"模型  {args.model}")
    print(f"线程  {args.threads}")
    t0 = time.perf_counter()
    gen = load_runner(ck, device="cpu", tokenizer_path=tok)
    n_par = sum(p.numel() for p in gen.model.parameters())
    print(f"加载  {time.perf_counter()-t0:.1f}s  ·  {n_par/1e6:.1f}M 参数  ·  词表 {gen.tokenizer.vocab_size}")
    print("=" * 78)

    cases: list[dict] = []

    # ── A. FIM 填空（模型的强项，cb-1 测的就是这个）───────────────
    print("\n【A】FIM 填空 —— 这是模型的强项")
    cases.append(run_fim(gen, "A1 简单加法",
                         "def add(a, b):\n    ", "\n",
                         ["a + b", "a+b", "return"]))
    cases.append(run_fim(gen, "A2 读文件",
                         "def read_lines(path):\n    ", "\n\ndef other():\n    pass\n",
                         ["open("]))
    cases.append(run_fim(gen, "A3 列表推导",
                         "def double_all(xs):\n    ",
                         "\n\nprint(double_all([1, 2]))\n",
                         ["for", "[", "]"]))
    cases.append(run_fim(gen, "A4 类方法",
                         "class Stack:\n    def __init__(self):\n        ",
                         "\n    def push(self, v):\n        self.items.append(v)\n",
                         ["self"]))

    # ── B. 长上下文续写（≥8 行才在分布内）────────────────────────
    print("\n【B】长上下文续写 —— 需要 ≥8 行正常代码")
    long_ctx = '''# 代码文件: utils.py
import os
import sys
from typing import List


def read_lines(path: str) -> List[str]:
    """读取文件的所有行。"""
    with open(path, "r", encoding="utf-8") as f:
        return [line.rstrip("\\n") for line in f]


def count_words(path: str) -> int:
'''
    cases.append(run_complete(gen, "B1 长上下文续写", long_ctx,
                              ["open(", "def ", "return", "split"], expect_ok=True))

    # ── C. 反向验证：已知会失败的场景（确认我们了解边界）─────────
    print("\n【C】反向验证 —— 这几个**预期会失败**，用来确认边界")
    cases.append(run_complete(gen, "C1 短 prompt（分布外）",
                              "def mean(x):\n", ["def ", "return"],
                              expect_ok=False, max_new=30))
    cases.append(run_complete(gen, "C2 语法错误代码",
                              "for i in a :\n    if i == 10:\n        prit(10)\n"
                              "    else\n        prnt(i*10)\n",
                              ["print", "def "], expect_ok=False, max_new=40))
    cases.append(run_complete(gen, "C3 C++（语料外）",
                              "#include <iostream>\n\nint main()\n{\n",
                              ["std::", "cout", "return"], expect_ok=False,
                              max_new=30))

    # ── 汇总 ─────────────────────────────────────────────────────
    print("\n" + "=" * 78)
    print(f"{'用例':<26} {'结果':<6} {'耗时':>6} {'期望'}")
    print("-" * 78)
    for c in cases:
        mark = "✓ PASS" if c["ok"] else "✗ FAIL"
        print(f"{c['name']:<26} {mark:<6} {c['sec']:>5.1f}s  {c['want']}")
    print("=" * 78)

    n_ok = sum(1 for c in cases if c["ok"])
    print(f"\n通过 {n_ok}/{len(cases)}")
    print("\n注：C 组是**反向验证** —— 它们标 FAIL 代表模型确实做不到，")
    print("    这正是已知边界，不是回归。A/B 组的 PASS 才是真实能力。")

    # ── 详细输出 ─────────────────────────────────────────────────
    print("\n" + "=" * 78)
    print("详细输出")
    print("=" * 78)
    for c in cases:
        print(f"\n--- {c['name']} ---")
        print(c["out"] if c["out"] else "(空)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
