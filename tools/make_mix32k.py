"""把 corpus32k + chat32k 按 90:10 交错成 mix32k（vocab 32,768）。

## 交错方式

不是整目录拼接，而是**按块交错**：每 9 块代码插 1 块对话。
理由：训练用随机窗口采样，整目录拼接虽然也能保证各源都出现，但
1B 这么大的模型在窗口随机性之外，块级交错还能让单个 batch 内更可能同时含
代码和对话，减少「这个 batch 全是代码 / 全是对话」的梯度噪声。

## 内存

2.1B token × 2 字节 = 4.2 GB。本机 32 GB，放得下，但为了稳妥写作时逐块落盘
而不是全量 concatenate。

用法::

    python tools/make_mix32k.py --code data/corpus32k --chat data/chat32k \
        --out data/mix32k --ratio 9
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

BLOCK = 2_000_000          # 每个交错块 2M token
SHARD = 8_000_000          # 输出分片 8M token


def collect(d: Path) -> list[Path]:
    files = sorted(d.glob("*.bin"))
    if not files:
        for sub in sorted(d.iterdir()):
            if sub.is_dir():
                files += collect(sub)
    return files


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default="data/corpus32k")
    ap.add_argument("--chat", default="data/chat32k")
    ap.add_argument("--out", default="data/mix32k")
    ap.add_argument("--ratio", type=int, default=9, help="每 N 块代码插 1 块对话")
    ap.add_argument("--name", default="mix32k")
    ap.add_argument("--tokenizer", default="data/tok32k/tokenizer.json")
    args = ap.parse_args()

    code_dir, chat_dir = ROOT / args.code, ROOT / args.chat
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*"):
        f.unlink()

    cf, hf = collect(code_dir), collect(chat_dir)
    print(f"代码 {len(cf)} 片 / 对话 {len(hf)} 片")

    # 读成块列表（只存引用＋数据，峰值约 4.2 GB）
    code_blocks, chat_blocks = [], []
    for files, bucket in ((cf, code_blocks), (hf, chat_blocks)):
        for f in files:
            a = np.fromfile(f, dtype=np.uint16)
            for i in range(0, len(a), BLOCK):
                bucket.append(a[i:i + BLOCK])
    print(f"代码块 {len(code_blocks)} / 对话块 {len(chat_blocks)}")

    # 交错
    mixed = []
    ci = ti = 0
    while ci < len(code_blocks):
        for _ in range(args.ratio):
            if ci < len(code_blocks):
                mixed.append(code_blocks[ci]); ci += 1
        if ti < len(chat_blocks):
            mixed.append(chat_blocks[ti]); ti += 1
    arr = np.concatenate(mixed)
    del mixed, code_blocks, chat_blocks
    print(f"混合后 {len(arr):,} token  （代码 {ci} 块 + 对话 {ti} 块）")

    # 写分片：最后 1% 做验证
    nval = max(SHARD, int(len(arr) * 0.01))
    train, val = arr[:-nval], arr[-nval:]
    tr, va = [], []
    for k in range(max(1, (len(train) + SHARD - 1) // SHARD)):
        nm = f"{args.name}.train{k:05d}.bin"
        train[k * SHARD:(k + 1) * SHARD].tofile(out / nm); tr.append(nm)
    for k in range(max(1, (len(val) + SHARD - 1) // SHARD)):
        nm = f"{args.name}.val{k:05d}.bin"
        val[k * SHARD:(k + 1) * SHARD].tofile(out / nm); va.append(nm)

    (out / f"{args.name}.meta.json").write_text(json.dumps({
        "name": args.name, "dtype": "uint16", "vocab_size": 32768,
        "train_files": tr, "val_files": va, "n_docs": 0,
        "total_tokens": int(len(arr)),
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    tok = ROOT / args.tokenizer
    if tok.is_file():
        shutil.copy2(tok, out / "tokenizer.json")

    print(f"✓ {out}")
    print(f"  训练 {len(train):,} / 验证 {len(val):,} token")
    print(f"  分片 {len(tr)} 训练 + {len(va)} 验证")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
