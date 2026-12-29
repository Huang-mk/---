"""Recompute the report table from JSON Lines using the standard library."""
import json
import sys
from pathlib import Path
from statistics import median


def summarize(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines()]
    print("| 模型 | 完成 | 首字 ms | token/s | 加载 GiB | 基础 | 无检索 | 有检索 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for model in sorted({row["model"] for row in rows}):
        group = [r for r in rows if r["model"] == model]
        ok = [r for r in group if not r["error"]]
        scores = []
        for kind in ("基础", "无检索", "有检索"):
            items = [r for r in group if r["group"] == kind and r["expected"] is not None]
            matches = sum(not r["error"] and r["answer"].strip() == r["expected"] for r in items)
            scores.append(f"{matches}/{len(items)}")
        speed = [f"{median(r[key] for r in ok):.1f}" if ok else "—"
                 for key in ("first_ms", "tokens_s")]
        print("|", " | ".join([model, f"{len(ok)}/{len(group)}", *speed,
                               f"{group[0]['size_bytes']/2**30:.2f}", *scores]), "|")


if __name__ == "__main__":
    summarize(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("results.jsonl"))
