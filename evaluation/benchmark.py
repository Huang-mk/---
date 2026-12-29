"""Run sequentially to avoid interference between models."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from core import ROOT
from core.inference import SYSTEM, Metrics, available, client, generate
from core.retrieval import Index, grounded

CASES = [
    ("计算", "计算 37×24+19，只输出数字。", "907"),
    ("逻辑", "甲比乙高，丙比甲高，谁最矮？只输出一个人名。", "乙"),
    ("网络", "输入32×32，卷积核3×3，步幅2，填充1，膨胀1，输出宽度是多少？只输出数字。", "16"),
    ("解释", "用约100字解释过拟合，并给出两种缓解方法。", None),
]
FACTS = [
    ("预约", "云杉实验室的夜间预约码是什么？只输出代码。", "SY-4826"),
    ("归还", "星河项目的设备归还地点在哪里？只输出楼名与房间号，包含室字。", "青竹楼407室"),
    ("日期", "远帆小组的汇报日期是什么？只输出数字月数字日。", "11月17日"),
    ("样本", "海棠计划的样本数量是多少？只输出数字。", "316"),
]


def tasks(index):
    for case in CASES:
        yield "基础", *case
    for name, question, expected in FACTS:
        yield "无检索", name, question, expected
        yield "有检索", name, grounded(question, index.search(question)), expected


def ask(model, question):
    stats = Metrics()
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    for answer in generate(model, messages, 0, 192, stats, seed=42):
        pass
    return answer.strip(), stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["qwen2.5:1.5b", "qwen2.5:7b"])
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "results.jsonl")
    args = parser.parse_args()
    if args.repeat < 1 or not set(args.models) <= set(available()):
        parser.error("请检查重复次数和 ollama list 中的本地模型。")
    index = Index(ROOT / "examples/handbook.md")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as file:
        for model in args.models:
            ask(model, "预热：只回答好。")
            info = next(m for m in client.ps().models if m.model == model)
            for trial in range(1, args.repeat + 1):
                for group, name, question, expected in tasks(index):
                    error = None
                    try:
                        answer, metrics = ask(model, question)
                    except ValueError as exc:
                        error = str(exc)
                        answer, metrics = "", Metrics(reason="error")
                    row = dict(error=error, model=model, digest=info.digest, size_bytes=int(info.size),
                               trial=trial, group=group, task=name, prompt=question,
                               expected=expected, answer=answer,
                               correct=answer == expected if expected else None, **asdict(metrics))
                    print(json.dumps(row, ensure_ascii=False), file=file, flush=True)
                    print(model, trial, group, name, metrics.tokens_s, flush=True)


if __name__ == "__main__":
    main()
