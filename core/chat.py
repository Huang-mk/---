from collections import deque

from core.inference import SYSTEM, Metrics, generate
from core.retrieval import grounded


def as_text(content):
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(
            block["text"] for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
            and block.get("type", "text") == "text"
        ).strip()
    return ""


def build_messages(message, history, rounds, system):
    pairs = deque(maxlen=int(rounds))
    pending = None
    for item in history or []:
        role = item.get("role")
        content = as_text(item.get("content"))
        if role == "user":
            pending = content
        elif role == "assistant":
            if pending and content:
                pairs.append((pending, content))
            pending = None

    messages = [{"role": "system", "content": system.strip() or SYSTEM}]
    for question, answer in pairs:
        messages.extend([{"role": "user", "content": question},
                         {"role": "assistant", "content": answer}])
    return messages + [{"role": "user", "content": message.strip()}]


def respond(message, history, model, rounds, temperature, limit, system, index=None):
    if not message.strip():
        raise ValueError("请输入问题。")
    stats = Metrics()
    hits = index.search(message) if index else []
    if index and not hits:
        yield "资料不足，未找到匹配片段。请尝试使用文档中的关键词。", stats, []
        return
    question = grounded(message, hits) if index else message
    # Isolate document queries from stale context in other documents.
    messages = build_messages(question, history, 0 if index else rounds, system)
    for answer in generate(model, messages, temperature, limit, stats):
        yield answer, stats, hits
