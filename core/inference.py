"""Local Ollama streaming client."""
from dataclasses import dataclass
from time import perf_counter

import httpx
import ollama

from core import CONFIG

DEFAULT_MODEL = CONFIG["chat"]["default_model"]
SYSTEM = CONFIG["chat"]["system"]
HOST = "http://127.0.0.1:11434"
OFFLINE = "无法连接本机 Ollama。请打开 Ollama 或运行 ollama serve，然后重试。"
client = ollama.Client(host=HOST, timeout=httpx.Timeout(180, connect=3), trust_env=False)


def status():
    try:
        for model in client.list().models:
            if model.model == DEFAULT_MODEL and (model.size or 0) > 1024**2:
                return f"已就绪 · {DEFAULT_MODEL}"
    except (ConnectionError, httpx.HTTPError, ollama.ResponseError):
        return OFFLINE
    return f"未安装模型，请运行 ollama pull {DEFAULT_MODEL}"


@dataclass
class Metrics:
    first_ms: float = 0
    elapsed_ms: float = 0
    tokens: int = 0
    tokens_s: float = 0
    reason: str = ""


def generate(model, messages, temperature, limit, metrics):
    if model != DEFAULT_MODEL or model.endswith((":cloud", "-cloud")):
        raise ValueError("仅支持配置中的本地模型。")
    options = {"temperature": float(temperature), "num_predict": int(limit)}
    start = perf_counter()
    answer = ""
    try:
        stream = client.chat(model=model, messages=messages, stream=True, options=options)
        for chunk in stream:
            if chunk.message.content:
                if not answer:
                    metrics.first_ms = round((perf_counter() - start) * 1000, 2)
                answer += chunk.message.content
                yield answer
            if chunk.done_reason or getattr(chunk, "done", False):
                metrics.reason = chunk.done_reason or "stop"
                metrics.tokens = chunk.eval_count or 0
                if chunk.eval_duration:
                    metrics.tokens_s = round(metrics.tokens * 1e9 / chunk.eval_duration, 2)
    except ollama.ResponseError as exc:
        if exc.status_code == 404:
            raise ValueError(f"未找到 {model}。请运行 ollama pull {model}。") from exc
        raise ValueError(f"Ollama 返回错误：{exc.error}") from exc
    except httpx.TimeoutException as exc:
        raise ValueError("等待模型超时。请减少历史轮数后重试。") from exc
    except (ConnectionError, httpx.HTTPError) as exc:
        raise ValueError("生成中断，请检查 Ollama 后重试。" if answer else OFFLINE) from exc
    metrics.elapsed_ms = round((perf_counter() - start) * 1000, 2)
    if not answer.strip():
        raise ValueError("模型未返回正文，请提高生成上限后重试。")
    if not metrics.reason:
        raise ValueError("生成中断，未收到完成标记。请重试。")
