"""基于本机 Ollama 的流式聊天界面。"""

from collections import deque

import gradio as gr
import httpx
import ollama

DEFAULT_MODEL = "qwen2.5:1.5b"
SYSTEM = "你是一个友好、专业的中文智能助手。"
HOST = "http://127.0.0.1:11434"
OFFLINE = "无法连接本机 Ollama。请打开 Ollama 或运行 ollama serve，然后重试。"
client = ollama.Client(host=HOST, timeout=httpx.Timeout(180, connect=3), trust_env=False)


def model_choices():
    try:
        names = sorted(m.model for m in client.list().models if m.model
                       and not m.model.endswith((":cloud", "-cloud")))
    except (ConnectionError, httpx.HTTPError, ollama.ResponseError):
        names = []
    if DEFAULT_MODEL in names:
        names.remove(DEFAULT_MODEL)
        names.insert(0, DEFAULT_MODEL)
    return names or [DEFAULT_MODEL]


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


def chat(message, history, model=DEFAULT_MODEL, rounds=6, temperature=0.7,
         limit=512, system=SYSTEM):
    if not message.strip():
        raise gr.Error("请输入问题。")
    if not model or model.endswith((":cloud", "-cloud")):
        raise gr.Error("请选择本机已安装的模型。")
    answer = ""
    try:
        stream = client.chat(
            model=model, messages=build_messages(message, history, rounds, system),
            stream=True, options={"temperature": float(temperature), "num_predict": int(limit)}
        )
        for chunk in stream:
            if chunk.message.content:
                answer += chunk.message.content
                yield answer
            if chunk.done_reason == "length":
                gr.Warning("已达到生成长度限制，可提高上限或请模型继续。")
    except ollama.ResponseError as exc:
        if exc.status_code == 404:
            raise gr.Error(f"未找到 {model}。请用 ollama pull 下载模型，或切换模型后重试。") from exc
        raise gr.Error(f"Ollama 返回错误：{exc.error}") from exc
    except httpx.TimeoutException as exc:
        raise gr.Error("等待模型超时。请尝试更小的模型或减少历史轮数。") from exc
    except (ConnectionError, httpx.HTTPError) as exc:
        raise gr.Error("生成中断，请检查 Ollama 后重试。" if answer else OFFLINE) from exc
    if not answer.strip():
        raise gr.Error("模型未返回正文，请提高生成上限或切换模型。")


def create_demo():
    models = model_choices()
    return gr.ChatInterface(
        fn=chat, title="本地对话助手",
        description="通过本机 Ollama 生成回答。切换模型会沿用当前对话，开始新话题前可清空记录。",
        textbox=gr.Textbox(placeholder="输入问题，按 Enter 发送", container=False, submit_btn="发送", stop_btn="停止"),
        additional_inputs=[
            gr.Dropdown(models, value=models[0], label="本机模型", info="安装新模型后请重启网页服务。"),
            gr.Slider(0, 20, value=6, step=1, label="保留最近几轮对话（0 为单轮）"),
            gr.Slider(0, 1.5, value=0.7, step=0.1, label="温度（越低越稳定）"),
            gr.Slider(64, 4096, value=512, step=64, label="生成上限（token）"),
            gr.Textbox(value=SYSTEM, lines=2, label="系统提示词"),
        ],
        additional_inputs_accordion="模型与对话设置",
        editable=True, analytics_enabled=False,
    )


if __name__ == "__main__":
    create_demo().launch(server_name="127.0.0.1", share=False)
