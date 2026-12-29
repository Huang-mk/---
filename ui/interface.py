from pathlib import Path
import gradio as gr

from core import CONFIG, ROOT
from core.chat import respond
from core.inference import model_choices
from core.retrieval import Index
from core import history

CFG = CONFIG["chat"]
READY = "发送问题后，这里会显示首字延迟与生成速度。"


def reply(question, messages, model, rounds, temperature, limit, system, document):
    question = question.strip()
    if not question:
        raise gr.Error("请输入问题。")
    pending = messages + [{"role": "user", "content": question}]
    try:
        for answer, stats, hits in respond(question, messages, model, rounds, temperature,
                                           limit, system, document):
            view = pending + [{"role": "assistant", "content": answer}]
            yield view, gr.skip(), gr.skip(), "正在生成…", ""
    except ValueError as exc:
        gr.Warning(str(exc))
        yield messages, messages, question, "本轮未保存，请重试。", ""
        return
    summary = (f"{model}  ·  首字 {stats.first_ms:.0f} ms  ·  {stats.tokens_s:.1f} token/s"
               f"  ·  生成 {stats.tokens} token  ·  共 {stats.elapsed_ms/1000:.2f} s")
    if not stats.tokens:
        summary = "检索无匹配，未调用模型。"
    if stats.reason == "length":
        summary += "  ·  已达生成上限"
    evidence = "\n\n".join(f"{p.label}  |  相似度 {score:.3f}\n{p.text}" for p, score in hits)
    yield view, view, "", summary, evidence


def index_file(path):
    if not path:
        return None, "普通对话"
    try:
        index = Index(path)
    except Exception as exc:
        gr.Warning(f"文档读取失败：{exc}")
        return None, "读取失败，当前为普通对话"
    return index, f"文档问答 · {Path(path).name} · {len(index.parts)} 个片段"


def save_snapshot(messages):
    try:
        key = history.save(messages)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    return gr.update(choices=history.choices(), value=str(key))


def restore(key):
    try:
        messages = history.load(key)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    return messages, messages, "", READY, "", None, None, "普通对话"


def remove(key):
    history.delete(key)
    return gr.update(choices=history.choices(), value=None)


def revise(messages):
    if len(messages) < 2:
        raise gr.Error("尚无可修改的问题。")
    return messages[:-2], messages[:-2], messages[-2]["content"], READY, ""


def refresh():
    models = model_choices()
    return gr.update(choices=models, value=models[0])


def create_demo():
    models = model_choices()
    with gr.Blocks(title="本地问答实验室", analytics_enabled=False) as demo:
        messages = gr.State([])
        document = gr.State(None)
        gr.Markdown("# 本地问答实验室\nQwen2.5　 /　 Ollama　 /　 本机推理", elem_id="mast")
        with gr.Tab("对话与文档"):
            with gr.Row():
                with gr.Column(scale=1, min_width=265):
                    model = gr.Dropdown(models, value=models[0], label="本机模型")
                    with gr.Row():
                        refresh_btn = gr.Button("刷新模型", size="sm")
                        clear = gr.Button("新对话", size="sm")
                    file = gr.File(label="上传文档 · 5 MiB 以内", file_types=[".pdf", ".md", ".txt"])
                    status = gr.Textbox(value="普通对话", interactive=False, show_label=False)
                    gr.Markdown("上传后按单轮检索，移除文件可恢复普通对话。")
                    with gr.Accordion("推理参数", open=False):
                        rounds = gr.Slider(0, 20, CFG["rounds"], step=1, label="历史轮数")
                        temp = gr.Slider(0, 1.5, CFG["temperature"], step=0.1, label="温度")
                        limit = gr.Slider(64, 4096, CFG["max_tokens"], step=64, label="生成上限 · token")
                        system = gr.Textbox(value=CFG["system"], label="系统提示词")
                    with gr.Accordion("本地会话快照", open=True):
                        saved = gr.Dropdown(history.choices(), value=None, label="选择快照")
                        with gr.Row():
                            save = gr.Button("保存", size="sm")
                            load = gr.Button("恢复", size="sm")
                            delete = gr.Button("删除", size="sm", variant="stop")
                        gr.Markdown("手动保存到本机，删除仅影响选中快照。")
                with gr.Column(scale=3):
                    bot = gr.Chatbot(height=440, show_label=False, buttons=["copy", "copy_all"],
                                     placeholder="输入问题，或上传文档后询问其中的细节。")
                    summary = gr.Markdown(READY, elem_id="metrics")
                    with gr.Row():
                        question = gr.Textbox(show_label=False, placeholder="输入问题，按 Enter 发送",
                                              max_lines=5, scale=6, container=False)
                        send = gr.Button("发送", variant="primary", scale=1, min_width=76)
                        stop = gr.Button("停止", scale=1, min_width=76)
                    edit = gr.Button("撤回上一轮并修改问题", size="sm")
                    evidence = gr.Textbox(label="本轮检索原文", lines=3, max_lines=9, interactive=False)

            outputs = [bot, messages, question, summary, evidence]
            reset = outputs + [file, document, status]
            event = gr.on([send.click, question.submit], reply,
                          [question, messages, model, rounds, temp, limit, system, document],
                          outputs, api_name="ask", trigger_mode="once")
            stop.click(lambda m: (m, "已停止，保留已完成的对话。", ""), messages,
                       [bot, summary, evidence], cancels=[event])
            clear.click(lambda: ([], [], "", READY, "", None, None, "普通对话"),
                        outputs=reset, cancels=[event])
            file.change(index_file, file, [document, status], api_name="index_file")
            edit.click(revise, messages, outputs, cancels=[event])
            refresh_btn.click(refresh, outputs=model)
            save.click(save_snapshot, messages, saved, api_name="save_chat")
            load.click(restore, saved, reset, cancels=[event], api_name="restore_chat")
            delete.click(remove, saved, saved, api_name="delete_chat")
        with gr.Tab("实验与复现"):
            gr.Markdown((ROOT / "docs/report.md").read_text(encoding="utf8"))
            gr.File(value=str(ROOT / "examples/handbook.md"), label="下载演示资料", interactive=False)
    return demo


def launch():
    return create_demo().launch(server_name="127.0.0.1", share=False, max_file_size=5*1024**2,
                         theme=gr.themes.Soft(primary_hue="teal", font=["system-ui"]),
                         css=(ROOT / "ui/style.css").read_text(encoding="utf8"), footer_links=[])
