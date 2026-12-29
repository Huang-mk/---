import gradio as gr

from core import CONFIG, ROOT
from core.chat import respond
from core.inference import DEFAULT_MODEL, status
from core import history

CFG = CONFIG["chat"]
READY = "发送问题后，这里会显示首字延迟与生成速度。"


def reply(question, messages, rounds, temperature, limit, system):
    question = question.strip()
    if not question:
        raise gr.Error("请输入问题。")
    pending = messages + [{"role": "user", "content": question}]
    try:
        for answer, stats in respond(question, messages, DEFAULT_MODEL, rounds, temperature,
                                           limit, system):
            view = pending + [{"role": "assistant", "content": answer}]
            yield view, gr.skip(), gr.skip(), "正在生成…"
    except ValueError as exc:
        gr.Warning(str(exc))
        yield messages, messages, question, "本轮未保存，请重试。"
        return
    summary = (f"{DEFAULT_MODEL}  ·  首字 {stats.first_ms:.0f} ms  ·  {stats.tokens_s:.1f} token/s"
               f"  ·  生成 {stats.tokens} token  ·  共 {stats.elapsed_ms/1000:.2f} s")
    if stats.reason == "length":
        summary += "  ·  已达生成上限"
    yield view, view, "", summary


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
    return messages, messages, "", READY


def remove(key):
    history.delete(key)
    return gr.update(choices=history.choices(), value=None)


def revise(messages):
    if len(messages) < 2:
        raise gr.Error("尚无可修改的问题。")
    return messages[:-2], messages[:-2], messages[-2]["content"], READY


def create_demo():
    with gr.Blocks(title="本地对话助手", analytics_enabled=False) as demo:
        messages = gr.State([])
        gr.Markdown(f"# 本地对话助手\n{DEFAULT_MODEL}　 /　 Ollama　 /　 本机推理", elem_id="mast")
        with gr.Row():
            with gr.Column(scale=1, min_width=265):
                health = gr.Textbox(value=status(), interactive=False, label="本地服务")
                with gr.Row():
                    refresh_btn = gr.Button("检查连接", size="sm")
                    clear = gr.Button("新对话", size="sm")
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
                                 placeholder="输入问题开始对话。")
                summary = gr.Markdown(READY, elem_id="metrics")
                with gr.Row():
                    question = gr.Textbox(show_label=False, placeholder="输入问题，按 Enter 发送",
                                          max_lines=5, scale=6, container=False)
                    send = gr.Button("发送", variant="primary", scale=1, min_width=76)
                    stop = gr.Button("停止", scale=1, min_width=76)
                edit = gr.Button("撤回上一轮并修改问题", size="sm")

        outputs = [bot, messages, question, summary]
        event = gr.on([send.click, question.submit], reply,
                      [question, messages, rounds, temp, limit, system],
                      outputs, api_name="ask", trigger_mode="once")
        stop.click(lambda m: (m, "已停止，保留已完成的对话。"), messages,
                   [bot, summary], cancels=[event])
        clear.click(lambda: ([], [], "", READY),
                    outputs=outputs, cancels=[event])
        edit.click(revise, messages, outputs, cancels=[event])
        refresh_btn.click(status, outputs=health)
        save.click(save_snapshot, messages, saved, api_name="save_chat")
        load.click(restore, saved, outputs, cancels=[event], api_name="restore_chat")
        delete.click(remove, saved, saved, api_name="delete_chat")
    return demo


def launch():
    return create_demo().launch(server_name="127.0.0.1", share=False,
                         theme=gr.themes.Soft(primary_hue="teal", font=["system-ui"]),
                         css=(ROOT / "ui/style.css").read_text(encoding="utf8"), footer_links=[])
