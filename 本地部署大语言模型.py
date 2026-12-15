
import gradio as gr
import ollama


def chat(message, history):
    messages = [
        {
            "role": "system",
            "content": "你是一个友好、专业的中文智能助手。"
        }
    ]

    # 转换历史聊天记录格式
    for item in history:
        content = item["content"]

        if isinstance(content, list):
            content = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict)
            )

        messages.append({
            "role": item["role"],
            "content": content
        })

    # 添加当前用户的问题
    messages.append({
        "role": "user",
        "content": message
    })

    # 调用本地模型
    response = ollama.chat(
        model="qwen2.5:1.5b",
        messages=messages,
        stream=True
    )

    answer = ""

    for chunk in response:
        answer += chunk["message"]["content"]
        yield answer


demo = gr.ChatInterface(
    fn=chat,
    title="本地大语言模型智能助手",
    description="基于 Qwen2.5-1.5B 的本地智能对话系统"
)

if __name__ == "__main__":
    demo.launch()
