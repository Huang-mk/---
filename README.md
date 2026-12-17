# 作业二｜本地大语言模型部署

使用 Qwen2.5-1.5B、Ollama 和 Gradio 搭建一个本地聊天系统。模型由本机 Ollama 服务加载和推理，Python 程序负责处理对话，Gradio 提供网页界面。不需要商业 API 密钥。

## 运行效果

[查看本地聊天界面截图（2026-12-15）](截屏2026-12-15%2016.42.45.png)

截图记录了实际运行时的两轮中文问答。

## 环境与运行

- Python 3.11（macOS）
- [Ollama](https://ollama.com/download)
- 模型：`qwen2.5:1.5b`

先安装并启动 Ollama，在终端下载模型：

```bash
ollama pull qwen2.5:1.5b
ollama list
```

然后在项目目录中执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python 本地部署大语言模型.py
```

打开终端输出的本地网址（通常是 `http://127.0.0.1:7860`）。端口被占用时，以终端显示的地址为准。首次下载模型需要联网，之后可以本地推理。Ollama 会自动选择可用的计算设备，可用 `ollama ps` 查看实际推理设备。

## 实现过程

```mermaid
flowchart LR
    A[用户输入] --> B[Gradio]
    B --> C[整理历史消息]
    C --> D[本机 Ollama]
    D --> E[Qwen2.5-1.5B]
    E --> F[流式返回文字]
    F --> B
```

程序将 system、user 和 assistant 消息按顺序传给模型。历史消息中若含 Gradio 返回的文本块列表，先转换成字符串，解决第二轮对话的格式报错。通过 `stream=True` 接收生成片段，并用 `yield` 在界面中实时显示累计回答。

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `本地部署大语言模型.py` | 聊天界面与模型推理 |
| `requirements.txt` | Python 依赖 |
| `README.md` | 项目说明 |
| `截屏2026-12-15 16.42.45.png` | 实际运行截图 |

## 测试与不足

已启动本地聊天界面并完成中文对话。复现时可先进行普通问答，再输入一个自定义昵称并追问，检查历史上下文是否生效。小参数模型可能在复杂计算、事实性问答等任务上出现错误，且默认无法获取实时信息。

参考：[Qwen2.5 模型](https://ollama.com/library/qwen2.5) · [Gradio](https://www.gradio.app/)
