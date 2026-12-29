# Qwen2.5-1.5B 本地部署与多轮对话

使用 Ollama 在本机加载 `qwen2.5:1.5b`，通过 Gradio 网页进行中文对话。Python 程序负责组织历史消息、接收流式回答和保存会话。无需商业 API 密钥。

## 安装与启动

已在 macOS、Apple M2 和 Python 3.11 上验证。先安装并打开 [Ollama](https://ollama.com/download)，在终端下载模型并确认安装成功。

```bash
ollama pull qwen2.5:1.5b
ollama list
```

在项目根目录执行以下命令。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

打开终端输出的本机地址，通常为 `http://127.0.0.1:7860`。端口占用时以实际输出为准。首次安装依赖和下载模型需要联网，安装后可在本机推理。按 Ctrl+C 结束网页服务。

再次启动时，打开 Ollama，激活环境并运行 `python app.py`。原入口 `python 本地部署大语言模型.py` 也可使用。

## 使用方法

1. 点击“检查连接”，确认列表中已安装目标模型。首次提问时 Ollama 会将权重加载到内存。
2. 输入“请记住我的编号是 37”，再问“我的编号是什么？”。回答会逐步显示，可停止生成或撤回上一轮并修改问题。
3. 展开“推理参数”，调整历史轮数、温度、生成上限和系统提示词。历史轮数为 0 时仅发送系统提示词和当前问题。
4. 点击“保存”创建会话快照。点击“新对话”后可选择快照恢复，删除快照不会删除当前页面中的对话。

## 推理流程

`ui/interface.py` 接收问题，`core/chat.py` 提取最近 N 轮完整问答，按系统提示、历史消息、当前问题的顺序组成请求。`core/inference.py` 通过 `127.0.0.1:11434` 调用本机 Ollama，累计返回的文本片段并更新页面。

首字延迟从发起请求计到收到第一个非空文本片段，首次请求包含模型加载时间。生成速度由 Ollama 返回的生成 token 数和解码时间计算。模型可能给出错误答案，长对话也可能因上下文限制被截断。

默认参数保存在 `config.toml`，修改后重启生效。会话由 `core/history.py` 手动保存到本机 `data/chat.sqlite3`，该文件以明文保存，不随源码提交。应用面向本机单用户使用。

## 运行检查

```bash
python -m unittest discover -v
python -m tests.smoke
```

第一条命令运行离线测试。第二条命令需要本机 Ollama 和已下载的模型，使用临时数据库检查实际多轮对话和会话恢复。若连接失败，请打开 Ollama 或运行 `ollama serve`，再点击“检查连接”。推理时可执行 `ollama ps` 查看模型加载情况。

[Qwen2.5 模型说明](https://ollama.com/library/qwen2.5:1.5b) · [原版运行截图](截屏2026-12-15%2016.42.45.png)
