# 本地问答实验室 · Qwen2.5 部署与检索增强

课程项目研究两个问题：同一台电脑上运行 1.5B 与 7B 模型的成本有何差异？为模型提供可核查的资料能否改善文档事实问答？

[实验报告](docs/report.md) · [离线打印版（下载后打开）](docs/report.html) · [课堂演示](docs/demo.md) · [逐题记录](evaluation/results.jsonl) · [示例资料](examples/handbook.md)

## 快速运行

在 Python 3.11、macOS、Apple M2 上验证。安装并启动 [Ollama](https://ollama.com/download)，确认本机 11434 端口可用。在解压后的项目根目录执行：

```bash
ollama pull qwen2.5:1.5b
ollama list
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Windows PowerShell 可用 `py -3.11 -m venv .venv` 和 `.venv\Scripts\Activate.ps1`。原入口 `python 本地部署大语言模型.py` 仍然可用。打开终端实际输出的 127.0.0.1 地址，按 Ctrl+C 结束服务。初次获取依赖和模型需要联网。已安装后，再次启动只需激活环境、打开 Ollama 并运行 app.py。

界面支持流式生成、停止、撤回修改、模型切换、系统提示词与历史轮数设置。点击“保存”将问答写入本地 SQLite。上传示例文档后，等待索引完成，再问“云杉实验室的夜间预约码是什么？只输出代码。”对照回答与检索原文中的 SY-4826。

## 复核实验

| 检查内容 | 命令 | 前提 |
|---|---|---|
| 核对 48 条原始数据 | `python -m evaluation.summary` | 只需 Python 3.11 |
| 离线单元测试 | `python -m unittest discover -v` | 安装 Python 依赖 |
| 通过 Gradio 接口验证真实问答和快照 | `python -m evaluation.smoke` | 本机运行 1.5B，使用临时数据库 |
| 只复测小模型 | `python -m evaluation.benchmark --models qwen2.5:1.5b --repeat 1 --out runs/small.jsonl` | 本机运行 1.5B |
| 完整对照实验 | `python -m evaluation.benchmark --out runs/full.jsonl` | 另执行 `ollama pull qwen2.5:7b` |
| 查看新结果 | `python -m evaluation.summary runs/full.jsonl` | 已完成完整对照 |

新实验需指定未使用的文件名，避免覆盖历史记录。端到端检查包含答案断言，模型版本变化时可能出现不同措辞，可直接检查打印的回答。

## 实现与数据流

```mermaid
flowchart LR
    U[Gradio 提问] --> M{已上传文档}
    M -->|否| H[最近 N 轮完整对话]
    M -->|是| R[TF-IDF 余弦检索]
    R -->|命中| P[原文与当前问题]
    R -->|无命中| F[资料不足]
    H --> O[本机 Ollama]
    P --> O
    O --> S[流式文本与计时]
    S --> C[界面展示]
    C -->|手动保存| D[(SQLite)]
```

- `config.toml` 保存默认模型、推理参数和检索窗口。调整后重启程序。
- `ui/` 实现界面、状态和交互。普通对话会沿用历史，切换模型后可点“新对话”独立比较。
- `core/chat.py` 处理历史与资料提示，`core/inference.py` 请求模型并测量性能，`core/retrieval.py` 解析、分块并检索，`core/history.py` 管理会话快照。
- `evaluation/` 包含真实模型检查、批量实验、原始数据与统计程序。`test_chat.py` 和 `tests/` 用模拟响应及临时文件进行离线验证。

## 限制与排错

- Ollama 未启动时先打开应用或运行 `ollama serve`。未发现模型时界面会回退显示默认名称，请以 `ollama list` 为准，安装后点“刷新模型”。仅选本机已下载的聊天模型。
- 接受 UTF-8 TXT、Markdown、未加密的文本 PDF。上限 5 MiB、80 页 PDF、20 万字符、2000 个片段。扫描件需先 OCR。仅使用可信文件。词项检索容易漏掉同义改写，相关片段也可能包含错误或干扰指令。
- 页面只绑定本机，面向单用户。快照在本机明文保存，同一服务的访问者可看到已保存的快照。上传文件可能留在 Gradio 临时缓存中。请勿上传敏感数据、开放公网或把 data 目录打包。
- 如果出现重复生成或超时，可停止并缩短历史、改写问题或换用其他模型。模型可能给出错误数字，应以原文或独立运算为准。

## 参考与版本

[Qwen2.5 模型](https://ollama.com/library/qwen2.5) · [Ollama Python](https://github.com/ollama/ollama-python) · [Gradio](https://www.gradio.app/) · [pypdf](https://pypdf.readthedocs.io/)

[原版作业截图](截屏2026-12-15%2016.42.45.png) 保留用于版本对照。当前版本的运行结果见实验报告和逐题记录。
