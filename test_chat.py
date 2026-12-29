import unittest
from types import SimpleNamespace
from unittest.mock import patch

from core import inference as app
from core.chat import build_messages, respond


def chat(question, history, model="qwen2.5:1.5b", rounds=6, temp=0.7, limit=512):
    for answer, _ in respond(question, history, model, rounds, temp, limit, ""):
        yield answer


class ChatTests(unittest.TestCase):
    history = [
        {"role": "user", "content": "旧问题"},
        {"role": "assistant", "content": "旧回答"},
        {"role": "user", "content": [{"type": "text", "text": "新问题"}]},
        {"role": "assistant", "content": [{"text": "新"}, {"text": "回答"}]},
        {"role": "user", "content": "未完成"},
    ]

    def test_recent_pairs(self):
        messages = build_messages("继续", self.history, 1, "简答")
        self.assertEqual([m["content"] for m in messages], ["简答", "新问题", "新回答", "继续"])

    def test_single_turn(self):
        messages = build_messages("继续", self.history, 0, "")
        self.assertEqual([m["content"] for m in messages], [app.SYSTEM, "继续"])

    @patch.object(app.client, "chat")
    def test_stream(self, request):
        request.return_value = [
            SimpleNamespace(message=SimpleNamespace(content=t), done_reason=None)
            for t in ("你", "", "好")
        ]
        request.return_value.append(SimpleNamespace(message=SimpleNamespace(content=""),
            done_reason="stop", eval_count=2, eval_duration=100000000))
        self.assertEqual(list(chat("问题", [], app.DEFAULT_MODEL, 1, 0, 128)), ["你", "你好"])
        self.assertEqual(request.call_args.kwargs["model"], app.DEFAULT_MODEL)
        self.assertEqual(request.call_args.kwargs["options"], {"temperature": 0, "num_predict": 128})

    @patch.object(app.client, "chat")
    def test_blank(self, request):
        with self.assertRaisesRegex(ValueError, "请输入"):
            list(chat("  ", []))
        request.assert_not_called()

    @patch.object(app.client, "chat", return_value=[])
    def test_empty_reply(self, request):
        with self.assertRaisesRegex(ValueError, "未返回正文"):
            list(chat("问题", []))

    @patch.object(app.client, "chat")
    def test_errors(self, request):
        for error, hint in [(ConnectionError(), "ollama serve"),
                            (app.httpx.ReadTimeout("timeout"), "超时"),
                            (app.ollama.ResponseError("missing", 404), "ollama pull")]:
            request.side_effect = error
            with self.assertRaisesRegex(ValueError, hint):
                list(chat("问题", []))

    @patch.object(app.client, "list", side_effect=ConnectionError())
    def test_offline_default(self, models):
        self.assertIn("ollama serve", app.status())

    @patch.object(app.client, "list")
    def test_deployment(self, models):
        models.return_value = SimpleNamespace(models=[])
        self.assertIn("ollama pull", app.status())
        models.return_value.models.append(SimpleNamespace(model=app.DEFAULT_MODEL, size=980000000))
        self.assertIn("已就绪", app.status())

    @patch.object(app.client, "chat")
    def test_reject_unconfigured_model(self, request):
        with self.assertRaises(ValueError):
            list(chat("问题", [], "other"))
        request.assert_not_called()
