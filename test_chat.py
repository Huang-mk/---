import unittest
from types import SimpleNamespace
from unittest.mock import patch

import 本地部署大语言模型 as app


class ChatTests(unittest.TestCase):
    history = [
        {"role": "user", "content": "旧问题"},
        {"role": "assistant", "content": "旧回答"},
        {"role": "user", "content": [{"type": "text", "text": "新问题"}]},
        {"role": "assistant", "content": [{"text": "新"}, {"text": "回答"}]},
        {"role": "user", "content": "未完成"},
    ]

    def test_recent_pairs(self):
        messages = app.build_messages("继续", self.history, 1, "简答")
        self.assertEqual([m["content"] for m in messages], ["简答", "新问题", "新回答", "继续"])

    def test_single_turn(self):
        messages = app.build_messages("继续", self.history, 0, "")
        self.assertEqual([m["content"] for m in messages], [app.SYSTEM, "继续"])

    @patch.object(app.client, "chat")
    def test_stream(self, request):
        request.return_value = [
            SimpleNamespace(message=SimpleNamespace(content=t), done_reason=None)
            for t in ("你", "", "好")
        ]
        self.assertEqual(list(app.chat("问题", [], "other", 1, 0, 128)), ["你", "你好"])
        self.assertEqual(request.call_args.kwargs["model"], "other")
        self.assertEqual(request.call_args.kwargs["options"], {"temperature": 0, "num_predict": 128})

    @patch.object(app.client, "chat")
    def test_blank(self, request):
        with self.assertRaisesRegex(app.gr.Error, "请输入"):
            list(app.chat("  ", []))
        request.assert_not_called()

    @patch.object(app.client, "chat", return_value=[])
    def test_empty_reply(self, request):
        with self.assertRaisesRegex(app.gr.Error, "未返回正文"):
            list(app.chat("问题", []))

    @patch.object(app.client, "chat")
    def test_errors(self, request):
        for error, hint in [(ConnectionError(), "ollama serve"),
                            (app.httpx.ReadTimeout("timeout"), "超时"),
                            (app.ollama.ResponseError("missing", 404), "ollama pull")]:
            request.side_effect = error
            with self.assertRaisesRegex(app.gr.Error, hint):
                list(app.chat("问题", []))

    @patch.object(app.client, "list", side_effect=ConnectionError())
    def test_offline_default(self, models):
        self.assertEqual(app.model_choices(), [app.DEFAULT_MODEL])
