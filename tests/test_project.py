from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace

from core import history
from core.inference import DEFAULT_MODEL, client, generate, Metrics


class HistoryTests(TestCase):
    def test_save_restore_delete(self):
        with TemporaryDirectory() as temp, patch.object(history, "DB", Path(temp)/"chat.db"):
            data = [{"role": "user", "content": "O'Brien 的记录"},
                    {"role": "assistant", "content": "好"}]
            key = history.save(data)
            self.assertEqual(history.load(key), data)
            history.delete(key)
            self.assertFalse(history.choices())
            with self.assertRaises(ValueError):
                history.load(key)

    def test_no_partial(self):
        with self.assertRaises(ValueError):
            history.save([{"role": "user", "content": "test"}])


class StreamTests(TestCase):
    @patch.object(client, "chat")
    def test_interrupted(self, request):
        request.return_value = [SimpleNamespace(message=SimpleNamespace(content="半"), done_reason=None)]
        with self.assertRaisesRegex(ValueError, "中断"):
            list(generate(DEFAULT_MODEL, [], 0, 64, Metrics()))

    @patch.object(client, "chat")
    def test_cloud(self, request):
        with self.assertRaises(ValueError):
            list(generate("model:cloud", [], 0, 64, Metrics()))
        request.assert_not_called()

    @patch.object(client, "chat")
    def test_stats(self, request):
        request.return_value = [SimpleNamespace(message=SimpleNamespace(content="好"),
                                done_reason="length", eval_count=15, eval_duration=500000000)]
        stats = Metrics()
        list(generate(DEFAULT_MODEL, [], 0, 64, stats))
        self.assertEqual(stats.tokens_s, 30)
        self.assertEqual(stats.reason, "length")
