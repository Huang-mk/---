from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace

from core import ROOT, history
from core.chat import respond
from core.inference import client, generate, Metrics
from core.retrieval import Index, split, read_pages
from evaluation.benchmark import FACTS


class RetrievalTests(TestCase):
    def setUp(self):
        self.index = Index(ROOT / "examples/handbook.md")

    def test_top_hit(self):
        for _, question, expected in FACTS:
            self.assertIn(expected, self.index.search(question)[0][0].text)

    def test_boundaries(self):
        parts = split(["abcdef", "ghi"], 4, 2)
        self.assertEqual([p.text for p in parts], ["abcd", "cdef", "ghi"])
        self.assertIn("第2页", parts[-1].label)
        with self.assertRaises(ValueError):
            split(["abc"], 2, 2)

    def test_empty(self):
        with self.assertRaises(ValueError):
            split(["  "])

    @patch.object(client, "chat")
    def test_unknown(self, request):
        answer, _, hits = next(respond("银河系直径", [], "m", 2, 0, 32, "", self.index))
        self.assertIn("资料不足", answer)
        self.assertFalse(hits)
        request.assert_not_called()

    def test_pdf(self):
        from pypdf import PdfWriter
        from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
        with TemporaryDirectory() as temp:
            writer = PdfWriter()
            page = writer.add_blank_page(width=240, height=200)
            font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                     NameObject("/Subtype"): NameObject("/Type1"),
                                     NameObject("/BaseFont"): NameObject("/Helvetica")})
            page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
            stream = DecodedStreamObject()
            stream.set_data(b"BT /F1 12 Tf 20 100 Td (Project 316) Tj ET")
            page[NameObject("/Contents")] = stream
            path = Path(temp)/"sample.pdf"
            writer.write(path)
            self.assertIn("Project 316", read_pages(path)[0])

    def test_txt(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/"test.txt"
            path.write_text("预约码 SY-4826", encoding="utf-8-sig")
            self.assertTrue(Index(path).search("预约码"))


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
            list(generate("m", [], 0, 64, Metrics()))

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
        list(generate("m", [], 0, 64, stats))
        self.assertEqual(stats.tokens_s, 30)
        self.assertEqual(stats.reason, "length")
