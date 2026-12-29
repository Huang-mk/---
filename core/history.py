"""Only explicit snapshots are persisted. The uploaded file itself is never stored here."""
import json
import sqlite3
from contextlib import closing, contextmanager

from core import ROOT

DB = ROOT / "data/chat.sqlite3"


@contextmanager
def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS chats (
            id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, payload TEXT,
            created TEXT DEFAULT (datetime('now','localtime')))""")
        yield db


def save(messages):
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("请先完成一轮对话。")
    with connect() as db:
        return db.execute("INSERT INTO chats(title,payload) VALUES (?,?)",
                          (messages[0]["content"][:24], json.dumps(messages, ensure_ascii=False))).lastrowid


def choices():
    with connect() as db:
        rows = db.execute("SELECT id,created,title FROM chats ORDER BY id DESC")
        return [(f"#{key} · {date} · {title}", str(key)) for key, date, title in rows]


def load(key):
    with connect() as db:
        row = db.execute("SELECT payload FROM chats WHERE id=?", (key,)).fetchone()
    if not row:
        raise ValueError("请选择有效的会话快照。")
    return json.loads(row[0])


def delete(key):
    with connect() as db:
        db.execute("DELETE FROM chats WHERE id=?", (key,))
