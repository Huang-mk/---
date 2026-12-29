"""End-to-end loopback test using a temporary conversation database."""
from tempfile import TemporaryDirectory
from pathlib import Path

from gradio_client import Client

from ui.interface import create_demo
from core import history


def main():
    with TemporaryDirectory() as temp:
        history.DB = Path(temp) / "test.sqlite3"
        demo = create_demo()
        try:
            _, url, _ = demo.launch(prevent_thread_lock=True, server_name="127.0.0.1", share=False)
            client = Client(url)

            def ask(question):
                result = client.predict(question, 6, 0, 128, "你是中文助手",
                                        api_name="/ask")
                print(result[0][-1]["content"], result[2])
                return result

            first = ask("只输出数字37")
            second = ask("我刚才让你输出的数字是什么？只输出数字。")
            assert len(first[0]) == 2 and len(second[0]) == 4
            assert "37" in str(second[0][-1]["content"])
            client.predict(api_name="/save_chat")
            restored = client.predict("1", api_name="/restore_chat")
            assert restored[0] == second[0]
            client.predict("1", api_name="/delete_chat")
            assert not history.choices()
            print("端到端检查通过")
        finally:
            demo.close()


if __name__ == "__main__":
    main()
