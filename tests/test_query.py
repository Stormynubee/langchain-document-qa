import json
import urllib.request

import pytest

import query
from query import DocumentQA, OpenAIChatClient


class FakeLLM:
    def __init__(self, response="generated answer"):
        self.response = response
        self.calls = []

    def generate(self, question, contexts):
        self.calls.append((question, contexts))
        return self.response


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def test_document_qa_retrieves_and_answers_from_documents(tmp_path):
    first = tmp_path / "france.txt"
    first.write_text("Paris is the capital of France.", encoding="utf-8")
    second = tmp_path / "recipe.txt"
    second.write_text("Bread is baked with flour and yeast.", encoding="utf-8")
    llm = FakeLLM()
    qa = DocumentQA(llm=llm, top_k=1, chunk_size=100, chunk_overlap=10)
    indexed = qa.add_documents([str(first), str(second)])
    assert indexed == 2
    answer = qa.answer("What is the capital of France?")
    assert answer == "generated answer"
    question, contexts = llm.calls[0]
    assert question == "What is the capital of France?"
    assert contexts == ["Paris is the capital of France."]


def test_document_qa_answer_requires_llm(tmp_path):
    qa = DocumentQA()
    qa.add_text("Paris is the capital of France.")
    with pytest.raises(RuntimeError):
        qa.answer("What is the capital of France?")


def test_openai_client_sends_chat_completion_request(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeResponse({"choices": [{"message": {"content": " Paris"}}]})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = OpenAIChatClient(
        api_key="test-key",
        model="gpt-3.5-turbo",
        base_url="https://api.example.test/v1",
        timeout=5,
    )
    answer = client.generate("Question?", ["context one", "context two"])
    assert answer == "Paris"
    request = captured["request"]
    assert request.full_url == "https://api.example.test/v1/chat/completions"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer test-key"
    assert request.get_header("Content-type") == "application/json"
    payload = json.loads(request.data.decode("utf-8"))
    assert payload["model"] == "gpt-3.5-turbo"
    assert payload["temperature"] == 0
    assert payload["messages"][0]["role"] == "system"
    assert "context one" in payload["messages"][1]["content"]
    assert "context two" in payload["messages"][1]["content"]
    assert "Question?" in payload["messages"][1]["content"]
    assert captured["timeout"] == 5


def test_openai_client_rejects_unexpected_response(monkeypatch):
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda request, timeout=None: FakeResponse({"unexpected": True}),
    )
    client = OpenAIChatClient(api_key="test-key")
    with pytest.raises(RuntimeError):
        client.generate("q", ["ctx"])


def test_openai_client_requires_api_key():
    client = OpenAIChatClient(api_key="")
    assert not client.configured
    with pytest.raises(RuntimeError):
        client.generate("q", ["ctx"])


def test_cli_retrieve_only(tmp_path, capsys):
    doc = tmp_path / "doc.txt"
    doc.write_text("Paris is the capital of France. Bread uses flour.", encoding="utf-8")
    exit_code = query.main(
        [str(doc), "-q", "capital of France", "--retrieve-only", "--chunk-size", "200", "--chunk-overlap", "20"]
    )
    out = capsys.readouterr()
    assert exit_code == 0
    assert "Retrieved context:" in out.out
    assert "Paris is the capital of France." in out.out
    assert out.err == ""


def test_cli_without_api_key_shows_context(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    doc = tmp_path / "doc.txt"
    doc.write_text("Paris is the capital of France.", encoding="utf-8")
    exit_code = query.main([str(doc), "-q", "capital of France"])
    out = capsys.readouterr()
    assert exit_code == 0
    assert "OPENAI_API_KEY is not set" in out.err
    assert "Paris is the capital of France." in out.out


def test_cli_uses_llm_when_api_key_is_set(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    doc = tmp_path / "doc.txt"
    doc.write_text("Paris is the capital of France.", encoding="utf-8")
    monkeypatch.setattr(
        query.OpenAIChatClient,
        "generate",
        lambda self, question, contexts: "Generated: Paris",
    )
    exit_code = query.main([str(doc), "-q", "capital of France"])
    out = capsys.readouterr()
    assert exit_code == 0
    assert out.out.strip() == "Generated: Paris"


def test_cli_missing_document_fails(tmp_path, capsys):
    exit_code = query.main([str(tmp_path / "missing.txt"), "-q", "anything"])
    out = capsys.readouterr()
    assert exit_code == 1
    assert "Error:" in out.err


def test_cli_invalid_chunk_settings_exit_with_parse_error(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text("content", encoding="utf-8")
    with pytest.raises(SystemExit) as exc_info:
        query.main([str(doc), "-q", "question", "--chunk-size", "50", "--chunk-overlap", "50"])
    assert exc_info.value.code == 2


def test_cli_question_without_usable_terms(tmp_path, capsys):
    doc = tmp_path / "doc.txt"
    doc.write_text("Paris is the capital of France.", encoding="utf-8")
    exit_code = query.main([str(doc), "-q", "!!!", "--retrieve-only"])
    out = capsys.readouterr()
    assert exit_code == 1
    assert "No relevant context" in out.err
