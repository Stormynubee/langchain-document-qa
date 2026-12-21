import argparse
import json
import os
import sys
import urllib.error
import urllib.request

from loader import load_document
from splitter import split_text, validate_split_parameters
from vector_store import VectorStore

DEFAULT_MODEL = "gpt-3.5-turbo"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question using only the provided "
    "context. If the answer is not in the context, say you don't know."
)


class OpenAIChatClient:
    def __init__(self, api_key=None, model=DEFAULT_MODEL, base_url=None, timeout=60):
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = timeout

    @property
    def configured(self):
        return bool(self.api_key)

    def build_messages(self, question, contexts):
        context = "\n\n---\n\n".join(contexts)
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]

    def generate(self, question, contexts):
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        payload = {
            "model": self.model,
            "messages": self.build_messages(question, contexts),
            "temperature": 0,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw_body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenAI API request failed with status {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not reach OpenAI API: {exc.reason}") from exc
        try:
            body = json.loads(raw_body)
            return body["choices"][0]["message"]["content"].strip()
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise RuntimeError("Unexpected response from OpenAI API.") from exc


class DocumentQA:
    def __init__(self, vector_store=None, llm=None, top_k=4, chunk_size=500, chunk_overlap=50):
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")
        validate_split_parameters(chunk_size, chunk_overlap)
        self.vector_store = vector_store if vector_store is not None else VectorStore()
        self.llm = llm
        self.top_k = top_k
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def add_text(self, text):
        chunks = split_text(text, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
        self.vector_store.add_texts(chunks)
        return len(chunks)

    def add_document(self, file_path):
        return self.add_text(load_document(file_path))

    def add_documents(self, file_paths):
        total = 0
        for file_path in file_paths:
            total += self.add_document(file_path)
        return total

    def retrieve(self, question, k=None):
        count = self.top_k if k is None else k
        return self.vector_store.similarity_search_with_score(question, k=count)

    def answer(self, question, k=None):
        if self.llm is None:
            raise RuntimeError("No language model is configured.")
        contexts = [text for text, _ in self.retrieve(question, k=k)]
        return self.llm.generate(question, contexts)


def _print_context(results):
    print("Retrieved context:")
    for index, (text, score) in enumerate(results, start=1):
        print(f"[{index}] score={score:.3f}")
        print(text)
        print()


def build_parser():
    parser = argparse.ArgumentParser(
        description="Retrieval-augmented question answering over text and PDF documents."
    )
    parser.add_argument("documents", nargs="+", help="Paths to text or PDF documents to index.")
    parser.add_argument("-q", "--question", required=True, help="Question to answer from the documents.")
    parser.add_argument("-k", "--top-k", type=int, default=4, help="Number of chunks to retrieve (default: 4).")
    parser.add_argument("--chunk-size", type=int, default=500, help="Maximum characters per chunk (default: 500).")
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=50,
        help="Characters of overlap between chunks (default: 50).",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", DEFAULT_MODEL),
        help="OpenAI chat model (default: gpt-3.5-turbo).",
    )
    parser.add_argument(
        "--retrieve-only",
        action="store_true",
        help="Print retrieved context without calling OpenAI.",
    )
    return parser


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except (OSError, ValueError):
                pass
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        qa = DocumentQA(top_k=args.top_k, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        indexed = qa.add_documents(args.documents)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if indexed == 0:
        print("Error: No content could be extracted from the provided documents.", file=sys.stderr)
        return 1
    results = qa.retrieve(args.question)
    if not results:
        print("Error: No relevant context found for the question.", file=sys.stderr)
        return 1
    if args.retrieve_only:
        _print_context(results)
        return 0
    client = OpenAIChatClient(model=args.model)
    if not client.configured:
        print(
            "OPENAI_API_KEY is not set; showing retrieved context instead of a generated answer.",
            file=sys.stderr,
        )
        _print_context(results)
        return 0
    try:
        answer = client.generate(args.question, [text for text, _ in results])
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(answer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
