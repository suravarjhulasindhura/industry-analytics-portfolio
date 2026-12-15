"""Ask the S3 documentation assistant a question from the command line.

    python ask.py "How do I host a static website on S3?"

Set ANTHROPIC_API_KEY or OPENAI_API_KEY for LLM-generated answers; otherwise answers are extractive.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from rag import BM25Retriever, answer, chunk_by_heading, load_docs  # noqa: E402

root = Path(__file__).parent
subprocess.run(["bash", str(root / "data/download_docs.sh")], check=True, capture_output=True)
chunks = chunk_by_heading(load_docs(root / "data/amazon-s3-developer-guide/doc_source"), max_words=100, overlap=25)
retriever = BM25Retriever(chunks)

question = " ".join(sys.argv[1:]) or input("Question: ")
out = answer(question, retriever, chunks)
print(f"\n{out['answer']}\n\nSources:\n" + "\n".join(out["sources"]) + f"\n\n(engine: {out['engine']})")
