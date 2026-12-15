# RAG Support Assistant over the Amazon S3 Developer Guide

**Company problem (Amazon / AWS):** cloud support teams answer the same documentation questions thousands of times. AWS and other cloud providers are deploying **retrieval-augmented generation (RAG)** assistants that find the right documentation and answer in plain language. The hard part is retrieval: if the right page isn't found, even the best LLM answers wrong.

**This project** builds a RAG assistant over the open-source Amazon S3 Developer Guide (413 pages) and evaluates retrieval rigorously against 30 realistic customer questions, to answer:
1. Which retrieval method finds the right page most often: keyword, semantic, or hybrid?
2. Does chunking strategy and size matter?
3. Where does the system fail, and what should be built next?

## Key results

| | |
|---|---|
| **Best retriever** | BM25 on heading-aware chunks: correct page in the **top 5 for 80%** of questions (95% CI 67–93%), **#1 for 37%**, MRR 0.54 |
| **Latency** | **~3 ms per query** over 3,363 chunks, on a laptop CPU |
| **Hybrid and semantic search** | Word-embedding search reached only **30%** Hit@5, and fusing it with BM25 *lowered* accuracy to **63%** |
| **Query expansion** | Raised #1-rank accuracy to **43%** and MRR to **0.58**, within noise of plain BM25 |
| **Corpus cleaning** | Removing code samples from the index was the biggest single fix. SDK code pages otherwise swamp results |
| **Failures** | 6 of 30 questions miss the top 5, mostly when users' wording differs from the docs' terms (e.g. "folders" vs. "prefix and delimiter") |

![Retriever comparison](figures/01_retriever_comparison.png)

## Recommendation

1. **Ship BM25 on clean, heading-aware ~100-word chunks** as the first-stage retriever. It's the most accurate option tested, needs no GPU, and costs almost nothing to run.
2. **Feed the top 4–5 pages to the LLM.** The correct page is in the top 5 for 80% of questions, versus 37% at position 1.
3. **Next investment: a reranker plus transformer embeddings.** The misses are vocabulary mismatches, which is exactly what cross-encoder rerankers and sentence-transformer embeddings fix. Static word vectors are not enough for technical text.
4. **Grow the test set from real support tickets.** With 30 questions, one question moves accuracy by 3.3 points, so only large differences are conclusive.

## Approach

| Step | Method | Why |
|---|---|---|
| Ingestion | Parse 413 markdown pages; strip anchors, links, escapes, and code blocks | Code samples were drowning out explanatory text |
| Chunking | Split at headings, cap at ~100 words with 25-word overlap, prefix each chunk with page title + section | Self-contained chunks retrieve and cite better |
| Retrievers | BM25, TF-IDF (1–2 grams), dense (IDF-weighted 300-d word vectors), hybrid via **reciprocal rank fusion**, **pseudo-relevance-feedback** query expansion | Compare keyword vs. semantic vs. combined approaches fairly |
| Evaluation | 30 customer-style questions, each with labeled correct pages; Hit@1/3/5/10, **MRR**, latency; **bootstrap 95% CIs** | Retrieval quality caps answer quality, so measure it first |
| Error analysis | Rank of the first correct page for every question | Shows *why* it fails, which guides the next investment |
| Generation | Grounded prompt (answer only from context, cite [n]) via the **Anthropic or OpenAI API**; offline extractive fallback | Citations make answers verifiable and reduce hallucination |

| Chunking experiment | Where the right answer lands |
|---|---|
| ![chunking](figures/02_chunking.png) | ![ranks](figures/03_rank_distribution.png) |

## Try it

```bash
pip install -r requirements.txt
python -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_md-3.8.0/en_core_web_md-3.8.0-py3-none-any.whl

python ask.py "How do I host a static website on S3?"          # extractive answer + sources
export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY
python ask.py "I accidentally deleted a file. How do I get it back?"   # LLM answer with citations
```

| File | Contents |
|---|---|
| `rag_assistant.ipynb` | Full analysis with outputs: chunking, retriever comparison, chunk-size study, error analysis, answer demo |
| `src/rag.py` | Loader, chunkers, BM25 / TF-IDF / dense / hybrid / query-expansion retrievers, evaluation, prompt, LLM + extractive answering |
| `ask.py` | Command-line assistant |
| `eval/gold_questions.csv` | 30 test questions with their correct pages |
| `data/download_docs.sh` | Fetches the documentation corpus |

## Data

The [Amazon S3 Developer Guide source](https://github.com/awsdocs/amazon-s3-developer-guide), published by AWS on GitHub under **CC BY-SA 4.0**. It's downloaded at runtime, not redistributed. The 30 evaluation questions were written for this project in customer language, deliberately avoiding the docs' wording, and labeled with the page(s) that answer them.

## Limitations

- The test set is small (30 questions) and was written by the project author. Real support tickets would make a stronger benchmark.
- Design choices (chunk size, method) were compared on the same 30 questions, so the top score is slightly optimistic.
- Answer *generation* quality (faithfulness, completeness) is not scored here. It needs an LLM API and a judging rubric. Offline extractive answers are a crude fallback.
- The repo is the archived 2020-era guide. Production would index the live docs and refresh them regularly.

**Skills shown:** RAG · information retrieval (BM25, embeddings, rank fusion) · LLM prompting with citations · evaluation design (Hit@k, MRR, bootstrap CIs) · error analysis · Python
