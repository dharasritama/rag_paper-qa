# Research Paper Q&A: RAG over Protein-Protein Interaction Papers

A retrieval-augmented generation (RAG) system that answers questions from 43 PPI research
papers with paper-and-page citations. It refuses to answer when the papers don't contain
the answer.

## How it works
1. **Ingestion:** PDFs are read page by page (PyMuPDF), duplicates removed by file hash,
   and split into overlapping chunks (1000 characters, 150 overlap). Each chunk keeps its
   paper name and page number.
2. **Embedding + storage:** chunks are embedded with `all-MiniLM-L6-v2`
   (sentence-transformers) and stored in ChromaDB (3,730 chunks).
3. **Retrieval:** the question is embedded and the top-k most similar chunks are returned.
   (k = number of chunks, not papers.)
4. **Generation:** chunks are numbered and sent to an LLM (Groq, `openai/gpt-oss-20b`).
   The model must answer only from the context, cite chunk numbers, or reply
   "Papers me nahi mila."
5. **Citations:** my code maps chunk numbers to `[paper, page]`, so the LLM cannot attach
   a wrong source label.
6. **UI:** Gradio app with a k slider; the sources panel shows only the chunks actually cited.

## Evaluation
21 answerable questions (each tied to a known paper and page) and 5 unanswerable ones.
Questions were drafted by an LLM from random chunks and filtered by hand.
I manually checked a few reference answers and citations against the PDFs.

| Setting | Paper hit | Page hit |
|---|---|---|
| chunk 2000, k=4 (baseline) | 71% | 38% |
| chunk 2000, k=8 | 90% | 57% |
| chunk 1000, k=4 | 86% | 67% |
| chunk 1000, k=6 | 86% | 76% |
| **chunk 1000, k=8 (final)** | **95%** | **81%** |

- **Paper hit:** the correct paper appears in the top-k chunks.
- **Page hit:** the correct paper and page appear in the top-k chunks.
- **Refusals:** 5/5 off-topic questions correctly answered with "Papers me nahi mila."

## What worked
- Smaller chunks (2000 to 1000 characters) raised page hit from 38% to 67% at k=4 with
  no other change, and reduced tokens sent to the LLM.
- Strict prompt ("answer only from context") gave 5/5 correct refusals.

## What failed and how I fixed it
- **Citation mismatch:** the LLM sometimes attached the wrong `[paper, page]` label to a
  correct answer (found by checking one case with Ctrl+F). Fixed by numbering chunks and
  mapping numbers to paper/page in code.
- **Empty answers at some k:** at k=5 the model returned only a citation. Fixed by
  changing the prompt to require a full sentence before the citation.
- **Retrieval depends on k:** for one question, k=4 returned "not found" because the right
  chunk was not retrieved, while k>=6 answered correctly. The bottleneck is retrieval
  recall, not the LLM.

## Limitations
- Eval set is small (21 questions; one question is about 5%) and LLM-drafted, which
  favours retrieval. Answer correctness is not scored automatically yet.
- Questions that mention another paper's authors often retrieve related-work chunks from
  the wrong paper.
- Tables and figures from PDFs are not extracted well.

## Future work
Cross-encoder reranker, answer-correctness scoring (LLM-as-judge), table-aware parsing,
hybrid (BM25 + vector) search.

## Run it
Open `research_rag.ipynb` in Google Colab, mount Drive, add `GROQ_API_KEY` in Colab
Secrets, put PDFs in `data/papers/`, and run all cells.

## Demo
[Watch the 2-3 min demo](https://drive.google.com/file/d/1kzaxf0NKKvBVyP7kQf9cWytxW__tqCZ7/view?usp=sharing)
