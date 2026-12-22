# Assistant documentaire — Université X (mini-projet RAG)

A question-answering assistant for the fictional university X. It answers student questions **only from the official documents of the corpus**, cites the passages it used, and **refuses to answer** when the information is not in the corpus.

The project compares a plain LLM with the full RAG system on the 15 test questions of the project statement, with two model sizes (Qwen2.5 3B and 7B).

- Report (French, 10 pages): `rapport/rapport.pdf` (source: `rapport/rapport.tex`)
- Demo video: `[link to the video]`

## How it works

```
question
   │
   ▼
embedding (paraphrase-multilingual-MiniLM-L12-v2)
   │
   ▼
ChromaDB: 4 closest passages (cosine distance)
   │
   ├── best distance > 0.56 ──► fixed refusal message (the LLM is NOT called)
   │
   ▼
prompt: 8 rules + the passages (only those within 0.20 of the best one)
   │
   ▼
local LLM (Ollama, qwen2.5:3b or qwen2.5:7b)
   │
   ├── model answers INFORMATION_NON_DISPONIBLE ──► fixed refusal message
   │
   ▼
citation check ──► answer + sources (file, section, date, version) + excerpts
```

Refusal is decided by the code first (distance threshold) and by the model second. The sources shown are the ones the model actually cited, after checking that the numbers exist. If it cites nothing valid, the retrieved passages are shown instead with a warning.

## Project structure

```
rag-project/
├── corpus/
│   ├── metadata.csv              one line per document (id, title, type, date, version, URL, file)
│   ├── questions_test.csv        the 15 test questions
│   └── documents/                the 10 Markdown documents
├── chunking.py                   loading + heading-aware chunking
├── indexing.py                   embeddings + ChromaDB index
├── llm.py                        client for the local Ollama server
├── query.py                      RAG pipeline (retrieval, refusal, prompt, citations)
├── evaluation.py                 LLM alone vs RAG on the test questions
├── app.py                        Streamlit interface
├── expectations.csv              optional annotations used by evaluation.py
├── evaluation_results_*.json     raw results of the evaluation runs
├── comparison_table_*.csv        tables used for the manual verdicts
├── comparison_3b_vs_7b.csv       per-question verdicts, 3B vs 7B
├── rapport/                      report (LaTeX source and PDF)
├── requirements.txt
└── README.md
```

The vector index (`chroma_db/`) is not committed: it is rebuilt with `python indexing.py`.

## Setup

You need Python 3.10 or newer and [Ollama](https://ollama.com).

1. Install the Python packages:

   ```
   pip install -r requirements.txt
   ```

2. Download the model(s):

   ```
   ollama pull qwen2.5:3b
   ollama pull qwen2.5:7b        (optional, about 4.7 GB)
   ```

   On Windows, if `ollama` is not recognized, use the full path:

   ```
   & "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" pull qwen2.5:3b
   ```

3. Make sure the Ollama server is running (open the Ollama app, or run `ollama serve`).

4. Build the vector index (the first run also downloads the embedding model, about 470 MB):

   ```
   python indexing.py
   ```

## Run

**Web interface:**

```
python -m streamlit run app.py
```

(`streamlit run app.py` works too if `streamlit` is on your PATH.)

The interface has four pages, selected in the top bar:

| Page | Content |
|---|---|
| Accueil | the chat: question box, answers, sources and retrieval details |
| Fields | the 15 corpus questions grouped by source document |
| General questions | the 15 questions with their expected answers, filterable, each testable in one click |
| Read more about us | the full text of the 10 documents, with a search box |

The bottom bar (button "Modèle & Mode") selects the model (Qwen 2.5 3B or 7B) and the mode:

- **LLM + RAG**: answer from the corpus, with sources, excerpts, distances and the refusal message when the information is missing.
- **LLM seul**: the model alone, without the corpus (with an instruction not to invent school rules).
- **Comparaison**: both answers side by side.

**Command line:**

```
python query.py "Quelle est la date limite d'inscription ?"
python query.py                      (interactive mode)
```

**Evaluation (LLM alone vs RAG):**

```
python evaluation.py --retrieval-only     retrieval only (no LLM): distances, hit rate, threshold suggestion
python evaluation.py                      full run: LLM alone and RAG on the 15 questions
python evaluation.py --skip-llm-alone     RAG only (faster)
```

It writes `evaluation_results.json` and `comparison_table.csv`; rename them after each run so the next one does not overwrite them. Automatic checks only cover refusals, sources and keywords: the answers must be read and judged manually.

## Configuration

| What | Where | Default |
|---|---|---|
| LLM model | environment variable `RAG_LLM_MODEL` (the app overrides it with its model selector) | `qwen2.5:3b` |
| Refusal threshold (cosine distance) | `DISTANCE_THRESHOLD` in `query.py` | `0.56` |
| Passages retrieved | `TOP_K` in `query.py` | `4` |
| Context margin | `CONTEXT_MARGIN` in `query.py` | `0.20` |
| Chunk size and overlap | `--max-chars`, `--overlap-chars` in `indexing.py` | 800 / 150 |
| LLM request timeout | `llm.py` | 900 s |

To evaluate with the 7B model:

```
$env:RAG_LLM_MODEL = "qwen2.5:7b"        (PowerShell)
python evaluation.py
```

Re-run `python evaluation.py --retrieval-only` to re-check the threshold every time you change the chunking or the embedding model.

## Main design choices

- **Chunking by headings**: one section is one idea, and the heading path (for example "Procédure d'inscription > Dérogation") is stored as metadata, which allows precise citations. Version lines such as "Version 2.1" are skipped because they add noise: 49 chunks became 39, and the distance of the off-topic question went from 0.549 to 0.632.
- **Embedding text**: the document title and the section are added in front of each passage before embedding, so a short chunk keeps its topic. The stored and displayed text stays the original passage.
- **Threshold on the closest passage**: valid questions have a best distance between 0.207 and 0.520; the off-topic questions tested are between 0.632 and 0.899. The threshold is 0.56.
- **Context margin**: the LLM receives the closest passage and those within 0.20 of it, which keeps useful secondary passages without adding noise.
- **No orchestration framework**: the pipeline is written by hand to keep control of the refusal logic, the citation check and the threshold calibration.

## Results (15 test questions)

RAG answers, judged manually (a correct refusal of the off-topic question Q14 counts as correct):

| | RAG 3B | RAG 7B |
|---|---|---|
| Correct | 10 | 13 |
| Partially correct | 2 (Q01, Q03) | 2 (Q01, Q03) |
| Erroneous | 2 (Q11, Q15) | 0 |
| Wrongly refused | 1 (Q10) | 0 |

LLM alone: no question receives the school-specific fact. 3B: 1 correct but generic and unsourced (Q11), 2 invented (Q04, Q07), 12 vague or "no information". 7B: 1 generic (Q11), 1 invented (Q07), 13 vague or "no information".

Retrieval: the expected document is the first result for 10 of the 14 questions that have a source, and among the 4 first results for all 14.

Off-topic questions: 6 out of 6 refused (the project question Q14 and 5 extra ones, with distances from 0.632 to 0.899).

Notes from the iterations:
- Early 7B runs wrote a garbled refusal code for Q10 (`INFO_INDISPO`, then a long uppercase token). Two prompt rules fixed it (start yes/no answers with "Oui" or "Non"; no uppercase words joined by underscores except the refusal code).
- The same change made the 3B start Q11 and Q15 with "Oui", and changed Q03 for the 7B: a prompt fix for one question can shift errors to another. An extra rule meant to fix Q03 invented a requirement and was removed.

Per-question verdicts: `comparison_3b_vs_7b.csv`. Raw runs: `evaluation_results_3b_final.json`, `evaluation_results_7b_final.json` (final prompt, LLM alone included), and the earlier 7B runs `evaluation_results_7b.json`, `evaluation_results_7b_v1.json`, `evaluation_results_7b_v2.json`.

## Troubleshooting

- **`Cannot reach Ollama` / connection refused**: the Ollama server is not running. Open the Ollama app or run `ollama serve`, and keep it open.
- **Timeout with the 7B model**: the first call loads the model (about a minute) and the 7B is slow on a CPU (two to three minutes per question on the test machine). Do not interrupt the run with Ctrl+C. The timeout is set to 900 s in `llm.py`.
- **`streamlit` is not recognized**: use `python -m streamlit run app.py`.
- **No passage retrieved / empty answers**: run `python indexing.py` to build the index.
- **Fewer than 15 questions loaded**: `corpus/questions_test.csv` has rows wrapped in one quoted cell with a trailing `;`; the loader in `evaluation.py` repairs them, and `app.py` has its own repair step.

## Known limits

- The test set is small (15 questions, one off-topic in the official file) and was also used to tune the threshold and the prompt, so the results are optimistic.
- Q01: every run omits the 30 September deadline for the dérogation request, although the passage is retrieved.
- Q03: the answer is partly off topic (the 3B mixes two aids, the 7B lists conditions as if they were documents).
- Small models can invert a yes/no answer while citing the right source (3B, Q11 and Q15): a citation proves the passage was read, not that the answer is right.
- The threshold looks only at the closest passage; a question using university vocabulary without an answer in the corpus relies on the model's own refusal.
- The expected answer of Q09 in `questions_test.csv` says "contrat de travail" while the corpus says "attestation de travail".
- No conversation memory: each question is handled alone.
