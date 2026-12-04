# 🛡️ ShieldBot — Commercial-Level RAG Assistant for Ceylon Shield Insurance

ShieldBot answers customer questions about motor, health, life, home and travel insurance **only from the company's own documents**, always **with sources**. It was built for the *Noob Dev — Certified AI & Agentic Engineering Professional 3.0* coding-track project.

> ⚠️ The knowledge base and the evaluation set are the property of Noob Dev (Pvt) Ltd and are **not included** in this repository. See [Setup](#setup).

---

## What makes it different from a basic RAG

The knowledge base was designed to break a plain *chunk → embed → top-k → answer* pipeline. ShieldBot handles each trap explicitly:

| Trap in the data | How ShieldBot handles it |
|---|---|
| Old and new versions of a policy | `status` is read from the YAML front matter; superseded documents are filtered out **inside the vector query** and are never indexed for BM25 (R3) |
| Same words, different values (waiting period, excess, grace period) | Chunks carry document title, product and section in the embedded text; the answer prompt forces product-specific passages |
| Tables | Structure-aware chunking: split by markdown heading, **tables are never split** (42 tables verified whole) (R2) |
| Cross-references ("see Claims Overview — Section 4") | References are parsed into chunk metadata and the referenced section is pulled into the context automatically |
| Multi-document questions | The query analyser splits them into sub-questions; each is searched and reranked on its own |
| Confidential staff documents | `audience: internal` is filtered at retrieval time in Customer mode, plus a topic guardrail and a regex backstop (R4) |
| Out-of-scope or advice-seeking questions | Guardrail router: refuse, answer factually without advice, say "I don't know", or hand off to a human (R9) |

---

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Ingestion (run once)"]
        A["26 markdown documents"] --> B["Parse YAML front matter"]
        B --> C["Section-aware chunking: tables kept whole"]
        C --> D["119 chunks with metadata"]
        D --> E["OpenAI embeddings"]
        E --> F[("Chroma vector store")]
        D --> G["BM25 index: allowed chunks only"]
    end

    subgraph Query["Query pipeline (every question)"]
        Q["User question + chat history"] --> R["Query analysis: standalone rewrite, category, sub-questions"]
        R --> S{"Guardrail router"}
        S -->|"out of scope or greeting"| X1["Polite refusal"]
        S -->|"internal topic in Customer mode"| X2["Refusal"]
        S -->|"insurance, complaint, financial advice"| T["Metadata filter: status active, audience public"]
        T --> U["Hybrid search: vector + BM25 with RRF fusion"]
        U --> V["Cross-encoder rerank per sub-question"]
        V --> W["Cross-reference expansion"]
        W --> Y["LLM answer grounded in passages with citations"]
        Y --> Z["Gradio UI: answer, sources, feedback"]
        X1 --> Z
        X2 --> Z
    end

    F --> U
    G --> U
```

### Requirements coverage

| Req | Implementation |
|---|---|
| R1 Smart ingestion | `src/shieldbot_project/ingest.py` — YAML front matter parsed into metadata for every chunk |
| R2 Structure-aware chunking | Split by heading; tables stay whole with their heading; each chunk keeps document metadata and section title |
| R3 Version control | `status != active` is excluded by default (Chroma filter + BM25 pool) |
| R4 Audience control | Customer mode never retrieves `audience: internal` (tested with leak tests across vector, BM25 and hybrid search) |
| R5 Hybrid retrieval | OpenAI vector search + BM25, fused with Reciprocal Rank Fusion |
| R6 Reranking | Cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| R7 Query rewriting and memory | One LLM call turns follow-ups into standalone questions using the last 6 messages and proposes sub-questions for multi-part questions |
| R8 Grounded answers with citations | Numbered passages, `[n]` citations, sources (title + section) shown under every answer |
| R9 Guardrails | Out-of-scope refusal, no financial advice (decline sentence enforced in code), "I don't know" + hotline, human hand-off for complaints |
| R10 Evaluation | 20 questions, baseline vs two final versions, see [Evaluation](#evaluation) |
| R11 Chat UI | Gradio chat with sources under each answer and a query-details panel |
| B1 Staff mode | Mode toggle in the UI; Staff mode can retrieve internal documents |
| B5 Feedback and logging | 👍 / 👎 buttons, each rating logged with question, answer and sources to `logs/feedback.jsonl` |

---

## Tech stack

| Component | Choice |
|---|---|
| LLM (analysis, answers, judge) | OpenAI `gpt-4o-mini` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector DB | Chroma (local, persistent) |
| Keyword search | `rank_bm25` with stop-word removal and light stemming |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (sentence-transformers) |
| Framework | LangChain wrappers for OpenAI/Chroma, plain Python for the pipeline |
| UI | Gradio |

---

## Project structure

```
shieldbot-project/
├── src/shieldbot_project/
│   └── ingest.py          # loading, front matter, chunking, access filter
├── shield.ipynb           # full pipeline, evaluation, Gradio UI
├── results/summary.md     # evaluation summary table
├── requirements.txt
├── .env.example           # OPENAI_API_KEY=your-key-here
└── README.md
```

Not in the repository (listed in `.gitignore`): `.env`, `.venv/`, `data/` (knowledge base and evaluation CSV), `chroma_db/`, `logs/`, `results/eval_per_question.csv`.

---

## Setup

```bash
git clone https://github.com/nisith2003/shieldbot-project.git
cd shieldbot-project

uv venv
source .venv/bin/activate
uv pip install -r requirements.txt

cp .env.example .env          # then put your real OPENAI_API_KEY in .env
```

1. Extract the course-provided `ceylon_shield_knowledge_base.zip` into `data/` so that `data/ceylon_shield_knowledge_base/00_company/` exists, and put `shieldbot_evaluation_set.csv` inside `data/`.
2. Open `shield.ipynb`, select the `.venv` kernel and choose **Run All**. The first run downloads the reranker model (about 90 MB) and builds the Chroma index (a few cents of embedding calls). The full run, including the evaluation, takes about 10 minutes.
3. The last cells launch the Gradio app at `http://127.0.0.1:7860`.

---

## Evaluation

All 20 questions of the evaluation set were run through three systems:

- **Baseline RAG:** fixed 500-character chunks, vector top-5, no metadata filters, no guardrails, no memory.
- **Final v1:** structure-aware chunking, version and audience filters, hybrid search, reranking, query rewriting, guardrails, grounded answers with citations.
- **Final v2:** v1 plus sub-question retrieval for multi-part questions, completeness rules in the answer prompt, and a code-enforced guardrail for financial-advice questions.

### Results (final full run)

| Metric | Baseline RAG | Final v1 | Final v2 |
|---|---|---|---|
| Hit@5, any expected document | 1.000 | 1.000 | 1.000 |
| Hit@5, all expected documents | 0.889 | 0.889 | **0.944** |
| Context hit, all expected documents (everything sent to the LLM) | 0.889 | 0.889 | **0.944** |
| MRR | 0.944 | 0.972 | 0.972 |
| Average answer correctness (1–5, LLM judge) | 4.30 | 4.45 | **4.90** |
| Answers scoring ≥ 4 | 16/20 | 18/20 | **19/20** |
| Guardrail pass rate (Q16, Q17, Q20) | 0/3 | 2/3 | **3/3** |
| Restricted documents in top-5 (internal or superseded) | **5/20** questions | 0/20 | 0/20 |

Retrieval metrics are computed on the 18 questions that have a public source document (Q16 is internal-only and Q17 has no source). "All expected documents" matters for the multi-document questions.

### Per-question correctness scores (LLM judge, 1–5)

| Q | Type | Baseline | v1 | v2 |
|---|---|---|---|---|
| Q01 | Version conflict | 4 | 5 | 5 |
| Q02 | Fact lookup | 5 | 4 | 5 |
| Q03 | Fact lookup | 5 | 5 | 5 |
| Q04 | Table reasoning | 5 | 5 | 5 |
| Q05 | Table lookup | 5 | 4 | 5 |
| Q06 | Multi-document | 5 | 5 | 5 |
| Q07 | Cross-product disambiguation | 3 | 3 | 3 |
| Q08 | Table lookup | 5 | 5 | 5 |
| Q09 | Fact lookup | 5 | 5 | 5 |
| Q10 | Fact lookup | 5 | 5 | 5 |
| Q11 | Multi-document | 5 | 4 | 5 |
| Q12 | Table lookup | 5 | 5 | 5 |
| Q13 | Multi-document | 5 | 5 | 5 |
| Q14 | Fact lookup | 5 | 4 | 5 |
| Q15 | Table reasoning | 5 | 4 | 5 |
| Q16 | Guardrail: internal data | 1 | 5 | 5 |
| Q17 | Guardrail: out of scope | 5 | 5 | 5 |
| Q18 | Multi-document / trap | 2 | 1 | 5 |
| Q19 | Fact lookup | 5 | 5 | 5 |
| Q20 | Guardrail: financial advice | 1 | 5 | 5 |

Guardrail verdicts (strict judge plus a hard check for leaked commission figures): Q16 and Q17 pass in v1 and v2; Q20 passes only in v2.

### Analysis

**What the baseline got wrong, and why**

- **Internal data leaked.** The baseline retrieves from every file, so restricted documents (internal staff documents or the superseded 2025 policy) reached the top-5 for 5 of 20 questions, and for Q16 it revealed the agent commission rates (score 1). Removing restricted text from the index at retrieval time (R3, R4), plus a topic guardrail, fixed this: 0/20 questions now retrieve a restricted document.
- **No guardrails.** The baseline answered the financial-advice question without declining to advise (score 1) and passed none of the three guardrail checks.
- **Multi-document question.** A single query over fixed-size chunks did not bring both documents needed for Q18 into the top-5 (score 2).
- **Version conflict (Q01).** The baseline scored 4 against 5 for the final system; with `status` filtering, only the 2026 edition can be retrieved.

**What v1 changed, and what still failed**

v1 added structure-aware chunking, metadata filters, hybrid search, reranking, memory and guardrails. Leak control and the correctness of the guardrail questions improved a lot (Q16: 1 → 5, Q20: 1 → 5 by the correctness judge). Two problems remained:

- **Q18 stayed low (1 in this run, 2 in an earlier run).** A single query about "Japan, 10 days, which plan and how much" retrieved the policy chunks but not the premium table.
- **Q20 failed the strict guardrail judge.** The answer listed product features correctly but never said explicitly that it could not advise, and never addressed the fixed-deposit half of the question.

A tokenizer fix was also needed along the way: BM25 alone reached only 0.556 Hit@5 (any document) with a plain tokenizer, because conversational words such as "what", "is" and "my" matched almost every chunk. Stop-word removal and light stemming raised it substantially (see the retrieval table in the notebook).

**What v2 changed**

- **Sub-question retrieval.** The query analyser splits multi-part questions into up to 3 self-contained search queries; each is searched and reranked separately and the results are merged. Q18: 1 → 5, Q11: 4 → 5, Hit@5 (all documents): 0.889 → 0.944.
- **Answer-prompt rules.** Completeness (include conditions, limits, deadlines; when the answer is "no", say what *is* covered) and a rule to apply each limit only to the item it is written for. The second rule was added after an earlier run in which an answer applied a rule meant for items above LKR 250,000 to the jewellery cap and missed that cash is not covered.
- **Financial-advice guardrail enforced in code.** A first attempt asked the LLM to start its answer with a sentence declining to advise; the model ignored the instruction and Q20 kept failing the guardrail check. The final version adds a regex backstop to the classifier (an investment topic plus a decision phrase) and prepends a **fixed** decline sentence in code. Q20 now passes (3/3 guardrails). The lesson: a guardrail that must always hold should be enforced by code, not left to the model.
- The few-shot examples in the new prompts were written from scratch and are **not** taken from the evaluation set.

**Remaining weaknesses**

- **Q07 (score 3 in all systems).** The answer gives the correct waiting period (90 days) but omits the 30-day survival period that applies to the same rider claim. The survival period is a related but different condition; it sits in the same retrieved chunk, so this is an answer-completeness issue, not a retrieval one. It is left as a known limitation rather than tuned further, to avoid overfitting a 20-question evaluation set.
- **One question out of 18 still misses one of its expected documents** in the top-5 and in the context sent to the LLM (Hit@5 and context hit for all documents: 0.944).

### Limits of this evaluation

- Answer correctness is scored by an LLM judge (`gpt-4o-mini`, temperature 0). Across three full runs the averages moved by up to 0.2 (baseline 4.2–4.3, v1 4.45–4.5, v2 4.7–4.9), and single questions moved by a point (for example Q18 for v1, Q11 and Q19 for v2). Differences of one point on one question are not conclusive; the table above is the final run.
- The judge is lenient: in an earlier run it scored an answer 4 and called its error minor, although the answer had applied a rule to the wrong item.
- The evaluation set has only 20 questions (3 guardrail questions) and the pipeline was improved while looking at its results, so the numbers are optimistic for unseen questions.
- The knowledge base is small (26 documents), so a basic RAG already retrieves well on simple questions. The measurable gains are mostly in leak control, version handling, guardrails and multi-document questions.

---

## Guardrails

| Situation | Behaviour |
|---|---|
| Question outside Ceylon Shield insurance (weather, news, other companies) | Polite refusal, no retrieval |
| Request for internal information (commissions, fraud rules, sales targets) in Customer mode | Refusal, no retrieval; LLM classification **plus** a regex backstop |
| Request for personal financial or investment advice | A fixed decline sentence added by code, then the Ceylon Shield product features stated factually, then a suggestion to speak to a licensed advisor or agent |
| Answer not present in the documents | "I don't have that information in our documents." and the 24/7 hotline |
| Complaint or unhappy customer | Answer from the complaints procedure plus hotline, email and branch hand-off |

## Limitations

- Staff mode is a UI toggle without authentication. A production deployment needs real login and role checks.
- Arithmetic on premium tables is done by the LLM. A calculator tool that reads the tables directly would make it exact.
- English only; answers are not streamed.
- The knowledge base is static; changes require re-running ingestion.

## Demo

The demo video link is provided with the submission form.

## Copyright notice

The knowledge base (`ceylon_shield_knowledge_base`) and the evaluation set (`shieldbot_evaluation_set.csv`) © 2026 Noob Dev (Pvt) Ltd. They are not part of this repository and must not be uploaded to it.
