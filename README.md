# LiteratureExplorer evaluation

Black-box quality and system evaluation for the LiteratureExplorer RAG API. Credentials and endpoint URLs are intentionally not stored in code. The report follows the assignment's three required sections.

## Files

- `report.md`: report draft with current captured results and limitations.
- `data/testset.json`: 16 curated questions with types, difficulty, expected answer/abstention, reference answers, and source titles.
- `src/capture.py`: calls both API routes and caches raw responses and normalized records.
- `src/evaluate_ragas.py`: runs five Ragas metrics, caches per-metric scores, reuses successes, and retries failed metric calls on reruns.
- `src/summarize.py`: summarizes latency, statuses, source-title matches, abstentions, Ragas scores, and judge errors.
- `outputs/raw_responses.jsonl`, `outputs/evaluation_records.jsonl`, `outputs/ragas_scores.json`, `outputs/summary.json`: captured endpoint data and current evaluation outputs.
- `tests/`: offline tests for response parsing, cache behavior, summary calculation, and the test set.

The test set is purposeful rather than random or collection-wide. It includes direct factual and conceptual questions, a list question, paraphrase, cross-paper comparison/synthesis, and three expected abstentions. Review references against the uploaded paper versions before final submission.

## Metrics

For answerable cases:

- **Faithfulness** checks whether answer claims are supported by the retrieved context.
- **Answer relevancy** checks question/answer alignment, not truth.
- **Context precision** and **context recall** estimate retrieval usefulness and whether reference claims appear in retrieved contexts. Recall uses the reference answer as a proxy for reference contexts.
- **Factual correctness** compares response claims with the curated reference.

The judge is Lehmus GPT OSS 120B; answer relevancy uses the supplied Lehmus embedding model. The system itself uses Titan Text Embeddings v2 and Amazon Nova Lite v1:0. Agent/tool-use, multimodal, SQL, and text-overlap metrics are not suitable for this single-turn text RAG API. Noise sensitivity would require controlled context perturbations not exposed by the API. Ragas scores are LLM-judge estimates, not objective probabilities or human ratings.

## Setup (Windows PowerShell)

Use Python 3.11 or 3.12 for a clean environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set local values in `.env` using the assignment handout. `RAG_API_BASE_URL` should be the endpoint origin only; the collector appends `/v1/context` or `/v1/chat/completions`. `JUDGE_API_BASE_URL` should include the OpenAI-compatible `/v1` path. Never commit or share `.env`.

## Run

Offline tests:

```powershell
python -m unittest discover -s tests -v
```

Capture all 16 cases (32 requests on a clean run; retries may add requests):

```powershell
python -m src.capture --request-budget 200
```

Score the captured answerable cases and summarize:

```powershell
python -m src.evaluate_ragas --model large --workers 4
python -m src.summarize
```

`--model small` selects the smaller judge. `--workers` must be 1–4. Successful metric scores are reused individually; failed calls retry on a subsequent run. `--force` recomputes scores intentionally. Summary latency includes successful endpoint calls only.


