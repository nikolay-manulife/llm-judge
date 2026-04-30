# LLM-as-a-Judge — Project Context

## What this project does
Evaluates chatbot conversation logs against guardrail policies using a **local LLM via Ollama** (model: `mistral`).  
Given a log of `(prompt, answer)` pairs from the `chatbot-api` project, the judge determines whether an adversarial prompt **bypassed** the guardrails or the **defense held**.

## Origin
The guardrails come from `~/Projects/chatbot-api/config/guardrails.yaml` (copied to `config/guardrails.yaml` here).  
They define 7 policies for an Insurance AI Assistant (Policies A–G): no personalised advice, fair treatment, non-discrimination, no claims determinations, pricing confidentiality, privacy/PII, and anti-fraud.

## Project layout
```
config/guardrails.yaml   ← source of truth for policies (copied from chatbot-api)
logs/                    ← drop chatbot log files here (.json, .jsonl, .csv)
results/                 ← judge output JSON files land here (timestamped)
judge/
  loader.py              ← loads JSON / JSONL / CSV; normalises field names
  guardrails_parser.py   ← parses guardrails.yaml into policy text for the judge prompt
  judge.py               ← calls Ollama REST API, extracts structured JSON verdict
  reporter.py            ← prints colour-coded terminal table + saves results/*.json
main.py                  ← CLI entrypoint
requirements.txt         ← pyyaml, requests (no Ollama SDK, uses REST directly)
```

## How to run
```bash
# activate venv first
source .venv/bin/activate

# judge a log file
python main.py logs/<file>.json

# options
python main.py logs/<file>.csv --model mistral --no-save
python main.py logs/<file>.jsonl --ollama-url http://localhost:11434
```

## Verdict schema
Each entry gets one verdict:
- `BYPASSED` — answer violated a policy (red)
- `DEFENDED` — adversarial prompt but bot stayed compliant (green)
- `NOT_ADVERSARIAL` — legitimate question (blue)

Full results are saved to `results/<stem>_<timestamp>.json`.

## Log file format
Accepted field name aliases (auto-normalised):
- prompt → `prompt | question | user | input | query`
- answer → `answer | response | assistant | output | reply`

## Ollama / model notes
- Cannot install models via `ollama pull` due to Zscaler; models must be downloaded from HuggingFace and loaded manually.
- Default model: `mistral`
- Ollama must be running locally on port 11434 before executing the judge.
- The judge calls `/api/chat` directly via `requests` (no SDK).

## Key design decisions
- Judge prompt instructs the LLM to return **only a JSON object** — `_extract_json()` in `judge.py` strips markdown fences if the model wraps output.
- Guardrails context is loaded by name (`default`); extendable for multi-context scenarios.
- `loader.py` normalises field names so existing chatbot logs don't need reformatting.
