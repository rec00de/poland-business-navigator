# Poland Business Navigator

> **🚧 Work in progress.** This is an early v0. Most commands are not implemented yet, and nothing here is ready to use.

A command-line tool that turns a description of your business situation in Poland into a **cited first-pass report** on the obligations that apply to you: registration, tax, social insurance (ZUS) and employment.

Every statement in the report points to the exact article of Polish law or official guidance it comes from, and has a confidence label: `verified`, `supported`, `uncertain` or `needs professional review`. Language models fill in detail. A hand-written catalog of obligations decides which obligations are in scope.

**This is not legal or tax advice.** Each report ends with a list of open questions to take to a Polish lawyer or accountant.

## Scope of v0

- **Scenario:** IT and software services only.
- **Who it's for:**
  - EU/EEA people and companies
  - founders from outside the EU
  - foreign companies choosing a legal form in Poland
- **Sources:** a hand-picked set of Polish acts (fetched through the Sejm ELI API) and biznes.gov.pl pages, stored in a local SQLite file.
- **Models:** hosted models called through [OpenRouter](https://openrouter.ai), restricted to providers with zero data retention. A different model family checks every claim the drafting model writes.

## Status

| Area | State |
| --- | --- |
| Repo layout, settings, CLI skeleton | ✅ Done |
| `LLMClient`: roles, structured output, SQLite call log | ✅ Done |
| FactSheet schema, rules engine, 8 eval cases | ✅ Done |
| Corpus ingestion: 7 acts from the Sejm ELI API, PDF parser, chunks, `navigator show` | ✅ Done |
| Polish lemmas, embeddings, cross-references | ⏳ Planned |
| Obligation catalog (6 reviewed cards of 15–20) | 🔨 In progress |
| Pipeline: intake, follow-up questions, confirm, applicable obligations (`navigator run`) | ✅ Done |
| Pipeline: plan → pinned law passages → draft claims with exact quotes → written report | ✅ Done |
| Verification: number guard, support and applicability checks, confidence labels | ⏳ Planned |
| Evaluation: intake scoring on 8 cases (`navigator eval`) | ✅ Done |
| Evaluation of later stages, CI | ⏳ Planned |

## Getting started

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env          # then set OPENROUTER_API_KEY
uv run pytest                 # tests run offline, no key needed
uv run navigator ingest       # download and parse the acts into corpus.sqlite (no key needed)
uv run navigator show vat "art. 113 ust. 1"   # print one provision in Polish
uv run navigator ping         # one live call through OpenRouter (a fraction of a cent)
uv run navigator run          # describe your situation; get a cited first-pass report (about $0.15–0.20)
uv run navigator eval         # score intake on the 8 eval cases (about $0.15)
```

## Project layout

```text
navigator/      Python package: CLI, LLM client, pipeline steps, retrieval, ingestion
data/pl/        Polish source manifests, obligation catalog, scenarios, disclaimers
prompts/        versioned prompt files
evals/          eval cases, recorded responses, results
tests/          unit tests
docs/           design documents
```

## Privacy

Your description is sent to model providers through OpenRouter, so the tool asks only for categories such as citizenship, residence status and city, never names or ID numbers. Every request requires zero-data-retention routing. Run data stays on your machine, in `runs.sqlite`.
