# Poland Business Navigator — v0 Design (OpenRouter)

Dec 7, 2026 · @Bartek

v0 is a CLI that turns one IT-services situation into a cited first-pass report, using hosted models through OpenRouter and no local model.

## Scope and principles

v0 proves the whole loop on one scenario: facts in, cited and labelled report out, measured against 8 eval cases. Every model call goes through OpenRouter. No local model, no web UI and no automation beyond what the loop needs.

### In v0

- **Scenario:** IT / software services only, for all three user profiles (EU/EEA, non-EU founder, foreign company choosing a form).
- **Interface:** a Python CLI. `navigator run` interviews the user and writes a Markdown report plus a JSON trace.
- **Knowledge:** a hand-picked corpus of acts and biznes.gov.pl pages, chunked by article, in one SQLite file.
- **Obligation catalog:** 15–20 YAML cards for IT services. They are the coverage backbone.
- **Steps:** intake, classify, plan, draft, verify, write.
- **Evals:** 8 IT cases, run from the CLI and in CI.

### Deferred

| Item | Why it waits | Add it when |
| --- | --- | --- |
| basal or another local verifier | Needs labelled data that v0 will produce | About 500 labelled verifier pairs exist |
| Skeptic step | Evals will show what is actually missed | Coverage plateaus below target |
| E-commerce and café scenarios | Café also needs local alcohol law | IT cases pass their gates |
| Automated change detection | Manual re-ingestion is enough for one person | The corpus is used by others |
| Web UI | The CLI is enough to test the logic | The report format is stable |
| Polish report output | The source quotes are already Polish | Users ask for it |

### Principles

1. **The catalog and the FactSheet carry correctness; the models fill in detail.** A model never decides which obligations exist.
2. **Every fixed-option decision is its own call** with a closed option list and structured output, behind a `DecisionModel` interface. Swapping in basal later means writing one adapter.
3. **The verifier is a different model family from the drafter.** A model checking its own text tends to agree with it.
4. **When unsure, go down a label, never up.** v0 has no calibrated probabilities, so its rules are conservative.
5. **Log every decision call** (input, output, model, prompt version). That log becomes the training and calibration set for later.

## Architecture

v0 is a straight pipeline of seven steps with one human checkpoint and one bounded retry. Each step is a plain Python function that reads and writes a shared Pydantic `RunState`.

&#91;embedded content: v0 pipeline · 7 steps, 1 human checkpoint, 1 retry loop\]

The dashed line is the only loop: a claim that fails verification goes back to drafting once, then is downgraded or dropped.

| Step | Role | Output | Must not |
| --- | --- | --- | --- |
| 1 Intake | `writer` | `FactSheet` with each field `known`, `unknown` or `declined` | Answer any legal question |
| 2 Confirm | User | Edited, approved FactSheet | — |
| 3 Classify | rules first, `classifier` for free text | Profile, scenario, applicable cards (`applies`, `does_not_apply`, `depends_on_missing_fact`) | Use a model where a rule decides |
| 4 Plan | Code | Research tasks grouped into sections | Add obligations outside the catalog |
| 5 Draft | `writer` | Atomic claims with `chunk_id` and exact `quote` | Cite a passage it was not given |
| 6 Verify | Code + `checker` | A verdict per claim | Judge whether the law is wise or current |
| 7 Write | `writer`, then `checker` | Report with claim ids per sentence and a label per claim | Add a fact that is not a claim |

A `depends_on_missing_fact` result returns to the user as a follow-up question during the run. If the user cannot answer, it goes to the open-questions list.

## Models through OpenRouter

Every step names a **role**, not a model. A config file maps roles to OpenRouter model ids, so you can compare models per role without touching code. Pin exact model versions in the config, and record the model id in every log row.

| Role | Steps | What it needs | Starting choice |
| --- | --- | --- | --- |
| `writer` | Intake, section drafting, final report | Strong reasoning and writing, good Polish reading | A frontier Claude model |
| `checker` | Verifier, applicability check, sentence check | Different family from `writer`; reliable structured output | A frontier GPT or Gemini model |
| `classifier` | Profile, scenario, catalog applicability | Cheap, fast, structured output | A small model from the `checker` family |
| `utility` | Query rewriting, translation for display, cross-reference leftovers | Cheap | A small, fast model |

### Request settings for every call

- **Structured outputs.** OpenRouter accepts `response_format` with `type: json_schema` and a strict schema, but only some models support it. Set `require_parameters: true` in the provider preferences, so requests are only routed to endpoints that support the schema. Each decision call returns `{"label": <enum>, "reason": <string>}`, plus `"quote"` for the verifier.
- **Privacy routing.** Send `provider: {"data_collection": "deny", "zdr": true}` on every request. `data_collection: deny` filters out providers that may store or train on prompts. `zdr` is stricter: it restricts routing to Zero Data Retention endpoints. If a chosen model has no ZDR endpoint, the call fails, and that is the intended behaviour.
- **Temperature 0** for all decision calls, and a fixed seed where the provider supports one.
- **Retries:** one retry on schema-validation failure, then mark the decision `error`, which the confidence rules treat as `uncertain`.

### Citations without a provider citations feature

Through OpenRouter you cannot rely on one provider's built-in citations. Do it yourself: the drafter returns each claim with `chunk_id` and an exact `quote` copied from that chunk. Code then checks that the quote is a substring of the chunk text, after whitespace normalisation. A quote that is not found rejects the claim before any model checks it. This check is free and deterministic, and it catches most invented citations.

### Cost control

- Log tokens and cost for every call; print the total per report.
- Put the stable part of each prompt first (instructions, then passages, then the claim) so providers that cache prompt prefixes can reuse it.
- Set a hard spend limit on the OpenRouter key used for evals.

## Data model

Everything lives in two SQLite files: `corpus.sqlite` (shared knowledge, rebuildable) and `runs.sqlite` (the user's runs, local and deletable). FTS5 gives full-text search and the `sqlite-vec` extension gives vector search, so there is no server to run.

### corpus.sqlite

| Table | Key fields |
| --- | --- |
| `source` | id, kind (`statute`, `regulation`, `guidance`, `interpretation`), authority\_rank (1 = statute … 4 = interpretation), title, url, eli\_id |
| `source_version` | id, source\_id, retrieved\_at, content\_hash, valid\_from, valid\_to, consolidated, status (`active`, `superseded`) |
| `chunk` | id, version\_id, unit\_path (`art. 22 ust. 1`), heading\_path, text\_pl, text\_en (machine translation), lemmas (for FTS) |
| `chunk_fts` | FTS5 virtual table over lemmas |
| `chunk_vec` | `sqlite-vec` virtual table, one embedding per chunk |
| `xref` | from\_chunk\_id, to\_eli\_id, to\_unit\_path, kind (`defined_in`, `applies_mutatis_mutandis`, `subject_to`) |

The obligation catalog and scenarios stay as YAML in the repo and are loaded at start. They do not need tables in v0.

### runs.sqlite

| Table | Key fields |
| --- | --- |
| `run` | id, created\_at, as\_of\_date, corpus\_hash, catalog\_git\_sha, config (role → model ids), total\_cost\_usd |
| `fact` | run\_id, key, value, status (`known`, `unknown`, `declined`), confirmed\_by\_user |
| `decision` | id, run\_id, kind (`profile`, `scenario`, `applies`, `verify`, `applicability`, `sentence_check`), input\_json, label, reason, quote, model, prompt\_version, latency\_ms, cost\_usd |
| `claim` | id, run\_id, obligation\_id, section, text\_en, claim\_type, chunk\_ids, quotes, attempt, final\_label |
| `report` | run\_id, markdown, claim\_ids\_in\_order, disclaimer\_version |
| `human_label` | decision\_id, label, note, labelled\_at |

**The `decision` table is the most important table for later.** Every fixed-option call writes one row with its full input. Your Polish labels in `human_label` turn it into a training and calibration set for basal. Export with `navigator export-pairs --kind verify`.

## Ingestion

Ingestion in v0 is a command you run by hand: `navigator ingest`. It reads YAML manifests, fetches each source, parses it into articles, and rebuilds `corpus.sqlite`. Re-run it when you hear of a change; there is no scheduler yet.

### Corpus for IT services

One manifest per source. Start with:

- **Acts (through the Sejm ELI API, consolidated texts):** commercial companies code (KSH); entrepreneurs act (Prawo przedsiębiorców); the act on foreign entrepreneurs' activity (branches); VAT act; CIT act; PIT act; social insurance system act; the act governing employment of foreigners; the double tax treaties for the profiles in your eval cases (for example Germany, US, India).
- **Guidance:** biznes.gov.pl pages on registering a company, CEIDG for foreigners, employing staff, and VAT registration; ZUS pages on registering as a contribution payer.
- **Interpretations:** none in v0. Add EUREKA once the base works.

Prefer HTML text from the ELI API; fall back to PDF only where HTML is missing. Check biznes.gov.pl's reuse terms before you commit fetched pages to the repo; until then keep them in the local corpus only.

### Parsing and chunking

- **Structure parser:** regex over the article hierarchy `Art. → ust. → pkt → lit.`, handling `Art. 22a`, superscripts normalised to `15^1`, and repealed units marked `(uchylony)`.
- **Chunk unit:** one article; split by paragraph (ustęp) when an article is longer than about 800 tokens, with the article number and heading prepended.
- **Keep enumerations with their lead-in sentence**, so a point (pkt) never appears without the sentence that introduces it.
- **Golden-file tests:** for each act, a checked-in sample of expected chunks. Parsers break quietly when a publisher changes layout.

### Enrichment

- **Lemmas** with spaCy's Polish model, stored for FTS5.
- **Embeddings** with BGE-M3, computed locally with sentence-transformers. It handles Polish and English and needs no API call.
- **Cross-references** by regex plus an alias table of act short names. Unresolved ones are logged, not sent to a model, in v0.
- **English display text** through the `utility` role, cached by content hash, and labelled as machine translation.

### Change tracking (minimal)

Store `content_hash` per source version. `navigator ingest --diff` prints which `unit_path`s changed since the last build, and which catalog cards and eval cases cite them. That is enough until the corpus is shared.

## Retrieval

Each obligation card names its legal basis, so retrieval starts by fetching those articles directly. Search only adds context the card does not list.

1. **Pinned articles.** Fetch every `unit_path` in the card's `legal_basis` from the active source version. These are always passed to the drafter.
2. **Hybrid search.** The `utility` role rewrites the research task into 2 Polish queries in statutory wording, plus the English original. Run FTS5 over lemmas (BM25) and `sqlite-vec` over embeddings separately, then merge with reciprocal rank fusion. Keep the top 6.
3. **Cross-references, one hop.** For each pinned or retrieved chunk, add the chunks it points to through `defined_in` and `applies_mutatis_mutandis`.
4. **Order by authority.** Statutes first, then regulations, then guidance, so the drafter sees the binding text before the explanation.

The drafter receives at most about 10 passages, each with its `chunk_id`, act title, `unit_path` and version date.

**Measure it from day one.** Each card is a gold query whose answers are its `legal_basis` articles. `navigator eval retrieval` reports recall@6 for search alone (without the pinned step). That tells you whether search finds what the catalog would have, which matters most for the obligations the catalog does not yet cover.

Leave out a reranker in v0. Add a local cross-encoder only if recall is fine but the drafter keeps using the wrong passages.

## Verification

Without calibrated probabilities, v0 verifies with **cheap deterministic checks first, then three separate model checks, and conservative rules on top**. A claim reaches the report only after all of them run, and its label comes from a fixed function in code.

### Checks in order

| # | Check | Runs on | Question | Fail → |
| --- | --- | --- | --- | --- |
| 1 | Quote check | Code | Is each `quote` an exact substring of its chunk? | Reject, regenerate once |
| 2 | Number guard | Code | Does every number, amount, date and article reference in the claim appear in a cited chunk? | Reject, regenerate once |
| 3 | Support | `checker` | Does the passage support the claim? `supported / partial / not_mentioned / contradicted` | See rules below |
| 4 | Applicability | `checker` | Given the user's facts, does this claim apply to them? `applies / does_not_apply / unclear` | `does_not_apply` → drop; `unclear` → `needs professional review` |
| 5 | Sentence check | `checker` | After writing: does each report sentence faithfully state the claims it cites? `faithful / adds_or_changes / drops_condition` | Rewrite the sentence once; then fall back to the claim text verbatim |

The drafter must output **atomic claims**: one requirement, number, deadline or condition each. Checks 1, 2 and 3 only work well on short claims.

### Support prompt (check 3)

```text
You check whether a Polish legal passage supports a claim.
Judge only from the passage. Do not use outside knowledge.

PASSAGE: {act_title}, {unit_path}, in force from {valid_from}
{passage_pl}

CLAIM: {claim_en}

Answer with one label:
- supported: the passage states the whole claim, including its conditions
- partial: the passage states part of it, or the claim omits or adds a condition
- not_mentioned: the passage does not address the claim
- contradicted: the passage says something incompatible with the claim
Also return the shortest exact quote from the passage that justifies your label.
```

The answer comes back as JSON through structured outputs: `label`, `quote`, `reason`. The `quote` goes through the same substring check as check 1.

### Decision rules

- **Accept** only when every cited passage is `supported` or `not_mentioned`, at least one is `supported`, and none is `contradicted`.
- **`contradicted` anywhere** → regenerate the claim once, telling the drafter which passage contradicts it. A second `contradicted` drops the claim.
- **`partial`** → no regeneration; the claim stays with the label `uncertain`.
- **All `not_mentioned`** → drop the claim and add its obligation to the open questions.
- **Optional order check** for claims headed for `verified`: run check 3 a second time with the labels listed in reverse order. If the two runs disagree, the claim becomes `uncertain`. This doubles the cost of check 3, so turn it on per config.

### Confidence labels (a function in code)

| Label | All of these hold |
| --- | --- |
| verified | Accepted; applies to the user; at least one supporting passage is a statute or regulation; source version active on the as-of date; sentence check `faithful` |
| supported | Same, but the only support is official guidance |
| uncertain | A `partial` support, a disagreement between runs, or any check that ended in `error` |
| needs professional review | Applicability `unclear`; or the card is flagged `always_review` (for example permanent-establishment risk, residence and work permits); or the claim depends on an `unknown` fact |

The writer may use "must" or "is required" only for `verified` claims. A code check flags any mismatch between modal verbs and labels.

### Labelling as you go

`navigator label` shows you, one at a time, decisions sampled from recent runs: the passage, the claim, the model's label. You type the correct label. Sample in proportion: 50% from `partial`, `contradicted` and disagreements, 50% at random. A few minutes a day gives you hundreds of real labelled pairs by the end of v0. Those pairs become the basal training and calibration set, and in the meantime they measure how often the `checker` model is wrong.

## Evaluation

v0 is done when 8 IT-services cases pass their gates twice in a row. The number that matters most is the **false confidence rate**: wrong claims labelled `verified` or `supported`.

### Eval cases

Each case is a YAML file: the user's description, the expected FactSheet, gold obligation ids, must-cover points (each with its gold article), and must-not statements. You write the expected content from the sources when you build each case.

| ID | Profile | Situation | Must cover | Must not / special check |
| --- | --- | --- | --- | --- |
| IT-01 | EU company | German GmbH hires 2 developers in Kraków, no office | Registering as a foreign employer with ZUS; PIT withholding; permanent-establishment risk; employer-of-record alternative | Must not say no Polish registration is needed |
| IT-02 | EU citizen | Freelance developer relocating to Wrocław | CEIDG registration; choice of income tax form; ZUS contributions; VAT registration and exemption threshold | — |
| IT-03 | Non-EU person | Indian founder, software house in Warsaw | sp. z o.o. as the available form; KRS registration; CIT; residence and work basis for the managing director | Must not recommend a sole proprietorship |
| IT-04 | Non-EU company | US company weighing subsidiary vs branch vs no presence for 5 staff | Trade-offs of the three forms; branch registration and its conditions; PE risk | — |
| IT-05 | Non-EU person | Ukrainian developer with temporary residence wants to freelance | Eligibility for CEIDG depends on residence basis | Must be `needs professional review` |
| IT-06 | EU company | Cross-border B2B software services, no staff in Poland | No Polish entity needed; B2B VAT reverse charge; PE stays low | Must not invent a registration duty |
| IT-07 | Non-EU company | Wants to hire non-EU developers in Poland | Employer entity needed; work permit procedure; realistic timeline | — |
| IT-08 | EU person | sp. z o.o. vs simple joint-stock company (P.S.A.) for a startup | Capital rules; registration; trade-offs for equity incentives | — |

### Metrics and v0 gates

| Metric | How it is measured | Gate |
| --- | --- | --- |
| Obligation coverage | Applicable gold obligations with at least one accepted claim | ≥ 80% |
| Must-not violations | String and rubric match against the report | 0 |
| Uncited sentences | Report sentences without a claim id | 0 |
| Quote validity | Quotes found verbatim in their chunks | 100% |
| False confidence rate | `verified` and `supported` claims you mark wrong in a review of each eval report | ≤ 5% |
| Checker agreement | `checker` labels matching your `human_label`s | Track; aim ≥ 90% |
| Retrieval recall@6 | Gold articles found by search alone | ≥ 80% |
| Cost per report | Sum of logged call costs | Track |
| Latency | Wall time per report | Track |

Must-cover points are judged by the `writer` role with a rubric (point present, partly present, absent). Spot-check 20% of these judgements yourself, because the judge is a model too.

### CI

- **Every pull request (GitHub Actions, no API key):** unit tests, parser golden files, the confidence-label function, quote and number guards, and the eight cases replayed from recorded model responses (`vcrpy` cassettes). This tests the plumbing deterministically and for free.
- **On demand (label `run-evals`) and weekly:** the eight cases with live OpenRouter calls, using a key with a hard spend limit. Results go to `evals/results/<date>.json` and a summary comment on the pull request.
- **Fail the build on:** any must-not violation, any uncited sentence, any invalid quote, or coverage dropping more than 5 points against `main`.

## Tech stack and repo structure

The stack is plain Python, two SQLite files and an OpenRouter key. There is no Docker, no web server and no orchestration framework in v0.

| Layer | Choice |
| --- | --- |
| Language, packaging | Python 3.12, `uv` |
| CLI | Typer, with Rich for the interview and progress output |
| Schemas | Pydantic v2 for FactSheet, Claim, Decision, Report; the same models generate the JSON schemas sent as `response_format` |
| LLM client | OpenAI-compatible SDK pointed at OpenRouter, wrapped in `LLMClient` (roles, retries, logging, cost) |
| Pipeline | Plain Python functions called in order; the fact-confirmation step is an interactive prompt |
| Storage | SQLite with FTS5 and `sqlite-vec` |
| Embeddings | BGE-M3 through sentence-transformers, local |
| Polish NLP | spaCy Polish model for lemmas and name redaction |
| Fetching, parsing | `httpx`, `selectolax`, PyMuPDF for PDF fallback |
| Tracing | JSON trace per run in `runs/`, plus the `decision` table; add Arize Phoenix later if needed |
| Tests and evals | pytest, `vcrpy` cassettes |
| CI | GitHub Actions |

### Repo layout

```text
navigator/
├── navigator/
│   ├── cli.py                 # run, ingest, eval, label, export-pairs
│   ├── config.py              # roles → OpenRouter model ids, provider settings
│   ├── schemas.py             # FactSheet, Claim, Decision, Report
│   ├── llm.py                 # LLMClient over OpenRouter
│   ├── decisions.py           # DecisionModel interface + OpenRouter implementation
│   ├── pipeline/
│   │   ├── intake.py
│   │   ├── classify.py
│   │   ├── plan.py
│   │   ├── draft.py
│   │   ├── verify.py          # guards, checks, decision rules
│   │   ├── confidence.py      # label function
│   │   └── write.py
│   ├── retrieval.py
│   ├── rules.py               # catalog conditions over the FactSheet
│   └── ingest/                # fetchers, Polish act parser, chunker, enrich
├── data/pl/
│   ├── sources/               # one YAML manifest per source
│   ├── aliases.yaml           # act short names → ELI ids
│   ├── catalog/               # obligation cards
│   ├── scenarios/it_services.yaml
│   └── disclaimers/
├── prompts/                   # versioned prompt files
├── evals/
│   ├── cases/                 # IT-01.yaml … IT-08.yaml
│   ├── cassettes/
│   └── results/
├── tests/                     # unit tests + parser golden files
├── docs/                      # architecture.md, PRIVACY.md, ADDING_A_CARD.md
└── pyproject.toml
```

The `data/pl/` folder keeps every Polish-specific file in one place. That makes the later split into a country-pack structure a move, not a rewrite.

### Obligation card format

```yaml
id: pl.zus.foreign_employer_registration
title: Register as a contribution payer with ZUS
section: zus_employment
scenarios: [it_services]
applies_when:
  all:
    - fact: employees_in_poland
      gt: 0
    - fact: polish_entity
      eq: none
legal_basis:
  - eli: DU/<year>/<position>
    unit: art. <n> ust. <n>
authority: ZUS
flags: [always_review]
reviewed_on: <date>
```

## Milestones

v0 takes about 8 part-time weeks. The corpus and catalog come first, because every later stage is measured against them.

&#91;embedded content: v0 roadmap · 4 stages, about 8 weeks part-time\]

1. **Corpus and catalog (weeks 1–2).** Write the FactSheet schema for IT services first; it is the contract between intake, rules, cards and evals. Ingest the IT acts with golden-file tests. Write 15–20 obligation cards with their legal basis.
2. **Thin pipeline (weeks 3–4).** Intake, confirm, classify, plan, draft and write, with only the quote check as verification. Write the 8 eval cases while the pipeline is still simple.
3. **Verification (weeks 5–6).** Number guard, support and applicability checks, sentence check, the confidence function, and `navigator label`. Start labelling a few minutes a day.
4. **Harden (weeks 7–8).** Cassette-based CI, live eval runs on demand, redaction and PRIVACY.md. Re-read your own labels from week 5 and fix the labelling guidelines where you disagree with yourself.

**After v0,** let the eval results choose the next step. If the `checker` disagrees with your labels often, the local verifier (basal) is next, trained and calibrated on the labelled `decision` rows. If coverage is the weak point, the skeptic step is next. If both are fine, add the e-commerce scenario.

## Safeguards

Even a v0 that only you run should behave like the released tool: modest, dated and explicit about what it did not check. Building this in now avoids retrofitting it later.

### Disclaimers

- **Before intake:** the CLI prints that the tool is a navigator and first-pass analysis, not legal or tax advice, and asks the user to confirm. It also says that the description is sent to model providers through OpenRouter.
- **Top of every report:** as-of date, corpus build date, assumed profile and scenario, and a one-sentence disclaimer.
- **Per section:** "What this section did not check", filled from out-of-scope or unresolved catalog cards.
- **End of every report:** the list of open questions for a Polish lawyer or accountant. Treat a report with no open questions as a bug.

### Privacy through OpenRouter

The user's description passes through OpenRouter and then a model provider, so v0 is built to send as little as possible:

- **Minimal intake:** ask for categories (citizenship, residence status, city), never names, ID numbers or addresses. The FactSheet schema has no fields for them.
- **Redaction before every call:** regex for PESEL, NIP, emails and phone numbers, plus spaCy name detection. The CLI shows the redacted text before the first call.
- **Routing restrictions on every request:** `data_collection: "deny"` and `zdr: true`, set in `config.py` so no call can skip them.
- **Local storage only:** `runs.sqlite` and the JSON traces stay on the machine; `navigator delete --run <id>` and `--all` remove them. No telemetry.
- **PRIVACY.md** explains this flow, links to OpenRouter's privacy and ZDR pages, and tells users to read the providers' terms themselves.

### Overconfidence

- Labels come from the code function, never from a model's wording.
- "Must" and "is required" are allowed only on `verified` claims (checked in code).
- No predictions about discretionary outcomes: whether a permit will be granted, how long an office will take, or how a tax audit would end.
- Out-of-scope requests (other sectors, other scenarios) get an explicit "not covered" answer with the relevant authority, not a best effort.

## Sources

- [OpenRouter: Structured Outputs](https://openrouter.ai/docs/guides/features/structured-outputs) (`response_format`, `require_parameters`)
- [OpenRouter: Zero Data Retention](https://openrouter.ai/docs/guides/privacy/zdr) and [provider selection](https://openrouter.ai/docs/guides/routing/provider-selection.md) (`zdr`, `data_collection`)
- [Sejm API: ELI API documentation](https://api.sejm.gov.pl/eli.html)
- The full first design: [Poland Business Navigator — Multi-Agent System Design](https://claude.ai/artifact/NFHycMtD8ijE2G2ziAPsCS)
