# Changelog

All notable changes to this project will be documented in this file.

## fasteval-core (unreleased)

### Dependencies

- The `langfuse` extra now requires `langfuse>=4.0,<5.0`, matching the new fasteval-langfuse major release.

### Fixes

- `tool_call_accuracy` and `tool_sequence` count a tool that is expected more than once. For `search → book → search`, a run that made exactly those calls scored 0.67, or 0.0 with `strict=True`. Each call now matches at most one expected tool, so it scores 1.0.
- `word_error_rate`, `character_error_rate` and `match_error_rate` work with their default `normalize_text=True`. Every transcript, even a perfect one, scored 0.0 with an evaluation error from jiwer.
- `tool_sequence` ignores calls to optional tools (`required=False`). Calling one used to lower the score, and `strict=True` failed.
- No more `Event loop is closed` errors from LLM judges with async SDK clients (`OpenAIClient`, `AnthropicClient`, httpx). `fe.score` ran each eval on a new event loop (`asyncio.run`), while those clients keep connections bound to the loop they first ran on. Closing them after that loop was gone logged `Task exception was never retrieved … Event loop is closed`; 1.3.2 stopped the failed calls but not this noise. `run_async` now reuses one event loop per thread, or a single background loop when a loop is already running (Jupyter), so clients and their connections are reused across evals.
- UI: the case list is scrollable again when a run has many tags. The tag chips filled the whole panel and left the list no height, so cases couldn't be reached (reported with ~50 tags and ~7,000 cases). Tags now show the 8 most used with counts and a "+N more" toggle (expanded, they scroll within a capped area), and the list always keeps a usable height.
- UI: the case list renders only the visible rows, so runs with thousands of cases scroll and update smoothly; grouping no longer does quadratic work on every update.
- UI: the judge playground's **Test** uses the judge your tests set up, including `fe.set_default_provider(...)` in a test module or `conftest.py`. It used to run in the UI process, which never imports the tests, so without `[tool.fasteval] judge_client` it fell back to env keys and failed for custom clients (for example ones with auth headers). It now runs in a warm pytest process that imports the cases' test files (no datasets loaded, no tests run). The process is restarted when those files change, and every 30 minutes.
- UI: case rows show the case id (the test name moves to the file header when a file has one test function) and truncate in the middle, so ids that differ only at the end stay distinguishable.

## fasteval-observe (unreleased)

### Dependencies

- Requires fasteval-core 1.3.3 or later, which no longer logs "Event loop is closed" from async judge clients.
- Requires fasteval-core 1.3.2 or later (the playground uses the tests' judge; async judge clients no longer fail with "Event loop is closed").

### Fixes

- `shutdown()` / `shutdown_observer()` no longer lose queued observations. The worker waited out the full flush interval (5s by default, the same as the shutdown join timeout) before flushing, so shutdown, including at process exit, often returned before anything was flushed. The worker now flushes and drains as soon as shutdown is requested.
- `shutdown()` flushes observations queued before a worker was started.

## fasteval-langfuse (unreleased)

### Breaking changes

- Requires the Langfuse Python SDK v4 (`langfuse>=4.0.0,<5.0.0`); v2 and v3 are no longer supported. The plugin used v2-only calls (`fetch_traces`, `score`, `DatasetItemClient.run()`) that v3 and v4 removed.
- `@langfuse_dataset(version=...)` is now a timestamp (ISO 8601 string or `datetime`), e.g. `version="2026-01-15T00:00:00Z"`. The dataset is read as it was at that time. Labels such as `"v2"` are no longer accepted.

### Changes

- Traces are fetched through `api.trace.list` (paginated), scores are pushed with `create_score`, and dataset items are linked to experiment runs through `LangfuseClient.run_dataset_item()` (replaces `item.run()`).

### Dependencies

- Requires fasteval-core 1.3.4 or later.
- Requires fasteval-core 1.3.3 or later, which no longer logs "Event loop is closed" from async judge clients.
- Requires fasteval-core 1.3.2 or later (the playground uses the tests' judge; async judge clients no longer fail with "Event loop is closed").

### Fixes

- `@langfuse_traces` and `@langfuse_dataset` work under pytest again; every documented use failed with `fixture 'trace_id' not found`.
- A failing trace no longer stops the remaining traces, and its scores are now pushed to Langfuse (they were skipped, and scores could be left unflushed).
- Async test functions push their scores; they never reached Langfuse before.

### Changes

- Each trace / dataset item is its own pytest case (`test_x[<trace_id>]`): per-trace pass/fail, `--lf`, `-k <id>`, and `pytest -n` across traces, with all xdist workers evaluating the same sampled traces.
- Dataset items missing a metadata field some other item has get `None` for it.
- Calling a decorated function directly evaluates every trace and raises one `AssertionError` at the end listing the failures.
- Requires `fasteval-core>=1.3.0`.

## fasteval-langgraph (unreleased)

### Dependencies

- Requires fasteval-core 1.3.3 or later, which no longer logs "Event loop is closed" from async judge clients.
- Requires fasteval-core 1.3.2 or later (the playground uses the tests' judge; async judge clients no longer fail with "Event loop is closed").

## Unreleased

### Features

- `@fe.traces()` now runs: each yielded `EvalInput` becomes its own test case, evaluated against the stacked metrics (it was documented but never executed).
- `fe.evaluate()` / `fe.evaluate_async()`: score an output against named metrics outside pytest; failing results are returned, not raised.
- `fe.register_metric(name, MetricClass)`: register a custom metric and get its `@fe.<name>()` decorator.
- `llm=` is accepted as an alias for `llm_client=` on metric decorators (documented before, but crashed with a TypeError).
- Relative `fe.csv` / `fe.jsonl` paths are looked up next to the test file first, then in the working directory.

- **`fasteval` CLI** (also `python -m fasteval`): `fasteval` (project status), `run`, `list`/`ls`, `profiles`, `report`, `ui` and `init`. `fasteval run` runs only fasteval evals by default (`--all` includes plain tests), selects with `-t` tag expressions and `-k`, supports `-n` (pytest-xdist), `--lf`, `-x`, `--dry-run`, quality gates (`--min-score`, `--min-pass-rate`), judge swaps (`--judge METRIC=JUDGE`), `--json` and `--html`, and passes unknown flags (and anything after `--`) to pytest.
- **Live UI mode**: from a terminal, `fasteval run` opens the run in the browser and keeps the local UI open until Ctrl+C. **Headless mode** (`--headless`, `--ci`, profile `headless = true`, `$CI`, or no terminal) writes a self-contained HTML report to `.fasteval/report.html`.
- **Run history**: every run is recorded under `.fasteval/runs/<id>/` (gitignored automatically; the 50 most recent are kept) and can be re-run, re-run for failures only, compared and exported.
- **Profiles** in `[tool.fasteval]` or `fasteval.toml`: `default_profile`, a tag registry, and `profiles.<name>` with `paths`, `tags`, `keyword`, `workers`, `outputs`, `review_prompts`, `headless`, `min_score`, `min_pass_rate`, `env`, `pytest_args` and `extends` inheritance. Unknown keys are rejected with "did you mean" suggestions.
- **`@fe.tag(...)`**: tags are pytest markers (a tag alone doesn't make a test an eval), registered automatically (they work with `--strict-markers`), selectable with `fasteval run -t` or `pytest -m`, and usable on classes.
- **Datasets**: `@fe.dataset` (generator, function or iterable), `fe.case(id=..., tags=[...], **values)` and the new `@fe.jsonl(path, id_field=...)`. Every item becomes its own pytest test case with a readable id. `fe.Dataset` and `fe.Case` are exported.
- **Prompt judges**: LLM judges defined as `judges/<name>.toml` templates with `{{variable}}` placeholders, used with `@fe.prompt_judge("name")` or swapped in at run time with `fasteval run --judge metric=name` (pytest: `--fe-judge`). A swap changes the prompt; the eval keeps its own threshold and judge model unless the judge file sets `threshold` or `model`.
- **`judge_client`** in `[tool.fasteval]`: the project's default LLM judge, loaded by the pytest plugin unless code calls `fe.set_default_provider()`, and used by the UI judge playground.
- **Judge call recording**: LLM metrics record every judge call (provider, model, prompt messages, raw response, latency, error) in `MetricResult.details["judge_calls"]`.
- **Local UI** (`fasteval ui`): run history, live run view with per-case input/expected/actual, metric reasoning, judge prompts and raw responses, quality gates, re-run comparisons, an evals catalog, saved judges, and a judge playground for tuning a judge prompt against real, optionally labeled cases. Binds to localhost and requires a session token for state-changing requests.
- **pytest plugin options**: `--fe-only`, `--fe-min-score`, `--fe-min-pass-rate`, `--fe-judge`, `--fe-inventory` and `--fe-events`. Every eval gets an automatic `fasteval` marker.

### Changes

- **`@fe.csv` now creates one test case per row** (at collection time) instead of looping over all rows inside a single test, which didn't work under pytest. Columns are passed to parameters of the same name, or the whole row to a `case`/`row` parameter; an `id` column or `id_field=` names the cases. `fe.csv()` returns a `fe.Dataset`.
- Result test names include the parametrize id (`test_x[case]`), so cases are reported separately.

### Fixes

- Results are aggregated across pytest-xdist workers; previously the summary and `--fe-output` reports were empty under `-n`.

### Documentation

- New "CLI & UI" section (CLI overview, running evals, profiles, tags, local UI, prompt judges) and a CLI and pytest options reference; data sources, pytest integration, CI/CD and configuration pages updated for the CLI, datasets and the new `[tool.fasteval]` keys.

---

## v1.0.0a1 (2026-02-12)

### Changes

- Version reset to `1.0.0a1` for all packages (core + plugins)
- PR-label-driven release process (replaces manual tag-based releases)
- Dev preview releases via `release:*:dev` labels on open PRs
- Dynamic `__version__` via `importlib.metadata`
- Aligned `uv_build` across all packages

---

## Previous Versions (pre-reset)

## v3.0.0 (2026-01-30)

### Breaking Changes

- Initial open source release
- Package renamed to `fasteval` on PyPI
- Criteria documentation updated

## v2.6.1 (2026-01-30)

- Metric stacks implemented

## v2.5.1 (2026-01-29)

- Cookbook examples added
- Refactored `geval` to `criteria` metric

## v2.4.1 (2026-01-28)

- Cache documentation removed

## v2.4.0 (2026-01-28)

### Enhancements

- pytest mocking for tool calls and nodes added

## v2.2.1 (2026-01-25)

- pytest patterns documentation added

## v2.1.0 (2026-01-24)

### Enhancements

- Tool trajectory evaluation added
- Human review moved to main section

## v1.0.0 (2026-01-23)

### Breaking Changes

- Initial release
- Documentation added (LLM setup, RAG context, human-in-the-loop)
