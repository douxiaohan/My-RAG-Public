tests/fixtures/README

Purpose
---
This folder contains small sample documents and test fixtures used by the test-suite.

Structure
---
- files/: small example documents used by ingestion tests (pdf/docx/html). Keep each file < 200 KB.
- vectorstore/: optional pre-seeded Chroma sqlite DB snapshots for fast integration tests.
- golden/: gold standard QA pairs for evaluation (used by eval tests).

How to update
---
- To add/replace sample files, place them under `tests/fixtures/files/` and commit.
- If files are large, prefer to keep only tiny representative samples in repo and provide a script to regenerate larger fixtures.
- To create a Chroma sqlite snapshot: run an ingestion of `tests/fixtures/files/` in a local environment and copy the generated Chroma sqlite files into `tests/fixtures/vectorstore/`.

CI notes
---
- CI uses `chromadb_local` fixture (created by tests) that initializes a temporary sqlite path; avoid relying on committed large DB files in CI.
- Use `TEST_SETTINGS_PATH` environment variable to point pytest to a test settings file (e.g. `tests/settings/test_settings.yaml`).

Local run examples
---
```bash
# run unit tests
pytest -q

# run integration tests (ensure chromadb dependency installed)
pytest tests/integration -q
```
