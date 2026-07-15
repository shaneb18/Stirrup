# Harvey LAB-AA harness (Stirrup)

A standalone CLI that mimics **Artificial Analysis' implementation of Harvey's
Legal Agent Benchmark (LAB)**, built on the [Stirrup](https://github.com/ArtificialAnalysis/Stirrup)
agent harness.

Each task is a self-contained legal-work assignment. A Stirrup agent reads the
task's read-only input documents inside an **offline Linux sandbox** with a
document-processing toolchain, produces the requested deliverables (`.docx`,
`.xlsx`, `.md`, ...) under the exact filenames specified, and submits them via a
`finish` tool. Deliverables are then graded **criterion-by-criterion** against a
task-specific rubric of atomic, binary pass/fail criteria by a single LLM judge.

Two headline metrics are reported:

- **all-pass rate** — the share of tasks where every criterion passes (no partial credit).
- **criterion pass rate** — the share of atomic pass/fail criteria satisfied (mean over criteria).

## How it maps to the benchmark

| Benchmark element | This harness |
|---|---|
| Agent harness | Stirrup (`Agent` + `session()`) |
| Sandbox | Docker container, `network_mode=none`, `/home/user` working dir, docs read-only at `/home/user/documents` |
| Doc-processing tools | pandoc, poppler/pdftotext, LibreOffice, python-docx, python-pptx, openpyxl, pdfplumber, PyMuPDF, markitdown (see `Dockerfile`) |
| Turn budget | 200 turns per task (`--max-turns`) |
| Per-command timeout | 20 minutes (`--command-timeout`) |
| Tools | `code_exec` (sandbox shell) + `view_image` |
| Finish tools | `finish` (validates files exist and are not directories) and `abandon_task_finish` |
| Grading | Text-only, per-criterion strict pass/fail via an LLM judge |
| Prompts | The exact agent + judge prompts from the spec (see `prompts.py`) |

### Differences / caveats vs. the real benchmark

- Runs on a local **Docker** sandbox rather than E2B. For cross-platform
  robustness the container runs as root (not the UID-1000 `user`); read-only
  inputs are enforced with `chmod -R a-w`.
- Uses OpenRouter for both the agent and the judge by default. The spec grades
  with Gemini; the default judge is `google/gemini-2.5-pro` (override with
  `--judge-model`).
- Ships one public-style example task (`nda-review`). The real headline numbers
  come from Harvey's private 120-task dataset, which is not released.
- No document-generation "skill scripts" are provided to the agent, so scores
  reflect raw model capability.

## Requirements

- Docker (Desktop) running locally.
- The `docker` extra for Stirrup: from the repo root, `uv sync --all-extras`
  (or `uv pip install -e '.[docker]'`).
- An `OPENROUTER_API_KEY` (put it in a `.env` file at the repo root).

## Usage

Run from the repository root (`C:\_code\Stirrup`) so the `lab_aa` package is importable.

```bash
# List bundled tasks
uv run python -m lab_aa list

# Build the sandbox image ahead of time (optional; built on first run otherwise)
uv run python -m lab_aa build-image

# Run everything
uv run python -m lab_aa run --all

# Run one task with specific models
uv run python -m lab_aa run \
    --task nda-review \
    --agent-model anthropic/claude-sonnet-4.5 \
    --judge-model google/gemini-2.5-pro
```

Artifacts (agent output files, logs, and `results.json`) are written under
`lab_aa/output/`.

## Adding a task

Create a new directory under `tasks/`:

```
tasks/
  my-task/
    task.json          # title, instructions, deliverables (exact filenames), rubric
    documents/         # read-only input documents staged into the sandbox
      contract.md
```

`task.json` schema:

```jsonc
{
  "id": "my-task",
  "title": "…",
  "practice_area": "…",
  "instructions": "…",                 // full instructions for the agent
  "deliverables": ["Memo.docx"],       // exact filenames, saved in /home/user
  "rubric": [
    {
      "id": "c1",
      "title": "…",
      "match_criteria": "…",           // what the work product must satisfy to pass
      "deliverable_files": ["Memo.docx"] // criterion is graded against these files' text
    }
  ]
}
```

Grading rules mirror the benchmark: a criterion **auto-fails** (without being
shown to the judge) if none of its declared deliverable files were produced;
partial submissions are still judged with missing files marked absent; and only
files matching the **exact** deliverable filename count as produced.
