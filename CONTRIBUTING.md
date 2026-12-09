# Contributing to VectorMind

VectorMind is a solo portfolio/research project. Contributions are welcome as issues, bug reports, and discussion. Pull requests are accepted on a case-by-case basis.

## How to contribute

1. Open an issue to discuss the change before writing code.
2. Fork the repo and create a branch from `main`.
3. Make your change, with tests.
4. Run the checks below.
5. Open a pull request against `main`.

## Development setup

```bash
git clone https://github.com/Aryan41211/VectorMind.git
cd VectorMind
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt   # if available
```

## Checks

```bash
# Lint
ruff check .

# Type check
mypy src/vectormind backend

# Tests (CPU-only torch in CI)
pytest tests/ -q --tb=short

# Frontend
cd frontend && npm ci && npx tsc --noEmit && npm run test && npm run build
```

## Commit style

Use Conventional Commits: `feat(area): description`, `fix(area): description`, `docs(area): description`.

## Before you submit

- No new dependencies without justification.
- No uncommitted datasets or checkpoints (they are large and gitignored).
- All quantitative claims must be reproducible from `scripts/generate_reports.py`.