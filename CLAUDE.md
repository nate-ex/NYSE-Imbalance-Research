# CLAUDE.md — public_portfolio_repo

Read `README.md` and `docs/methodology.md` first. This file covers *how*
to work in this repo day to day.

## Stack & tooling

- Python, `requirements.txt` pinned — lighter than `private_workspace/`
  (no broker/data-vendor API dependencies).
- Same code style as `private_workspace/`: vectorized, not row-wise loops.

## Conventions

- Any file mirrored from `private_workspace/src/` must have zero real-data
  dependency before it lands here — if it encodes real schema quirks,
  real field names, or real data-quality findings, generalize it first or
  leave it out.
- `docs/methodology.md` tracks the *approach*, kept in sync with the
  private repo's methodology — never real numbers or findings.
- Commit after every meaningful change, per `../GIT_WORKFLOW.md`.

## Non-negotiables

- **Run `scripts/sanitization_check.sh` before every commit, no
  exceptions** — or confirm the pre-commit hook is installed
  (`.git/hooks/pre-commit`, see `../SETUP.md`).
- No real data, ever — only `data/synthetic/synthetic_imbalances.csv`.
- No firm-identifying terms anywhere in this repo (code, comments, commit
  messages, filenames) — the sanitization check catches the data/text
  cases but use judgment for anything it wouldn't catch.
