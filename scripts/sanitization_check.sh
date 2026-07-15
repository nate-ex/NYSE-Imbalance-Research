#!/usr/bin/env bash
# Sanitization check from GIT_WORKFLOW.md — run before every commit to
# public_portfolio_repo. Install as a pre-commit hook via SETUP.md, or run
# manually: bash scripts/sanitization_check.sh
set -euo pipefail
cd "$(git rev-parse --show-toplevel 2>/dev/null || dirname "$(dirname "$(readlink -f "$0")")")"

echo "Running sanitization check..."

# Exclude this script itself and .git — the restricted terms necessarily
# appear literally in this file's own grep pattern below, that's not a
# real hit.
TERM_HITS=$(grep -ril "TradeMas\|Mattis" . --exclude-dir=.git --exclude="sanitization_check.sh" || true)
CSV_HITS=$(find . -iname "*.csv" -not -path "./data/synthetic/*" -not -path "./.git/*" || true)

FAILED=0

if [ -n "$TERM_HITS" ]; then
  echo "FAIL: found restricted terms in:"
  echo "$TERM_HITS"
  FAILED=1
fi

if [ -n "$CSV_HITS" ]; then
  echo "FAIL: found non-synthetic CSV files:"
  echo "$CSV_HITS"
  FAILED=1
fi

if [ "$FAILED" -eq 1 ]; then
  echo ""
  echo "Sanitization check FAILED. Fix before committing — do not commit"
  echo "and clean up after, git history retains it either way."
  exit 1
fi

echo "Sanitization check passed."
