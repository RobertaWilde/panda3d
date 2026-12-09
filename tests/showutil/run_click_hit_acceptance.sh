#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$REPOSITORY_ROOT"

python3 -m py_compile \
  direct/src/showutil/ClickHitArbiter.py \
  tests/showutil/test_click_hit_arbiter.py \
  tests/showutil/test_click_hit_arbiter_panda.py \
  tests/showutil/bench_click_hit_arbiter.py

python3 tests/showutil/test_click_hit_arbiter.py
python3 tests/showutil/test_click_hit_arbiter_panda.py
python3 tests/showutil/bench_click_hit_arbiter.py

git diff --check -- \
  direct/src/showutil/ClickHitArbiter.py \
  tests/showutil/test_click_hit_arbiter.py \
  tests/showutil/test_click_hit_arbiter_panda.py \
  tests/showutil/bench_click_hit_arbiter.py \
  tests/test_imports.py

echo "CLICK_HIT_ACCEPTANCE_OK"
