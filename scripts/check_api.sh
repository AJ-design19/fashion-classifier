#!/usr/bin/env bash
# Smoke-test a running API with curl. Usage: scripts/check_api.sh [base_url]
set -euo pipefail
BASE_URL="${1:-http://localhost:8000}"
curl -fsS "$BASE_URL/api/v1/health" && echo
curl -fsS "$BASE_URL/api/v1/classes" && echo
