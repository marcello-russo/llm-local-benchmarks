#!/usr/bin/env bash
set -euo pipefail
cd /tmp/opencode
run_cfg() {
  local tag=$1; shift
  local name=$1; shift
  case "$name" in
    base) ./benchrun.sh "$tag" ;;
    t8) ./benchrun.sh "$tag" -t 8 ;;
    tb12ub1024) ./benchrun.sh "$tag" -tb 12 -ub 1024 ;;
    tb8ub1024) ./benchrun.sh "$tag" -tb 8 -ub 1024 ;;
    muge) ./benchrun.sh "$tag" -muge ;;
  esac
}
for pair in t8 tb12ub1024; do
  echo "=== $pair $(date +%T)"
  for r in 1 2; do
    run_cfg "A$r" base
    run_cfg "B$r" "$pair"
  done
done
