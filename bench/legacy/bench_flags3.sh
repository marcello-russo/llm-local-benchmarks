#!/usr/bin/env bash
set -euo pipefail
cd /tmp/opencode
run_cfg() {
  local tag=$1 cfg=$2
  case "$cfg" in
    base) ./benchrun.sh "$tag" ;;
    spin1m) BENCH_ENV="GOMP_SPINCOUNT=1000000" ./benchrun.sh "$tag" ;;
    ub1024) ./benchrun.sh "$tag" -ub 1024 ;;
    both) BENCH_ENV="GOMP_SPINCOUNT=1000000" ./benchrun.sh "$tag" -ub 1024 ;;
  esac
}
echo "=== cycle1 $(date +%T)"
for cfg in base spin1m ub1024 both; do run_cfg "${cfg}-c1" "$cfg"; done
echo "=== cycle2 $(date +%T)"
for cfg in spin1m both base ub1024; do run_cfg "${cfg}-c2" "$cfg"; done
echo "=== cycle3 $(date +%T)"
for cfg in ub1024 base both spin1m; do run_cfg "${cfg}-c3" "$cfg"; done
