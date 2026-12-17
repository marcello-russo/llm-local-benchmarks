#!/usr/bin/env bash
set -euo pipefail
cd /tmp/opencode
run_cfg() {
  local tag=$1 cfg=$2
  case "$cfg" in
    base) ./benchrun.sh "$tag" ;;
    ub1024) ./benchrun.sh "$tag" -ub 1024 ;;
    pin) ./benchrun.sh "$tag" -cr 0-5 ;;
    spin1m) BENCH_ENV="GOMP_SPINCOUNT=1000000" ./benchrun.sh "$tag" ;;
    spin10m) BENCH_ENV="GOMP_SPINCOUNT=10000000" ./benchrun.sh "$tag" ;;
    act_spin0) BENCH_ENV="OMP_WAIT_POLICY=ACTIVE GOMP_SPINCOUNT=0" ./benchrun.sh "$tag" ;;
  esac
}
echo "=== cycle1 $(date +%T)"
for cfg in base ub1024 pin spin1m spin10m act_spin0; do
  run_cfg "${cfg}-c1" "$cfg"
done
echo "=== cycle2 $(date +%T)"
for cfg in act_spin0 spin10m spin1m pin ub1024 base; do
  run_cfg "${cfg}-c2" "$cfg"
done
