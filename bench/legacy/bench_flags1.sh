#!/usr/bin/env bash
set -euo pipefail
cd /tmp/opencode
run_flag() {
  local tag=$1 flag=$2
  case "$flag" in
    muge) ./benchrun.sh "$tag" -muge ;;
    thp) ./benchrun.sh "$tag" -thp ;;
    omp_active) BENCH_ENV="OMP_WAIT_POLICY=ACTIVE" ./benchrun.sh "$tag" ;;
    fa_off) ./benchrun.sh "$tag" -fa off ;;
  esac
}
for flag in muge thp omp_active fa_off; do
  echo "=== $flag $(date +%T)"
  for r in 1 2; do
    if [ "$r" = 1 ]; then
      ./benchrun.sh "base-$flag-r$r"
      run_flag "$flag-r$r" "$flag"
    else
      run_flag "$flag-r$r" "$flag"
      ./benchrun.sh "base-$flag-r$r"
    fi
  done
done
