#!/usr/bin/env bash
set -euo pipefail
cd /tmp/opencode
run_one() {
  local tag=$1 name=$2
  case "$name" in
    t6) ./benchrun.sh "$tag" -t 6 ;;
    t8) ./benchrun.sh "$tag" -t 8 ;;
    t10) ./benchrun.sh "$tag" -t 10 ;;
    t12) ./benchrun.sh "$tag" -t 12 ;;
  esac
  printf '  temp=%s freq_MHz=%s\n' "$(sensors 2>/dev/null | awk '/Package id 0/{print $4}')" "$(awk '{s+=$1}END{printf "%.0f", s/NR/1000}' /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq)"
}
for round in 1 2; do
  echo "=== round $round $(date +%T)"
  for cfg in t6 t8 t10 t12; do
    run_one "${cfg}r${round}" "$cfg"
  done
done
