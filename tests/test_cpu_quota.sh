#!/usr/bin/env bash
# cpu_quota.sh against fake cgroup trees. Run with `make test`; CI runs it before the build.
set -euo pipefail
script="${1:-$(cd "$(dirname "$0")/.." && pwd)/scripts/cpu_quota.sh}"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/bin"; printf '#!/bin/sh\necho "${OMP_NUM_THREADS:-255}"\n' > "$tmp/bin/nproc"; chmod +x "$tmp/bin/nproc"
export PATH="$tmp/bin:$PATH" OMP_NUM_THREADS=1      # a GNU-like nproc, which obeys OMP_NUM_THREADS
fail=0
check() {  # name expected
    local got; got=$(CGROUP_ROOT="$tmp/$1" bash "$script") || got="exit $?"
    if [ "$got" = "$2" ]; then echo "ok    $1: $got"; else echo "FAIL  $1: got '$got', expected '$2'"; fail=1; fi
}
v2() { mkdir -p "$tmp/$1"; printf '%s\n' "$2" > "$tmp/$1/cpu.max"; }
v1() { mkdir -p "$tmp/$1/$2"; echo "$3" > "$tmp/$1/$2/cpu.cfs_quota_us"; echo "$4" > "$tmp/$1/$2/cpu.cfs_period_us"; }
v2 v2-quota "2720000 100000";              check v2-quota "27 cgroup-v2"
v2 v2-unlimited "max 100000";              check v2-unlimited "255 no-quota"
v2 v2-half-cpu "50000 100000";             check v2-half-cpu "1 cgroup-v2"
v1 v1-quota cpu 2720000 100000;            check v1-quota "27 cgroup-v1"      # the 2026-12-21 pod
v1 v1-cpuacct cpu,cpuacct 800000 100000;   check v1-cpuacct "8 cgroup-v1"
v1 v1-unlimited cpu -1 100000;             check v1-unlimited "255 no-quota"
mkdir "$tmp/nothing";                      check nothing "255 no-quota"
exit $fail
