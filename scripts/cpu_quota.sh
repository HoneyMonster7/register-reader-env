#!/usr/bin/env bash
# Print the number of whole CPUs this container may use: its cgroup quota if there is one, else the cores it can see.
#
#   bash cpu_quota.sh        -> "27 cgroup-v1"      (count, then where it came from)
#
# RunPod hosts differ: the 2026-12-18 A100 pod and the 2026-12-21 one each showed all 255 host cores with a quota of
# ~27. The quota sits in cpu.max on cgroup v2 and in cpu.cfs_quota_us / cpu.cfs_period_us on v1. Reading v2 alone
# fell back to 255 on the second pod and stalled dataset preparation for 35 minutes.
# CGROUP_ROOT is only for the tests.
set -euo pipefail
root="${CGROUP_ROOT:-/sys/fs/cgroup}"

whole() {  # quota period -> whole CPUs, at least 1
    local n=$(( $1 / $2 ))
    if [ "$n" -lt 1 ]; then n=1; fi
    echo "$n"
}
number() { [[ "${1:-}" =~ ^[0-9]+$ ]] && [ "$1" -gt 0 ]; }

# v2: "<quota> <period>", or "max <period>" for no limit.
if [ -r "$root/cpu.max" ]; then
    quota="" period=""
    read -r quota period < "$root/cpu.max" || true
    if number "$quota" && number "$period"; then
        echo "$(whole "$quota" "$period") cgroup-v2"; exit 0
    fi
fi
# v1: the controller is mounted as cpu, cpu,cpuacct or cpuacct,cpu; a quota of -1 means no limit.
for dir in cpu cpu,cpuacct cpuacct,cpu; do
    if [ -r "$root/$dir/cpu.cfs_quota_us" ] && [ -r "$root/$dir/cpu.cfs_period_us" ]; then
        quota="" period=""
        read -r quota < "$root/$dir/cpu.cfs_quota_us" || true
        read -r period < "$root/$dir/cpu.cfs_period_us" || true
        if number "$quota" && number "$period"; then
            echo "$(whole "$quota" "$period") cgroup-v1"; exit 0
        fi
    fi
done
# GNU nproc obeys OMP_NUM_THREADS, which start.sh sets to 1: without clearing it this would answer 1.
echo "$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc) no-quota"
