#!/usr/bin/env bash
# Runs a command while recording the state of the job's GPUs, for timings that
# depend on the GPU clock. It prints each GPU's clock and power settings, then
# samples its SM and memory clocks, power, temperature and the reasons the SM
# clock is held down every 500 ms while the command runs, and summarizes the
# samples taken under load (utilization of 50% or more). It warns about a GPU
# whose settings differ from the defaults, whose clock was held down for
# another reason than the power cap, which A40s reach in large GEMMs, or that
# ran most of its samples under load below its maximum SM clock without a
# reason, as a locked clock would, or below its maximum memory clock: such a
# GPU runs slower than others. A40s report why they run below their maximum SM
# clock; consumer GPUs such as the RTX 5090 often do not, so the SM clock
# warning does not apply to them.
#
# Usage: ./gpu_watch.sh COMMAND [ARGS...]; exits with the command's status.

set -uo pipefail

if ! command -v nvidia-smi > /dev/null; then
    exec "$@"
fi

# Drivers before 535 call the reasons clocks_throttle_reasons.
reasons=clocks_event_reasons.active
nvidia-smi --help-query-gpu 2> /dev/null | grep -q '"clocks_event_reasons.active"' \
    || reasons=clocks_throttle_reasons.active

settings=index,pci.bus_id,name,clocks.max.sm,clocks.applications.graphics,clocks.default_applications.graphics,enforced.power.limit,power.default_limit,clocks.max.memory
echo "GPU settings:"
nvidia-smi --query-gpu="$settings" --format=csv 2>&1
limits=$(nvidia-smi --query-gpu="$settings" --format=csv,noheader,nounits 2> /dev/null)
awk -F', *' '
        $5 != $6 { printf "WARNING: GPU %s runs at application clock %s MHz, not the default %s\n", $1, $5, $6 }
        $7 + 0 < $8 + 0 { printf "WARNING: GPU %s has a power limit of %s W, below the default %s\n", $1, $7, $8 }' <<< "$limits"

samples=$(mktemp)
nvidia-smi --query-gpu=index,utilization.gpu,clocks.sm,power.draw,temperature.gpu,"$reasons",clocks.mem \
    --format=csv,noheader,nounits -lms 500 > "$samples" 2>&1 &
sampler=$!

"$@"
status=$?

kill "$sampler" 2> /dev/null
wait "$sampler" 2> /dev/null

awk -F', *' -v limits="$limits" '
    function median(values, count,    sorted) {
        count = asort(values, sorted)
        return count % 2 ? sorted[(count + 1) / 2] : (sorted[count / 2] + sorted[count / 2 + 1]) / 2
    }
    BEGIN {
        # The maximum clocks of each GPU, from the settings.
        lines = split(limits, line, "\n")
        for (i = 1; i <= lines; ++i) {
            split(line[i], field, ", *")
            max_sm[field[1]] = field[4] + 0
            max_memory[field[1]] = field[9] + 0
        }
    }
    $2 ~ /^[0-9]+$/ {
        total[$1]++
        if ($2 + 0 < 50) next
        n = ++loaded[$1]
        clock[$1][n] = $3; power[$1][n] = $4; memory[$1][n] = $7
        if (!($1 in hottest) || $5 + 0 > hottest[$1]) hottest[$1] = $5 + 0
        if (!($1 in slowest) || $3 + 0 < slowest[$1]) slowest[$1] = $3 + 0
        if (!($1 in fastest) || $3 + 0 > fastest[$1]) fastest[$1] = $3 + 0
        reason = strtonum($6)
        held[$1] = or(held[$1], reason)
        # Below the maximum with no reason but idle.
        if ($3 + 0 < max_sm[$1] && and(reason, compl(1)) == 0) unexplained[$1]++
        if ($7 + 0 < max_memory[$1]) slow_memory[$1]++
    }
    END {
        split("idle,application clock setting,SW power cap,HW slowdown,sync boost," \
              "SW thermal slowdown,HW thermal slowdown,HW power brake,display clock setting", name, ",")
        for (gpu in total) {
            if (!(gpu in loaded)) {
                printf "GPU %s: none of %d samples under load\n", gpu, total[gpu]
                continue
            }
            list = ""; bad = ""
            for (bit = 1; bit <= 9; ++bit)
                if (and(held[gpu], lshift(1, bit - 1))) {
                    list = list (list ? ", " : "") name[bit]
                    # Idle, the power cap and sync boost are expected.
                    if (bit != 1 && bit != 3 && bit != 5) bad = bad (bad ? ", " : "") name[bit]
                }
            printf "GPU %s under load in %d of %d samples: SM clock %d to %d MHz, median %d;" \
                   " memory clock median %d of %d MHz; power median %.0f W; up to %d C;" \
                   " clock held down by: %s\n",
                   gpu, loaded[gpu], total[gpu], slowest[gpu], fastest[gpu], median(clock[gpu]),
                   median(memory[gpu]), max_memory[gpu], median(power[gpu]), hottest[gpu],
                   list ? list : "nothing"
            if (bad) printf "WARNING: GPU %s was held down by %s, so it ran slower than usual\n", gpu, bad
            if (2 * unexplained[gpu] > loaded[gpu])
                printf "WARNING: GPU %s ran %d of %d samples under load below its maximum SM clock," \
                       " %d MHz, without a reason: its clock may be locked, so it ran slower than" \
                       " usual\n", gpu, unexplained[gpu], loaded[gpu], max_sm[gpu]
            if (2 * slow_memory[gpu] > loaded[gpu])
                printf "WARNING: GPU %s ran %d of %d samples under load below its maximum memory" \
                       " clock, %d MHz, so it ran slower than usual\n",
                       gpu, slow_memory[gpu], loaded[gpu], max_memory[gpu]
        }
    }' "$samples"
# GPU_WATCH_SAMPLES names a file to keep the raw samples in.
if [[ -n "${GPU_WATCH_SAMPLES:-}" ]]; then
    cp "$samples" "$GPU_WATCH_SAMPLES"
fi
rm -f "$samples"
exit "$status"
