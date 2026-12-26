#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Drive the host gate against isolated command fixtures. No models or GPU needed.
set -euo pipefail
gate="$1"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
# An exact 16-byte final row still needs exactly one terminator. An
# interrupted compiler must not replace a good header with truncated PTX.
embed="$(dirname "$0")/../cuda/embed_ptx.py"
printf '1234567890123456' >"$work/input"
python3 "$embed" "$work/input" "$work/ptx.hpp"
grep -q '^    0x00$' "$work/ptx.hpp"
cp "$work/ptx.hpp" "$work/original"
for data in '' 'partial\0ptx'; do
    printf '%b' "$data" >"$work/input"
    if python3 "$embed" "$work/input" "$work/ptx.hpp"; then exit 1; fi
    cmp "$work/original" "$work/ptx.hpp"
done

mkdir "$work/sim"
touch "$work/sim/libcv84x6_sim_bmlib.so" "$work/libggml-cv84x6.so" "$work/Qwen3-0.6B-Q4_K_M.gguf"
for test in test_sim_topologies test_sim_isa test_sim_timing test_sim_e2e_bmlib cv84x6-sim-report; do
    ln -s "$(type -P true)" "$work/sim/$test"
done
cat >"$work/sim/test_sim_cuda_parity" <<'EOF'
#!/usr/bin/env bash
echo "Backend init: active=$CV84X6_SIM_CUDA Speedup=10x"
EOF
# Stop at the timeout boundary so LD_PRELOAD never reaches a real subprocess.
cat >"$work/timeout" <<'EOF'
#!/usr/bin/env bash
set -eu
[[ $1 == -k && $4 == env ]]
shift 4
while [[ $1 == *=* ]]; do
    if [[ $1 == CV84X6_* ]]; then export "$1"; fi
    shift
done
case "${1##*/}" in
    llama-cli)
        case "$CV84X6_SIM_TOPO" in
            single*) echo 'CV84X6:' ;;
            dual*) printf 'CV84X6:%d:\n' 0 1 ;;
            quad*) printf 'CV84X6:%d:\n' 0 1 2 3 ;;
        esac
        if [[ $FAULT == duplicate ]]; then echo 'CV84X6:0:'; fi
        exit 0 ;;
    llama-bench)
        printf '{"topology":"%s","exec_mode":"timing_only","total_launches":1,"predicted_prefill_tps":NaN,"predicted_decode_tps":34.92}\n' "$CV84X6_SIM_TOPO" >"$CV84X6_SIM_REPORT_JSON" ;;
    llama-completion)
        cdma=0
        if [[ ${CV84X6_MULTI_MODE:-} == tp && ${CV84X6_C2C_ALLREDUCE:-1} == 1 ]]; then cdma=1; fi
        if [[ ${CV84X6_PP_C2C:-0} == 1 && $FAULT != cdma ]]; then cdma=1; fi
        active=false
        count=0
        if [[ $CV84X6_SIM_CUDA == 1 ]]; then
            active=true
            if [[ $FAULT != kernels ]]; then count=3; fi
            if [[ $FAULT == mismatch ]]; then printf ' '; fi
        fi
        printf '{"topology":"%s","exec_mode":"%s","total_launches":2,"cuda_active":%s,"counters":{"cuda_kernels_launched":%d,"cdma_cmds":%d}}\n' \
            "$CV84X6_SIM_TOPO" "$CV84X6_SIM_EXEC_MODE" "$active" "$count" "$cdma" >"$CV84X6_SIM_REPORT_JSON"
        if [[ ${CV84X6_POISON_ION_MIB:-} == 1024 ]]; then
            for d in 0 1 2 3; do
                if [[ $FAULT == poison && $d == 3 ]]; then continue; fi
                echo "poisoned and released 1024.0 MiB ION on dev=$d OK" >&2
            done
        fi
        if [[ $FAULT == empty ]]; then echo '  '; else echo token; fi ;;
    *) exit 2 ;;
esac
# Simulate llama's timestamp and the plugin writing to the same stderr.
echo '[cv84x6-ggml-stats] graphs=0 fallback=0 mode=npu multi_fullnet=0 cpu_fallback_ops=0' >&2
echo '0.47.707.553 [cv84x6-ggml-stats] graphs=1 fallback=0 mode=npu multi_fullnet=2 cpu_fallback_ops=0' >&2
if [[ $FAULT == fallback ]]; then
    echo '0.47.707.554 [cv84x6-ggml-stats] graphs=1 fallback=1 mode=npu multi_fullnet=1 cpu_fallback_ops=1' >&2
fi
if [[ $FAULT == exit ]]; then exit 9; fi
EOF
chmod +x "$work/sim/test_sim_cuda_parity" "$work/timeout"
for bin in llama-cli llama-completion llama-bench; do ln -s "$work/timeout" "$work/$bin"; done

check() {
    local rc=0
    PATH="$work:$PATH" CV84X6_SIM_CUDA=1 FAULT="$1" bash "$gate" \
        --build-dir "$work" --llama-bin "$work" --model-dir "$work" >"$work/log" 2>&1 || rc=$?
    if [[ $rc != "$2" ]] || ! grep -Fq "$3" "$work/log"; then
        echo "Unexpected selftest result for $1 (exit $rc)" >&2
        cat "$work/log" >&2
        exit 1
    fi
}
check ok 0 'cuda_split_pp4: EXACT_MATCH'
check cdma 1 'unexpected CDMA execution path'
check duplicate 1 'distinct CV84X6 devices'
check empty 1 'failed or returned empty output'
check exit 1 'failed or returned empty output'
check fallback 1 'expected real NPU launches'
check kernels 1 'kernel execution not observed'
check mismatch 1 'greedy mismatch'
check poison 1 'missing 1024 MiB poison on dev=3'
touch "$work/Qwen3.5-4B-Q4_K_M.gguf"
check nan 1 'invalid timing report'
