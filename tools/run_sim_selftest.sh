#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# CV84X6 Full-Stack Simulator Self-Test & Calibration Regression Suite
# Runs entirely on a host machine (no EVB hardware required):
#   [S1] 6-Topology Probe & Simulator Unit Tests (topologies, timing anchors, 1/2/4-chip C2C E2E)
#   [S2] CUDA vs CPU Parity Gate (auto-detects GPU; runs CPU-only parity if no GPU present)
#   [S3] 1/2/4-Chip Real-Model Functional & Poison Regression (optional: requires --model-dir & --llama-bin)
#   [S4] < 5.0% Calibration Timing Regression Gate (optional: requires --model-dir & --llama-bin)
#
# Usage:
#   tools/run_sim_selftest.sh [--build-dir DIR] [--llama-bin DIR] [--model-dir DIR] [--skip-cuda] [--skip-models]
#
# Environment variables (overridden by CLI flags):
#   CV84X6_BUILD_DIR  - Simulator build dir containing sim/libcv84x6_sim_bmlib.so & libggml-cv84x6.so
#   LLAMA_BUILD_DIR   - Upstream llama.cpp build dir (or bin dir containing llama-cli/llama-bench/llama-completion)
#   CV84X6_MODEL_DIR  - Directory containing GGUF test models (optional; enables S3 & S4 real-model checks)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BUILD_DIR="${CV84X6_BUILD_DIR:-}"
LLAMA_DIR="${LLAMA_BUILD_DIR:-}"
MODEL_DIR="${CV84X6_MODEL_DIR:-}"
SKIP_CUDA=0
SKIP_MODELS=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-dir)   BUILD_DIR="$2"; shift 2 ;;
        --llama-bin)   LLAMA_DIR="$2"; shift 2 ;;
        --model-dir)   MODEL_DIR="$2"; shift 2 ;;
        --skip-cuda)   SKIP_CUDA=1; shift ;;
        --skip-models) SKIP_MODELS=1; shift ;;
        -h|--help)
            sed -n '2,18p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "${BUILD_DIR}" ]]; then
    for cand in "${REPO_ROOT}/build-sim-host" "${REPO_ROOT}/build-sim" "${REPO_ROOT}/build"; do
        if [[ -f "${cand}/sim/libcv84x6_sim_bmlib.so" ]]; then
            BUILD_DIR="${cand}"
            break
        fi
    done
fi

if [[ -z "${BUILD_DIR}" || ! -f "${BUILD_DIR}/sim/libcv84x6_sim_bmlib.so" ]]; then
    echo "ERROR: libcv84x6_sim_bmlib.so not found. Build with -DCV84X6_BUILD_SIM=ON and pass --build-dir." >&2
    exit 1
fi

BUILD_DIR="$(realpath "${BUILD_DIR}")"
SIM_DIR="${BUILD_DIR}/sim"
SIM_SO="${SIM_DIR}/libcv84x6_sim_bmlib.so"
PLUGIN_SO="${BUILD_DIR}/libggml-cv84x6.so"

LLAMA_BIN=""
if [[ -n "${LLAMA_DIR}" ]]; then
    if [[ -x "${LLAMA_DIR}/llama-bench" ]]; then
        LLAMA_BIN="$(realpath "${LLAMA_DIR}")"
    elif [[ -x "${LLAMA_DIR}/bin/llama-bench" ]]; then
        LLAMA_BIN="$(realpath "${LLAMA_DIR}/bin")"
    else
        echo "ERROR: llama-bench not found under --llama-bin ${LLAMA_DIR}" >&2
        exit 1
    fi
fi

TMP_WORK="$(mktemp -d)"
cleanup() { rm -rf "${TMP_WORK}"; }
trap cleanup EXIT

echo "=== CV84X6 Simulator Selftest Suite ==="
echo "  BUILD_DIR : ${BUILD_DIR}"
echo "  SIM_SO    : ${SIM_SO}"
echo "  LLAMA_BIN : ${LLAMA_BIN:-<not provided; unit-only mode>}"
echo "  MODEL_DIR : ${MODEL_DIR:-<not provided; real-model gates skipped>}"

# ---------------------------------------------------------------------------
# [S1] 6-Topology Probe & Core Simulator Unit Tests
# ---------------------------------------------------------------------------
echo "--- [S1] 6-Topology Probe & Simulator Unit Tests ---"
for ut in test_sim_topologies test_sim_timing test_sim_e2e_bmlib; do
    BIN="${SIM_DIR}/${ut}"
    if [[ ! -x "${BIN}" ]]; then
        echo "ERROR: missing simulator test binary: ${BIN}" >&2
        exit 1
    fi
    if [[ "${ut}" == "test_sim_e2e_bmlib" && -x "${SIM_DIR}/cv84x6-sim-report" ]]; then
        "${BIN}" "${SIM_DIR}/cv84x6-sim-report"
    else
        "${BIN}"
    fi
done

if [[ -n "${LLAMA_BIN}" && -f "${PLUGIN_SO}" && -x "${LLAMA_BIN}/llama-cli" ]]; then
    for topo in single_soc single_ep dual_c2c dual_pcie quad_pcie_sw quad_pcie_cascade; do
        exp_devs=1
        [[ "${topo}" == dual_* ]] && exp_devs=2
        [[ "${topo}" == quad_* ]] && exp_devs=4
        PROBE_OUT="$(LD_LIBRARY_PATH="${SIM_DIR}:${LLAMA_BIN}:${LD_LIBRARY_PATH:-}" \
            GGML_BACKEND_PATH="${PLUGIN_SO}" LD_PRELOAD="${SIM_SO}" \
            CV84X6_SIM_TOPO="${topo}" CV84X6_SIM_EXEC_MODE=timing_only CV84X6_SIM_CUDA=0 \
            timeout -k 5 30 "${LLAMA_BIN}/llama-cli" --list-devices < /dev/null 2>&1)"
        found_devs="$(echo "${PROBE_OUT}" | grep -cE "CV84X6" || true)"
        if [[ "${found_devs}" -lt "${exp_devs}" ]]; then
            echo "ERROR: 6-topology probe failed for ${topo}: expected >=${exp_devs} CV84X6 device(s), got ${found_devs}" >&2
            echo "${PROBE_OUT}" >&2
            exit 1
        fi
        echo "  [OK] llama-cli --list-devices (${topo}): ${found_devs} device lines"
    done
fi
echo "[PASS] S1 6-topology probe & unit tests passed"

# ---------------------------------------------------------------------------
# [S2] CUDA vs CPU Parity Gate
# ---------------------------------------------------------------------------
echo "--- [S2] CUDA vs CPU Parity Gate ---"
CUDA_TEST="${SIM_DIR}/test_sim_cuda_parity"
if [[ ! -x "${CUDA_TEST}" ]]; then
    echo "ERROR: missing ${CUDA_TEST}" >&2
    exit 1
fi
CV84X6_SIM_CUDA=0 "${CUDA_TEST}"
if [[ "${SKIP_CUDA}" -eq 0 ]]; then
    CV84X6_SIM_CUDA=auto "${CUDA_TEST}"
fi
echo "[PASS] S2 CUDA vs CPU parity passed"

if [[ "${SKIP_MODELS}" -eq 1 || -z "${MODEL_DIR}" || -z "${LLAMA_BIN}" || ! -f "${PLUGIN_SO}" ]]; then
    echo "=== Simulator Selftest COMPLETE (S1+S2 passed; S3+S4 skipped: no --model-dir/--llama-bin) ==="
    exit 0
fi

# ---------------------------------------------------------------------------
# [S3] 1/2/4-Chip Real-Model Functional & Poison Regression
# ---------------------------------------------------------------------------
echo "--- [S3] 1/2/4-Chip Functional & Poison Regression ---"
M06="${MODEL_DIR}/Qwen3-0.6B-Q4_K_M.gguf"
COMP_BIN="${LLAMA_BIN}/llama-completion"
if [[ -f "${M06}" && -x "${COMP_BIN}" ]]; then
    PROMPT="The capital of France is"
    run_greedy() {
        local label="$1"; shift
        local log="${TMP_WORK}/s3_${label}.log"
        local out
        out="$(env LD_LIBRARY_PATH="${SIM_DIR}:${LLAMA_BIN}:${LD_LIBRARY_PATH:-}" \
            GGML_BACKEND_PATH="${PLUGIN_SO}" LD_PRELOAD="${SIM_SO}" \
            CV84X6_GGML_STATS=1 "$@" \
            timeout -k 10 300 "${COMP_BIN}" -m "${M06}" -no-cnv -p "${PROMPT}" -n 8 \
            --temp 0 --seed 42 -fa 1 -lm none --no-display-prompt < /dev/null 2>"${log}")"
        if ! grep -q "fallback=0" "${log}"; then
            echo "ERROR: [${label}] expected fallback=0" >&2
            cat "${log}" >&2
            exit 1
        fi
        printf '%s' "${out}" | tr '\n' ' ' | sed 's/^ *//;s/ *$//'
    }

    GOLD="$(run_greedy soc_cpu CV84X6_SIM_TOPO=single_soc CV84X6_SIM_EXEC_MODE=full_cpu CV84X6_SIM_CUDA=0)"
    echo "  [GOLD] single_soc CPU : ${GOLD}"

    for cfg in \
        "dual_c2c_tp2|CV84X6_SIM_TOPO=dual_c2c CV84X6_MULTI_MODE=tp CV84X6_SIM_EXEC_MODE=full_cpu CV84X6_SIM_CUDA=0" \
        "dual_c2c_tp2_c2c0|CV84X6_SIM_TOPO=dual_c2c CV84X6_MULTI_MODE=tp CV84X6_C2C_ALLREDUCE=0 CV84X6_SIM_EXEC_MODE=full_cpu CV84X6_SIM_CUDA=0" \
        "dual_c2c_pp2|CV84X6_SIM_TOPO=dual_c2c CV84X6_MULTI_MODE=pp CV84X6_SIM_EXEC_MODE=full_cpu CV84X6_SIM_CUDA=0" \
        "quad_sw_tp4|CV84X6_SIM_TOPO=quad_pcie_sw CV84X6_MULTI_MODE=tp CV84X6_SIM_EXEC_MODE=full_cpu CV84X6_SIM_CUDA=0" \
        "quad_cas_tp4_poison|CV84X6_SIM_TOPO=quad_pcie_cascade CV84X6_MULTI_MODE=tp CV84X6_SIM_EXEC_MODE=full_cpu CV84X6_SIM_CUDA=0 CV84X6_SIM_POISON=1 CV84X6_POISON_ION_MIB=1024" \
        "quad_cas_pp4_poison|CV84X6_SIM_TOPO=quad_pcie_cascade CV84X6_MULTI_MODE=pp CV84X6_SIM_EXEC_MODE=full_cpu CV84X6_SIM_CUDA=0 CV84X6_SIM_POISON=1 CV84X6_POISON_ION_MIB=1024"; do
        name="${cfg%%|*}"
        env_str="${cfg#*|}"
        # shellcheck disable=SC2086
        GOT="$(run_greedy "${name}" ${env_str})"
        if [[ "${GOT}" != "${GOLD}" ]]; then
            echo "ERROR: [${name}] greedy mismatch!" >&2
            echo "  GOLD: ${GOLD}" >&2
            echo "  GOT : ${GOT}" >&2
            exit 1
        fi
        echo "  [OK]   ${name}: EXACT_MATCH (fallback=0)"
    done
    echo "[PASS] S3 1/2/4-chip functional & poison regression passed"
else
    echo "  [SKIP] S3: ${M06} or ${COMP_BIN} not present"
fi

# ---------------------------------------------------------------------------
# [S4] < 5.0% Calibration Timing Regression Gate
# ---------------------------------------------------------------------------
echo "--- [S4] < 5.0% Calibration Timing Regression Gate ---"
M4B="${MODEL_DIR}/Qwen3.5-4B-Q4_K_M.gguf"
if [[ -f "${M4B}" && -x "${LLAMA_BIN}/llama-bench" ]]; then
    check_timing() {
        local model_path="$1" label="$2" ub="$3" ref_pp="$4" ref_tg="$5" max_pp_err="$6" max_tg_err="$7"; shift 7
        local rep="${TMP_WORK}/s4_${label}.json"
        env LD_LIBRARY_PATH="${SIM_DIR}:${LLAMA_BIN}:${LD_LIBRARY_PATH:-}" \
            GGML_BACKEND_PATH="${PLUGIN_SO}" LD_PRELOAD="${SIM_SO}" \
            CV84X6_SIM_EXEC_MODE=timing_only CV84X6_SIM_REPORT_JSON="${rep}" "$@" \
            timeout -k 10 240 "${LLAMA_BIN}/llama-bench" \
            -m "${model_path}" -p 512 -n 4 -r 1 -fa 1 -lm none -b 2048 -ub "${ub}" >/dev/null 2>&1
        python3 - "${label}" "${rep}" "${ref_pp}" "${ref_tg}" "${max_pp_err}" "${max_tg_err}" << 'PYEOF'
import json, sys
label, rep = sys.argv[1], sys.argv[2]
rpp, rtg = float(sys.argv[3]), float(sys.argv[4])
mpp, mtg = float(sys.argv[5]), float(sys.argv[6])
d = json.load(open(rep))
pp, tg = d["predicted_prefill_tps"], d["predicted_decode_tps"]
epp = abs(pp - rpp) / rpp * 100.0 if rpp > 0 else 0.0
etg = abs(tg - rtg) / rtg * 100.0 if rtg > 0 else 0.0
print(f"  [{label:22s}] pp={pp:7.2f} vs {rpp:7.2f} (err={epp:4.2f}%) | tg={tg:6.2f} vs {rtg:6.2f} (err={etg:4.2f}%)")
if epp > mpp or etg > mtg:
    print(f"ERROR: [{label}] exceeded calibration threshold ({mpp}%/{mtg}%)!", file=sys.stderr)
    sys.exit(1)
PYEOF
    }

    check_timing "${M4B}" "q35_4b_soc_4c"      512  2272.90 34.92 5.0 5.0 CV84X6_SIM_TOPO=single_soc
    check_timing "${M4B}" "q35_4b_ep_4c"       512  2143.74 34.07 5.0 5.0 CV84X6_SIM_TOPO=single_ep
    check_timing "${M4B}" "q35_4b_tp2_c2c1"    512  3201.84 61.21 5.0 5.0 CV84X6_SIM_TOPO=dual_c2c CV84X6_MULTI_MODE=tp
    check_timing "${M4B}" "q35_4b_tp2_c2c0"    512  1973.32 27.50 10.0 5.0 CV84X6_SIM_TOPO=dual_c2c CV84X6_MULTI_MODE=tp CV84X6_C2C_ALLREDUCE=0
    check_timing "${M4B}" "q35_4b_pp2_ub2k"    2048 2967.74 33.59 5.0 5.0 CV84X6_SIM_TOPO=dual_c2c CV84X6_MULTI_MODE=pp

    M27B="${MODEL_DIR}/Qwen3.8-27B-UD-Q4_K_M.gguf"
    if [[ -f "${M27B}" ]]; then
        check_timing "${M27B}" "q38_27b_tp2_c2c0"    512  566.35 7.67 5.0 5.0 CV84X6_SIM_TOPO=dual_c2c CV84X6_MULTI_MODE=tp CV84X6_C2C_ALLREDUCE=0
        check_timing "${M27B}" "q38_27b_tp2_hostxfer" 512 302.36 6.84 5.0 5.0 CV84X6_SIM_TOPO=dual_pcie CV84X6_MULTI_MODE=tp CV84X6_FORCE_HOST_XFER=1
        check_timing "${M27B}" "q38_27b_pp2_ub2k"    2048 620.28 5.86 5.0 5.0 CV84X6_SIM_TOPO=dual_c2c CV84X6_MULTI_MODE=pp
    fi
    echo "[PASS] S4 calibration timing regression gate passed"
else
    echo "  [SKIP] S4: ${M4B} not present"
fi

echo "=== CV84X6 Simulator Selftest Suite ALL PASSED ==="
