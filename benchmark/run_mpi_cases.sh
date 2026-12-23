#!/usr/bin/env bash
# Run benchmark cases under mpirun, compare their outputs bitwise with a
# serial run, and print a timing table.
#
# Usage:
#   benchmark/run_mpi_cases.sh <nprocs> <npx> <npz>
#   benchmark/run_mpi_cases.sh --check <nprocs> <npx> <npz>
#   benchmark/run_mpi_cases.sh --help
#
# Arguments:
#   nprocs  Number of MPI processes passed to mpirun -np.
#   npx     Number of process blocks in x.
#   npz     Number of process blocks in z.
#           npx * npz must equal nprocs.
#
# Cases:
#   b01_cart_cfspml_analytic_code
#   b03_import_cfspml_analytic_code
#   large_cart_5000x3000
#
# Environment:
#   CUDA_VISIBLE_DEVICES  Visible GPUs; provide at least nprocs devices so
#                         rank r can select visible device r.
#   MPIRUN                MPI launcher command (default: mpirun).
#   PYTHON                Python executable (default: python3).
#   CGFD2D_WORK_ROOT      Output/config/log root
#                         (default: <repo>/benchmark/output/mpi_test).
#   REUSE_SERIAL=1        Reuse a complete serial reference output directory
#                         if its .done marker and timing file exist.
#   RERUN_SERIAL=1        Force rerunning the serial reference even with
#                         REUSE_SERIAL=1.
#
# Outputs:
#   <work>/serial/<case>/                         serial reference files
#   <work>/mpi_<nprocs>_<npx>x<npz>/<case>/       MPI files
#   <work>/configs/                               generated JSON configs
#   <work>/logs/                                  run logs
#   <work>/timing_<nprocs>_<npx>x<npz>.tsv        timing table
#
# The MPI invocation is:
#   "$MPIRUN" -np "$NPROCS" "$PYTHON" -m cgfd2d <mpi-config.json>
# The serial reference is run without mpirun using process_grid [1, 1].
# Existing output directories are replaced before each run. Use --check to
# validate arguments and print planned paths/commands without executing them.
set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
MPIRUN="${MPIRUN:-mpirun}"

usage() {
  cat <<'USAGE'
Usage: benchmark/run_mpi_cases.sh <nprocs> <npx> <npz>
       benchmark/run_mpi_cases.sh --check <nprocs> <npx> <npz>
       benchmark/run_mpi_cases.sh --help

Run b01_cart_cfspml_analytic_code, b03_import_cfspml_analytic_code, and
large_cart_5000x3000 with mpirun -np <nprocs> and process_grid
[<npx>, <npz>]. Each MPI output directory is compared byte for byte with a
serial run of the same case, and a per-case timing table is printed.

Arguments:
  nprocs  number of MPI processes (must equal npx * npz)
  npx     x-direction process grid size
  npz     z-direction process grid size

Examples:
  # Show this help
  benchmark/run_mpi_cases.sh --help

  # Validate arguments and show planned paths/commands without running
  benchmark/run_mpi_cases.sh --check 4 2 2

  # One GPU, one process
  CUDA_VISIBLE_DEVICES=3 benchmark/run_mpi_cases.sh 1 1 1

  # Two GPUs, two or four processes (use when that many GPUs are free)
  CUDA_VISIBLE_DEVICES=0,1 benchmark/run_mpi_cases.sh 2 1 2
  CUDA_VISIBLE_DEVICES=0,1,2,3 benchmark/run_mpi_cases.sh 4 2 2

Environment:
  CUDA_VISIBLE_DEVICES  GPUs exposed to the ranks (rank r uses visible r)
  MPIRUN                MPI launcher (default: mpirun)
  PYTHON                Python executable (default: python3)
  CGFD2D_WORK_ROOT      Work root (default: benchmark/output/mpi_test)
  REUSE_SERIAL=1        reuse an existing complete serial reference output
  RERUN_SERIAL=1        force rerunning the serial reference

Outputs and timing go under CGFD2D_WORK_ROOT (default ignored by git:
benchmark/output/mpi_test).
USAGE
}

if [[ $# -eq 0 ]]; then
  usage >&2
  exit 2
fi

CHECK_ONLY=0
case "$1" in
  -h|--help)
    usage
    exit 0
    ;;
  --check)
    CHECK_ONLY=1
    shift
    ;;
esac

if [[ $# -ne 3 ]]; then
  echo "error: expected <nprocs> <npx> <npz>" >&2
  usage >&2
  exit 2
fi

NPROCS="$1"
NPX="$2"
NPZ="$3"
for name in NPROCS NPX NPZ; do
  value="${!name}"
  if ! [[ "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: $name must be a positive integer, got '$value'" >&2
    exit 2
  fi
done
if (( NPX * NPZ != NPROCS )); then
  echo "error: process_grid [${NPX}, ${NPZ}] product $((NPX * NPZ)) does not equal nprocs ${NPROCS}" >&2
  exit 2
fi

WORK_ROOT="${CGFD2D_WORK_ROOT:-$REPO/benchmark/output/mpi_test}"
CASE_NAMES=(
  "b01_cart_cfspml_analytic_code"
  "b03_import_cfspml_analytic_code"
  "large_cart_5000x3000"
)

config_for_case() {
  local case_name="$1"
  if [[ "$case_name" == "large_cart_5000x3000" ]]; then
    echo "$REPO/benchmark/cases_large/${case_name}/config.json"
  else
    echo "$REPO/benchmark/cases/${case_name}/config.json"
  fi
}

write_config() {
  local src="$1" dst="$2" out_dir="$3" npx="$4" npz="$5"
  "$PYTHON" - "$src" "$dst" "$out_dir" "$npx" "$npz" <<'PY'
import json
import sys

src, dst, out_dir, npx, npz = sys.argv[1:6]
with open(src, "r", encoding="utf-8") as f:
    cfg = json.load(f)
cfg.setdefault("parallel", {})["process_grid"] = [int(npx), int(npz)]
cfg.setdefault("output", {})["directory"] = out_dir
with open(dst, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
PY
}

elapsed() {
  awk -v start="$1" -v end="$2" 'BEGIN { printf "%.3f", end - start }'
}

run_timed() {
  local log_file="$1"
  shift
  local start end
  start=$(date +%s.%N)
  "$@" >"$log_file" 2>&1
  end=$(date +%s.%N)
  elapsed "$start" "$end"
}

if [[ "$CHECK_ONLY" == "1" ]]; then
  echo "MPI case run check: nprocs=${NPROCS}, process_grid=[${NPX}, ${NPZ}]"
  echo "work_root=${WORK_ROOT}"
  echo "python=${PYTHON}"
  echo "mpirun=${MPIRUN}"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-<unset>}"
  for case_name in "${CASE_NAMES[@]}"; do
    src_cfg="$(config_for_case "$case_name")"
    if [[ ! -f "$src_cfg" ]]; then
      echo "error: missing config: $src_cfg" >&2
      exit 2
    fi
    serial_cfg="$WORK_ROOT/configs/${case_name}_serial.json"
    mpi_cfg="$WORK_ROOT/configs/${case_name}_mpi_${NPROCS}_${NPX}x${NPZ}.json"
    serial_dir="$WORK_ROOT/serial/${case_name}"
    mpi_dir="$WORK_ROOT/mpi_${NPROCS}_${NPX}x${NPZ}/${case_name}"
    echo "case=${case_name}"
    echo "  config=${src_cfg}"
    echo "  serial_output=${serial_dir}"
    echo "  mpi_output=${mpi_dir}"
    echo "  serial_command=${PYTHON} -m cgfd2d ${serial_cfg}"
    echo "  mpi_command=${MPIRUN} -np ${NPROCS} ${PYTHON} -m cgfd2d ${mpi_cfg}"
    echo "  compare=diff -rq ${serial_dir} ${mpi_dir}"
  done
  echo "usage_check=PASS"
  exit 0
fi

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "error: Python executable not found: $PYTHON" >&2
  exit 127
fi
if ! command -v "$MPIRUN" >/dev/null 2>&1; then
  echo "error: MPI launcher not found: $MPIRUN" >&2
  exit 127
fi

CONFIG_DIR="$WORK_ROOT/configs"
LOG_DIR="$WORK_ROOT/logs"
SERIAL_ROOT="$WORK_ROOT/serial"
MPI_ROOT="$WORK_ROOT/mpi_${NPROCS}_${NPX}x${NPZ}"
TIMING_FILE="$WORK_ROOT/timing_${NPROCS}_${NPX}x${NPZ}.tsv"
mkdir -p "$CONFIG_DIR" "$LOG_DIR" "$SERIAL_ROOT" "$MPI_ROOT"

printf "case\tserial_wall_s\tmpi_wall_s\tbitwise\tserial_log\tmpi_log\tdiff_log\n" > "$TIMING_FILE"
overall=0
cd "$REPO"

for case_name in "${CASE_NAMES[@]}"; do
  src_cfg="$(config_for_case "$case_name")"
  serial_cfg="$CONFIG_DIR/${case_name}_serial.json"
  mpi_cfg="$CONFIG_DIR/${case_name}_mpi_${NPROCS}_${NPX}x${NPZ}.json"
  serial_dir="$SERIAL_ROOT/$case_name"
  mpi_dir="$MPI_ROOT/$case_name"
  serial_log="$LOG_DIR/${case_name}_serial.log"
  mpi_log="$LOG_DIR/${case_name}_mpi_${NPROCS}_${NPX}x${NPZ}.log"
  diff_log="$LOG_DIR/${case_name}_diff_${NPROCS}_${NPX}x${NPZ}.log"
  serial_done="$SERIAL_ROOT/${case_name}.done"
  serial_time_file="$SERIAL_ROOT/${case_name}.time"

  printf "=== %s: serial reference\n" "$case_name"
  if [[ "${REUSE_SERIAL:-0}" == "1" && "${RERUN_SERIAL:-0}" != "1" \
        && -f "$serial_done" && -d "$serial_dir" \
        && -f "$serial_time_file" ]]; then
    serial_wall="$(cat "$serial_time_file")"
    printf "reusing serial output %s (wall %s s)\n" "$serial_dir" "$serial_wall"
  else
    rm -rf "$serial_dir" "$serial_done" "$serial_time_file"
    mkdir -p "$serial_dir"
    write_config "$src_cfg" "$serial_cfg" "$serial_dir" 1 1
    printf "running: %s -m cgfd2d %s\n" "$PYTHON" "$serial_cfg"
    serial_wall="$(run_timed "$serial_log" "$PYTHON" -m cgfd2d "$serial_cfg")"
    touch "$serial_done"
    printf "%s\n" "$serial_wall" > "$serial_time_file"
    printf "serial wall=%s s\n" "$serial_wall"
  fi

  printf "=== %s: MPI %d process(es), grid [%d, %d]\n" \
    "$case_name" "$NPROCS" "$NPX" "$NPZ"
  rm -rf "$mpi_dir"
  mkdir -p "$mpi_dir"
  write_config "$src_cfg" "$mpi_cfg" "$mpi_dir" "$NPX" "$NPZ"
  printf "running: %s -np %d %s -m cgfd2d %s\n" \
    "$MPIRUN" "$NPROCS" "$PYTHON" "$mpi_cfg"
  if ! mpi_wall="$(run_timed "$mpi_log" \
      "$MPIRUN" -np "$NPROCS" "$PYTHON" -m cgfd2d "$mpi_cfg")"; then
    printf "FAILED: MPI run for %s; see %s\n" "$case_name" "$mpi_log" >&2
    exit 1
  fi
  printf "MPI wall=%s s\n" "$mpi_wall"

  if diff -rq "$serial_dir" "$mpi_dir" >"$diff_log" 2>&1; then
    result="PASS"
    printf "bitwise comparison: PASS (outputs identical)\n"
  else
    result="FAIL"
    overall=1
    printf "bitwise comparison: FAIL; see %s\n" "$diff_log" >&2
  fi
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "$case_name" "$serial_wall" "$mpi_wall" "$result" \
    "$serial_log" "$mpi_log" "$diff_log" >> "$TIMING_FILE"
done

echo
echo "Timing summary (process count ${NPROCS}, process_grid [${NPX}, ${NPZ}]):"
printf "%-32s %14s %14s %8s\n" "Case" "Serial wall (s)" "MPI wall (s)" "Bitwise"
for case_name in "${CASE_NAMES[@]}"; do
  line="$(grep -m1 "^${case_name}	" "$TIMING_FILE" || true)"
  if [[ -n "$line" ]]; then
    IFS=$'\t' read -r _ serial_wall mpi_wall result _ _ _ <<< "$line"
    printf "%-32s %14s %14s %8s\n" "$case_name" "$serial_wall" "$mpi_wall" "$result"
  fi
done
echo "timing table: $TIMING_FILE"
exit "$overall"
