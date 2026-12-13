#!/bin/bash
# EXPLORATORY analyses (not pre-registered): cold-start prior widening and unmodelled offset charge. See README.md.
# usage: bash run_exploratory.sh <smoke|run|analyze> [out_root=./exploratory_out] [workers=2]
#   smoke    2 seeds of each configuration (about 2 min); checks that everything runs and prints the seed trace
#   run      all sweeps (about 1-1.5 h on 2 CPU cores; resumable: finished per-seed files are skipped)
#   analyze  rerun the analysis scripts on <out_root>, writing <out_root>/tables/*.txt
# Needs the same environment as the repo (pip install -r requirements.txt) and `python` on PATH.
set -u
MODE=${1:-smoke}; ROOT=$(realpath -m "${2:-./exploratory_out}"); W=${3:-2}
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE" || exit 2
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" OMP_NUM_THREADS=1
mkdir -p "$ROOT"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
# sweep <script> <m> <lo> <hi> <outdir> [truth_m]: split [lo,hi] into $W contiguous chunks, one process each
sweep() {
  local script=$1 m=$2 lo=$3 hi=$4 out=$5 tm=${6:-$2} n=$((($4-$3+W)/W)) a b i
  for ((i=0;i<W;i++)); do a=$((lo+i*n)); b=$((a+n-1)); ((b>hi)) && b=$hi; ((a<=hi)) && python "$script" "$m" "$a" "$b" "$out" 5 "$tm" 2>&1 | grep -v "^Warning" & done; wait
}
offset() {  # offset <half-width> <lo> <hi> <dir>
  local h=$1 lo=$2 hi=$3 out=$4 n=$((($3-$2+W)/W)) a b i
  for ((i=0;i<W;i++)); do a=$((lo+i*n)); b=$((a+n-1)); ((b>hi)) && b=$hi; ((a<=hi)) && Q0_HALF=$h python offset_charge_sweep.py 1 "$a" "$b" "$out" 5 2>&1 | grep -v "^Warning" & done; wait
}
analyze() {
  mkdir -p "$ROOT/tables"
  python analyze_cold_start.py "$ROOT" 2>&1 | grep -v "^Warning" > "$ROOT/tables/cold_start_tables.txt"
  python analyze_offset_charge.py "$ROOT/A_m1" "$ROOT/offset" 2>&1 | grep -v "^Warning" > "$ROOT/tables/offset_charge_200seed.txt"
  python analyze_offset_charge.py "$ROOT/A_m1" "$ROOT/offset" 2059 2>&1 | grep -v "^Warning" > "$ROOT/tables/offset_charge_first60seeds.txt"
  python trace_seed.py "$ROOT/B_m5" 2>&1 | grep -v "^Warning" > "$ROOT/tables/trace_5x_filter_median_margin_seed.txt"
  log "tables written to $ROOT/tables"
}
case $MODE in
smoke)
  log "Arm A 1x and 5x, Arm B 5x, offset +-0.5 e: seeds 2000-2001"
  sweep cold_start_sweep.py 1 2000 2001 "$ROOT/A_m1"; sweep cold_start_sweep.py 5 2000 2001 "$ROOT/A_m5"
  sweep cold_start_sweep.py 5 2000 2001 "$ROOT/B_m5" 1; offset 0.5 2000 2001 "$ROOT/offset/q50"
  python trace_seed.py "$ROOT/B_m5" 2000 2>&1 | grep -v "^Warning" ;;
run)
  for m in 1 2 3 5; do log "Arm A ${m}x (seeds 2000-2199)"; sweep cold_start_sweep.py $m 2000 2199 "$ROOT/A_m$m"; done
  for m in 2 3 5;   do log "Arm B ${m}x filter (seeds 2000-2059)"; sweep cold_start_sweep.py $m 2000 2059 "$ROOT/B_m$m" 1; done
  for h in 0.1 0.25 0.5; do q=$(python -c "print(int(round($h*100)))"); log "offset charge +-$h e (seeds 2000-2199)"; offset $h 2000 2199 "$ROOT/offset/q$q"; done
  analyze ;;
analyze) analyze ;;
*) echo "usage: $0 <smoke|run|analyze> [out_root] [workers]"; exit 2 ;;
esac
