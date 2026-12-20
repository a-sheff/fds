#!/bin/bash
#
# Run a representative CI subset of FDS validation cases (Tier 1, Tier 1+2,
# or targeted PR selection via git diff / changed files).
#
# Designed to integrate cleanly with Firebot and Utilities/Scripts/qfds.sh
# without modifying or clobbering full-sweep Validation/*/Current_Results dirs.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FDS_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SELECTOR="$FDS_ROOT/Utilities/Python/scripts/validation_ci_select.py"
MANIFEST="$SCRIPT_DIR/FDS_CI_Val_Cases.json"
QFDS_DEFAULT="$FDS_ROOT/Utilities/Scripts/qfds.sh"

# Defaults
TIER="1"
MODE="tier"
GIT_BASE=""
GIT_HEAD=""
FILES_LIST=()
FILES_FROM=""
DOMAINS=()
TAGS=()
TIER_CAP="2"
ESCALATE_TIER="1"
MAX_RANKS=""
FULL_TABLES=0

OUTDIR="CI_Results"
BUILD_TYPE=""
EXE_PATH=""
MPI_FLAG=""
QUEUE_NAME=""
WALLTIME_VAL=""
JOBPREFIX_VAL="ci_"
RESOURCE_MGR=""
MAXITER=""
STOP_RUNS=0
CHECK_ONLY=0
DRY_RUN=0
DONOTCOPY=0
DELETEFILES=0
OVERWRITE=0
SHOW_SCRIPT=""
SHOW_CMD=""
PYTHON_BIN="${PYTHON:-python3}"

if [ "$(uname)" != "Darwin" ]; then
  MPI_FLAG="-I"
fi

usage() {
  cat <<'EOF'
Usage: FDS_CI_Val_Cases.sh [selection options] [execution options]

Selection options (mutually exclusive modes; default: --tier 1):
  --tier 1|2            Run Tier 1 (30 Fast Core cases) or Tier 1+2 (56 cases)
  --all                 Alias for --tier 2
  --git-diff BASE [HEAD]  Select targeted cases for changed files in git diff
  --files PATH ...      Select targeted cases for explicit repo-relative paths
  --files-from FILE     Read changed repo-relative paths from FILE
  --domain NAME         Filter static tier selection by domain (repeatable)
  --tag NAME            Filter static tier selection by tag (repeatable)
  --tier-cap 1|2        Max tier for targeted PR selection (default: 2)
  --escalate-tier 1|2   Tier used on core/build escalation (default: 1)
  --max-ranks N         Skip cases requiring more than N MPI ranks
  --full-tables         Include companion cases (e.g., Ranz_Marshall Table 2)

Execution options (mirrors Validation/Common_Run_All.sh and qfds.sh):
  -b                    Use debug FDS build (-T db)
  -u                    Use development FDS build (-T dv)
  -e EXE                Use explicit FDS executable path
  -I                    Use Intel MPI FDS build
  -O                    Use Intel Fortran + OpenMPI build (-L)
  -G                    Use GNU + OpenMPI build (-G)
  -q QUEUE              Batch queue name (e.g. batch, firebot)
  -r SLURM|PBS          Resource manager (default: qfds.sh default)
  -w WALLTIME           Walltime limit (SLURM dd-hh:mm:ss or PBS hh:mm:ss)
  -j PREFIX             Job name prefix (default: ci_)
  -m N                  Stop FDS after N time steps (e.g. -m 1 for Stage 3 debug)
  -o DIR                Per-dataset output subdirectory (default: CI_Results)
  -x                    Do not copy input files into output directory
  -y                    Remove existing files in output directory before staging
  -z                    Overwrite existing files in output directory
  -s                    Stop running selected jobs (STOPFDS=1)
  -C                    Check completion status of selected cases
  -n, --dry-run         Print selection, staging, and qfds commands only
  -v                    Pass -v to qfds.sh (show generated batch script)
  -V                    Pass -V to qfds.sh (show qfds.sh command line)
  -h, --help            Show this help message
EOF
}

resolve_abs_path() {
  local target="$1"
  if [[ "$target" == /* ]]; then
    printf '%s\n' "$target"
  else
    printf '%s/%s\n' "$(cd "$(dirname "$target")" && pwd)" "$(basename "$target")"
  fi
}

# Parse options (supports both GNU long options and Common_Run_All.sh short flags)
while [ $# -gt 0 ]; do
  case "$1" in
    --tier)
      MODE="tier"; TIER="$2"; shift 2 ;;
    --all)
      MODE="tier"; TIER="2"; shift ;;
    --git-diff)
      MODE="git-diff"; GIT_BASE="$2"; shift 2
      if [ $# -gt 0 ] && [[ "$1" != -* ]]; then
        GIT_HEAD="$1"; shift
      fi ;;
    --files)
      MODE="files"; shift
      while [ $# -gt 0 ] && [[ "$1" != -* ]]; do
        FILES_LIST+=("$1"); shift
      done ;;
    --files-from)
      MODE="files-from"; FILES_FROM="$2"; shift 2 ;;
    --domain)
      DOMAINS+=("$2"); shift 2 ;;
    --tag)
      TAGS+=("$2"); shift 2 ;;
    --tier-cap)
      TIER_CAP="$2"; shift 2 ;;
    --escalate-tier)
      ESCALATE_TIER="$2"; shift 2 ;;
    --max-ranks)
      MAX_RANKS="$2"; shift 2 ;;
    --full-tables)
      FULL_TABLES=1; shift ;;
    --dry-run|-n)
      DRY_RUN=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    -b)
      BUILD_TYPE="db"; shift ;;
    -u)
      BUILD_TYPE="dv"; shift ;;
    -e)
      EXE_PATH="$(resolve_abs_path "$2")"; MPI_FLAG=""; BUILD_TYPE=""; shift 2 ;;
    -I)
      MPI_FLAG="-I"; EXE_PATH=""; shift ;;
    -O)
      MPI_FLAG="-L"; EXE_PATH=""; shift ;;
    -G)
      MPI_FLAG="-G"; EXE_PATH=""; shift ;;
    -q)
      QUEUE_NAME="$2"; shift 2 ;;
    -r)
      RESOURCE_MGR="$2"; shift 2 ;;
    -w)
      WALLTIME_VAL="$2"; shift 2 ;;
    -j)
      JOBPREFIX_VAL="$2"; shift 2 ;;
    -m)
      MAXITER="$2"; shift 2 ;;
    -o)
      OUTDIR="$2"; shift 2 ;;
    -x)
      DONOTCOPY=1; shift ;;
    -y)
      DELETEFILES=1; OVERWRITE=0; shift ;;
    -z)
      OVERWRITE=1; DELETEFILES=0; shift ;;
    -s)
      STOP_RUNS=1; shift ;;
    -C)
      CHECK_ONLY=1; shift ;;
    -v)
      SHOW_SCRIPT="-v"; shift ;;
    -V)
      SHOW_CMD="-V"; shift ;;
    *)
      echo "Error: unknown option '$1'" >&2
      usage >&2
      exit 2 ;;
  esac
done

# Build selector arguments
SEL_ARGS=("--manifest" "$MANIFEST" "--tier-cap" "$TIER_CAP" "--escalate-tier" "$ESCALATE_TIER")
if [ -n "$MAX_RANKS" ]; then
  SEL_ARGS+=("--max-ranks" "$MAX_RANKS")
fi
if [ "$FULL_TABLES" -eq 1 ]; then
  SEL_ARGS+=("--full-tables")
fi

case "$MODE" in
  tier)
    SEL_ARGS+=("--tier" "$TIER")
    for d in "${DOMAINS[@]+"${DOMAINS[@]}"}"; do
      SEL_ARGS+=("--domain" "$d")
    done
    for t in "${TAGS[@]+"${TAGS[@]}"}"; do
      SEL_ARGS+=("--tag" "$t")
    done
    ;;
  git-diff)
    SEL_ARGS+=("--git-diff" "$GIT_BASE")
    if [ -n "$GIT_HEAD" ]; then
      SEL_ARGS+=("$GIT_HEAD")
    fi
    ;;
  files)
    if [ "${#FILES_LIST[@]}" -eq 0 ]; then
      echo "Error: --files requires at least one path" >&2
      exit 2
    fi
    SEL_ARGS+=("--files" "${FILES_LIST[@]}")
    ;;
  files-from)
    SEL_ARGS+=("--files-from" "$FILES_FROM")
    ;;
esac

# Print summary header in dry-run or check mode
if [ "$DRY_RUN" -eq 1 ]; then
  "$PYTHON_BIN" "$SELECTOR" "${SEL_ARGS[@]}" --format text
  echo ""
fi

TSV_ROWS="$("$PYTHON_BIN" "$SELECTOR" "${SEL_ARGS[@]}" --format tsv)"
if [ -z "$TSV_ROWS" ]; then
  echo "No CI validation simulations selected."
  exit 0
fi

# Check completion mode (-C)
if [ "$CHECK_ONLY" -eq 1 ]; then
  total=0; passed=0; failed=0; missing=0
  while IFS=$'\t' read -r ds fds_file ranks threads aux_csv; do
    [ -z "$ds" ] && continue
    total=$((total + 1))
    stem="${fds_file%.fds}"
    out_file="$SCRIPT_DIR/$ds/$OUTDIR/${stem}.out"
    if [ ! -f "$out_file" ]; then
      printf "MISSING : %s/%s (%s)\n" "$ds" "$fds_file" "$out_file"
      missing=$((missing + 1))
    elif grep -q "STOP: FDS completed successfully" "$out_file"; then
      printf "PASS    : %s/%s\n" "$ds" "$fds_file"
      passed=$((passed + 1))
    else
      printf "FAIL/RUN: %s/%s (no successful completion message in %s)\n" "$ds" "$fds_file" "$out_file"
      failed=$((failed + 1))
    fi
  done <<< "$TSV_ROWS"
  echo ""
  echo "CI validation run summary: total=$total passed=$passed failed_or_running=$failed missing=$missing"
  [ "$passed" -eq "$total" ] && exit 0 || exit 1
fi

# Configure QFDS environment
if [ -n "$MAXITER" ]; then
  export STOPFDSMAXITER="$MAXITER"
fi
if [ "$STOP_RUNS" -eq 1 ]; then
  export STOPFDS=1
fi
if [ -n "$RESOURCE_MGR" ]; then
  export RESOURCE_MANAGER="$RESOURCE_MGR"
fi

# Respect pre-set $QFDS (Firebot pattern), otherwise construct from qfds.sh
if [ -z "${QFDS:-}" ]; then
  QFDS_BASE="$QFDS_DEFAULT"
else
  QFDS_BASE="$QFDS"
fi

CLEANED_DIRS=""
submitted=0

while IFS=$'\t' read -r ds fds_file ranks threads aux_csv; do
  [ -z "$ds" ] && continue
  ds_dir="$SCRIPT_DIR/$ds"
  in_dir="$ds_dir/FDS_Input_Files"
  run_dir="$ds_dir/$OUTDIR"

  if [ ! -f "$in_dir/$fds_file" ]; then
    echo "Error: missing input file $in_dir/$fds_file" >&2
    exit 1
  fi

  # Stage input file and any &CATF auxiliary files
  if [ "$STOP_RUNS" -eq 0 ] && [ "$DONOTCOPY" -eq 0 ]; then
    if [ "$DRY_RUN" -eq 1 ]; then
      if [ -n "$aux_csv" ]; then
        echo "[stage] mkdir -p $ds/$OUTDIR && cp $ds/FDS_Input_Files/{$fds_file,$aux_csv} -> $ds/$OUTDIR/"
      else
        echo "[stage] mkdir -p $ds/$OUTDIR && cp $ds/FDS_Input_Files/$fds_file -> $ds/$OUTDIR/"
      fi
    else
      if [ -d "$run_dir" ] && [ -n "$(ls -A "$run_dir" 2>/dev/null)" ]; then
        if [ "$DELETEFILES" -eq 1 ]; then
          case " $CLEANED_DIRS " in
            *" $run_dir "*) ;;
            *) rm -f "$run_dir"/*; CLEANED_DIRS="$CLEANED_DIRS $run_dir" ;;
          esac
        elif [ "$OVERWRITE" -eq 0 ]; then
          echo "Error: $run_dir already exists and is non-empty. Pass -y (clean) or -z (overwrite)." >&2
          exit 1
        fi
      else
        mkdir -p "$run_dir"
      fi
      cp "$in_dir/$fds_file" "$run_dir/"
      if [ -n "$aux_csv" ]; then
        IFS=',' read -r -a aux_arr <<< "$aux_csv"
        for aux_f in "${aux_arr[@]}"; do
          [ -z "$aux_f" ] && continue
          if [ ! -f "$in_dir/$aux_f" ]; then
            echo "Error: missing auxiliary file $in_dir/$aux_f for $ds/$fds_file" >&2
            exit 1
          fi
          cp "$in_dir/$aux_f" "$run_dir/"
        done
      fi
    fi
  fi

  # Assemble qfds command (array-safe for paths containing spaces)
  cmd=("$QFDS_BASE")
  [ -n "$WALLTIME_VAL" ]  && cmd+=("-w" "$WALLTIME_VAL")
  [ -n "$SHOW_CMD" ]      && cmd+=("$SHOW_CMD")
  [ -n "$SHOW_SCRIPT" ]   && cmd+=("$SHOW_SCRIPT")
  [ -n "$BUILD_TYPE" ]    && cmd+=("-T" "$BUILD_TYPE")
  [ -n "$MPI_FLAG" ]      && cmd+=("$MPI_FLAG")
  [ -n "$EXE_PATH" ]      && cmd+=("-e" "$EXE_PATH")
  [ -n "$JOBPREFIX_VAL" ] && cmd+=("-j" "$JOBPREFIX_VAL")
  [ -n "$QUEUE_NAME" ]    && cmd+=("-q" "$QUEUE_NAME")
  if [ "$ranks" -gt 1 ]; then
    cmd+=("-p" "$ranks")
  fi
  if [ "$threads" -gt 1 ]; then
    cmd+=("-o" "$threads")
  fi
  cmd+=("-d" "$ds/$OUTDIR" "$fds_file")

  if [ "$DRY_RUN" -eq 1 ]; then
    printf '[run]   '
    printf '%q ' "${cmd[@]}"
    printf '\n'
  else
    (cd "$SCRIPT_DIR" && "${cmd[@]}")
  fi
  submitted=$((submitted + 1))
done <<< "$TSV_ROWS"

if [ "$DRY_RUN" -eq 1 ]; then
  echo ""
  echo "Dry-run complete: $submitted case(s) ready."
else
  echo "Submitted $submitted CI validation case(s) into */$OUTDIR."
fi
