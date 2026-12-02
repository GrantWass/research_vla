#!/usr/bin/env bash
# Generalist round 1 (docs/generalist_dataset.md): 10 tasks x 8 demos, one `make record`
# session per phrasing. The recorder refuses an existing directory, so each run gets its
# own dir, demos/generalist/<task>_p<N>[_b, _c ...]; `merge` joins them into one dataset.
#
#   scripts/record_generalist.sh status          saved / wanted per run, and the next 3 runs
#                                                (NEXT_N=5 for more) with each demo's layout
#   scripts/record_generalist.sh next            record the next unfinished run
#   scripts/record_generalist.sh all             every unfinished run, one after another
#   scripts/record_generalist.sh <task> <N>      record phrasing N of <task>
#   scripts/record_generalist.sh merge           all finished runs -> demos/generalist_v1
#
# ROUND=2 (30 demos, docs/generalist_dataset.md "Round 2"): pushes in new directions, place
# skills that start holding the object, two-step stacking. ONE recorder session runs all 30
# in order (teleop --plan), each episode with its own prompt and layout:
#   ROUND=2 scripts/record_generalist.sh status   progress x/30 and the next episodes
#   ROUND=2 scripts/record_generalist.sh next     record (all, or the rest after a q), in
#                                                 demos/generalist2/session_a, _b, ...
#   ROUND=2 scripts/record_generalist.sh merge    -> demos/generalist2_v1
#
# Keys (make record): Space start, Enter save, r discard, q quit. Arms hover between episodes.
# Runs marked "hold" start each episode by opening the close arm's gripper: put the object
# between its jaws by hand, Space closes them and recording starts (teleop --start-holding).
set -euo pipefail
cd "$(dirname "$0")/.."
ROUND=${ROUND:-1}
PY=${LEROBOT_PY:-$HOME/lerobot_robot_piper/.venv/bin/python}

# task|phrasing|episodes|instruction[|hold]  (doc table, phrasings rotate 3/3/2 or 4/4)
if [ "$ROUND" = 2 ]; then
ROOT=${GENERALIST_ROOT:-demos/generalist2}
RUNS=$(cat <<'EOF'
push_duck|1|2|push the duck right
push_duck|2|2|push the duck left
push_duck|3|2|push the duck forward
push_needoh|1|2|push the needoh right
push_needoh|2|2|push the needoh left
push_cube_fwd|1|2|push the rubik's cube forward
held_put_down|1|2|put down the rubik's cube|hold
held_put_down|2|2|put down the duck|hold
held_put_down|3|1|set the needoh down on the table|hold
held_put_down|4|1|drop the orange|hold
held_in_bowl|1|2|put the rubik's cube in the bowl|hold
held_in_bowl|2|2|put the duck in the bowl|hold
stack_in_bowl|1|3|put the duck in the bowl and then put the needoh on top of it
stack_in_bowl|2|3|put the needoh in the bowl and then put the rubik's cube on top of it
stack_in_bowl|3|2|put the rubik's cube in the bowl and then put the duck on top of it
EOF
)
else
ROOT=${GENERALIST_ROOT:-demos/generalist}
RUNS=$(cat <<'EOF'
pick_duck|1|3|pick up the yellow duck
pick_duck|2|3|grab the rubber duck
pick_duck|3|2|lift the duck
pick_orange|1|3|pick up the orange
pick_orange|2|3|grab the orange
pick_orange|3|2|lift the orange
cube_in_bowl|1|3|put the rubik's cube in the bowl
cube_in_bowl|2|3|place the cube into the bowl
cube_in_bowl|3|2|drop the rubik's cube in the bowl
needoh_in_bowl|1|3|put the blue needoh in the bowl
needoh_in_bowl|2|3|place the squishy ball into the bowl
needoh_in_bowl|3|2|drop the needoh in the bowl
duck_in_bowl|1|3|put the duck in the bowl
duck_in_bowl|2|3|place the rubber duck into the bowl
duck_in_bowl|3|2|drop the yellow duck in the bowl
orange_out_of_bowl|1|3|take the orange out of the bowl
orange_out_of_bowl|2|3|remove the orange from the bowl
orange_out_of_bowl|3|2|get the orange out of the bowl
push_cube|1|4|push the rubik's cube left
push_cube|2|4|push the rubik's cube right
push_bowl|1|4|push the bowl forward
push_bowl|2|4|push the bowl back
needoh_next_to_orange|1|3|put the needoh next to the orange
needoh_next_to_orange|2|3|place the blue needoh beside the orange
needoh_next_to_orange|3|2|move the needoh next to the orange
orange_next_to_duck|1|3|put the orange next to the duck
orange_next_to_duck|2|3|place the orange beside the yellow duck
orange_next_to_duck|3|2|move the orange next to the duck
EOF
)
fi
TOTAL=$(awk -F'|' '{n += $3} END {print n}' <<<"$RUNS")

# A dataset the recorder closed properly. info.json is rewritten after every episode, but the
# episode index (meta/episodes) and the data parquet's footer only land at finalize: a session
# killed hard (kill -9, power cut) leaves info.json counting episodes that cannot be loaded.
finished() { [ -f "$1/meta/info.json" ] && compgen -G "$1/meta/episodes/chunk-*/file-*.parquet" >/dev/null; }

# Episodes saved across a run's finished dirs (<task>_p<N>, <task>_p<N>_b, ...).
saved() {
  local n=0 d e
  for d in "$ROOT/$1_p$2" "$ROOT/$1_p$2"_?; do
    finished "$d" || continue
    e=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['total_episodes'])" "$d/meta/info.json")
    n=$((n + e))
  done
  echo "$n"
}

# First unused dir for a run: <task>_p<N>, then _b, _c, ...
new_dir() {
  local d="$ROOT/$1_p$2" s
  [ -e "$d" ] || { echo "$d"; return; }
  for s in b c d e f g h; do [ -e "${d}_$s" ] || { echo "${d}_$s"; return; }; done
  echo "too many partial dirs for $d" >&2; exit 1
}

# Rows of the doc's 8-demo schedule this run still needs (skips the $3 already saved).
schedule() {
  local task=$1 p=$2 done=${3:-0} first last
  if [[ $task == push_* ]]; then first=$(( (p - 1) * 4 + 1 )); last=$((first + 3))
  else first=$(( (p - 1) * 3 + 1 )); last=$((first + 2)); [ "$last" -gt 8 ] && last=8; fi
  local rows=(
    "1 front-left, no other objects"
    "2 front-right, 1 other object"
    "3 back-left, 2 other objects"
    "4 back-right, all 4 other objects"
    "5 center, 1 other, target rotated / upside down"
    "6 near the arm base, 2 others"
    "7 far edge of reach, all 4 others, RECOVERY: miss the first grasp on purpose, regrasp"
    "8 anywhere, all 4 others, different cloth or lighting"
  )
  if [ "$ROUND" = 2 ]; then
    case $task in
      push_*) echo "    vary where the object starts, other objects on the table in one of the two;"
              echo "    push it ~10-15 cm the way the prompt says (same left/right as round 1), back to hover" ;;
      held_*) echo "    starts HOLDING: at the prompt put the object in the close arm's jaws, Space closes them;"
              echo "    then lower, open, lift clear, back to hover; move the bowl / spot every demo" ;;
      stack_*) echo "    one episode, both objects: first into the bowl, then straight to the second"
               echo "    (do NOT stop at the hover in between: the hover ends a run), second on top, hover" ;;
    esac
    return
  fi
  first=$((first + done))
  local i; for ((i = first; i <= last; i++)); do echo "    demo ${rows[$((i - 1))]}"; done
}

record() {
  local task=$1 p=$2 line want instr have dir flags=""
  line=$(echo "$RUNS" | awk -F'|' -v t="$task" -v p="$p" '$1 == t && $2 == p')
  [ -n "$line" ] || { echo "no run $task phrasing $p (see: $0 status)"; exit 2; }
  want=$(cut -d'|' -f3 <<<"$line"); instr=$(cut -d'|' -f4 <<<"$line")
  [ "$(cut -d'|' -f5 <<<"$line")" = hold ] && flags=--start-holding
  have=$(saved "$task" "$p")
  [ "$have" -lt "$want" ] || { echo "$task p$p already has $have/$want"; return; }
  dir=$(new_dir "$task" "$p")
  echo "== $task, phrasing $p: \"$instr\" -> $dir ($((want - have)) to go, $have saved)"
  echo "   schedule (doc): move the bowl every demo in bowl tasks; end by lifting 5-10 cm, hold, Enter"
  schedule "$task" "$p" "$have"
  mkdir -p "$ROOT"
  make record DIR="$dir" INSTR="$instr" EPISODES=$((want - have)) RECORD_FLAGS="$flags" || {
    echo "== run stopped early: episodes saved before the stop are kept in $dir."
    echo "   Check the arms (make status), then: $0 next  (records only what is missing, in a new dir)"
    exit 1
  }
}

# Round 2 as one plan: every run's episodes in order, `instruction|hold|layout note`.
LAYOUT_PUSH=("front-left, alone" "back-right, 2 other objects" "center, all objects out" "near the base, 1 other object")
LAYOUT_DOWN=("set it down front-left, table clear" "set it down back-right, 2 other objects around")
LAYOUT_BOWL=("bowl front-left, table clear" "bowl back-right, 2 other objects around")
LAYOUT_STACK=("bowl center, both objects to its left" "bowl back-left, objects spread, 1 extra object" "bowl front-right, all objects out")
plan() {
  local k=0 task p want instr hold i note group last=""
  while IFS='|' read -r task p want instr hold; do
    group=${task%%_*}; [ "$group" = "$last" ] || k=0; last=$group  # layouts restart per group
    for ((i = 0; i < want; i++)); do
      case $task in
        push_*) note="${LAYOUT_PUSH[$((k % 4))]}; push it 10-15 cm, back to the hover" ;;
        held_put_down) note="${LAYOUT_DOWN[$((k % 2))]}; open, lift clear, back to the hover" ;;
        held_in_bowl) note="${LAYOUT_BOWL[$((k % 2))]}; open over it, lift clear, back to the hover" ;;
        stack_*) note="${LAYOUT_STACK[$((k % 3))]}; NO stop at the hover between the two" ;;
        *) note="" ;;
      esac
      echo "$instr|$hold|$note"; k=$((k + 1))
    done
  done <<<"$RUNS"
}

# Episodes saved so far across the session dirs (they record the plan in order).
session_saved() {
  local n=0 d
  for d in "$ROOT"/session_?; do
    finished "$d" || continue
    n=$((n + $("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['total_episodes'])" "$d/meta/info.json")))
  done
  echo "$n"
}

session() {
  local have dir s
  have=$(session_saved)
  [ "$have" -lt "$TOTAL" ] || { echo "all $TOTAL recorded; run: ROUND=2 $0 merge"; exit 0; }
  mkdir -p "$ROOT"
  plan > "$ROOT/plan.txt"
  dir=""
  for s in a b c d e f g h i j; do [ -e "$ROOT/session_$s" ] || { dir="$ROOT/session_$s"; break; }; done
  [ -n "$dir" ] || { echo "too many session dirs in $ROOT"; exit 1; }
  echo "== round 2: $((TOTAL - have)) of $TOTAL to go ($have saved) -> $dir"
  echo "   each episode's prompt and layout are shown before its Space; r redoes it, q stops"
  echo "   (ROUND=2 $0 next carries on from there)"
  make record DIR="$dir" INSTR="(plan)" RECORD_FLAGS="--plan $ROOT/plan.txt --plan-skip $have" || {
    echo "== session stopped early: episodes saved before the stop are kept in $dir."
    echo "   Check the arms (make status), then: ROUND=2 $0 next"
    exit 1
  }
}

if [ "$ROUND" = 2 ]; then
  case "${1:-status}" in
    status)
      have=$(session_saved)
      echo "round 2: $have/$TOTAL saved"
      for d in "$ROOT"/session_?; do
        [ -e "$d" ] && ! finished "$d" && echo "  $d was not closed properly (killed?): not counted, not merged"
      done
      plan | tail -n +$((have + 1)) | head -n "${NEXT_N:-5}" | awk -F'|' -v n="$have" '
        NR == 1 { print "next up:" }
        { printf "  %d. %s%s\n       %s\n", n + NR, $1, ($2 == "hold" ? "  [starts holding]" : ""), $3 }'
      exit 0 ;;
    next|all) session; exit 0 ;;
    merge) ;;  # below, shared with round 1
    *) sed -n '2,23p' "$0"; exit 2 ;;
  esac
fi

case "${1:-status}" in
  status)
    total=0; next=""
    while IFS='|' read -r task p want instr _; do
      have=$(saved "$task" "$p"); total=$((total + have))
      mark=" "; [ "$have" -ge "$want" ] && mark="x"
      [ -z "$next" ] && [ "$have" -lt "$want" ] && next="$task $p"
      printf "[%s] %-22s p%s %d/%d  %s\n" "$mark" "$task" "$p" "$have" "$want" "$instr"
      for d in "$ROOT/${task}_p$p" "$ROOT/${task}_p$p"_?; do
        [ -e "$d" ] && ! finished "$d" && echo "      $d was not closed properly (killed?): not counted, not merged"
      done
    done <<<"$RUNS"
    echo "total $total/$TOTAL; next: ${next:-none (run: $0 merge)}"
    # The next few unfinished runs, with the layout of each demo still to record.
    shown=0
    while IFS='|' read -r task p want instr _; do
      [ "$shown" -lt "${NEXT_N:-3}" ] || break
      have=$(saved "$task" "$p"); [ "$have" -lt "$want" ] || continue
      [ "$shown" -eq 0 ] && echo && echo "next up (each line is one demo; run with: $0 next):"
      shown=$((shown + 1))
      echo "  $shown. $task p$p: \"$instr\" ($((want - have)) to go)"
      schedule "$task" "$p" "$have"
    done <<<"$RUNS"
    ;;
  next)
    # Pick the run inside the loop, record outside it: the loop's stdin is the run list,
    # and the recorder needs the terminal's stdin for its keys.
    run=""
    while IFS='|' read -r task p want instr _; do
      if [ "$(saved "$task" "$p")" -lt "$want" ]; then run="$task $p"; break; fi
    done <<<"$RUNS"
    [ -n "$run" ] || { echo "all $TOTAL recorded; run: $0 merge"; exit 0; }
    record $run
    ;;
  all)
    # Every unfinished run back to back, one recorder session each. q (or a fault) stops
    # it, keeping what is saved; run `all` again to carry on where it stopped.
    while :; do
      run="" short=""
      while IFS='|' read -r task p want instr _; do
        if [ "$(saved "$task" "$p")" -lt "$want" ]; then run="$task $p" short=$want; break; fi
      done <<<"$RUNS"
      [ -n "$run" ] || { echo "all $TOTAL recorded; run: $0 merge"; exit 0; }
      record $run
      # q ends a session cleanly but early: stop here instead of reopening the same run
      [ "$(saved $run)" -ge "$short" ] || { echo "== stopped ($run unfinished): $0 all carries on"; exit 0; }
    done
    ;;
  merge)
    # All runs -> one recorded dataset (every episode keeps its own instruction);
    # then: make convert DIR=$ROOT_v1 OUT=$ROOT_v1_pi05 (docs/generalist_dataset.md)
    out="${MERGE_OUT:-${ROOT}_v1}"
    [ -e "$out" ] && { echo "$out exists: merge into a new directory (MERGE_OUT=...)"; exit 1; }
    srcs=""  # a pattern that matches nothing stays literal and fails finished()
    for d in "$ROOT"/*_p* "$ROOT"/session_?; do finished "$d" && srcs="$srcs $d"; done
    [ -n "$srcs" ] || { echo "nothing recorded"; exit 1; }
    make merge OUT="$out" SRCS="$srcs"
    ;;
  *)
    [ $# -eq 2 ] || { sed -n '2,23p' "$0"; exit 2; }
    record "$1" "$2"
    ;;
esac
