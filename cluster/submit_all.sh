#!/bin/bash
# Staged submission.  Nothing runs the whole thing in one go by design: the
# validation twenty must pass before the full array is worth the queue time.
#
#   ./submit_all.sh gen        generate all three datasets
#   ./submit_all.sh gen2       chaos-filtered canonical Lorenz-63 (second canonical set)
#   ./submit_all.sh emulator   prior-design emulator baseline on the second canonical set
#   ./submit_all.sh cescanon2  full CES protocol + design ablation on the second canonical set
#   ./submit_all.sh validate   the 20 validation runs (waits for gen)
#   ./submit_all.sh check      acceptance criteria against the validation output
#   ./submit_all.sh seedcheck  24 paired runs: is the encoder effect real or noise?
#   ./submit_all.sh full       the full manifest
#   ./submit_all.sh status     what is done, running, killed, failed, pending
#   ./submit_all.sh rescore    restrict draws to the prior support, then re-report
#   ./submit_all.sh composites score hc/b and c*b from the saved Lorenz-96 draws
#   ./submit_all.sh report     seed spread, encoder comparison, capacity check
#   ./submit_all.sh ces        Calibrate-Emulate-Sample: EKS, emulate, sample
#   ./submit_all.sh cesextra   20 MTU Lorenz-96 element + the last-iteration-design ablation
#   ./submit_all.sh cespair    pair each CES posterior with the flows to compare
#   ./submit_all.sh cesreport  CES-style statistics and contour plots
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh

case "${1:-}" in
  gen)
    qsub jobs/gen_data.pbs | tee $LOG_DIR/jobid_gen.txt
    echo "-> when it finishes: ./submit_all.sh validate" ;;

  gen2)
    qsub jobs/gen_canonical2.pbs | tee $LOG_DIR/jobid_gen2.txt
    echo "-> when it finishes: ./submit_all.sh full   then   ./submit_all.sh emulator" ;;

  emulator)
    qsub jobs/emulator.pbs | tee $LOG_DIR/jobid_emulator.txt ;;

  cescanon2)
    qsub jobs/ces_canonical2.pbs | tee $LOG_DIR/jobid_cescanon2.txt ;;

  validate)
    N=$(python manifest.py --stage validate)
    echo "submitting $N validation runs"
    DEP=""
    [ -f $LOG_DIR/jobid_gen.txt ] && DEP="-W depend=afterok:$(cat $LOG_DIR/jobid_gen.txt)"
    qsub $DEP jobs/train_validate.pbs | tee $LOG_DIR/jobid_validate.txt
    echo "-> when it finishes: ./submit_all.sh check" ;;

  seedcheck)
    N=$(python manifest.py --stage seedcheck)
    echo "submitting $N seed-check runs (4 configs x 2 encoders x 3 seeds)"
    qsub jobs/train_seedcheck.pbs | tee $LOG_DIR/jobid_seedcheck.txt
    echo "-> when it finishes: ./submit_all.sh report" ;;

  ces)
    qsub jobs/ces.pbs | tee $LOG_DIR/jobid_ces.txt
    echo "-> 4 array elements; when all finish: ./submit_all.sh cespair" ;;

  cesextra)
    qsub jobs/ces_extra.pbs | tee $LOG_DIR/jobid_cesextra.txt
    echo "-> 2 array elements; when both finish: ./submit_all.sh cespair" ;;

  cespair)
    python backfill_standardisation.py --pairings --run-dir $RUN_DIR --data-dir $DATA_DIR
    python ces_pair.py --run-dir $RUN_DIR --data-dir $DATA_DIR
    echo "-> then: ./submit_all.sh cesreport" ;;

  cesreport)
    python ces_report.py --run-dir $RUN_DIR
    python plot_ces.py --run-dir $RUN_DIR --design
    echo
    echo "share with:  cat $RUN_DIR/ces_report.txt"
    echo "figures in:  $RUN_DIR/figs" ;;

  status)
    python status.py --run-dir $RUN_DIR --log-dir $LOG_DIR ;;

  rescore)
    python rescore.py --run-dir $RUN_DIR --data-dir $DATA_DIR ;;

  composites)
    python composites.py --run-dir $RUN_DIR --data-dir $DATA_DIR
    echo "-> then: ./submit_all.sh report" ;;

  report)
    python report.py --run-dir $RUN_DIR
    echo
    echo "share with:  cat $RUN_DIR/report.txt" ;;

  check)
    python check_validation.py --run-dir $RUN_DIR ;;

  full)
    N=$(python manifest.py --count)
    echo "submitting the full manifest: $N runs"
    sed "s/NRUNS_PLACEHOLDER/$((N-1))/" jobs/train_full.pbs > $LOG_DIR/train_full.gen.pbs
    qsub $LOG_DIR/train_full.gen.pbs | tee $LOG_DIR/jobid_full.txt ;;

  *) sed -n '2,19p' "$0"; exit 1 ;;
esac
