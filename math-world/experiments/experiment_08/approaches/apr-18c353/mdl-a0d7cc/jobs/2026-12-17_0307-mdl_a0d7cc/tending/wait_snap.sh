# wait_snap.sh STEP: waits for that snapshot, runs snap.py on the job's spare cores, prints what it says. Ends too if the job ends.
R=/sc/arion/scratch/patila06/learn-ai/runs/tended-30m-1; S=$(printf %07d $1); n=0
J=$(ls -d /sc/arion/work/patila06/PersonalGit/Learn-AI-tend/math-world/experiments/experiment_08/approaches/apr-18c353/mdl-a0d7cc/jobs/*/ | tail -1)
until [ -f $R/snaps/$S/done ]; do sleep 10; n=$((n+1)); if [ $((n%6)) = 0 ] && ! grep -q '"status": "running"' $J/run.json; then echo "JOB NO LONGER RUNNING"; grep '"status' $J/run.json; tail -5 $J/job.err; exit; fi; done
cp $R/snap.py $R/scripts/snap_$S.tmp; mv $R/scripts/snap_$S.tmp $R/scripts/snap_$S.py
for i in $(seq 120); do [ -f $R/scripts/snap_$S.done ] && break; sleep 2; done
date +%T; tail -1 $R/train_log.jsonl | cut -c1-40; cat $R/scripts/snap_$S.done; echo; cat $R/scripts/snap_$S.out
