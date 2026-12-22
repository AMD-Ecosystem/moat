#!/bin/bash
# usage: diff_run.sh <tag> <overlay ws> <fill 0|1> [params]: node run with dumps, frame-0 report,
# full comparison, then the dumps are deleted (reports kept in w/sp/reports).
J=/var/lib/jenkins/fleet/jobs/mi300b-20261221-175916-fix6-autoware-universe-prompt
T=$1; OV=$2; FILL=$3; PAR=${4:-$J/w/sp/sp_params_fp16_003.yaml}
R=$J/w/sp/reports; mkdir -p $R
bash $J/w/sp/run_dump.sh $T $PAR 20 $OV $FILL > $R/$T.run.txt 2>&1
cd $J/w/sp
timeout 900 $FLEET_VENV/bin/python -I frame0.py dumps/$T $J/w/sp_models 3 > $R/$T.frame0.txt 2>&1
timeout 1800 $FLEET_VENV/bin/python -I cmp_ort.py dumps/$T $J/w/sp_models logs/$T.pub.json 0.03,0.03,0.03,0.03,0.03 0.3,0.3,0.3,0.3,0.0 > $R/$T.cmp.txt 2>&1
rm -rf dumps/$T
grep -E 'node rc|SUMMARY|handler' $R/$T.run.txt | tr '\n' ' '; echo
cat $R/$T.frame0.txt | cut -c1-600
grep -E 'messages whose|same-class|^frame [0-2]:' $R/$T.cmp.txt | cut -c1-300
