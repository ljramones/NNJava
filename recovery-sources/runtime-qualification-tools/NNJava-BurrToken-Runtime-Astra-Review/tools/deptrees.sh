#!/usr/bin/env bash
set -uo pipefail
W=<workspace>
mkdir -p "$W/evidence/deptree"
for spec in A:wt-A C:wt-C D:nnjava; do
  label=${spec%%:*} tree=${spec#*:}
  for prof in default simd,gpu,metal; do
    out="$W/evidence/deptree/$label-$prof.txt"; rm -f "$out"
    extra=(); [[ $prof != default ]] && extra=(-P$prof)
    mvn -B -s "$W/tools/settings.xml" "-Dmaven.repo.local=$W/m2-work" -f "$W/$tree/pom.xml" "${extra[@]}" dependency:tree \
      -DoutputFile="$out" -DappendOutput=true > "$W/evidence/deptree/$label-$prof.log" 2>&1
    echo "$label $prof exit $?"
  done
done
