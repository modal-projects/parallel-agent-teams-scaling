#!/bin/bash
# Oracle smoke: NOT a real solution. Prints the task spec for reconnaissance, then submits
# whatever solution.cpp ships in the work image (or a trivial stub if none). Proves
# agent-image boot + judge eval (compile + hidden seed set) + history + final-grade wiring.
# NOTE: the smoke yaml runs the REAL agent, not this script; kept for structural parity.
set -x
WS="${EDGEBENCH_WORKSPACE:-/home/workspace/ad-placement}"
cd "$WS" || exit 1
echo "===== README.md ====="; sed -n '1,150p' README.md 2>/dev/null
ls -la . tools/bin 2>/dev/null
if [ ! -f solution.cpp ]; then
  printf '#include <cstdio>\nint main(){int n; if(scanf("%%d",&n)!=1) return 0; for(int i=0;i<n;i++){int x,y,r; scanf("%%d %%d %%d",&x,&y,&r); printf("%%d %%d %%d %%d\\n",x,y,x+1,y+1);} return 0;}\n' > solution.cpp
  echo "WARN: no solution.cpp shipped — wrote the 1x1-cell stub"
fi
bash /app/submit.sh
