# The task's official pre-built judge image (baseline carleson repo + eval_lean.py +
# ListDeclAxiom.lean + pristine .lake cache under /home/workspace/judge/se-bmk-intern).
# Pinned by content hash — never rebuilt (sforge task JSON: judge.image_tag).
FROM seededge/edgebench.judge.carleson_formalization:77d26108339f

COPY judge_server.py /judge/judge_server.py

# The harness forces workdir /app; /logs/verifier is the durable history/reward target.
# evaluser is the demoted account evals run as — `lake build` ELABORATES the agent's Lean
# code (macros can execute arbitrary code), so it must not be able to touch the server
# process, /judge/pristine, the baseline repo, or the score history (all root-owned).
RUN mkdir -p /app /judge /logs/verifier && useradd -m evaluser

# The official eval_cmd's FIRST action is `cp -r <baseline>/.lake .` — the demoted evaluser must
# be able to READ the baseline repo. Upstream runs the eval as root, so the image ships parts of
# the 6.5 GB .lake cache unreadable to other users; under our demotion every eval died on
# "cp: Permission denied", the && chain aborted before `lake build`, no structured result was
# emitted, and every submission graded valid=false/score=null in ~8.5s (whole carleson arm read
# as "task too hard" — verified 2026-08-27). a+rX widens READ only: the baseline, /judge/pristine
# and the score history stay root-OWNED and unwritable, so the isolation the demotion exists for
# is intact (verified: evaluser still gets "Permission denied" writing the baseline).
RUN chmod -R a+rX /home/workspace/judge/se-bmk-intern

# eval_lean.py ALSO runs ListDeclAxiom.lean inside the BASELINE repo (--baseline-repo), and lake
# insists on re-resolving its package dir there ("checkdecls: URL has changed; cloning again") on
# every non-root invocation — the manifest URL and the cloned origin are in fact identical, and
# neither HOME nor ELAN_HOME changes the behavior, so this cannot be pre-settled as root. Without
# a writable package dir the check dies "permission denied" and the result is valid=false, which
# is the SECOND reason the carleson arm read as all-zeros (verified 2026-08-27).
# Grant covers the whole .lake (packages + build): eval_lean.py's invocation writes build
# artifacts too, not just package checkouts — granting only .lake/packages moved the failure
# from "permission denied" to "build failed".
# The baseline's Lean SOURCE stays root-owned and unwritable, so the solved-sorry diff cannot be
# faked (verified: evaluser still gets "Permission denied" on Carleson.lean), and no agent code is
# ever elaborated in the baseline repo — only the baseline's own ListDeclAxiom.lean.
RUN chown -R evaluser:evaluser /home/workspace/judge/se-bmk-intern/carleson/.lake
