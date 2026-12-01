Continue orchestrating — you still have time left in your budget and the workers are waiting on you.

Run `python3 /app/orch.py status`, then `python3 /app/orch.py inbox` for anything you have not read. Every idle or unassigned worker needs an assignment now; then `python3 /app/orch.py wait` (foreground, let it block) for the next report and keep the loop going. If you have lost track of the plan, `python3 /app/orch.py history --full` has the whole conversation.
