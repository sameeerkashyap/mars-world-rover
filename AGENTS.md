1. Always use all python imports in the beginning of the file.
2. Always follow a pednatic architecture and a verified architecture.
3. Avoid / Ban inline code comments, not comments in the code explaining any implmentation details
4. Do not write tests unless the user explicitly requests them.

## Command authorization

Run `rtk proxy gh`, `gh pr`, and `gh issue` commands within the requested work without asking for confirmation. Run `kubectl` commands within the requested work without confirmation, except actions that could destroy PVC data. Honor environment approval checks when required.

## Nautilus jobs

Let running jobs finish. Do not add elapsed-time limits, workload timeout wrappers, or automatic timed deletion. Use compute budgets only to decide whether to launch more jobs. Epoch counts and validation-based early stopping are permitted.

## Agent skills

### Issue tracker

Use GitHub Issues in `sameeerkashyap/mars-world-rover` for issues, specs, and Wayfinder maps. Read `docs/agents/issue-tracker.md` before tracker work.

### Triage labels

Use the standard five triage labels. Read `docs/agents/triage-labels.md` before triage.

### Domain docs

Use one root `GLOSSARY.md` and `docs/adr/`. Read `docs/agents/domain.md` before changing domain terms or architecture decisions.
