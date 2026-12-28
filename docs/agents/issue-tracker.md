# Issue tracker: GitHub

Issues and specs live in `sameeerkashyap/mars-world-rover` on GitHub. Use the
`gh` CLI through RTK. Pass `--repo sameeerkashyap/mars-world-rover` explicitly
on issue commands so a fork cannot send work to its upstream repository.

## Operations

- Read: `rtk proxy gh issue view <number> --repo sameeerkashyap/mars-world-rover --json number,title,body,labels,assignees,comments`.
- List: `rtk proxy gh issue list --repo sameeerkashyap/mars-world-rover --state open --json number,title,labels,assignees`.
- Create: `rtk proxy gh issue create --repo sameeerkashyap/mars-world-rover --title "<title>" --body-file <file>`.
- Comment: `rtk proxy gh issue comment <number> --repo sameeerkashyap/mars-world-rover --body-file <file>`.
- Edit labels or assignees: `rtk proxy gh issue edit <number> --repo sameeerkashyap/mars-world-rover` with the required flags.
- Resolve: post the evidence and decision in a comment, then close the issue.

Use files or structured JSON for multiline bodies. Never interpolate issue
text into shell code. Preserve existing unrelated labels and assignments.
Publishing to the tracker means creating an issue. Fetching a ticket means
reading its issue body and comments.

**PRs as a request surface: no.**

## Wayfinding operations

- The map is one issue labelled `wayfinder:map`.
- Decision tickets are native GitHub sub-issues. Each has exactly its relevant
  `wayfinder:research`, `wayfinder:prototype`, `wayfinder:grilling`, or
  `wayfinder:task` label. Keep triage labels off these issues.
- Link sub-issues and blocking edges with the installed CLI when supported.
  Otherwise use `rtk proxy gh api` and GitHub's native sub-issue and issue
  dependency endpoints. These endpoints take issue database IDs, not issue numbers.
- If native relationships are unavailable, add `Part of #<map>` and
  `Blocked by: #<blocker>` to ticket bodies and link children from the map.
- The frontier is the map's open children with no open blockers and no assignee.
- Claim a ticket by assigning the driving developer before working on it.
- On resolution, comment with the evidence, close the ticket, and add one
  named link and a short gist to the map's Decisions so far.
- Refer to maps and tickets by their linked titles in user-facing text.

Research branches are evidence artifacts. Follow the invoked skill's branch
and handoff rules. Keep runtime source and checkpoint hashes with experiment
results. A completed cluster job is not evidence that a model passed its target.
