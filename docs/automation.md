# Automation

`tickerkit` uses [opencode-ci](https://github.com/Cairnstew/opencode-ci) for
budget-aware headless agent runs. Every paid run is gated by the OpenCode Go
usage API before it starts.

## Workflows

| Workflow | Trigger | Result |
|---|---|---|
| `ci.yml` | push, pull request | ruff, offline pytest, wheel + sdist |
| `publish.yml` | `v*` tag | version check and PyPI Trusted Publishing |
| `opencode-harden.yml` | every other UTC day, manual | `harden` + `verify`; scheduled runs open a PR for review (manual defaults to plan) |
| `opencode-issue.yml` | issue opened/reopened, `opencode-fix` label, manual | triage; in fix mode, actionable fixes are merged and closed and invalid issues are closed |
| `opencode-pr-review.yml` | same-repo PR opened/synchronized/reopened/ready for review | `pr-review-fix`; fixes blockers, runs checks, merges when approved |

## Configuration

- Auth: GitHub OIDC with the `production` environment for scheduled/issue
  runs and a Pull Requests-scoped credential for PR review. PR review falls
  back to `OPENCODE_API_KEY` only if the PR credential is unavailable.
- Budget: `.opencode-ci.json` sets a 3pp daily soft cap, 5pp hard cap, and a
  3pp single-run warning. The ledger is cached between runs.
- Models: the built-in chain starts with `opencode-go/deepseek-v4.1-flash`,
  falls back to `opencode-go/muse-spark-1.3-contributor`, then the free
  `opencode-go/longcat-2.5-preview-free`.
- Variables: `OPENCODE_ISSUE_AUTOFIX=true` makes opened/reopened issues run
  in fix mode. Issue and PR auto-merge are on by default; set
  `OPENCODE_ISSUE_AUTOMERGE=false` or `OPENCODE_PR_AUTOMERGE=false` to
  disable them.

### Bot pull requests

The feature, harden, and issue workflows open their PRs with an installation
token from the opencode-ci App (`vars.OPENCODE_CI_APP_ID` +
`secrets.OPENCODE_CI_APP_PRIVATE_KEY`), falling back to
`secrets.OPENCODE_CI_PR_TOKEN` and then `secrets.GITHUB_TOKEN`.

That fallback order matters because of the repository's approval policy. A PR
opened with `GITHUB_TOKEN` is attributed to `github-actions[bot]`, which has no
write access, so GitHub holds every `pull_request` run for that PR behind
"Approve and run". Nothing runs, and the held runs are finalized as `failure`
the moment the PR is merged or closed — which is what the red X's on bot
branches are. An App installation token carries `contents: write`, so `ci.yml`
runs on the PR normally.

Feature and harden PRs are still reviewed through `workflow_dispatch`; the
`pull_request` path skips both bot actors, which also keeps the pr-review
fix-push from re-triggering itself. Those dispatches run on `main`, so the
approval policy does not apply to them.

If the App is not installed or lacks the permission, the mint step fails
softly, the run emits an "App token unavailable" warning, and the PR falls back
to `GITHUB_TOKEN` — the old behaviour, with runs waiting for approval.

## Safety

Automatic PR and issue runs are limited to same-repository, non-draft work
by trusted authors. `.github/` and `.opencode-ci.json` are restored before any
automated commit, and the repository's own ruff + pytest checks run before a
PR is merged.
