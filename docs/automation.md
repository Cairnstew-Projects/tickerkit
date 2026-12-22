# Automation

`tickerkit` uses [opencode-ci](https://github.com/Cairnstew-Projects/opencode-ci) for
budget-aware headless agent runs. Every paid run is gated by the OpenCode Go
usage API before it starts.

## Workflows

| Workflow | Trigger | Result |
|---|---|---|
| `ci.yml` | push, pull request | ruff, offline pytest, wheel + sdist |
| `publish.yml` | `v*` tag | version check and PyPI Trusted Publishing |
| `opencode-ci.yml` | issues, PRs, push, manual | one call to `opencode-defaults.yml` for issue/PR automation, push gate, and manual tasks |
| `opencode-scheduled.yml` | daily schedule, manual | explicit `schedule-group: day` call to `opencode-defaults.yml` (implement/feature, harden/verify, weekly docs) |
| `opencode-failure-review.yml` | failed watched workflow runs, daily schedule, manual | files/updates deduplicated `ci-failure` issues, runs budget-gated `ci-review`, and optionally publishes upstream findings and dispatches bounded issue-fix repairs |
| `upstream-receive.yml`, `release-digest.yml` | repo-connect `repository_dispatch` | apply upstream issue changes and release digests locally |
| `upstream-setup.yml` | manual | upstream labels and diagnostics |

`opencode-ci.yml` calls
[`Cairnstew-Projects/opencode-ci/.github/workflows/opencode-defaults.yml@main`](https://github.com/Cairnstew-Projects/opencode-ci/blob/main/docs/defaults.md)
once; the action steps live in opencode-ci. Its caller sets `setup`, `checks`,
`add-paths`, OIDC ids, and the spread schedule, so this repository has no
per-action workflow files.

| Builtin | Trigger | Result |
|---|---|---|
| issue fix/triage | issue opened/reopened, `opencode-fix` label, manual | triage; in fix mode, actionable fixes are merged and closed and invalid issues are closed |
| PR review | same-repo PR opened/synchronized/reopened/ready for review, or manual | `pr-review-fix`; fixes blockers, runs checks, merges when approved |
| implement (`feature`) | daily schedule (or manual) | recommends and implements one small feature PR using `prompts/feature.md` |
| harden + verify | daily schedule on the anchored every-other-day cadence (or manual) | scheduled runs open a PR for review (manual defaults to plan) |
| docs | daily schedule on Tuesdays UTC (or manual) | documentation drift PR |
| failure sweep + `ci-review` | failed watched workflow runs (excluding `pull_request`), daily schedule, manual | reads failed runs and files/updates deduplicated `ci-failure` issues; budget-gated read-only review; bounded issue-fix repairs when enabled |
| upstream fallback poll | opt-in manual workflow (not installed here) | polls filed upstream issues for missed/third-party events; add opencode-ci's manual `upstream-watch` workflow only if needed |
| gate | push to `main`, manual | budget check only, no model spend |
| manual tasks | dispatch only | `triage`, `review`, `fix-ci` |

Schedules (UTC): `opencode-scheduled.yml` daily `23 19 * * *`, docs day
Tuesday, harden anchor `2026-12-11`; `opencode-failure-review.yml` daily
`41 5 * * *` as a safety net for failed watched runs. The slots are spread
against the other opencode-ci repositories so scheduled runs do not overlap.
Upstream issue changes and release digests arrive through repo-connect
receivers, and a manual upstream poll workflow can be added from opencode-ci's
examples if needed.

`opencode-failure-review.yml` calls the reusable `opencode-failures.yml@main`
workflow with the repository's OIDC client id and a 24-hour lookback. It
excludes the reviewer itself from its sweep in `.opencode-ci.json` so a failed
review cannot trigger a loop. Manual dispatch defaults to a dry run with
triage on and repair off.

## Configuration

- Auth: GitHub OIDC with the `production` environment for scheduled/issue
  runs and a PR-review environment (`pr-review`) with its own credential for
  PR review. The client ids in the callers are OAuth identifiers, not secrets.
  The credentials are exchanged by the action's OIDC step.
- Budget: `.opencode-ci.json` sets a 3pp daily soft cap, 5pp hard cap, and a
  3pp single-run warning. The ledger is cached between runs.
- Models: the built-in chain starts with `opencode-go/deepseek-v4.1-flash`,
  falls back to `opencode-go/muse-spark-1.3-contributor`, then the free
  `opencode-go/longcat-2.5-preview-free`.
- Variables: `OPENCODE_ISSUE_AUTOFIX=true` makes opened/reopened issues run
  in fix mode. Issue and PR auto-merge are on by default; set
  `OPENCODE_ISSUE_AUTOMERGE=false` or `OPENCODE_PR_AUTOMERGE=false` to
  disable them. `OPENCODE_FAILURE_REPAIR=true` lets automatic failure-review
  runs dispatch bounded issue-fix repairs; manual dispatch controls repair
  through its `repair` input.

### Bot pull requests

The feature (implement), harden, and issue builtins open their PRs with, in
order of preference: `secrets.OPENCODE_CI_PR_TOKEN`, an installation token from the
opencode-ci App (`vars.OPENCODE_CI_APP_ID` +
`secrets.OPENCODE_CI_APP_PRIVATE_KEY`), then `secrets.GITHUB_TOKEN`.

That order matters because of the repository's approval policy. A PR opened
with `GITHUB_TOKEN` is attributed to `github-actions[bot]`, which has no write
access, so GitHub holds every `pull_request` run for that PR behind "Approve
and run". Nothing runs, and the held runs are finalized as `failure` the moment
the PR is merged or closed — which is what the red X's on bot branches are. A
token with `contents: write` (a fine-grained PAT, or an App installation token)
is not held, so `ci.yml` runs on the PR normally.

The App (`opencode-ci-network`, ID `6184380`) is configured with `Contents:
Read and write` and `Pull requests: Read and write`; upstream filing only needs
`Issues`, so this pair exists solely for PR pushes.

**Raising a permission on the App is not enough.** Each installation keeps the
set it was granted at install time until the account accepts the request, so the
mint fails with HTTP 422 `The permissions requested are not granted to this
installation` until **Settings → Applications → opencode-ci-network →
Configure → Review request** is accepted. That is why the mint step here is
`continue-on-error` with an "App token unavailable" warning rather than a hard
failure: the fallback keeps the workflows running.

Once the installation is accepted, `ci.yml` runs on bot PRs with no other
change. If it cannot be accepted, set `OPENCODE_CI_PR_TOKEN` to a fine-grained
PAT scoped to this repository with `Contents: Read and write` and `Pull
requests: Read and write` — it is preferred over the App token in the fallback
order.

Feature and harden PRs are reviewed by the PR-review builtin. A PR opened with
the App or PAT token triggers that review through its `pull_request` event;
when the App token is unavailable, the generating workflow also dispatches
`opencode-ci.yml` with `task=pr-review` from `main`, so the `GITHUB_TOKEN`
fallback does not depend on the suppressed PR event.

Legacy pushes from before this change still show as failed runs; the approval
annotation ("This workflow run required approval but was not approved before it
expired") is only visible on the run page, not in the API.

## Safety

Automatic PR and issue runs are limited to same-repository, non-draft work
by trusted authors. `.github/` and `.opencode-ci.json` are restored before any
automated commit, and the repository's own checks configured in the caller
(ruff check/format and offline pytest) run before a PR is merged.
