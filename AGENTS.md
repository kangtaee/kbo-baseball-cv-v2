# Repository Agent Guidelines (`kbo-baseball-cv-v2`)

## Mandatory Workflow: Issue -> Branch -> PR -> Bot Review

Every future change in this repository MUST follow this workflow:

1. Do **not** push directly to `main`.
2. Open a GitHub Issue first — either via the YAML issue-form chooser on GitHub (`.github/ISSUE_TEMPLATE/`) or via `gh issue create --body-file` using the equivalent sections (Goal, Scope, Acceptance Criteria, Verification Plan).
3. Branch from `main`: `feat/<slug>`, `fix/<slug>`, `chore/<slug>`, `docs/<slug>`, or `refactor/<slug>`.
4. Verify locally before pushing:
   - `ruff check src tests`
   - `pytest -v --cov=kbo_cv --cov-report=term-missing --cov-fail-under=80`
5. Push the branch and open a Pull Request (`gh pr create`) including `Closes #<issue>` in the PR body.
6. Wait for automated bot reviews:
   - GitHub Actions **PR Review Bot** (`.github/workflows/pr-review-bot.yml`) posts/updates a sticky review comment with linked-issue verification, lint, test/coverage, static security scan, and changed files.
   - If **CodeRabbit** GitHub App is installed on the repository, also address its inline review comments before merging.
7. Merge only after checks and reviews are green. Never force-push `main`.
