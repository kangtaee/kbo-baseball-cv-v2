---
trigger: always_on
---

# Mandatory GitHub Issue -> PR -> Bot Review Workflow

For all future changes in `kbo-baseball-cv-v2` (features, bug fixes, refactors, docs, or configs):

1. **Never push directly to `main`.**
2. **Create a GitHub Issue first** via `gh issue create` describing the goal, scope, and acceptance criteria.
3. **Create a dedicated branch** from `main` using a descriptive Conventional prefix (`feat/...`, `fix/...`, `chore/...`, `docs/...`, `refactor/...`).
4. **Implement and verify locally** using TDD where applicable:
   - `ruff check src tests`
   - `pytest -v --cov=kbo_cv --cov-report=term-missing --cov-fail-under=80`
5. **Push the branch and open a Pull Request** via `gh pr create` referencing the issue (`Closes #<issue-number>`).
6. **Wait for automated bot review**:
   - Inspect the `PR Review Bot` sticky comment (`.github/workflows/pr-review-bot.yml`), `CI` status checks, and CodeRabbit review comments (if installed/enabled).
   - Fix all actionable review findings on the branch, push updates, and re-verify until all checks pass.
7. **Merge only after checks and bot review pass** (do not force-push shared history).
