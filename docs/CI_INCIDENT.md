# GitHub Actions incident: runner startup failures

## Public runner usage is free

Repository metadata confirms that `ControlCenterSoft/plasma` is **public**.
The test workflow uses the standard `ubuntu-24.04` GitHub-hosted runner.
[GitHub documents](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#choosing-github-hosted-runners)
that standard runners in public repositories are free and unlimited in usage.
The repository does not need to purchase runner minutes for this workflow.
That does not remove job, concurrency, storage or account-level restrictions;
[larger runners and storage](https://docs.github.com/en/billing/concepts/product-billing/github-actions)
have different billing rules.

## Confirmed cause on 26 December 2026

The public summary of pull request run `51905905888` displays the job
annotation: "The job was not started because your account is locked due to a
billing issue." The run finished in three seconds before test steps began.
This establishes an account billing lock as the reason this run could not
start. It does not imply exhausted public-runner minutes, a failed Python
test, a broken workflow, or necessarily an unpaid balance.

GitHub says a failed authorization hold can block even free-tier Actions.
Check **Billing & Licensing** for the account first. If there is no active
subscription, balance or payment issue to resolve, request a review of the
lock through [GitHub Support](https://docs.github.com/en/billing/how-tos/troubleshooting/locked-account).
Do not pay for runner minutes or change repository visibility as a presumed
fix. After GitHub lifts the lock, run the diagnostic and full test workflow;
require both to succeed before claiming CI is restored.

## Confirmed observations

- Multiple push-triggered `Python tests` runs concluded `failure`.
- A separate runner diagnostic, containing only `python3 --version` and
  no checkout or dependency installation, also concluded `failure`.
- The GitHub connector returned no job steps and failed to retrieve job logs
  for examined failed jobs (HTTP 404 / BlobNotFound).
- These facts do **not** establish that the Python unit tests failed.
  The reason for the earlier runs was unverified at the time; the later run
  above has an explicit billing annotation.

## Changes applied

- Python tests now use a fixed `ubuntu-24.04` runner, explicit read-only
  repository permissions, a 15-minute timeout, and no setup-python action.
- The diagnostic workflow tests both `ubuntu-24.04` and `ubuntu-22.04`
  with only shell commands, no checkout and no third-party actions.
- Both workflows support manual dispatch for independent reproduction.

## Next checks in repository settings (owner/admin access)

1. Open **Actions > Runner diagnostic** and inspect the latest run's
   annotations, job initialization and failure summary.
2. Check **Settings > Actions > General** for whether Actions and
   GitHub-hosted runners are permitted for the repository/organization.
3. Check account billing status for an account-level lock or failed
   authorization. Public standard-runner minutes are not the quota here.
4. Check whether a repository/organization policy prevents use of the
   requested runner images or workflow execution.
5. If the account shows no actionable billing issue, or jobs still fail
   before steps, open a GitHub Support request with run IDs and timestamps.

Do not declare CI repaired until both a diagnostic run and the full Python
test workflow finish with conclusion `success`.

## Independent local verification

The draft branch was checked out locally on 26 December 2026. After the
two-model CPU reference, bounded GGUF indexing and exclusive tier placement,
`python -m unittest discover -s tests -q` passed 191 tests in the complete
checkout. This
remains local evidence; the
GitHub-hosted CI run has not started successfully.

## Security

Never put secrets, private model assets, infrastructure credentials or
production host addresses into CI diagnostics or support tickets.
