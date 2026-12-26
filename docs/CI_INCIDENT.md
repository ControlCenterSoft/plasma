# GitHub Actions incident: runner startup failures

## Confirmed cause on 26 December 2026

The public summary of pull request run `51905905888` displays the job
annotation: "The job was not started because your account is locked due to a
billing issue." The run finished in three seconds before test steps began.
This establishes an account billing lock as the reason this run could not
start. It does not imply a failed Python test or a broken workflow.

The account owner must resolve the billing lock in GitHub account or
organization billing settings. After GitHub lifts the lock, run the runner
diagnostic and the full test workflow; require both to succeed before
claiming CI is restored. Do not change repository security or weaken tests
to work around this block.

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
3. Check account/organization billing and Actions usage restrictions,
   including spending limits and payment problems.
4. Check whether a repository/organization policy prevents use of the
   requested runner images or workflow execution.
5. If jobs fail before steps and logs remain unavailable, open a GitHub
   Support request with the run IDs and timestamps.

Do not declare CI repaired until both a diagnostic run and the full Python
test workflow finish with conclusion `success`.

## Independent local verification

The draft branch was checked out locally on 26 December 2026. After the
two-model CPU reference, bounded GGUF indexing and exclusive tier placement,
`python -m unittest discover -s tests -q` passed 181 tests in the complete
checkout. This
remains local evidence; the
GitHub-hosted CI run has not started successfully.

## Security

Never put secrets, private model assets, infrastructure credentials or
production host addresses into CI diagnostics or support tickets.
