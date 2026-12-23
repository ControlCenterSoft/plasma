# GitHub Actions incident: runner startup failures

## Confirmed observations

- Multiple push-triggered `Python tests` runs concluded `failure`.
- A separate runner diagnostic, containing only `python3 --version` and
  no checkout or dependency installation, also concluded `failure`.
- The GitHub connector returned no job steps and failed to retrieve job logs
  for examined failed jobs (HTTP 404 / BlobNotFound).
- These facts do **not** establish that the Python unit tests failed.
  The underlying reason remains unverified.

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

A partial local working tree containing seven test modules passed
`python -m unittest discover -s tests -q`: 42 tests. This is NOT a
complete repository test run; newer modules were not in that working tree.

## Security

Never put secrets, private model assets, infrastructure credentials or
production host addresses into CI diagnostics or support tickets.
