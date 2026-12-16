# Contributing to QU-bounds

## Working locally

Use Python 3.12 or later and [uv](https://docs.astral.sh/uv/). From the repository
root, run the tests with the locked dependencies.

```bash
MPLBACKEND=Agg uv run --locked --group test python -m pytest -ra
```

The tests use synthetic data. The [tutorial pipeline](README.md#tutorial-pipeline)
has separate setup instructions and can download datasets.

For changes that affect predictions, include a reproducible test and explain
which results may change. We write the changelog at release time, so individual
pull requests need no changelog entry.

## Preparing a release

1. Review the merged pull requests and the code changes since the previous
   release tag. For the first release, summarize the features available to users.
2. Add one entry at the top of [CHANGELOG.md](CHANGELOG.md) using the
   [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) categories
   **Added**, **Changed**, **Deprecated**, **Removed**, **Fixed** and **Security**.
   Omit empty categories and routine maintenance unless it affects users.
   Include the release date in `YYYY-MM-DD` format once known.
3. Check the entry for changes to numerical results, statistical assumptions,
   reproducibility, public APIs and Python support. Explain who is affected,
   whether earlier analyses need recomputing and how to migrate where applicable.
4. Set `project.version` in `pyproject.toml` to `X.Y.Z`, run `uv lock` and review
   the lockfile diff. Submit the version, lockfile and changelog together.
   Merge the pull request into `main` after the **CI gate** passes.

## Publishing a release

Publish a stable GitHub release tagged `vX.Y.Z` at the verified commit on
`main`. Match the version in `pyproject.toml` and use the reviewed changelog
entry as the release notes.

Publishing the GitHub release triggers [Publish to PyPI](.github/workflows/publish.yml).
A tag push, draft or prerelease alone does not publish to PyPI. The workflow
checks the tag and commit, validates the source distribution and wheel, runs
the tests against the installed wheel and uploads the verified files through
the `pypi` environment using Trusted Publishing.

Check the [workflow run](https://github.com/ideaconsult/qubounds/actions/workflows/publish.yml)
and the [PyPI project page](https://pypi.org/project/qubounds/). In a fresh
environment, install `qubounds==X.Y.Z` from PyPI and run the
[Python quick start](README.md#quick-start-with-the-python-api).
