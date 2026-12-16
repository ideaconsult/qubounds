# QU-bounds

## Working in this repository

- The installable library lives in `src/qubounds/`. Ploomber tasks, pipeline
  YAML files and `resources/` belong to the source checkout. Keep tutorial-only
  imports and dependencies out of the core library.
- Use `uv` with `pyproject.toml` and `uv.lock`. Run commands from the repository
  root. Use `uv lock` for intentional dependency or version changes and review
  the diff for unrelated upgrades.
- Run `MPLBACKEND=Agg uv run --locked --group test python -m pytest -ra`.
  For packaging or README example changes, build with `uv build` and run the
  quick start against the installed wheel outside the checkout. See
  [CI](.github/workflows/ci.yml) for the distribution checks and Python matrix.

## Scientific correctness

- Keep training, calibration and evaluation data separate. Regression
  `residuals` are absolute errors. Preserve the fitted `alpha` when predicting
  from a saved model.
- Use small, seeded, synthetic examples in `tests/`. Use temporary paths for
  models and `init_cache(None)` for in-memory fingerprint caching. Check cache
  hits and misses for identical values and dtypes when changing descriptors.
- For changes to numerical behavior, add a regression test and explain which
  predictions, metrics or saved models may be affected.

## Release preparation

- Update `CHANGELOG.md` only when preparing a release. Follow the
  [release checklist](CONTRIBUTING.md#preparing-a-release). Review merged PRs
  and the actual diff since the previous release, then draft one user-facing
  entry alongside the version and lockfile updates.
- Highlight changes to results, reproducibility or compatibility and give
  migration or recomputation guidance when needed. Reuse the reviewed entry
  for GitHub release notes.
- Release preparation stops before tagging or publishing unless explicitly
  requested. Publishing a stable GitHub release triggers the PyPI upload.
