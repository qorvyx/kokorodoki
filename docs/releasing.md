# Releasing

Versions follow [SemVer](https://semver.org/), still `0.x`: bump MINOR for a feature or
phase, PATCH for fixes only. The version lives only in `pyproject.toml`; `--version` and
the GUI read it from there.

During work, add user-facing changes to the top section of `CHANGELOG.md`
(`## [X.Y.Z] - Unreleased`, or `## [Unreleased]` when the next version isn't chosen yet).

## Checklist

1. On `staging`, with CI green:
   - set `version = "X.Y.Z"` in `pyproject.toml`, then run `uv lock`;
   - in `CHANGELOG.md`, rename the top section to `## [X.Y.Z] - YYYY-MM-DD` (today) and
     add the link at the bottom:
     `[X.Y.Z]: https://github.com/qorvyx/kokorodoki/releases/tag/vX.Y.Z`.
2. Commit `Release vX.Y.Z` and push `staging`.
3. Fast-forward `master` and push it:
   `git checkout master && git merge --ff-only staging && git push`.
4. Tag `master` and push the tag:
   `git tag -a vX.Y.Z -m "vX.Y.Z" && git push origin vX.Y.Z`.

Pushing the tag starts `.github/workflows/release.yml`, which:

- fails unless the tag equals `v` + the `pyproject.toml` version and `CHANGELOG.md` has a
  dated `## [X.Y.Z]` section;
- runs the CI checks (lint and tests on Linux and Windows);
- builds `docker/Dockerfile` and pushes `ghcr.io/qorvyx/kokorodoki:vX.Y.Z` and
  `ghcr.io/qorvyx/kokorodoki:latest`;
- creates the GitHub Release, with that version's CHANGELOG section as its notes.

After the first release, make the image public once: on GitHub, open the package
(Profile → Packages → kokorodoki → Package settings) and set its visibility to Public.
New GHCR packages start private.

If the workflow fails before the release is created, fix the cause on `staging`, then
move the tag: `git tag -d vX.Y.Z && git push origin :refs/tags/vX.Y.Z`, and tag again.
A failed job that just needs a retry (for example the Docker build running out of disk)
can be re-run from the Actions tab instead.
