# Versions and upgrades

A SimSentry release is one version of both packages, `simsentry` and
`simsentry-pro`, and the CI image that release was tested in. Your pipeline
stays on the release it names until you change two values. A seed or a
replay bundle that does not match the release is refused, never read wrongly.

## How a pipeline names a release

Each CI template names one release in two values:

| Value | What it names |
|---|---|
| `SIMSENTRY_VERSION` | the version of both packages every job installs |
| `SIMSENTRY_IMAGE` | the CI image, by its digest in a released template (`ghcr.io/simsentry/simsentry@sha256:<digest>`) |

No later push to the registry changes the image a digest points to. So a new
release changes nothing in your pipeline until you change both values.

## Both packages at one version

Each `simsentry-pro` release needs the `simsentry` release of the same
version. With another `simsentry` release installed, every command except
`simsentry version` stops with exit 2 and reports the `pip install` line that
fixes it. In CI, `ci/run-ci.sh` then prints `Seed validation failed (exit
code 2)`. Install both packages at one `SIMSENTRY_VERSION`, as the templates
do.

## Move to a new release

1. Take both values from the new release's entry in the
   [changelog](https://github.com/simsentry/simsentry/blob/main/CHANGELOG.md).
2. Copy that release's template file into your pipeline. On GitLab or any
   other CI that calls `ci/run-ci.sh`, copy that release's `ci/run-ci.sh`
   too. The GitHub template does not call it.
3. Run `simsentry validate --suite <dir> --strict` on your own seeds, which
   checks every file without starting a simulator.

A pipeline that calls `ci/run-ci.sh` and sets no `SIMSENTRY_VERSION` gets
the release of its `ci/run-ci.sh`. Every replay bundle's `metadata.json`
records the `simsentry` and `simsentry-pro` versions and the image build the
run used, so each bundle shows which release gave its verdict.

## Seeds from another release

A seed file has no `schema_version` field. This release reads one seed
format:

| What | Value |
|---|---|
| the schema a seed validates against | `scenario_seed_v1.schema.json` (JSON Schema Draft 2020-12, `$id: https://simsentry.io/schemas/scenario/v1.json`), shipped in the `simsentry` package |
| its `pack` field | `warehouse_nav_v1` |

A seed written for a newer format fails on this release, and is never read
wrongly. A newer format means an extra field, a new enum value or a new
`pack` value.

| Command | What a seed of a newer format does |
|---|---|
| `simsentry run --seed <file>` | the run stops with a schema error that reports the file and each violation |
| `simsentry run --suite <dir>` | the run leaves the file out, runs the valid seeds and exits 1. Each report lists the file as a `ConfigError`. |
| `simsentry validate` | lists each file's errors and exits 1 |

The release changes no seed file, and converts none from another format. A
seed library of your own runs on a release when `simsentry validate` passes
each file on that release.

## Bundles from another release

`simsentry replay` reads a bundle's `metadata.json` and `result.json` into
the models the run wrote them from. A bundle whose files do not match, for
example from another release, stops the replay with exit 1. The message
reports the file, and the field when one field fails.
`simsentry replay --list` reads only `metadata.json`. It leaves out a bundle
whose `metadata.json` does not match, with a warning that contains the same
message.
