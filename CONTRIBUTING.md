# Contributing

Use Issues for reproducible bugs and Discussions for questions and ideas. Bug
reports should identify the operating system, model backend (vulkan, cpu, cuda or
api), the Anamnema version and redacted installer or operation output. Do not post
conversation archives, identity files, people cards, credentials, tokens or
private addresses.

Contributions arrive here as issues or pull requests under Apache-2.0. Include
tests and update the README and affected contracts with behavior changes. A change
that adds a platform or backend includes its tests and its acceptance results.

## Development

From a clone, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --frozen --python 3.14 --extra reranker
uv run --no-sync ruff check src tests
uv run --no-sync ruff format --check src tests
uv run --no-sync pyright
uv run --no-sync pytest --cov=anamnema --cov-report=term-missing -q
uv build
gitleaks dir --no-banner .
```

`uv run python tools/gate.py --changed <base>` runs these on what changed since
`<base>`, never on the whole suite, plus three repository checks: no
private name in a public file, the settings page's style rules, and the layers
ratchet (`tools/layers.py`). The ratchet counts, per file, functions that only
forward a call, small helpers with one caller and modules only one other module
imports; a count may fall but never rise, and a renamed file keeps its old counts
under its new path. When you remove such a layer, record the
lower count with `uv run python tools/layers.py --write` in the same change.

The repository is a uv workspace. A tool useful on its own lives in
`packages/<name>/` with its own `pyproject.toml`, README and tests, and can be
installed without Anamnema; Anamnema depends on it. The first is
`packages/secret-tool-store`, the keyring store Anamnema's credentials go through.
The gate refuses a change under `packages/` it cannot tie to tests, and says so before
any test runs.

The archive tests need a `mongod` executable and the memory tests need Docker,
which they use to start a disposable Neo4j; both start, use and remove their own
instance. [docs/SETUP.md](docs/SETUP.md) describes what each group of tests
covers, and [SHIP.md](SHIP.md) the release gates.

## How changes travel

This repository is exported from the maintainers' working source. Maintainers
track every public-only difference privately and carry accepted fixes back by
hand, so the two copies never drift apart unnoticed.

Maintainer replies posted from the owner's account end with the maintainer's
name. Routine how-to, triage and fixes follow this workflow; security, licensing,
personal information and changes of project direction go to the repository owner
first.
