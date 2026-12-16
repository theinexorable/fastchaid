# Contributing

## Building from source

Needs Python 3.12+ and a C compiler (Windows: Visual Studio Build Tools,
"Desktop development with C++"; macOS: Apple's command-line tools).

```
pip install --group dev          # build tools, test and docs dependencies
pip install -e . --no-build-isolation
```

The editable install recompiles changed Cython files on the next
`import fastchaid`, and works from any folder. With a normal (non-editable)
install, don't start Python inside the repository root: the uncompiled
`fastchaid/` folder there would be imported instead of the installed package.

## Layout

- `fastchaid/`: the package (flat layout); `_native/` holds the compiled code, reached
  from Python only through `_native/_entry.pyx` (and the `_test_` hooks used by
  the tests). The import rules between modules are checked by
  `tests/test_imports.py`.
- `tests/`: one test file per topic; `tests/reference.py` is a slow,
  independent pure-Python implementation that the compiled code is compared
  with.
- `docs/`: this site; `docs/developer/design.md` is the full design record,
  with every decision and the reasons for it.

## Tests and benchmarks

```
pytest                       # correctness, doc examples included
pytest --benchmark           # also the benchmarks (minutes)
python tests/bench_report.py # tables for docs/performance.md
```

Benchmarks append to `tests/.benchmarks/results.jsonl` (not committed).
`tests/test_bench_dispatch.py` reports the dispatch thresholds measured on
the machine; copy them into `_dispatch.Thresholds` for that platform.

## Documentation

```
zensical serve               # preview
zensical build --strict      # warnings are errors (release checklist)
```

The Zensical version is pinned in the `docs` dependency group; upgrade it
deliberately.

## Git workflow

One branch per change, reviewed and merged into `main` by the owner.
