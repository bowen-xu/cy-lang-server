# cy-lang-server

Language Server Protocol (LSP) implementation for the Cy programming language.

`cy-lang-server` provides static IDE capabilities (diagnostics, semantic tokens, hover, go-to-definition, document symbols, references, completion, and signature help) by consuming Cy's compiler frontend (`cyc.hir`) without duplicating type inference or overload resolution rules.

## Quick Verification

```bash
conda activate cylang
PYTHONPATH=src:.. ruff check src tests
PYTHONPATH=src:.. basedpyright src tests
PYTHONPATH=src:.. pytest -q tests
```

## Run

```bash
PYTHONPATH=src:.. python -m cy_lang_server --stdio
```
