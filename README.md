> **Language**: **English** · [简体中文](README.zh-CN.md)

# cy-lang-server

Language Server Protocol (LSP) implementation for the [Cy programming language](https://github.com/bowen-xu/cy-lang).

`cy-lang-server` provides static IDE features by directly reusing Cy's compiler frontend (`cyc.hir`), avoiding duplicated type inference or overload resolution logic.

## Features

- Live syntax and semantic diagnostics
- Semantic token highlighting
- Hover type and symbol documentation
- Go to definition and find references
- Document symbols outline
- Context-aware completion and signature help

## Prerequisites

- Python `>= 3.14`
- A local checkout of [`cy-lang`](https://github.com/bowen-xu/cy-lang) (typically the parent directory when used as the `lsp/` submodule)
- Dependencies: `pygls>=3.0.0`, `lsprotocol>=2025.0.0`

## Installation

```bash
pip install -e .
```

## Running

Start the server over stdio (pointing `PYTHONPATH` to `src` and the `cy-lang` repository root):

```bash
PYTHONPATH=src:/path/to/cy-lang python -m cy_lang_server --stdio
```

When running from the `lsp/` submodule inside `cy-lang`:

```bash
PYTHONPATH=src:.. python -m cy_lang_server --stdio
```

## Development & Verification

```bash
PYTHONPATH=src:.. ruff check src tests
PYTHONPATH=src:.. basedpyright src tests
PYTHONPATH=src:.. python -m pytest -q tests
```

## License

Licensed under the [MIT License](LICENSE).
