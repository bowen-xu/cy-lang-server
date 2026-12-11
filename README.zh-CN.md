> **语言 / Language**: [English](README.md) · **简体中文**

# cy-lang-server

[Cy 编程语言](https://github.com/bowen-xu/cy-lang) 的 Language Server Protocol（LSP）实现。

`cy-lang-server` 直接复用 Cy 编译器前端（`cyc.hir`）提供静态 IDE 能力，避免在语言服务器中重复实现类型推断与重载解析逻辑。

## 特性

- 实时语法与语义诊断
- 语义 Token 高亮
- 悬停类型与符号说明
- 跳转定义与查找引用
- 文档符号大纲
- 上下文补全与签名帮助

## 环境要求

- Python `>= 3.14`
- 本地的 [`cy-lang`](https://github.com/bowen-xu/cy-lang) 仓库（作为 `lsp/` 子模块使用时即上级目录）
- 依赖：`pygls>=3.0.0`、`lsprotocol>=2025.0.0`

## 安装与运行

```bash
pip install -e .
PYTHONPATH=src:.. python -m cy_lang_server --stdio
```

## 开发验证

```bash
PYTHONPATH=src:.. ruff check src tests
PYTHONPATH=src:.. basedpyright src tests
PYTHONPATH=src:.. python -m pytest -q tests
```

## 开源许可

本项目采用 [MIT License](LICENSE) 开源。
