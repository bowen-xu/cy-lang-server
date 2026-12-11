"""CLI entry point for the Cy language server."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from cy_lang_server.server import SERVER_NAME, SERVER_VERSION, create_language_server


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the language server.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(prog=SERVER_NAME, description="Cy Language Server")
    _ = parser.add_argument(
        "--stdio",
        action="store_true",
        default=True,
        help="通过标准输入输出运行 JSON-RPC 语言服务器（默认）。",
    )
    _ = parser.add_argument(
        "--tcp",
        action="store_true",
        help="通过 TCP 模式监听客户端连接。",
    )
    _ = parser.add_argument("--host", default="127.0.0.1", help="TCP 监听地址。")
    _ = parser.add_argument("--port", type=int, default=2087, help="TCP 监听端口。")
    _ = parser.add_argument(
        "--compiler-root",
        type=Path,
        default=None,
        help="指定 Cy 编译器仓库根目录路径。",
    )
    _ = parser.add_argument(
        "--version",
        action="version",
        version=f"{SERVER_NAME} {SERVER_VERSION}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and start the language server.

    Args:
        argv: Optional sequence of CLI arguments.

    Returns:
        Process exit status code.
    """
    args = build_arg_parser().parse_args(argv)
    server = create_language_server(compiler_root=args.compiler_root)
    if args.tcp:
        server.start_tcp(args.host, args.port)
    else:
        server.start_io()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
