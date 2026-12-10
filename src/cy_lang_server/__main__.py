"""Cy 语言服务器命令行启动入口。"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from cy_lang_server.server import SERVER_NAME, SERVER_VERSION, create_language_server


def build_arg_parser() -> argparse.ArgumentParser:
    """构建语言服务器命令行参数解析器。

    Returns:
        配置完成的命令行参数解析器。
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
    """解析参数并启动语言服务器。

    Args:
        argv: 可选的命令行参数序列。

    Returns:
        进程退出状态码。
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
