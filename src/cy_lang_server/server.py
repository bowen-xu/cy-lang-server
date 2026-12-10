"""Cy 语言服务器实例定义与协议特性注册入口。"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from lsprotocol import types as lsp_types
from pygls.lsp.server import LanguageServer

__all__: list[str] = [
    "SERVER_NAME",
    "SERVER_VERSION",
    "CyLanguageServer",
    "create_language_server",
]

SERVER_NAME: Final[str] = "cy-lang-server"
SERVER_VERSION: Final[str] = "0.1.0"


class CyLanguageServer(LanguageServer):
    """封装 Cy 语言服务器会话状态与工作区上下文。"""

    compiler_root: Path | None

    def __init__(
        self,
        *,
        name: str = SERVER_NAME,
        version: str = SERVER_VERSION,
        compiler_root: Path | None = None,
    ) -> None:
        """初始化语言服务器实例。

        Args:
            name: 向客户端报告的服务器名称。
            version: 向客户端报告的服务器版本。
            compiler_root: 可选的 Cy 主仓库根目录路径，用于定位内置模块。
        """
        super().__init__(
            name=name,
            version=version,
            text_document_sync_kind=lsp_types.TextDocumentSyncKind.Full,
        )
        self.compiler_root = compiler_root


def create_language_server(*, compiler_root: Path | None = None) -> CyLanguageServer:
    """创建并完成基础协议注册的 Cy 语言服务器实例。

    Args:
        compiler_root: 可选的 Cy 编译器仓库根目录。

    Returns:
        已注册基础生命周期处理器的语言服务器实例。
    """
    server = CyLanguageServer(compiler_root=compiler_root)
    return server
