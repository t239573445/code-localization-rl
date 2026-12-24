"""Model-visible schemas; execution is scoped to LocalizationAgentLoop's environment."""
from verl.tools.function_tool import function_tool


@function_tool
def list_files(directory: str = ".", offset: int = 0) -> str:
    """List Python files with pagination.

    Args:
        directory: Repository-relative directory, usually dot.
        offset: Zero-based file offset; initially zero.
    """
    raise RuntimeError("Requires LocalizationAgentLoop")


@function_tool
def search(text: str, directory: str = ".") -> str:
    """Find source functions containing literal text; return path, symbol and match_line.

    Args:
        text: Distinctive identifier or symptom keyword from the issue.
        directory: Repository-relative directory or file; dot searches the repository.
    """
    raise RuntimeError("Requires LocalizationAgentLoop")


@function_tool
def list_symbols(path: str, query: str = "", offset: int = 0) -> str:
    """List actual function and class names and their line ranges.

    Args:
        path: Exact repository-relative Python file path.
        query: Case-insensitive substring of the symbol name; empty lists all.
        offset: Zero-based offset within matching functions; initially zero.
    """
    raise RuntimeError("Requires LocalizationAgentLoop")


@function_tool
def read_function(path: str, symbol: str, offset: int = 0) -> str:
    """Read source by exact function or class name with pagination.

    Args:
        path: Repository-relative Python path returned by search or list_files.
        symbol: Exact function or Class.method name returned by search or list_symbols.
        offset: Line offset within the symbol; initially zero, then use next offset.
    """
    raise RuntimeError("Requires LocalizationAgentLoop")


@function_tool
def read_lines(path: str, start: int = 1, end: int = 60) -> str:
    """Read numbered source lines, at most 100 lines per call.

    Args:
        path: Repository-relative source path.
        start: First line, numbered from one.
        end: Last line, inclusive; at most start plus 99.
    """
    raise RuntimeError("Requires LocalizationAgentLoop")


@function_tool
def submit(locations: list[dict]) -> str:
    """Submit files, classes and functions requiring modification, then stop.

    Args:
        locations: One to twenty objects with file (required), class_name and function_name (optional). For a method use {"file":"pkg/parser.py","class_name":"Parser","function_name":"parse"}; omit class_name for a top-level function. Never use line numbers.
    """
    raise RuntimeError("Requires LocalizationAgentLoop")
