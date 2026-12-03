import hashlib

import pytest

from app.ingestion.ast_chunker import chunk_source_file
from app.ingestion.models import SourceFile


def _make_source(content: str, file_path: str = "app/example.py") -> SourceFile:
    return SourceFile(
        file_path=file_path,
        language="python",
        content=content,
        content_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
    )


def _word_counter(text: str) -> int:
    """Deterministic whitespace token counter for tight budget tests."""
    return len(text.split())


def test_chunks_functions_decorators_comments_docstrings_and_imports() -> None:
    code = (
        "import os\n"
        "from pathlib import Path\n"
        "\n"
        "# Section banner separated by blank line (should NOT attach to foo)\n"
        "\n"
        "# Computes greeting for user\n"
        "# Supports custom prefix\n"
        "def greet(name: str) -> str:\n"
        '    """Return a greeting."""\n'
        '    return f"hi {name}"\n'
        "\n"
        "@staticmethod\n"
        "async def fetch_path(p: Path) -> str:\n"
        "    return os.fspath(p)\n"
    )
    chunks = chunk_source_file(
        _make_source(code),
        repo_id="oracle",
        commit_sha="sha123",
    )

    assert len(chunks) == 2

    greet, fetch = chunks
    assert greet.symbol_name == "greet"
    assert greet.symbol_type == "function_definition"
    assert greet.start_line == 6  # Includes contiguous leading comments
    assert greet.end_line == 10
    assert "# Computes greeting for user" in greet.content
    assert "# Section banner" not in greet.content
    assert '"""Return a greeting."""' in greet.content
    assert "# File: app/example.py" in greet.metadata_header
    assert "import os" in greet.metadata_header
    assert "from pathlib import Path" in greet.metadata_header

    assert fetch.symbol_name == "fetch_path"
    assert fetch.symbol_type == "function_definition"
    assert fetch.start_line == 12  # Includes @staticmethod decorator
    assert fetch.end_line == 14
    assert "@staticmethod" in fetch.content


def test_small_class_emitted_whole_without_duplicate_methods() -> None:
    code = (
        "class Greeter:\n"
        '    """Small helper class."""\n'
        "    def hi(self) -> str:\n"
        '        return "hi"\n'
        "    def bye(self) -> str:\n"
        '        return "bye"\n'
    )
    chunks = chunk_source_file(
        _make_source(code),
        repo_id="oracle",
        commit_sha="sha123",
        max_tokens=512,
    )

    assert len(chunks) == 1
    assert chunks[0].symbol_name == "Greeter"
    assert chunks[0].symbol_type == "class_definition"
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 6


def test_oversized_class_recursively_splits_into_methods_with_parent_scope() -> None:
    code = (
        "import logging\n"
        "\n"
        "class OrderService(BaseService):\n"
        '    """Handles customer orders."""\n'
        "    default_limit = 50\n"
        "\n"
        "    # Create an order\n"
        "    def create_order(self, item: str, qty: int) -> dict:\n"
        "        result = {'item': item, 'qty': qty, 'status': 'new'}\n"
        "        return result\n"
        "\n"
        "    def cancel_order(self, order_id: str) -> bool:\n"
        "        logging.info('cancelling %s', order_id)\n"
        "        return True\n"
    )
    chunks = chunk_source_file(
        _make_source(code),
        repo_id="oracle",
        commit_sha="sha123",
        max_tokens=38,
        token_counter=_word_counter,
    )

    names = [c.symbol_name for c in chunks]
    assert "OrderService.create_order" in names
    assert "OrderService.cancel_order" in names

    create_chunk = next(c for c in chunks if c.symbol_name == "OrderService.create_order")
    assert "# Scope: class OrderService(BaseService):" in create_chunk.metadata_header
    assert "# Create an order" in create_chunk.content
    assert create_chunk.start_line == 7
    assert create_chunk.end_line == 10

    for chunk in chunks:
        assert _word_counter(f"{chunk.metadata_header}\n{chunk.content}") <= 38


def test_oversized_function_splits_along_child_statements_under_budget() -> None:
    body_lines = [f"    val_{i} = compute_step_{i}(arg_a, arg_b, arg_c)" for i in range(1, 16)]
    code = "def big_pipeline(arg_a: int, arg_b: int, arg_c: int) -> int:\n" + "\n".join(body_lines) + "\n    return val_15\n"

    max_tokens = 35
    chunks = chunk_source_file(
        _make_source(code),
        repo_id="oracle",
        commit_sha="sha123",
        max_tokens=max_tokens,
        token_counter=_word_counter,
    )

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.symbol_name == "big_pipeline"
        assert chunk.symbol_type == "function_definition"
        assert "# Scope: def big_pipeline" in chunk.metadata_header
        assert _word_counter(f"{chunk.metadata_header}\n{chunk.content}") <= max_tokens

    # Chunk IDs must be strictly unique (NFR-2.2)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_top_level_module_code_and_import_only_files_are_not_dropped() -> None:
    app_code = (
        "from fastapi import FastAPI\n"
        "\n"
        'APP_NAME = "oracle"\n'
        "app = FastAPI(title=APP_NAME)\n"
        "\n"
        "def ping() -> str:\n"
        '    return "pong"\n'
    )
    chunks = chunk_source_file(_make_source(app_code, "app/main.py"), repo_id="oracle", commit_sha="sha1")
    assert len(chunks) == 2
    assert chunks[0].symbol_name is None
    assert chunks[0].symbol_type == "module"
    assert "FastAPI(title=APP_NAME)" in chunks[0].content
    assert chunks[1].symbol_name == "ping"

    init_code = "from app.db.models import CodeChunk\n"
    init_chunks = chunk_source_file(
        _make_source(init_code, "app/db/__init__.py"), repo_id="oracle", commit_sha="sha1"
    )
    assert len(init_chunks) == 1
    assert init_chunks[0].symbol_type == "module"
    assert "CodeChunk" in init_chunks[0].content


def test_multibyte_utf8_preserves_exact_text_and_line_numbers() -> None:
    code = (
        "# Arrow → and rocket 🚀 in leading comment\n"
        "def transform(x: str) -> str:\n"
        '    """Maps A → B with café ☕."""\n'
        '    return f"{x} → done"\n'
        "\n"
        "def after_unicode() -> int:\n"
        "    return 7\n"
    )
    chunks = chunk_source_file(_make_source(code), repo_id="oracle", commit_sha="sha1")

    assert len(chunks) == 2
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 4
    assert "🚀" in chunks[0].content
    assert "café ☕" in chunks[0].content
    assert chunks[1].symbol_name == "after_unicode"
    assert chunks[1].start_line == 6
    assert chunks[1].end_line == 7
    assert chunks[1].content == "def after_unicode() -> int:\n    return 7"


def test_empty_and_syntax_error_files_do_not_crash() -> None:
    assert chunk_source_file(_make_source("   \n\n\t "), repo_id="oracle", commit_sha="sha1") == []

    broken = "def broken(:\n    x = 1\n\ndef valid() -> int:\n    return 2\n"
    chunks = chunk_source_file(_make_source(broken), repo_id="oracle", commit_sha="sha1")
    assert len(chunks) >= 1
    assert any(c.symbol_name == "valid" for c in chunks)


def test_deterministic_chunk_ids_and_unsupported_language() -> None:
    code = "def stable() -> int:\n    return 42\n"
    first = chunk_source_file(_make_source(code), repo_id="oracle", commit_sha="sha1")
    second = chunk_source_file(_make_source(code), repo_id="oracle", commit_sha="sha1")
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]

    non_py = SourceFile(
        file_path="main.go",
        language="go",
        content="package main\n",
        content_sha256="abc",
    )
    with pytest.raises(ValueError, match="Unsupported language"):
        chunk_source_file(non_py, repo_id="oracle", commit_sha="sha1")
