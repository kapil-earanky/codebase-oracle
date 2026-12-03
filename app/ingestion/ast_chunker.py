from collections.abc import Callable
from dataclasses import dataclass

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

from app.db.models import CodeChunk, compute_chunk_id
from app.ingestion.models import SourceFile

PY_LANGUAGE = Language(tspython.language())

TokenCounter = Callable[[str], int]

_IMPORT_NODE_TYPES = frozenset({"import_statement", "import_from_statement"})
_DEFINITION_NODE_TYPES = frozenset(
    {"function_definition", "class_definition", "decorated_definition"}
)


def default_token_counter(text: str) -> int:
    """Conservative token estimate for Python code (~3 chars per WordPiece token)."""
    if not text:
        return 0
    return max(1, (len(text) + 2) // 3)


@dataclass(frozen=True)
class _ChunkContext:
    source: SourceFile
    source_bytes: bytes
    repo_id: str
    commit_sha: str
    import_lines: tuple[str, ...]
    max_tokens: int
    line_overlap: int
    token_counter: TokenCounter


def _slice_bytes(source_bytes: bytes, start_byte: int, end_byte: int) -> str:
    return source_bytes[start_byte:end_byte].decode("utf-8")


def _line_bounds(start_node: Node, end_node: Node) -> tuple[int, int]:
    """Convert Tree-sitter 0-based points to inclusive 1-based (start_line, end_line)."""
    start_line = start_node.start_point.row + 1
    end_row = end_node.end_point.row
    if end_node.end_point.column == 0 and end_row > start_node.start_point.row:
        end_line = end_row
    else:
        end_line = end_row + 1
    return start_line, max(start_line, end_line)


def _unwrap_definition(node: Node) -> Node:
    """Return the inner function_definition/class_definition for a decorated_definition."""
    if node.type == "decorated_definition":
        inner = node.child_by_field_name("definition")
        if inner is not None:
            return inner
    return node


def _extract_symbol_name(node: Node, source_bytes: bytes) -> str | None:
    inner = _unwrap_definition(node)
    name_node = inner.child_by_field_name("name")
    if name_node is None:
        return None
    return _slice_bytes(source_bytes, name_node.start_byte, name_node.end_byte)


def _extract_signature(node: Node, source_bytes: bytes) -> str:
    """Extract a concise class/function header signature up to (not including) its body."""
    inner = _unwrap_definition(node)
    body = inner.child_by_field_name("body")
    if body is not None and body.start_byte > inner.start_byte:
        sig = _slice_bytes(source_bytes, inner.start_byte, body.start_byte).strip()
        return sig
    full = _slice_bytes(source_bytes, inner.start_byte, inner.end_byte)
    return full.splitlines()[0].strip() if full else ""


def _extract_module_imports(root: Node, source_bytes: bytes) -> tuple[str, ...]:
    """Collect top-level import statements in source order."""
    imports: list[str] = []
    for child in root.children:
        if child.type in _IMPORT_NODE_TYPES:
            text = _slice_bytes(source_bytes, child.start_byte, child.end_byte).strip()
            if text:
                imports.append(text)
    return tuple(imports)


def _build_metadata_header(
    ctx: _ChunkContext,
    parent_scopes: tuple[str, ...],
) -> str:
    """Build the contextual header prepended to every chunk (file, capped imports, scopes)."""
    parts: list[str] = [f"# File: {ctx.source.file_path}"]

    # Reserve at most 25% of the token budget for module imports so the body isn't starved.
    import_budget = ctx.max_tokens // 4
    if ctx.import_lines and import_budget > 0:
        kept_imports: list[str] = []
        used = 0
        for imp in ctx.import_lines:
            cost = ctx.token_counter(imp)
            if used + cost > import_budget:
                break
            kept_imports.append(imp)
            used += cost
        if kept_imports:
            parts.append("\n".join(kept_imports))

    if parent_scopes:
        scope_block = "\n".join(f"# Scope: {scope}" for scope in parent_scopes)
        parts.append(scope_block)

    return "\n".join(parts)


def _fits_budget(ctx: _ChunkContext, header: str, content: str) -> bool:
    return ctx.token_counter(f"{header}\n{content}") <= ctx.max_tokens


def _make_chunk(
    ctx: _ChunkContext,
    *,
    symbol_name: str | None,
    symbol_type: str,
    start_line: int,
    end_line: int,
    content: str,
    metadata_header: str,
) -> CodeChunk:
    return CodeChunk(
        chunk_id=compute_chunk_id(
            commit_sha=ctx.commit_sha,
            repo_id=ctx.repo_id,
            filepath=ctx.source.file_path,
            start_line=start_line,
            end_line=end_line,
        ),
        repo_id=ctx.repo_id,
        commit_sha=ctx.commit_sha,
        file_path=ctx.source.file_path,
        language=ctx.source.language,
        symbol_name=symbol_name,
        symbol_type=symbol_type,
        start_line=start_line,
        end_line=end_line,
        content=content,
        metadata_header=metadata_header,
    )


def _split_by_lines(
    ctx: _ChunkContext,
    *,
    text: str,
    base_start_line: int,
    symbol_name: str | None,
    symbol_type: str,
    header: str,
) -> list[CodeChunk]:
    """Last-resort line-window splitter with overlap for indivisible oversized AST nodes."""
    lines = text.splitlines(keepends=True)
    if not lines:
        return []

    chunks: list[CodeChunk] = []
    n = len(lines)
    idx = 0

    while idx < n:
        end_idx = idx
        while end_idx < n:
            candidate = "".join(lines[idx : end_idx + 1]).rstrip("\n")
            if end_idx > idx and not _fits_budget(ctx, header, candidate):
                break
            end_idx += 1

        # Guarantee at least one line per chunk to ensure forward progress.
        if end_idx == idx:
            end_idx = idx + 1

        window_content = "".join(lines[idx:end_idx]).rstrip("\n")
        start_line = base_start_line + idx
        end_line = base_start_line + end_idx - 1
        chunks.append(
            _make_chunk(
                ctx,
                symbol_name=symbol_name,
                symbol_type=symbol_type,
                start_line=start_line,
                end_line=end_line,
                content=window_content,
                metadata_header=header,
            )
        )

        if end_idx >= n:
            break

        next_idx = max(idx + 1, end_idx - ctx.line_overlap)
        idx = next_idx

    return chunks


def _pack_statement_nodes(
    ctx: _ChunkContext,
    nodes: list[Node],
    *,
    symbol_name: str | None,
    symbol_type: str,
    parent_scopes: tuple[str, ...],
) -> list[CodeChunk]:
    """Greedily pack consecutive sibling AST nodes into chunks within max_tokens."""
    if not nodes:
        return []

    header = _build_metadata_header(ctx, parent_scopes)
    chunks: list[CodeChunk] = []
    group: list[Node] = []

    def _flush_group() -> None:
        nonlocal group
        if not group:
            return
        content = _slice_bytes(ctx.source_bytes, group[0].start_byte, group[-1].end_byte)
        start_line, end_line = _line_bounds(group[0], group[-1])
        chunks.append(
            _make_chunk(
                ctx,
                symbol_name=symbol_name,
                symbol_type=symbol_type,
                start_line=start_line,
                end_line=end_line,
                content=content,
                metadata_header=header,
            )
        )
        group = []

    for node in nodes:
        node_text = _slice_bytes(ctx.source_bytes, node.start_byte, node.end_byte)
        if not node_text.strip():
            continue

        if group:
            combined = _slice_bytes(ctx.source_bytes, group[0].start_byte, node.end_byte)
            if _fits_budget(ctx, header, combined):
                group.append(node)
                continue
            _flush_group()

        if _fits_budget(ctx, header, node_text):
            group = [node]
        else:
            # Single statement exceeds budget: try inner body block if present, else line-split.
            inner_block = node.child_by_field_name("body")
            if inner_block is not None and inner_block.children:
                stmt_header_text = _slice_bytes(
                    ctx.source_bytes, node.start_byte, inner_block.start_byte
                ).strip()
                nested_scopes = (
                    (*parent_scopes, stmt_header_text) if stmt_header_text else parent_scopes
                )
                chunks.extend(
                    _pack_statement_nodes(
                        ctx,
                        list(inner_block.children),
                        symbol_name=symbol_name,
                        symbol_type=symbol_type,
                        parent_scopes=nested_scopes,
                    )
                )
            else:
                start_line, _ = _line_bounds(node, node)
                chunks.extend(
                    _split_by_lines(
                        ctx,
                        text=node_text,
                        base_start_line=start_line,
                        symbol_name=symbol_name,
                        symbol_type=symbol_type,
                        header=header,
                    )
                )

    _flush_group()
    return chunks


def _chunk_definition_node(
    ctx: _ChunkContext,
    node: Node,
    *,
    leading_comments: list[Node],
    parent_scopes: tuple[str, ...],
    parent_symbol: str | None,
) -> list[CodeChunk]:
    """Emit a function/class as one chunk if it fits, else recursively split along child AST nodes."""
    inner = _unwrap_definition(node)
    raw_name = _extract_symbol_name(node, ctx.source_bytes)
    qualified_name = (
        f"{parent_symbol}.{raw_name}" if (parent_symbol and raw_name) else raw_name
    )
    symbol_type = inner.type

    start_node = leading_comments[0] if leading_comments else node
    content = _slice_bytes(ctx.source_bytes, start_node.start_byte, node.end_byte)
    header = _build_metadata_header(ctx, parent_scopes)

    if _fits_budget(ctx, header, content):
        start_line, end_line = _line_bounds(start_node, node)
        return [
            _make_chunk(
                ctx,
                symbol_name=qualified_name,
                symbol_type=symbol_type,
                start_line=start_line,
                end_line=end_line,
                content=content,
                metadata_header=header,
            )
        ]

    # Oversized definition: recurse into its body with its signature appended to parent_scopes.
    body = inner.child_by_field_name("body")
    signature = _extract_signature(node, ctx.source_bytes)
    child_scopes = (*parent_scopes, signature) if signature else parent_scopes

    if body is None or not body.children:
        start_line, _ = _line_bounds(start_node, node)
        return _split_by_lines(
            ctx,
            text=content,
            base_start_line=start_line,
            symbol_name=qualified_name,
            symbol_type=symbol_type,
            header=header,
        )

    if inner.type == "class_definition":
        return _chunk_block(
            ctx,
            list(body.children),
            parent_scopes=child_scopes,
            parent_symbol=qualified_name,
            fallback_symbol_name=qualified_name,
            fallback_symbol_type="class_definition",
            skip_imports=False,
        )

    # Oversized function_definition: pack its body statements (or split nested blocks/lines).
    return _pack_statement_nodes(
        ctx,
        list(body.children),
        symbol_name=qualified_name,
        symbol_type=symbol_type,
        parent_scopes=child_scopes,
    )


def _chunk_block(
    ctx: _ChunkContext,
    children: list[Node],
    *,
    parent_scopes: tuple[str, ...],
    parent_symbol: str | None,
    fallback_symbol_name: str | None,
    fallback_symbol_type: str,
    skip_imports: bool,
) -> list[CodeChunk]:
    """Walk sibling AST nodes, attaching contiguous leading comments to definitions."""
    chunks: list[CodeChunk] = []
    pending_comments: list[Node] = []
    pending_misc: list[Node] = []

    def _flush_misc() -> None:
        nonlocal pending_misc
        if pending_misc:
            chunks.extend(
                _pack_statement_nodes(
                    ctx,
                    pending_misc,
                    symbol_name=fallback_symbol_name,
                    symbol_type=fallback_symbol_type,
                    parent_scopes=parent_scopes,
                )
            )
            pending_misc = []

    for child in children:
        if skip_imports and child.type in _IMPORT_NODE_TYPES:
            # Top-level imports are injected into metadata_header; clear stale comments.
            pending_comments.clear()
            continue

        if child.type == "comment":
            if pending_comments and child.start_point.row > pending_comments[-1].end_point.row + 1:
                # Blank line breaks comment continuity; treat earlier comments as misc if relevant.
                pending_comments = [child]
            else:
                pending_comments.append(child)
            continue

        if child.type in _DEFINITION_NODE_TYPES:
            _flush_misc()
            attached: list[Node] = []
            if pending_comments and pending_comments[-1].end_point.row + 1 == child.start_point.row:
                attached = pending_comments
            pending_comments = []
            chunks.extend(
                _chunk_definition_node(
                    ctx,
                    child,
                    leading_comments=attached,
                    parent_scopes=parent_scopes,
                    parent_symbol=parent_symbol,
                )
            )
            continue

        # Any other non-definition statement (assignments, docstrings, top-level code, etc.).
        if pending_comments and pending_comments[-1].end_point.row + 1 == child.start_point.row:
            pending_misc.extend(pending_comments)
        pending_comments = []
        pending_misc.append(child)

    _flush_misc()
    return chunks


def chunk_source_file(
    source: SourceFile,
    *,
    repo_id: str,
    commit_sha: str,
    max_tokens: int = 512,
    line_overlap: int = 2,
    token_counter: TokenCounter | None = None,
) -> list[CodeChunk]:
    """Parse a Python SourceFile with Tree-sitter and emit AST-aware CodeChunks (FR-2).

    Thread-safe: instantiates a fresh Tree-sitter Parser per call while sharing the
    immutable compiled PY_LANGUAGE grammar.
    """
    if source.language != "python":
        raise ValueError(f"Unsupported language for Python AST chunker: {source.language!r}")

    if not source.content.strip():
        return []

    source_bytes = source.content.encode("utf-8")
    parser = Parser(PY_LANGUAGE)
    tree = parser.parse(source_bytes)
    root = tree.root_node

    counter = default_token_counter if token_counter is None else token_counter
    import_lines = _extract_module_imports(root, source_bytes)

    ctx = _ChunkContext(
        source=source,
        source_bytes=source_bytes,
        repo_id=repo_id,
        commit_sha=commit_sha,
        import_lines=import_lines,
        max_tokens=max_tokens,
        line_overlap=line_overlap,
        token_counter=counter,
    )

    chunks = _chunk_block(
        ctx,
        list(root.children),
        parent_scopes=(),
        parent_symbol=None,
        fallback_symbol_name=None,
        fallback_symbol_type="module",
        skip_imports=True,
    )

    # If a file contains only imports/comments (e.g., __init__.py re-exports), emit one module chunk.
    if not chunks:
        header = _build_metadata_header(ctx, ())
        all_lines = source.content.splitlines()
        end_line = max(1, len(all_lines))
        if _fits_budget(ctx, header, source.content):
            chunks.append(
                _make_chunk(
                    ctx,
                    symbol_name=None,
                    symbol_type="module",
                    start_line=1,
                    end_line=end_line,
                    content=source.content,
                    metadata_header=header,
                )
            )
        else:
            chunks.extend(
                _split_by_lines(
                    ctx,
                    text=source.content,
                    base_start_line=1,
                    symbol_name=None,
                    symbol_type="module",
                    header=header,
                )
            )

    return chunks
