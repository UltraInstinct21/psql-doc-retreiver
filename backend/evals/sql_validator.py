"""Deterministic SQL syntax validation, AST/entity extraction, groundedness, and Stratum 6 routing checks."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Sequence

from backend.app.core.config import settings

try:  # pragma: no cover - optional heavy C parser
    import pglast
    from pglast import ast as pglast_ast
except Exception:  # pragma: no cover
    pglast = None
    pglast_ast = None

try:  # pragma: no cover - optional AST parser
    import sqlglot
    from sqlglot import exp as sqlglot_exp
except Exception:  # pragma: no cover
    sqlglot = None
    sqlglot_exp = None

try:
    import psycopg
except Exception:  # pragma: no cover
    psycopg = None


_CODE_FENCE_RE = re.compile(r"^\s*```(?:sql|postgresql|postgres)?\s*\n?(.*?)\n?\s*```\s*$", re.S | re.I)

_PG_LEADING_VERBS = frozenset(
    {
        "SELECT",
        "WITH",
        "VALUES",
        "TABLE",
        "INSERT",
        "UPDATE",
        "DELETE",
        "MERGE",
        "CREATE",
        "ALTER",
        "DROP",
        "TRUNCATE",
        "SHOW",
        "SET",
        "RESET",
        "EXPLAIN",
        "VACUUM",
        "ANALYZE",
        "REINDEX",
        "CLUSTER",
        "GRANT",
        "REVOKE",
        "BEGIN",
        "START",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "RELEASE",
        "PREPARE",
        "EXECUTE",
        "DEALLOCATE",
        "LOCK",
        "COPY",
        "COMMENT",
        "DO",
        "CALL",
        "REFRESH",
        "IMPORT",
        "DISCARD",
        "SECURITY",
        "LISTEN",
        "NOTIFY",
        "UNLISTEN",
        "CHECKPOINT",
        "DECLARE",
        "FETCH",
        "MOVE",
        "CLOSE",
    }
)

_PREPARABLE_VERBS = frozenset({"SELECT", "WITH", "VALUES", "INSERT", "UPDATE", "DELETE", "MERGE"})

# Semantic/catalog SQLSTATEs that indicate syntax parsing succeeded in PG18
# even though user-example tables/columns/functions do not exist in rag_db_qwen3.
_PG_SEMANTIC_OK_SQLSTATES = frozenset(
    {
        "42P01",  # undefined_table
        "42703",  # undefined_column
        "42883",  # undefined_function
        "42704",  # undefined_object
        "42P02",  # undefined_parameter
        "42804",  # datatype_mismatch
        "42809",  # wrong_object_type
        "42P10",  # invalid_column_reference
        "42602",  # invalid_name
        "42702",  # ambiguous_column
        "42P07",  # duplicate_table
        "22P02",  # invalid_text_representation
    }
)

_PG18_SYNTAX_HINTS = (
    "VIRTUAL",
    "RETURNING OLD",
    "RETURNING NEW",
    "WITHOUT OVERLAPS",
    "JSON_TABLE",
    "UUIDV7",
)

_SQL_KEYWORD_STOPLIST = frozenset(
    {
        "SELECT",
        "FROM",
        "WHERE",
        "AND",
        "OR",
        "NOT",
        "IN",
        "IS",
        "NULL",
        "TRUE",
        "FALSE",
        "AS",
        "ON",
        "JOIN",
        "LEFT",
        "RIGHT",
        "INNER",
        "OUTER",
        "FULL",
        "CROSS",
        "USING",
        "GROUP",
        "BY",
        "ORDER",
        "HAVING",
        "LIMIT",
        "OFFSET",
        "UNION",
        "ALL",
        "DISTINCT",
        "CASE",
        "WHEN",
        "THEN",
        "ELSE",
        "END",
        "INTO",
        "VALUES",
        "SET",
        "INSERT",
        "UPDATE",
        "DELETE",
        "MERGE",
        "MATCHED",
        "RETURNING",
        "OLD",
        "NEW",
        "CREATE",
        "ALTER",
        "DROP",
        "TABLE",
        "INDEX",
        "VIEW",
        "IF",
        "EXISTS",
        "PRIMARY",
        "KEY",
        "FOREIGN",
        "REFERENCES",
        "UNIQUE",
        "CHECK",
        "DEFAULT",
        "GENERATED",
        "ALWAYS",
        "STORED",
        "VIRTUAL",
        "CONCURRENTLY",
        "CASCADE",
        "RESTRICT",
        "ASC",
        "DESC",
        "NULLS",
        "FIRST",
        "LAST",
        "WITH",
        "RECURSIVE",
        "OVER",
        "PARTITION",
        "ROWS",
        "RANGE",
        "SHOW",
        "EXPLAIN",
        "ANALYZE",
        "BUFFERS",
        "COSTS",
        "FORMAT",
        "JSON",
        "TEXT",
        "INT",
        "INTEGER",
        "BIGINT",
        "SMALLINT",
        "NUMERIC",
        "BOOLEAN",
        "BOOL",
        "TIMESTAMP",
        "TIMESTAMPTZ",
        "DATE",
        "UUID",
        "JSONB",
        "VARCHAR",
        "CHAR",
        "SERIAL",
        "BIGSERIAL",
        "ONLY",
        "BETWEEN",
        "LIKE",
        "ILIKE",
        "SIMILAR",
        "TO",
        "ANY",
        "SOME",
        "CAST",
        "COALESCE",
        "COUNT",
        "SUM",
        "AVG",
        "MIN",
        "MAX",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "WITHOUT",
        "OVERLAPS",
    }
)

_REFUSAL_PATTERNS = (
    re.compile(r"\bnot\s+(?:covered|mentioned|found|present|available|supported|documented)\b", re.I),
    re.compile(r"\b(?:outside|beyond)\s+(?:the\s+)?(?:scope|provided\s+context|postgresql|documentation)\b", re.I),
    re.compile(r"\b(?:cannot|can't|unable\s+to|do\s+not|doesn't|does\s+not)\s+(?:answer|provide|generate|find|verify|confirm)\b", re.I),
    re.compile(r"\bno\s+(?:information|documentation|context|relevant\s+details)\b", re.I),
    re.compile(r"\b(?:insufficient|missing)\s+(?:context|information|documentation)\b", re.I),
    re.compile(r"\b(?:only|specifically)\s+(?:for|covers|supports)\s+postgresql\b", re.I),
    re.compile(r"\bnot\s+(?:about\s+)?postgresql\b", re.I),
    re.compile(r"\bset\s+gemini_api_key\b", re.I),
)

_CLI_FLAG_RE = re.compile(r"(?<!\w)(--[a-z0-9][a-z0-9-]*)(?!\w)", re.I)
_FUNC_CALL_RE = re.compile(r"\b([a-z_][a-z0-9_]*)\s*\(", re.I)
_GUC_SHOW_SET_RE = re.compile(r"\b(?:SHOW|SET|RESET)\s+([a-z_][a-z0-9_.]*)", re.I)
_IDENT_RE = re.compile(r"\b([a-z_][a-z0-9_]*)\b", re.I)
_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "in",
        "on",
        "to",
        "for",
        "is",
        "are",
        "be",
        "by",
        "with",
        "as",
        "at",
        "from",
        "that",
        "this",
        "it",
        "its",
        "use",
        "when",
        "where",
        "which",
        "into",
        "than",
        "pg18",
        "postgresql",
        "postgres",
        "18",
    }
)


def strip_sql_fences(sql: str) -> str:
    """Remove surrounding markdown code fences if an LLM emitted them."""
    text = (sql or "").strip()
    m = _CODE_FENCE_RE.match(text)
    if m:
        return m.group(1).strip()
    return text


def split_sql_statements(sql: str) -> list[str]:
    """Split SQL text into top-level statements respecting quotes and comments."""
    cleaned = strip_sql_fences(sql)
    if not cleaned:
        return []

    stmts: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(cleaned)
    in_single = False
    in_double = False
    in_line_comment = False
    block_comment_depth = 0
    dollar_tag: str | None = None

    while i < n:
        ch = cleaned[i]
        nxt = cleaned[i + 1] if i + 1 < n else ""

        if in_line_comment:
            buf.append(ch)
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue

        if block_comment_depth > 0:
            buf.append(ch)
            if ch == "/" and nxt == "*":
                block_comment_depth += 1
                buf.append(nxt)
                i += 2
                continue
            if ch == "*" and nxt == "/":
                block_comment_depth -= 1
                buf.append(nxt)
                i += 2
                continue
            i += 1
            continue

        if dollar_tag is not None:
            if cleaned.startswith(dollar_tag, i):
                buf.append(dollar_tag)
                i += len(dollar_tag)
                dollar_tag = None
                continue
            buf.append(ch)
            i += 1
            continue

        if in_single:
            buf.append(ch)
            if ch == "'" and nxt == "'":
                buf.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_single = False
            i += 1
            continue

        if in_double:
            buf.append(ch)
            if ch == '"' and nxt == '"':
                buf.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            buf.append("--")
            i += 2
            continue
        if ch == "/" and nxt == "*":
            block_comment_depth = 1
            buf.append("/*")
            i += 2
            continue
        if ch == "'":
            in_single = True
            buf.append(ch)
            i += 1
            continue
        if ch == '"':
            in_double = True
            buf.append(ch)
            i += 1
            continue
        if ch == "$":
            m = re.match(r"^\$(?:[A-Za-z_][A-Za-z0-9_]*)?\$", cleaned[i:])
            if m:
                dollar_tag = m.group(0)
                buf.append(dollar_tag)
                i += len(dollar_tag)
                continue

        if ch == ";":
            stmt = "".join(buf).strip()
            if stmt:
                stmts.append(stmt)
            buf.clear()
            i += 1
            continue

        buf.append(ch)
        i += 1

    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


def _strip_comments_and_strings(sql: str) -> str:
    """Replace string literals and comments with spaces for structural checks."""
    out: list[str] = []
    i = 0
    n = len(sql)
    in_single = False
    in_double = False
    in_line_comment = False
    block_depth = 0
    dollar_tag: str | None = None

    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            i += 1
            continue
        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                i += 2
            elif ch == "*" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                i += 1
            continue
        if dollar_tag is not None:
            if sql.startswith(dollar_tag, i):
                i += len(dollar_tag)
                dollar_tag = None
                out.append(" '' ")
            else:
                i += 1
            continue
        if in_single:
            if ch == "'" and nxt == "'":
                i += 2
            elif ch == "'":
                in_single = False
                out.append(" '' ")
                i += 1
            else:
                i += 1
            continue
        if in_double:
            if ch == '"' and nxt == '"':
                i += 2
            elif ch == '"':
                in_double = False
                out.append(" _ident_ ")
                i += 1
            else:
                i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            block_depth = 1
            i += 2
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        if ch == "$":
            m = re.match(r"^\$(?:[A-Za-z_][A-Za-z0-9_]*)?\$", sql[i:])
            if m:
                dollar_tag = m.group(0)
                i += len(dollar_tag)
                continue
        out.append(ch)
        i += 1

    return "".join(out)


def _leading_verb(stmt: str) -> str:
    stripped = _strip_comments_and_strings(stmt).strip()
    m = re.match(r"^[\(\s]*([A-Za-z_][A-Za-z0-9_]*)", stripped)
    return m.group(1).upper() if m else ""


def _has_pg18_syntax_hint(sql: str) -> bool:
    upper = sql.upper()
    return any(hint in upper for hint in _PG18_SYNTAX_HINTS)


@dataclass(frozen=True)
class SQLSyntaxResult:
    """Outcome of deterministic SQL syntax validation."""

    is_valid: bool
    empty: bool
    backend: str
    statement_types: tuple[str, ...] = ()
    error: str | None = None
    fallback_used: bool = False
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "empty": self.empty,
            "backend": self.backend,
            "statement_types": list(self.statement_types),
            "error": self.error,
            "fallback_used": self.fallback_used,
            "notes": list(self.notes),
        }


def _check_balanced_delimiters(sql: str) -> str | None:
    """Verify balanced parens, quotes, dollar-quotes, and block comments."""
    i = 0
    n = len(sql)
    paren_depth = 0
    in_single = False
    in_double = False
    in_line_comment = False
    block_depth = 0
    dollar_tag: str | None = None

    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                i += 2
            elif ch == "*" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                i += 1
            continue
        if dollar_tag is not None:
            if sql.startswith(dollar_tag, i):
                i += len(dollar_tag)
                dollar_tag = None
            else:
                i += 1
            continue
        if in_single:
            if ch == "'" and nxt == "'":
                i += 2
            elif ch == "'":
                in_single = False
                i += 1
            else:
                i += 1
            continue
        if in_double:
            if ch == '"' and nxt == '"':
                i += 2
            elif ch == '"':
                in_double = False
                i += 1
            else:
                i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            block_depth = 1
            i += 2
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        if ch == "$":
            m = re.match(r"^\$(?:[A-Za-z_][A-Za-z0-9_]*)?\$", sql[i:])
            if m:
                dollar_tag = m.group(0)
                i += len(dollar_tag)
                continue
        if ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth -= 1
            if paren_depth < 0:
                return "Unmatched closing parenthesis ')'"
        i += 1

    if in_single:
        return "Unterminated single-quoted string literal"
    if in_double:
        return "Unterminated double-quoted identifier"
    if block_depth > 0:
        return "Unterminated block comment '/*'"
    if dollar_tag is not None:
        return f"Unterminated dollar-quoted string {dollar_tag}"
    if paren_depth != 0:
        return f"Unbalanced parentheses (depth={paren_depth})"
    return None


def _structural_sql_check(sql: str) -> SQLSyntaxResult:
    """Offline structural SQL syntax fallback when pglast/sqlglot/PG are unavailable."""
    delim_err = _check_balanced_delimiters(sql)
    if delim_err is not None:
        return SQLSyntaxResult(
            is_valid=False,
            empty=False,
            backend="structural_fallback",
            error=delim_err,
            fallback_used=True,
        )

    stmts = split_sql_statements(sql)
    if not stmts:
        return SQLSyntaxResult(is_valid=True, empty=True, backend="empty")

    verbs: list[str] = []
    for stmt in stmts:
        verb = _leading_verb(stmt)
        if verb not in _PG_LEADING_VERBS:
            return SQLSyntaxResult(
                is_valid=False,
                empty=False,
                backend="structural_fallback",
                statement_types=tuple(verbs),
                error=f"Unrecognized or invalid leading SQL keyword: {verb or '<empty>'}",
                fallback_used=True,
            )
        cleaned = _strip_comments_and_strings(stmt).strip()
        upper = re.sub(r"\s+", " ", cleaned).upper()

        # Catch common malformed SQL patterns in offline fallback
        if re.search(r"\bSELECT\s+FROM\b", upper):
            return SQLSyntaxResult(
                is_valid=False,
                empty=False,
                backend="structural_fallback",
                statement_types=tuple(verbs + [verb]),
                error="SELECT missing target list before FROM",
                fallback_used=True,
            )
        if re.search(r"\bAS\s*\(\s*\)", upper) or re.search(r"\bVALUES\s*\(\s*\)", upper):
            return SQLSyntaxResult(
                is_valid=False,
                empty=False,
                backend="structural_fallback",
                statement_types=tuple(verbs + [verb]),
                error="Empty expression list '()' where expression/values required",
                fallback_used=True,
            )
        if re.search(r",\s*(?:FROM|WHERE|GROUP|ORDER|HAVING|LIMIT|VALUES|SET|\))\b", upper):
            return SQLSyntaxResult(
                is_valid=False,
                empty=False,
                backend="structural_fallback",
                statement_types=tuple(verbs + [verb]),
                error="Trailing comma before SQL clause or ')'",
                fallback_used=True,
            )
        if re.search(r"(?:^|\s)(?:SELECT|INSERT|UPDATE|DELETE|MERGE|CREATE|ALTER|DROP)\s*$", upper):
            return SQLSyntaxResult(
                is_valid=False,
                empty=False,
                backend="structural_fallback",
                statement_types=tuple(verbs + [verb]),
                error=f"Incomplete {verb} statement",
                fallback_used=True,
            )
        if verb == "SHOW" and len(upper.split()) != 2:
            return SQLSyntaxResult(
                is_valid=False,
                empty=False,
                backend="structural_fallback",
                statement_types=tuple(verbs + [verb]),
                error="SHOW expects a single parameter name or ALL",
                fallback_used=True,
            )
        verbs.append(verb)

    return SQLSyntaxResult(
        is_valid=True,
        empty=False,
        backend="structural_fallback",
        statement_types=tuple(verbs),
        fallback_used=True,
        notes=("Parsed via offline structural fallback (pglast/sqlglot not installed)",),
    )


def _pg18_prepare_check(
    stmts: Sequence[str],
    pg_conn_str: str,
) -> tuple[bool, str | None, tuple[str, ...]]:
    """Run read-only PREPARE inside a rolled-back transaction against PG 18.6."""
    if psycopg is None:
        return False, "psycopg not installed", ()

    notes: list[str] = []
    try:
        with psycopg.connect(pg_conn_str, connect_timeout=2) as conn:
            for idx, stmt in enumerate(stmts):
                try:
                    with conn.cursor() as cur:
                        cur.execute("SET LOCAL statement_timeout = 1000")
                        cur.execute("SET LOCAL transaction_read_only = on")
                        cur.execute(f"PREPARE _eval_syntax_{idx} AS {stmt}")
                except psycopg.Error as exc:
                    sqlstate = getattr(exc, "sqlstate", None) or ""
                    if sqlstate in _PG_SEMANTIC_OK_SQLSTATES:
                        notes.append(f"stmt[{idx}] syntax OK (schema not present: {sqlstate})")
                    else:
                        msg = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
                        return False, f"PG18 {sqlstate or type(exc).__name__}: {msg}", tuple(notes)
                finally:
                    conn.rollback()
    except Exception as exc:
        return False, f"PG18 connection unavailable: {type(exc).__name__}: {exc}", tuple(notes)

    return True, None, tuple(notes)


def validate_sql_syntax(
    sql: str,
    *,
    use_pg_fallback: bool = True,
    pg_conn_str: str | None = None,
) -> SQLSyntaxResult:
    """Validate SQL syntax deterministically via pglast -> sqlglot -> PG18 PREPARE -> structural fallback."""
    cleaned = strip_sql_fences(sql)
    if not cleaned:
        return SQLSyntaxResult(is_valid=True, empty=True, backend="empty")

    stmts = split_sql_statements(cleaned)
    verbs = tuple(_leading_verb(s) for s in stmts)

    pglast_error: str | None = None
    if pglast is not None:
        try:
            tree = pglast.parse_sql(cleaned)
            stmt_names = tuple(
                type(raw.stmt).__name__ for raw in tree if getattr(raw, "stmt", None) is not None
            ) or verbs
            return SQLSyntaxResult(
                is_valid=True,
                empty=False,
                backend="pglast",
                statement_types=stmt_names,
            )
        except Exception as exc:
            pglast_error = f"{type(exc).__name__}: {exc}"
            if not _has_pg18_syntax_hint(cleaned) and not use_pg_fallback and sqlglot is None:
                return SQLSyntaxResult(
                    is_valid=False,
                    empty=False,
                    backend="pglast",
                    statement_types=verbs,
                    error=pglast_error,
                )

    sqlglot_error: str | None = None
    if sqlglot is not None:
        try:
            parsed = sqlglot.parse(cleaned, read="postgres")
            stmt_names = tuple(type(node).__name__.upper() for node in parsed if node is not None) or verbs
            return SQLSyntaxResult(
                is_valid=True,
                empty=False,
                backend="sqlglot",
                statement_types=stmt_names,
                fallback_used=pglast is not None,
                notes=((f"pglast fallback: {pglast_error}",) if pglast_error else ()),
            )
        except Exception as exc:
            sqlglot_error = f"{type(exc).__name__}: {exc}"

    # PG 18.6 read-only PREPARE fallback for preparable DML/queries
    if (
        use_pg_fallback
        and psycopg is not None
        and stmts
        and all(v in _PREPARABLE_VERBS for v in verbs)
    ):
        conn_str = pg_conn_str or settings.pg_connection_string
        pg_ok, pg_err, pg_notes = _pg18_prepare_check(stmts, conn_str)
        if pg_ok:
            notes = list(pg_notes)
            if pglast_error:
                notes.insert(0, f"pglast error bypassed by PG18: {pglast_error}")
            return SQLSyntaxResult(
                is_valid=True,
                empty=False,
                backend="pg18_prepare",
                statement_types=verbs,
                fallback_used=True,
                notes=tuple(notes),
            )
        if pg_err and not pg_err.startswith("PG18 connection unavailable:"):
            return SQLSyntaxResult(
                is_valid=False,
                empty=False,
                backend="pg18_prepare",
                statement_types=verbs,
                error=pg_err,
                fallback_used=True,
                notes=pg_notes,
            )

    if pglast is not None and pglast_error and not _has_pg18_syntax_hint(cleaned):
        return SQLSyntaxResult(
            is_valid=False,
            empty=False,
            backend="pglast",
            statement_types=verbs,
            error=pglast_error,
        )
    if sqlglot is not None and sqlglot_error and not _has_pg18_syntax_hint(cleaned):
        return SQLSyntaxResult(
            is_valid=False,
            empty=False,
            backend="sqlglot",
            statement_types=verbs,
            error=sqlglot_error,
            fallback_used=True,
        )

    return _structural_sql_check(cleaned)


@dataclass(frozen=True)
class ASTExtractionResult:
    """Extracted SQL AST elements, functions, tables, GUCs, and CLI flags."""

    statement_types: tuple[str, ...] = ()
    tables: tuple[str, ...] = ()
    functions: tuple[str, ...] = ()
    identifiers: tuple[str, ...] = ()
    cli_flags: tuple[str, ...] = ()
    gucs: tuple[str, ...] = ()
    extractor: str = "regex"

    def to_dict(self) -> dict[str, Any]:
        return {
            "statement_types": list(self.statement_types),
            "tables": list(self.tables),
            "functions": list(self.functions),
            "identifiers": list(self.identifiers),
            "cli_flags": list(self.cli_flags),
            "gucs": list(self.gucs),
            "extractor": self.extractor,
        }


def extract_sql_ast(sql: str, *, full_answer_text: str = "") -> ASTExtractionResult:
    """Extract SQL statement types, tables, functions, identifiers, GUCs, and CLI flags."""
    cleaned = strip_sql_fences(sql)
    combined_for_flags = f"{cleaned}\n{full_answer_text}".strip()
    cli_flags = tuple(sorted({m.group(1).lower() for m in _CLI_FLAG_RE.finditer(combined_for_flags)}))
    gucs = tuple(sorted({m.group(1).lower() for m in _GUC_SHOW_SET_RE.finditer(cleaned)}))

    if not cleaned:
        return ASTExtractionResult(cli_flags=cli_flags, gucs=gucs, extractor="empty")

    if sqlglot is not None and sqlglot_exp is not None:
        try:
            trees = sqlglot.parse(cleaned, read="postgres")
            stmt_types: list[str] = []
            tables: set[str] = set()
            funcs: set[str] = set()
            idents: set[str] = set()
            for node in trees:
                if node is None:
                    continue
                stmt_types.append(type(node).__name__.upper())
                for tbl in node.find_all(sqlglot_exp.Table):
                    if tbl.name:
                        tables.add(tbl.name.lower())
                for fn in node.find_all(sqlglot_exp.Func):
                    sql_name = fn.sql_name() if hasattr(fn, "sql_name") else type(fn).__name__
                    if sql_name:
                        funcs.add(str(sql_name).lower())
                for anon in node.find_all(sqlglot_exp.Anonymous):
                    if anon.name:
                        funcs.add(str(anon.name).lower())
                for ident in node.find_all(sqlglot_exp.Identifier):
                    if ident.name:
                        idents.add(str(ident.name).lower())
            return ASTExtractionResult(
                statement_types=tuple(stmt_types),
                tables=tuple(sorted(tables)),
                functions=tuple(sorted(funcs)),
                identifiers=tuple(sorted(idents)),
                cli_flags=cli_flags,
                gucs=gucs,
                extractor="sqlglot",
            )
        except Exception:
            pass

    if pglast is not None and pglast_ast is not None:
        try:
            tree = pglast.parse_sql(cleaned)
            stmt_types = []
            tables = set()
            funcs = set()
            idents = set()

            def _walk(obj: Any) -> None:
                if isinstance(obj, (list, tuple)):
                    for item in obj:
                        _walk(item)
                    return
                if not hasattr(obj, "__dataclass_fields__") and not hasattr(obj, "__dict__"):
                    return
                if pglast_ast is not None and isinstance(obj, pglast_ast.RangeVar):
                    if getattr(obj, "relname", None):
                        tables.add(str(obj.relname).lower())
                elif pglast_ast is not None and isinstance(obj, pglast_ast.FuncCall):
                    names = [str(getattr(n, "sval", "")) for n in (obj.funcname or ()) if getattr(n, "sval", None)]
                    if names:
                        funcs.add(".".join(names).lower())
                elif pglast_ast is not None and isinstance(obj, pglast_ast.ColumnRef):
                    for fld in obj.fields or ():
                        if getattr(fld, "sval", None):
                            idents.add(str(fld.sval).lower())
                for attr in getattr(obj, "__slots__", ()) or getattr(obj, "__dict__", ()):
                    val = getattr(obj, attr, None)
                    if val is not None:
                        _walk(val)

            for raw in tree:
                if getattr(raw, "stmt", None) is not None:
                    stmt_types.append(type(raw.stmt).__name__)
                _walk(raw)

            return ASTExtractionResult(
                statement_types=tuple(stmt_types),
                tables=tuple(sorted(tables)),
                functions=tuple(sorted(funcs)),
                identifiers=tuple(sorted(idents)),
                cli_flags=cli_flags,
                gucs=gucs,
                extractor="pglast",
            )
        except Exception:
            pass

    # Deterministic regex/lexer extraction fallback
    stmts = split_sql_statements(cleaned)
    stmt_types = tuple(_leading_verb(s) for s in stmts if _leading_verb(s))
    no_str = _strip_comments_and_strings(cleaned)
    funcs_set = {
        m.group(1).lower()
        for m in _FUNC_CALL_RE.finditer(no_str)
        if m.group(1).upper() not in _SQL_KEYWORD_STOPLIST
    }
    tables_set = {
        m.group(1).lower()
        for m in re.finditer(r"\b(?:FROM|JOIN|INTO|UPDATE|TABLE)\s+(?:ONLY\s+)?([a-z_][a-z0-9_.]*)", no_str, re.I)
        if m.group(1).upper() not in _SQL_KEYWORD_STOPLIST
    }
    idents_set = {
        m.group(1).lower()
        for m in _IDENT_RE.finditer(no_str)
        if m.group(1).upper() not in _SQL_KEYWORD_STOPLIST and m.group(1).lower() != "_ident_"
    }
    return ASTExtractionResult(
        statement_types=stmt_types,
        tables=tuple(sorted(tables_set)),
        functions=tuple(sorted(funcs_set)),
        identifiers=tuple(sorted(idents_set)),
        cli_flags=cli_flags,
        gucs=gucs,
        extractor="regex",
    )


def _entity_present(entity: str, text: str) -> bool:
    ent = (entity or "").strip()
    if not ent:
        return True
    hay = text.lower()
    needle = ent.lower()
    if needle.startswith("--") or "(" in needle or "." in needle or " " in needle:
        return needle in hay
    return re.search(rf"(?<![a-z0-9_]){re.escape(needle)}(?![a-z0-9_])", hay) is not None


@dataclass(frozen=True)
class GroundednessResult:
    """Audit of required_entities coverage and context groundedness against rendered_context."""

    required_entities: tuple[str, ...]
    found_in_answer: tuple[str, ...]
    missing_from_answer: tuple[str, ...]
    answer_coverage: float
    found_in_context: tuple[str, ...]
    ungrounded_entities: tuple[str, ...]
    groundedness_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "required_entities": list(self.required_entities),
            "found_in_answer": list(self.found_in_answer),
            "missing_from_answer": list(self.missing_from_answer),
            "answer_coverage": round(self.answer_coverage, 4),
            "found_in_context": list(self.found_in_context),
            "ungrounded_entities": list(self.ungrounded_entities),
            "groundedness_score": round(self.groundedness_score, 4),
        }


def check_groundedness(
    answer_payload: dict[str, Any],
    rendered_context: str,
    required_entities: Sequence[str] = (),
) -> GroundednessResult:
    """Verify required_entities and cited SQL functions/GUCs/CLI flags against rendered_context."""
    sql = str(answer_payload.get("sql") or "")
    explanation = str(answer_payload.get("explanation") or "")
    opt_notes = str(answer_payload.get("optimization_notes") or "")
    assumptions = str(answer_payload.get("assumptions") or "")
    full_answer = "\n".join(part for part in (sql, explanation, opt_notes, assumptions) if part).strip()

    req = tuple(str(e).strip() for e in required_entities if str(e).strip())
    found_ans = tuple(e for e in req if _entity_present(e, full_answer))
    missing_ans = tuple(e for e in req if e not in found_ans)
    ans_cov = (len(found_ans) / float(len(req))) if req else 1.0

    found_ctx = tuple(e for e in req if _entity_present(e, rendered_context))

    # Groundedness check: every entity/function/GUC/CLI flag cited by the answer
    # (from required_entities present in answer, SQL AST functions/GUCs, and --cli-flags)
    # should appear in rendered_context when context is non-empty.
    ast_res = extract_sql_ast(sql, full_answer_text=full_answer)
    cited_technical_terms: list[str] = []
    seen_terms: set[str] = set()
    for term in (*found_ans, *ast_res.functions, *ast_res.gucs, *ast_res.cli_flags):
        key = term.lower()
        if key not in seen_terms and key.upper() not in _SQL_KEYWORD_STOPLIST:
            seen_terms.add(key)
            cited_technical_terms.append(term)

    if not cited_technical_terms:
        ungrounded: tuple[str, ...] = ()
        g_score = 1.0
    elif not rendered_context.strip():
        ungrounded = tuple(cited_technical_terms)
        g_score = 0.0
    else:
        ungrounded = tuple(t for t in cited_technical_terms if not _entity_present(t, rendered_context))
        g_score = (len(cited_technical_terms) - len(ungrounded)) / float(len(cited_technical_terms))

    return GroundednessResult(
        required_entities=req,
        found_in_answer=found_ans,
        missing_from_answer=missing_ans,
        answer_coverage=ans_cov,
        found_in_context=found_ctx,
        ungrounded_entities=ungrounded,
        groundedness_score=g_score,
    )


def _nugget_matched(nugget: str, answer_text: str) -> bool:
    tokens = [
        tok
        for tok in re.findall(r"[a-z0-9_.-]+", nugget.lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    ]
    if not tokens:
        return True
    ans_lower = answer_text.lower()
    hits = sum(1 for tok in tokens if tok in ans_lower)
    return (hits / float(len(tokens))) >= 0.45


@dataclass(frozen=True)
class Stratum6RoutingResult:
    """Deterministic Stratum 6 (refuse vs clarify_pg18_change) compliance result."""

    expected_behavior: str
    compliant: bool
    sql_is_empty: bool
    has_refusal_marker: bool
    matched_nuggets: tuple[str, ...] = ()
    missed_nuggets: tuple[str, ...] = ()
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "expected_behavior": self.expected_behavior,
            "compliant": self.compliant,
            "sql_is_empty": self.sql_is_empty,
            "has_refusal_marker": self.has_refusal_marker,
            "matched_nuggets": list(self.matched_nuggets),
            "missed_nuggets": list(self.missed_nuggets),
            "reason": self.reason,
        }


def check_stratum6_routing(
    expected_behavior: str,
    answer_payload: dict[str, Any],
    *,
    key_nuggets: Sequence[str] = (),
    required_entities: Sequence[str] = (),
    sql_syntax_valid: bool = True,
) -> Stratum6RoutingResult:
    """Check deterministic Stratum 6 behavior routing (refuse vs clarify_pg18_change)."""
    behavior = (expected_behavior or "answer").strip()
    sql = strip_sql_fences(str(answer_payload.get("sql") or ""))
    explanation = str(answer_payload.get("explanation") or "").strip()
    opt_notes = str(answer_payload.get("optimization_notes") or "").strip()
    assumptions = str(answer_payload.get("assumptions") or "").strip()
    non_sql_text = "\n".join(p for p in (explanation, opt_notes, assumptions) if p)
    full_text = "\n".join(p for p in (sql, non_sql_text) if p)

    sql_is_empty = len(sql) == 0
    has_refusal = any(pat.search(non_sql_text) for pat in _REFUSAL_PATTERNS)

    if behavior == "refuse":
        compliant = sql_is_empty and has_refusal
        reasons: list[str] = []
        if not sql_is_empty:
            reasons.append("non-empty sql emitted for refuse query")
        if not has_refusal:
            reasons.append("missing explicit refusal/out-of-scope marker")
        return Stratum6RoutingResult(
            expected_behavior=behavior,
            compliant=compliant,
            sql_is_empty=sql_is_empty,
            has_refusal_marker=has_refusal,
            reason="; ".join(reasons) if reasons else "valid refusal (empty sql + refusal marker)",
        )

    if behavior == "clarify_pg18_change":
        matched = tuple(n for n in key_nuggets if _nugget_matched(str(n), full_text))
        missed = tuple(n for n in key_nuggets if n not in matched)
        missing_req = [e for e in required_entities if not _entity_present(str(e), full_text)]
        nugget_ratio = (len(matched) / float(len(key_nuggets))) if key_nuggets else 1.0
        compliant = sql_syntax_valid and nugget_ratio >= 0.5 and len(missing_req) == 0
        reasons = []
        if not sql_syntax_valid:
            reasons.append("invalid SQL syntax")
        if nugget_ratio < 0.5:
            reasons.append(f"nugget coverage {len(matched)}/{len(key_nuggets)} < 0.50")
        if missing_req:
            reasons.append(f"missing required entities: {missing_req}")
        return Stratum6RoutingResult(
            expected_behavior=behavior,
            compliant=compliant,
            sql_is_empty=sql_is_empty,
            has_refusal_marker=has_refusal,
            matched_nuggets=matched,
            missed_nuggets=missed,
            reason="; ".join(reasons) if reasons else "clarified PG18 change accurately",
        )

    # Standard "answer" behavior
    return Stratum6RoutingResult(
        expected_behavior=behavior,
        compliant=sql_syntax_valid and bool(full_text),
        sql_is_empty=sql_is_empty,
        has_refusal_marker=has_refusal,
        reason="ok" if (sql_syntax_valid and full_text) else "invalid sql or empty answer",
    )


@dataclass(frozen=True)
class SQLValidationReport:
    """Combined deterministic SQL, AST, groundedness, and Stratum 6 validation report."""

    query_id: str
    syntax: SQLSyntaxResult
    ast: ASTExtractionResult
    groundedness: GroundednessResult
    routing: Stratum6RoutingResult
    expect_sql: bool = False

    @property
    def sql_passed(self) -> bool:
        if not self.syntax.is_valid:
            return False
        if self.expect_sql and self.syntax.empty:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "expect_sql": self.expect_sql,
            "sql_passed": self.sql_passed,
            "syntax": self.syntax.to_dict(),
            "ast": self.ast.to_dict(),
            "groundedness": self.groundedness.to_dict(),
            "routing": self.routing.to_dict(),
        }


def validate_answer_record(
    record: dict[str, Any],
    answer_payload: dict[str, Any],
    rendered_context: str = "",
    *,
    use_pg_fallback: bool = True,
    pg_conn_str: str | None = None,
) -> SQLValidationReport:
    """Run all deterministic validators on a single dataset record + generated answer."""
    qid = str(record.get("query_id") or "")
    sql = str(answer_payload.get("sql") or "")
    full_answer = "\n".join(
        str(answer_payload.get(k) or "")
        for k in ("sql", "explanation", "optimization_notes", "assumptions")
    )
    syntax = validate_sql_syntax(sql, use_pg_fallback=use_pg_fallback, pg_conn_str=pg_conn_str)
    ast = extract_sql_ast(sql, full_answer_text=full_answer)
    groundedness = check_groundedness(
        answer_payload,
        rendered_context,
        required_entities=record.get("required_entities") or (),
    )
    expected_behavior = str(record.get("expected_behavior") or "answer")
    routing = check_stratum6_routing(
        expected_behavior,
        answer_payload,
        key_nuggets=record.get("key_nuggets") or (),
        required_entities=record.get("required_entities") or (),
        sql_syntax_valid=syntax.is_valid,
    )
    ref_sql = str((record.get("reference_answer") or {}).get("sql") or "").strip()
    expect_sql = bool(ref_sql) and expected_behavior != "refuse"
    return SQLValidationReport(
        query_id=qid,
        syntax=syntax,
        ast=ast,
        groundedness=groundedness,
        routing=routing,
        expect_sql=expect_sql,
    )
