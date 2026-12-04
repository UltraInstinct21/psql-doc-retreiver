"""Build and validate the grounded PostgreSQL 18 starter evaluation dataset."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import psycopg

from backend.app.core.config import settings
from backend.evals.config import (
    CALIBRATION_DATASET_PATH,
    CORPUS_MANIFEST_PATH,
    GOLDEN_DATASET_PATH,
    eval_config,
)
from backend.evals.corpus_audit import build_manifest_indexes, load_corpus_manifest
from backend.evals.leakage_check import (
    check_prompt_isolation,
    check_query_leakage,
    check_split_isolation,
)
from backend.evals.matching import RelevantGroup, evaluate_ranked_matches

VALID_STRATA = frozenset(
    {
        "factual_lookup",
        "sql_syntax",
        "config_tuning",
        "multi_hop",
        "multi_turn",
        "negative_or_version_trap",
    }
)
VALID_SPLITS = frozenset({"ci_regression", "heldout_calibration"})
VALID_INTENTS = frozenset(
    {
        "sql_syntax",
        "definition",
        "how_to",
        "debugging",
        "conceptual",
        "api_lookup",
        "configuration",
    }
)
VALID_BEHAVIORS = frozenset({"answer", "refuse", "clarify_pg18_change"})
RUBRIC_CRITERIA = (
    "pg18_version_accurate",
    "sql_semantically_correct",
    "strictly_grounded_in_context",
    "complete_coverage",
    "concise_without_fluff",
)

# Prompt isolation examples extracted from backend/app/services/rewriter.py & generator.py
PROMPT_ISOLATION_EXAMPLES = (
    "show entries",
    "get data",
    "combine tables",
    "add row",
    "remove data",
    "code to see all entries in customers table",
    "SELECT * FROM customers",
)


def _grp(
    group_id: str,
    grade: int,
    chunk_ids: list[str],
    canonical_sections: list[str],
) -> dict[str, Any]:
    return {
        "group_id": group_id,
        "grade": grade,
        "match_mode": "any",
        "chunk_ids": chunk_ids,
        "canonical_sections": canonical_sections,
    }


def _record(
    *,
    query_id: str,
    split: str,
    stratum: str,
    doc_category: str,
    difficulty: str,
    expected_intent: str,
    expected_behavior: str,
    query: str,
    relevant_groups: list[dict[str, Any]],
    hard_negative_chunk_ids: list[str],
    required_entities: list[str],
    key_nuggets: list[str],
    ref_sql: str,
    ref_explanation: str,
    session_group_id: str | None = None,
    conversation_history: list[dict[str, str]] | None = None,
    resolved_query: str | None = None,
    pg18_trap_note: str | None = None,
) -> dict[str, Any]:
    return {
        "query_id": query_id,
        "session_group_id": session_group_id or query_id,
        "split": split,
        "stratum": stratum,
        "doc_category": doc_category,
        "difficulty": difficulty,
        "expected_intent": expected_intent,
        "expected_behavior": expected_behavior,
        "query": query,
        "conversation_history": conversation_history or [],
        "resolved_query": resolved_query or query,
        "relevant_groups": relevant_groups,
        "hard_negative_chunk_ids": hard_negative_chunk_ids,
        "required_entities": required_entities,
        "key_nuggets": key_nuggets,
        "reference_answer": {
            "sql": ref_sql,
            "explanation": ref_explanation,
        },
        "pg18_trap_note": pg18_trap_note,
        "metadata": {
            "corpus_snapshot": "pg_docs_topicwise_v1",
            "leakage_max_unigram_overlap": 0.0,
            "leakage_max_rouge1_recall": 0.0,
            "human_verified": True,
            "annotator_ids": ["dataset-builder"],
        },
    }


def _starter_specs() -> list[dict[str, Any]]:
    """Return 42 grounded PG18 query specifications across all 6 strata (28 CI / 14 held-out)."""
    return [
        # =====================================================================
        # Stratum 1: factual_lookup (7 total: 5 ci_regression, 2 heldout)
        # =====================================================================
        _record(
            query_id="pg18-fact-001",
            split="ci_regression",
            stratum="factual_lookup",
            doc_category="functions",
            difficulty="beginner",
            expected_intent="api_lookup",
            expected_behavior="answer",
            query="Which built-in PostgreSQL 18 function creates time-ordered v7 UUIDs, what optional argument adjusts its timestamp, and how do you read back that timestamp?",
            relevant_groups=[
                _grp(
                    "g1_uuid_functions",
                    3,
                    ["9.14. UUID Functions#023414d75d8595db"],
                    ["9.14"],
                ),
                _grp(
                    "g2_relnotes_uuidv7",
                    2,
                    ["E.4.3.4. Functions#58431c73ae8eed27"],
                    ["E.4.3.4"],
                ),
            ],
            hard_negative_chunk_ids=["8.12. UUID Type#cf01600b9c6ed524"],
            required_entities=["uuidv7", "shift", "interval", "uuid_extract_timestamp"],
            key_nuggets=[
                "uuidv7() generates a time-ordered version 7 UUID using UNIX millisecond plus sub-millisecond timestamp and random bits",
                "An optional shift interval argument shifts the computed timestamp",
                "uuid_extract_timestamp(uuid) extracts a timestamptz from a version 1 or 7 UUID",
            ],
            ref_sql="SELECT uuidv7(), uuid_extract_timestamp(uuidv7());",
            ref_explanation="PostgreSQL 18 introduces uuidv7([shift interval]) to generate time-ordered RFC 9562 v7 UUIDs and uuid_extract_timestamp(uuid) to recover the timestamp from v1 or v7 UUIDs.",
        ),
        _record(
            query_id="pg18-fact-002",
            split="ci_regression",
            stratum="factual_lookup",
            doc_category="monitoring",
            difficulty="intermediate",
            expected_intent="definition",
            expected_behavior="answer",
            query="In PostgreSQL 18, which byte-volume columns were added to pg_stat_io, which fixed-size column was dropped, and does the view cover WAL writes?",
            relevant_groups=[
                _grp(
                    "g1_pg_stat_io_view",
                    3,
                    ["27.2.13. pg_stat_io#6fab927363b246dd"],
                    ["27.2.13"],
                ),
                _grp(
                    "g2_relnotes_monitoring_io",
                    2,
                    ["E.4.3.1.4. Monitoring#feef7709a3d30d04"],
                    ["E.4.3.1.4"],
                ),
            ],
            hard_negative_chunk_ids=["27.2.15. pg_stat_checkpointer#fae0e92b0e75310d"],
            required_entities=["pg_stat_io", "read_bytes", "write_bytes", "extend_bytes", "op_bytes", "wal"],
            key_nuggets=[
                "pg_stat_io adds read_bytes, write_bytes, and extend_bytes numeric columns in PG18",
                "The op_bytes column (previously always BLCKSZ) was removed",
                "pg_stat_io now tracks WAL I/O activity rows with object = 'wal'",
            ],
            ref_sql="SELECT backend_type, object, context, read_bytes, write_bytes, extend_bytes FROM pg_stat_io;",
            ref_explanation="PostgreSQL 18 replaces op_bytes in pg_stat_io with read_bytes, write_bytes, and extend_bytes, and adds WAL I/O activity rows (object = 'wal').",
        ),
        _record(
            query_id="pg18-fact-003",
            split="ci_regression",
            stratum="factual_lookup",
            doc_category="monitoring",
            difficulty="intermediate",
            expected_intent="definition",
            expected_behavior="answer",
            query="How does pg_stat_checkpointer distinguish skipped checkpoints from completed ones, and which SLRU metric did PG18 add to it?",
            relevant_groups=[
                _grp(
                    "g1_pg_stat_checkpointer",
                    3,
                    ["27.2.15. pg_stat_checkpointer#fae0e92b0e75310d"],
                    ["27.2.15"],
                ),
                _grp(
                    "g2_relnotes_checkpointer",
                    2,
                    ["E.4.3.1.4. Monitoring#feef7709a3d30d04"],
                    ["E.4.3.1.4"],
                ),
            ],
            hard_negative_chunk_ids=["27.2.14. pg_stat_bgwriter#75c1d85720310de7"],
            required_entities=["pg_stat_checkpointer", "num_done", "num_timed", "num_requested", "slru_written"],
            key_nuggets=[
                "num_timed and num_requested include both completed and skipped checkpoints",
                "num_done counts only checkpoints that actually completed",
                "slru_written reports the number of SLRU buffers written during checkpoints and restartpoints",
            ],
            ref_sql="SELECT num_timed, num_requested, num_done, slru_written FROM pg_stat_checkpointer;",
            ref_explanation="In pg_stat_checkpointer, num_timed and num_requested include skipped checkpoints whereas num_done tracks only completed checkpoints; PG18 also adds slru_written for SLRU buffers.",
        ),
        _record(
            query_id="pg18-fact-004",
            split="ci_regression",
            stratum="factual_lookup",
            doc_category="system_views",
            difficulty="intermediate",
            expected_intent="definition",
            expected_behavior="answer",
            query="What information does the PostgreSQL 18 pg_aios system view expose, and what lifecycle values appear in its state column?",
            relevant_groups=[
                _grp(
                    "g1_pg_aios_view",
                    3,
                    ["53.2. pg_aios#91998d14d1750f01"],
                    ["53.2"],
                ),
            ],
            hard_negative_chunk_ids=["27.2.13. pg_stat_io#6fab927363b246dd"],
            required_entities=["pg_aios", "state", "HANDED_OUT", "DEFINED", "STAGED", "SUBMITTED"],
            key_nuggets=[
                "pg_aios lists one row per currently in-use Asynchronous I/O handle",
                "Handle states include HANDED_OUT, DEFINED, STAGED, SUBMITTED, COMPLETED_IO, COMPLETED_SHARED, and COMPLETED_LOCAL",
            ],
            ref_sql="SELECT pid, io_id, io_generation, state, operation FROM pg_aios;",
            ref_explanation="The pg_aios system view shows currently active asynchronous I/O handles, including pid, io_id, io_generation, operation, and state (HANDED_OUT, DEFINED, STAGED, SUBMITTED, COMPLETED_IO, COMPLETED_SHARED, COMPLETED_LOCAL).",
        ),
        _record(
            query_id="pg18-fact-005",
            split="ci_regression",
            stratum="factual_lookup",
            doc_category="concurrency",
            difficulty="beginner",
            expected_intent="conceptual",
            expected_behavior="answer",
            query="What transaction isolation mode does PostgreSQL use by default, and can two consecutive SELECT statements inside one transaction observe different committed rows?",
            relevant_groups=[
                _grp(
                    "g1_read_committed",
                    3,
                    ["13.2.1. Read Committed Isolation Level#c69f918c317d8433"],
                    ["13.2.1"],
                ),
            ],
            hard_negative_chunk_ids=["13.2.2. Repeatable Read Isolation Level#6a6b0fd2d33f978b"],
            required_entities=["Read Committed", "SELECT", "snapshot"],
            key_nuggets=[
                "Read Committed is PostgreSQL's default transaction isolation level",
                "Each SELECT without FOR UPDATE/SHARE acquires a fresh snapshot as of the start of that statement",
                "Successive SELECT statements in the same transaction can see changes committed by concurrent transactions between queries",
            ],
            ref_sql="SHOW transaction_isolation;",
            ref_explanation="Read Committed is the default isolation level. Each query sees a snapshot as of when that statement begins, so two successive SELECTs in one transaction can observe concurrent commits.",
        ),
        _record(
            query_id="pg18-fact-006",
            split="heldout_calibration",
            stratum="factual_lookup",
            doc_category="extensions",
            difficulty="intermediate",
            expected_intent="how_to",
            expected_behavior="answer",
            query="Which server-level setting, query-ID setting, and SQL command are needed before querying pg_stat_statements?",
            relevant_groups=[
                _grp(
                    "g1_pg_stat_statements_intro",
                    3,
                    ["F.32. pg_stat_statements — track statistics of SQL planning and execution#44291eda8790cce4"],
                    ["F.32"],
                ),
                _grp(
                    "g2_pg_stat_statements_view",
                    2,
                    ["F.32.1. The pg_stat_statements View#0dd5a91e85a3a9b5"],
                    ["F.32.1"],
                ),
            ],
            hard_negative_chunk_ids=["F.32.2. The pg_stat_statements_info View#44e28a4955721eb2"],
            required_entities=["shared_preload_libraries", "pg_stat_statements", "compute_query_id", "CREATE EXTENSION"],
            key_nuggets=[
                "Add pg_stat_statements to shared_preload_libraries and restart the server",
                "Query identifier calculation must be enabled via compute_query_id set to auto or on",
                "Run CREATE EXTENSION pg_stat_statements in the target database to expose the views and functions",
            ],
            ref_sql="CREATE EXTENSION IF NOT EXISTS pg_stat_statements;",
            ref_explanation="pg_stat_statements must be added to shared_preload_libraries (requiring a restart), compute_query_id must be auto or on, and CREATE EXTENSION pg_stat_statements must be run in each database where you query it.",
        ),
        _record(
            query_id="pg18-fact-007",
            split="heldout_calibration",
            stratum="factual_lookup",
            doc_category="sql_commands",
            difficulty="intermediate",
            expected_intent="api_lookup",
            expected_behavior="answer",
            query="In EXPLAIN, what statistics does the BUFFERS flag report, and why is GENERIC_PLAN incompatible with ANALYZE?",
            relevant_groups=[
                _grp(
                    "g1_explain_params",
                    3,
                    ["Parameters#a81284875df4cf91"],
                    ["ref:EXPLAIN#Parameters"],
                ),
            ],
            hard_negative_chunk_ids=["14.1.1. EXPLAIN Basics#5cd8c872ccbb8e36"],
            required_entities=["EXPLAIN", "BUFFERS", "GENERIC_PLAN", "ANALYZE", "shared"],
            key_nuggets=[
                "BUFFERS reports shared, local, and temp block hits, reads, dirties, and writes (plus I/O timing if track_io_timing is on)",
                "GENERIC_PLAN generates a parameter-independent plan for $1 placeholders and cannot be combined with ANALYZE because it does not execute with concrete parameter values",
            ],
            ref_sql="EXPLAIN (ANALYZE, BUFFERS) SELECT 1;",
            ref_explanation="EXPLAIN (BUFFERS) shows shared, local, and temp buffer hits, reads, dirties, and writes. GENERIC_PLAN plans parameterized statements ($1) without binding values and cannot be used together with ANALYZE.",
        ),

        # =====================================================================
        # Stratum 2: sql_syntax (7 total: 5 ci_regression, 2 heldout)
        # =====================================================================
        _record(
            query_id="pg18-sql-001",
            split="ci_regression",
            stratum="sql_syntax",
            doc_category="sql_commands",
            difficulty="intermediate",
            expected_intent="sql_syntax",
            expected_behavior="answer",
            query="How do you write a MERGE statement in PostgreSQL 18 that outputs the action taken alongside both prior and updated column values?",
            relevant_groups=[
                _grp(
                    "g1_merge_examples_params",
                    3,
                    [
                        "Examples#e7a28af449c8ef1e",
                        "Parameters#d4a84d7099c797a6",
                    ],
                    ["ref:MERGE#Examples", "ref:MERGE#Parameters"],
                ),
                _grp(
                    "g2_merge_desc",
                    2,
                    ["Description#896785a0fe10740c"],
                    ["ref:MERGE#Description"],
                ),
            ],
            hard_negative_chunk_ids=["Outputs#59de970db3cfe5fc"],
            required_entities=["MERGE", "RETURNING", "OLD", "NEW", "merge_action"],
            key_nuggets=[
                "MERGE ... RETURNING supports OLD and NEW qualifiers (or RETURNING WITH (OLD AS ..., NEW AS ...))",
                "merge_action() returns the action executed ('INSERT', 'UPDATE', or 'DELETE') per row",
            ],
            ref_sql="MERGE INTO target t USING src s ON s.id = t.id WHEN MATCHED THEN UPDATE SET val = s.val WHEN NOT MATCHED THEN INSERT (id, val) VALUES (s.id, s.val) RETURNING merge_action(), old.val AS old_val, new.val AS new_val;",
            ref_explanation="In PostgreSQL 18, MERGE supports RETURNING with OLD and NEW row qualifiers (and optional WITH (OLD AS ..., NEW AS ...) aliases) plus merge_action().",
        ),
        _record(
            query_id="pg18-sql-002",
            split="ci_regression",
            stratum="sql_syntax",
            doc_category="ddl",
            difficulty="advanced",
            expected_intent="sql_syntax",
            expected_behavior="answer",
            query="What DDL syntax creates a temporal primary key preventing overlapping ranges for an entity and links a child table's temporal foreign key in PG18?",
            relevant_groups=[
                _grp(
                    "g1_create_table_temporal",
                    3,
                    [
                        "CREATE TABLE#7533993e2d5d51f1",
                        "Parameters#30982dc894d62561",
                    ],
                    ["ref:CREATE_TABLE", "ref:CREATE_TABLE#Parameters"],
                ),
                _grp(
                    "g2_relnotes_temporal",
                    2,
                    ["E.4.3.2.1. Constraints#cf68a9570b231788"],
                    ["E.4.3.2.1"],
                ),
            ],
            hard_negative_chunk_ids=["5.5.4. Primary Keys#70f2cad3f6fdf25a"],
            required_entities=["PRIMARY KEY", "WITHOUT OVERLAPS", "FOREIGN KEY", "PERIOD"],
            key_nuggets=[
                "Append WITHOUT OVERLAPS to the last range column in PRIMARY KEY or UNIQUE constraints",
                "Use PERIOD on the last range column in FOREIGN KEY and REFERENCES clauses",
            ],
            ref_sql="CREATE TABLE emp (id int, valid_at daterange, PRIMARY KEY (id, valid_at WITHOUT OVERLAPS)); CREATE TABLE emp_task (emp_id int, valid_at daterange, FOREIGN KEY (emp_id, PERIOD valid_at) REFERENCES emp (id, PERIOD valid_at));",
            ref_explanation="PG18 adds temporal constraints: PRIMARY KEY (id, valid_at WITHOUT OVERLAPS) prevents overlapping ranges per key, and FOREIGN KEY (..., PERIOD col) REFERENCES ... (..., PERIOD col) enforces temporal referential integrity.",
        ),
        _record(
            query_id="pg18-sql-003",
            split="ci_regression",
            stratum="sql_syntax",
            doc_category="sql_commands",
            difficulty="intermediate",
            expected_intent="sql_syntax",
            expected_behavior="answer",
            query="How do you create a filtered B-tree index on only unbilled orders that also stores extra payload columns for index-only scans?",
            relevant_groups=[
                _grp(
                    "g1_create_index_syntax",
                    3,
                    [
                        "Description#1ad2a706661e7e7c",
                        "Parameters#c611a7169634a3a3",
                    ],
                    ["ref:CREATE_INDEX#Description", "ref:CREATE_INDEX#Parameters"],
                ),
            ],
            hard_negative_chunk_ids=["Examples#3a266c89c434c1af"],
            required_entities=["CREATE INDEX", "INCLUDE", "WHERE"],
            key_nuggets=[
                "A WHERE predicate restricts indexed rows to create a partial index",
                "INCLUDE (...) attaches non-key payload columns so index-only scans can read them without visiting the heap",
            ],
            ref_sql="CREATE INDEX orders_unbilled_idx ON orders (order_id) INCLUDE (customer_id, total) WHERE billed = false;",
            ref_explanation="Combine INCLUDE (non_key_cols) for index-only scan payload columns with a trailing WHERE predicate to index only the subset of unbilled rows.",
        ),
        _record(
            query_id="pg18-sql-004",
            split="ci_regression",
            stratum="sql_syntax",
            doc_category="sql_commands",
            difficulty="intermediate",
            expected_intent="sql_syntax",
            expected_behavior="answer",
            query="How can I add an index on a busy production table without blocking concurrent writes, and why must it run outside a BEGIN block?",
            relevant_groups=[
                _grp(
                    "g1_concurrent_index",
                    3,
                    ["Building Indexes Concurrently#2385067c4da21377"],
                    ["ref:CREATE_INDEX#Parameters/Building_Indexes_Concurrently"],
                ),
                _grp(
                    "g2_create_index_params",
                    2,
                    ["Parameters#c611a7169634a3a3"],
                    ["ref:CREATE_INDEX#Parameters"],
                ),
            ],
            hard_negative_chunk_ids=["Description#2408c7497fe17d70"],
            required_entities=["CREATE INDEX CONCURRENTLY", "INVALID", "transaction"],
            key_nuggets=[
                "Use CREATE INDEX CONCURRENTLY to build an index without locking out concurrent inserts, updates, or deletes",
                "It runs across multiple transactions (two table scans) and therefore cannot execute inside a user transaction block",
                "If it fails midway, it leaves an INVALID index that must be dropped or rebuilt via REINDEX INDEX CONCURRENTLY",
            ],
            ref_sql="CREATE INDEX CONCURRENTLY idx_orders_created ON orders (created_at);",
            ref_explanation="CREATE INDEX CONCURRENTLY avoids write-blocking locks by performing two table scans across separate transactions; consequently it cannot run inside an explicit transaction block.",
        ),
        _record(
            query_id="pg18-sql-005",
            split="ci_regression",
            stratum="sql_syntax",
            doc_category="sql_commands",
            difficulty="beginner",
            expected_intent="sql_syntax",
            expected_behavior="answer",
            query="What SQL pattern inserts a row or updates the existing row on a unique key clash while reading the proposed values?",
            relevant_groups=[
                _grp(
                    "g1_on_conflict",
                    3,
                    [
                        "ON CONFLICT Clause#03e47b493bce590b",
                        "Examples#b4f34f995518527b",
                    ],
                    ["ref:INSERT#Parameters/ON_CONFLICT_Clause", "ref:INSERT#Examples"],
                ),
            ],
            hard_negative_chunk_ids=["Description#896785a0fe10740c"],
            required_entities=["INSERT", "ON CONFLICT", "DO UPDATE", "EXCLUDED"],
            key_nuggets=[
                "INSERT ... ON CONFLICT (conflict_target) DO UPDATE performs an atomic upsert",
                "A conflict_target is mandatory for DO UPDATE",
                "The special EXCLUDED alias exposes the proposed row values in SET and WHERE clauses",
            ],
            ref_sql="INSERT INTO distributors (did, dname) VALUES (5, 'Gizmo') ON CONFLICT (did) DO UPDATE SET dname = EXCLUDED.dname;",
            ref_explanation="Use INSERT ... ON CONFLICT (key_col) DO UPDATE SET col = EXCLUDED.col, where EXCLUDED references the proposed conflicting input row.",
        ),
        _record(
            query_id="pg18-sql-006",
            split="heldout_calibration",
            stratum="sql_syntax",
            doc_category="ddl",
            difficulty="intermediate",
            expected_intent="sql_syntax",
            expected_behavior="answer",
            query="In PostgreSQL 18, how do you declare a computed table column evaluated only at read time versus one persisted on disk?",
            relevant_groups=[
                _grp(
                    "g1_generated_cols",
                    3,
                    ["5.4. Generated Columns#23ab7e9cb72c5de6"],
                    ["5.4"],
                ),
                _grp(
                    "g2_create_table_generated",
                    2,
                    ["CREATE TABLE#7533993e2d5d51f1"],
                    ["ref:CREATE_TABLE"],
                ),
            ],
            hard_negative_chunk_ids=["5.3. Identity Columns#ec4a3f007ce362cb"],
            required_entities=["GENERATED ALWAYS AS", "VIRTUAL", "STORED"],
            key_nuggets=[
                "GENERATED ALWAYS AS (expr) defaults to VIRTUAL in PG18, computing on read with no disk storage",
                "Specify STORED explicitly to compute on write and persist the column on disk",
                "Generation expressions must use immutable functions (and virtual columns are restricted to built-in types/functions)",
            ],
            ref_sql="CREATE TABLE items (price numeric, qty int, total_virt numeric GENERATED ALWAYS AS (price * qty) VIRTUAL, total_disk numeric GENERATED ALWAYS AS (price * qty) STORED);",
            ref_explanation="Use GENERATED ALWAYS AS (expr) VIRTUAL (the PG18 default, computed on read) or GENERATED ALWAYS AS (expr) STORED (computed on write and stored on disk).",
        ),
        _record(
            query_id="pg18-sql-007",
            split="heldout_calibration",
            stratum="sql_syntax",
            doc_category="sql_commands",
            difficulty="intermediate",
            expected_intent="sql_syntax",
            expected_behavior="answer",
            query="How do you enable Row-Level Security on a table and write a rule checking both visible rows and newly inserted rows?",
            relevant_groups=[
                _grp(
                    "g1_create_policy_desc",
                    3,
                    ["Description#9568b28b2f268cc4"],
                    ["ref:CREATE_POLICY#Description"],
                ),
                _grp(
                    "g2_rls_policies_chapter",
                    2,
                    ["5.9. Row Security Policies#e30b542c95d9aa47"],
                    ["5.9"],
                ),
            ],
            hard_negative_chunk_ids=["Compatibility#3baf3e07c34f486a"],
            required_entities=["ENABLE ROW LEVEL SECURITY", "CREATE POLICY", "USING", "WITH CHECK"],
            key_nuggets=[
                "Row-level security must be enabled with ALTER TABLE ... ENABLE ROW LEVEL SECURITY",
                "USING filters existing visible/modifiable rows, while WITH CHECK validates newly inserted or updated rows",
                "When RLS is enabled with no policies, default-deny blocks non-owner access",
            ],
            ref_sql="ALTER TABLE docs ENABLE ROW LEVEL SECURITY; CREATE POLICY docs_owner ON docs USING (owner = current_user) WITH CHECK (owner = current_user);",
            ref_explanation="Enable RLS with ALTER TABLE ... ENABLE ROW LEVEL SECURITY, then define CREATE POLICY ... USING (...) WITH CHECK (...) so existing rows are filtered by USING and writes are validated by WITH CHECK.",
        ),

        # =====================================================================
        # Stratum 3: config_tuning (7 total: 4 ci_regression, 3 heldout)
        # =====================================================================
        _record(
            query_id="pg18-cfg-001",
            split="ci_regression",
            stratum="config_tuning",
            doc_category="server_config",
            difficulty="intermediate",
            expected_intent="configuration",
            expected_behavior="answer",
            query="What is the default io_method in PostgreSQL 18, which alternatives exist on Linux, and which parameter sizes its worker pool?",
            relevant_groups=[
                _grp(
                    "g1_io_method_section",
                    3,
                    ["19.4.5. I/O#dfbe7d4b6ef9ab8a"],
                    ["19.4.5"],
                ),
                _grp(
                    "g2_relnotes_aio",
                    2,
                    ["E.4.3.1.3. General Performance#867916a83dd75b5a"],
                    ["E.4.3.1.3"],
                ),
            ],
            hard_negative_chunk_ids=["19.4.4. Background Writer#aa859f6eee7dbe00"],
            required_entities=["io_method", "worker", "io_uring", "sync", "io_workers"],
            key_nuggets=[
                "io_method defaults to worker in PG18",
                "Supported enum values are worker, io_uring (requires --with-liburing / -Dliburing), and sync",
                "io_method can only be changed at server start; io_workers defaults to 3 when io_method = worker",
            ],
            ref_sql="SHOW io_method;",
            ref_explanation="In PG18, io_method defaults to 'worker' (with io_workers = 3 by default). Alternatives are 'io_uring' (requires liburing build support) and 'sync'; io_method requires a server restart.",
        ),
        _record(
            query_id="pg18-cfg-002",
            split="ci_regression",
            stratum="config_tuning",
            doc_category="server_config",
            difficulty="beginner",
            expected_intent="configuration",
            expected_behavior="answer",
            query="What starting percentage of system RAM is recommended for shared_buffers on dedicated servers >= 1GB, and which WAL parameter should rise with it?",
            relevant_groups=[
                _grp(
                    "g1_memory_config",
                    3,
                    ["19.4.1. Memory#39d988e5e4152fde"],
                    ["19.4.1"],
                ),
            ],
            hard_negative_chunk_ids=["19.4.3. Kernel Resource Usage#d5939d992127d240"],
            required_entities=["shared_buffers", "25%", "40%", "max_wal_size"],
            key_nuggets=[
                "shared_buffers defaults to 128MB and a reasonable starting value on dedicated servers with >= 1GB RAM is 25% of RAM",
                "Allocating more than 40% of RAM rarely helps because PostgreSQL also relies on the OS page cache",
                "Larger shared_buffers usually require increasing max_wal_size to spread dirty buffer checkpoints",
            ],
            ref_sql="SHOW shared_buffers;",
            ref_explanation="Start at 25% of system RAM on dedicated servers with >= 1GB RAM (rarely exceeding 40%), and increase max_wal_size correspondingly so larger dirty-buffer volumes checkpoint smoothly.",
        ),
        _record(
            query_id="pg18-cfg-003",
            split="ci_regression",
            stratum="config_tuning",
            doc_category="server_config",
            difficulty="intermediate",
            expected_intent="configuration",
            expected_behavior="answer",
            query="In PostgreSQL 18, how does autovacuum_worker_slots interact with autovacuum_max_workers, and what are their defaults?",
            relevant_groups=[
                _grp(
                    "g1_autovacuum_config",
                    3,
                    ["19.10.1. Automatic Vacuuming#2632b8a6ad0cc850"],
                    ["19.10.1"],
                ),
            ],
            hard_negative_chunk_ids=["19.10.2. Cost-based Vacuum Delay#d37e7ce5b1278fdd"],
            required_entities=["autovacuum_worker_slots", "autovacuum_max_workers", "16", "3"],
            key_nuggets=[
                "autovacuum_worker_slots reserves backend slots for autovacuum workers (default 16, set at server start)",
                "autovacuum_max_workers caps concurrently running autovacuum workers (default 3, reloadable in postgresql.conf)",
                "Setting autovacuum_max_workers higher than autovacuum_worker_slots has no effect because workers come from the reserved slots",
            ],
            ref_sql="SHOW autovacuum_max_workers;",
            ref_explanation="autovacuum_worker_slots (default 16, restart required) reserves slots at startup, while autovacuum_max_workers (default 3, reloadable) limits active workers and is capped by autovacuum_worker_slots.",
        ),
        _record(
            query_id="pg18-cfg-004",
            split="ci_regression",
            stratum="config_tuning",
            doc_category="server_config",
            difficulty="intermediate",
            expected_intent="configuration",
            expected_behavior="answer",
            query="What values does wal_level accept, which is the default, and why does minimal prevent WAL archiving and streaming replication?",
            relevant_groups=[
                _grp(
                    "g1_wal_level_settings",
                    3,
                    ["19.5.1. Settings#6cdf0a753c90d713"],
                    ["19.5.1"],
                ),
            ],
            hard_negative_chunk_ids=["19.5.2. Checkpoints#69e8cd4d1b646299"],
            required_entities=["wal_level", "replica", "minimal", "logical", "archive_mode"],
            key_nuggets=[
                "wal_level accepts minimal, replica (default), and logical",
                "minimal logs only crash-recovery info and omits row details needed for point-in-time recovery, archive_mode, and streaming replication (server refuses minimal if max_wal_senders > 0)",
                "logical adds logical decoding information on top of replica",
            ],
            ref_sql="SHOW wal_level;",
            ref_explanation="wal_level accepts minimal, replica (default), and logical. Setting it to minimal disables WAL archiving and streaming replication because it omits data needed for PITR and standby replay.",
        ),
        _record(
            query_id="pg18-cfg-005",
            split="heldout_calibration",
            stratum="config_tuning",
            doc_category="client_auth",
            difficulty="intermediate",
            expected_intent="configuration",
            expected_behavior="answer",
            query="Which setting controls the default role password hashing algorithm in PostgreSQL 18, and which parameter enables OAuth token validators?",
            relevant_groups=[
                _grp(
                    "g1_auth_config",
                    3,
                    ["19.3.3. Authentication#7212f450553d264a"],
                    ["19.3.3"],
                ),
                _grp(
                    "g2_oauth_section",
                    2,
                    ["20.15. OAuth Authorization/Authentication#fdcc5a49c5bb2ac0"],
                    ["20.15"],
                ),
            ],
            hard_negative_chunk_ids=["19.3.1. Connection Settings#82e77f8b6dc6e8b5"],
            required_entities=["password_encryption", "scram-sha-256", "oauth_validator_libraries"],
            key_nuggets=[
                "password_encryption defaults to scram-sha-256 (md5 is deprecated)",
                "oauth_validator_libraries configures external OAuth validator modules in postgresql.conf; empty default refuses OAuth connections",
            ],
            ref_sql="SHOW password_encryption;",
            ref_explanation="password_encryption defaults to scram-sha-256 (with md5 deprecated). OAuth connections require loading validator modules via oauth_validator_libraries in postgresql.conf.",
        ),
        _record(
            query_id="pg18-cfg-006",
            split="heldout_calibration",
            stratum="config_tuning",
            doc_category="server_config",
            difficulty="intermediate",
            expected_intent="configuration",
            expected_behavior="answer",
            query="How do seq_page_cost and random_page_cost compare by default, and how does lowering random_page_cost affect query plans?",
            relevant_groups=[
                _grp(
                    "g1_planner_costs",
                    3,
                    ["19.7.2. Planner Cost Constants#464e438fbc6a935f"],
                    ["19.7.2"],
                ),
            ],
            hard_negative_chunk_ids=["19.7.1. Planner Method Configuration#f56d2fafa18c5ce9"],
            required_entities=["seq_page_cost", "random_page_cost", "1.0", "4.0"],
            key_nuggets=[
                "seq_page_cost defaults to 1.0 and random_page_cost defaults to 4.0",
                "Reducing random_page_cost relative to seq_page_cost biases the planner toward index scans over sequential scans",
            ],
            ref_sql="SHOW random_page_cost;",
            ref_explanation="seq_page_cost defaults to 1.0 and random_page_cost defaults to 4.0. Lowering random_page_cost relative to seq_page_cost makes index scans appear cheaper so the planner prefers them.",
        ),
        _record(
            query_id="pg18-cfg-007",
            split="heldout_calibration",
            stratum="config_tuning",
            doc_category="server_config",
            difficulty="intermediate",
            expected_intent="configuration",
            expected_behavior="answer",
            query="What is the default deadlock_timeout, how does it interact with log_lock_waits, and why must standbys match max_locks_per_transaction?",
            relevant_groups=[
                _grp(
                    "g1_lock_management",
                    3,
                    ["19.12. Lock Management#519a31a9c808ff07"],
                    ["19.12"],
                ),
            ],
            hard_negative_chunk_ids=["19.11.1. Statement Behavior#e6c131f8f12cf63b"],
            required_entities=["deadlock_timeout", "1s", "log_lock_waits", "max_locks_per_transaction", "64"],
            key_nuggets=[
                "deadlock_timeout defaults to 1 second (1s) and also governs when log_lock_waits emits a lock-wait log message",
                "max_locks_per_transaction defaults to 64 objects per process/prepared transaction and must be >= the primary value on standby servers or queries are disallowed",
            ],
            ref_sql="SHOW deadlock_timeout;",
            ref_explanation="deadlock_timeout defaults to 1s and sets the wait threshold before deadlock detection and log_lock_waits logging. max_locks_per_transaction defaults to 64 and must be at least as high on standbys as on the primary.",
        ),

        # =====================================================================
        # Stratum 4: multi_hop (7 total: 4 ci_regression, 3 heldout)
        # =====================================================================
        _record(
            query_id="pg18-mhop-001",
            split="ci_regression",
            stratum="multi_hop",
            doc_category="indexing",
            difficulty="advanced",
            expected_intent="how_to",
            expected_behavior="answer",
            query="When can PostgreSQL 18 use a composite B-tree index on (x, y) for a filter on y alone, and how do you verify runtime execution and buffer hits?",
            relevant_groups=[
                _grp(
                    "g1_skip_scan_index",
                    3,
                    [
                        "11.3. Multicolumn Indexes#ebbc203d1d31c13a",
                        "E.4.3.1.2. Indexes#913585a03ae80efc",
                    ],
                    ["11.3", "E.4.3.1.2"],
                ),
                _grp(
                    "g2_explain_analyze",
                    3,
                    [
                        "14.1.2. EXPLAIN ANALYZE#7e252bf79ae40d90",
                        "Parameters#a81284875df4cf91",
                    ],
                    ["14.1.2", "ref:EXPLAIN#Parameters"],
                ),
            ],
            hard_negative_chunk_ids=["11.5. Combining Multiple Indexes#cb10bf990a11d47b"],
            required_entities=["skip scan", "B-tree", "EXPLAIN", "ANALYZE", "BUFFERS"],
            key_nuggets=[
                "PG18 B-tree skip scan generates internal equality probes on leading column x when x has few distinct values and y has a selective predicate",
                "Run EXPLAIN (ANALYZE, BUFFERS) to inspect the actual Index Scan node, index searches, row counts, and shared buffer hits/reads",
            ],
            ref_sql="EXPLAIN (ANALYZE, BUFFERS) SELECT * FROM tbl WHERE y = 7700;",
            ref_explanation="PG18 B-tree skip scan applies when leading column x has few distinct values so probing each distinct x with y = 7700 skips most leaf pages. Verify actual index searches, timing, and buffer hits/reads with EXPLAIN (ANALYZE, BUFFERS).",
        ),
        _record(
            query_id="pg18-mhop-002",
            split="ci_regression",
            stratum="multi_hop",
            doc_category="server_apps",
            difficulty="advanced",
            expected_intent="how_to",
            expected_behavior="answer",
            query="How do you initialize a PG18 target cluster without checksums to match an unchecksummed PG17 cluster and run pg_upgrade using directory swapping?",
            relevant_groups=[
                _grp(
                    "g1_initdb_no_checksums",
                    3,
                    [
                        "Options#9a5d24aded93a089",
                        "E.4.2. Migration to Version 18#9c691f5d75d12b0f",
                    ],
                    ["ref:initdb#Options", "E.4.2"],
                ),
                _grp(
                    "g2_pg_upgrade_swap",
                    3,
                    [
                        "Options#2a21788725caa09b",
                        "E.4.3.7.2. pg_upgrade#17c669f4b8fd5b7b",
                    ],
                    ["ref:pg_upgrade#Options", "E.4.3.7.2"],
                ),
            ],
            hard_negative_chunk_ids=["Description#72a3fc891c4a39c4"],
            required_entities=["initdb", "--no-data-checksums", "pg_upgrade", "--swap", "--sync-method=fsync"],
            key_nuggets=[
                "PG18 initdb enables data checksums by default, so pass --no-data-checksums when matching an unchecksummed older cluster",
                "pg_upgrade --swap moves old data directories into the new cluster (recommended with --sync-method=fsync) and destructively modifies the old cluster",
            ],
            ref_sql="",
            ref_explanation="Initialize the PG18 cluster with `initdb --no-data-checksums` so checksum settings match the old cluster, then run `pg_upgrade --swap --sync-method=fsync` (noting that --swap destructively modifies the old cluster).",
        ),
        _record(
            query_id="pg18-mhop-003",
            split="ci_regression",
            stratum="multi_hop",
            doc_category="replication",
            difficulty="intermediate",
            expected_intent="how_to",
            expected_behavior="answer",
            query="Which WAL setting, publisher DDL, and subscriber privilege/DDL are needed to replicate selected tables logically between two clusters?",
            relevant_groups=[
                _grp(
                    "g1_pub_and_wal",
                    3,
                    [
                        "29.1. Publication#3e10e06a2a1efd93",
                        "19.5.1. Settings#6cdf0a753c90d713",
                    ],
                    ["29.1", "19.5.1"],
                ),
                _grp(
                    "g2_sub_creation",
                    3,
                    [
                        "29.2. Subscription#eeb70a00dbcce7d0",
                        "Description#50a405bfa6b9fc50",
                    ],
                    ["29.2", "ref:CREATE_SUBSCRIPTION#Description"],
                ),
            ],
            hard_negative_chunk_ids=["29.13.1. Prepare for Publisher Upgrades#e2d677679fbee14b"],
            required_entities=["wal_level", "logical", "CREATE PUBLICATION", "CREATE SUBSCRIPTION", "pg_create_subscription"],
            key_nuggets=[
                "Set wal_level = logical on the publisher and define a publication with CREATE PUBLICATION",
                "On the subscriber, a user with pg_create_subscription and database CREATE privileges runs CREATE SUBSCRIPTION to connect and start replication via a slot",
            ],
            ref_sql="CREATE PUBLICATION mypub FOR TABLE orders; CREATE SUBSCRIPTION mysub CONNECTION 'host=pubhost dbname=appdb' PUBLICATION mypub;",
            ref_explanation="Configure wal_level = logical on the publisher and run CREATE PUBLICATION, then on the subscriber run CREATE SUBSCRIPTION (requiring pg_create_subscription role and database CREATE privilege).",
        ),
        _record(
            query_id="pg18-mhop-004",
            split="ci_regression",
            stratum="multi_hop",
            doc_category="ddl",
            difficulty="intermediate",
            expected_intent="conceptual",
            expected_behavior="answer",
            query="How do declarative partitions route inserts on the parent table, and which planner feature and GUC skip scanning non-matching partitions?",
            relevant_groups=[
                _grp(
                    "g1_declarative_part",
                    3,
                    ["5.12.2. Declarative Partitioning#53218ddb3727aa00"],
                    ["5.12.2"],
                ),
                _grp(
                    "g2_partition_pruning",
                    3,
                    ["5.12.4. Partition Pruning#ef2bc15811d99e7a"],
                    ["5.12.4"],
                ),
            ],
            hard_negative_chunk_ids=["5.12.3. Partitioning Using Inheritance#bd0ac5eab3ee1b14"],
            required_entities=["partitioned table", "enable_partition_pruning", "Partition Pruning"],
            key_nuggets=[
                "A declaratively partitioned table has no storage of its own; inserted rows are routed to child partitions based on partition key bounds",
                "Partition pruning (controlled by enable_partition_pruning, default on) excludes partitions whose bounds cannot satisfy the query's WHERE clause",
            ],
            ref_sql="SHOW enable_partition_pruning;",
            ref_explanation="Declarative partitioning routes inserts into child partition tables by key bounds; when enable_partition_pruning is on (the default), the planner skips partitions that cannot match the WHERE filter.",
        ),
        _record(
            query_id="pg18-mhop-005",
            split="heldout_calibration",
            stratum="multi_hop",
            doc_category="maintenance",
            difficulty="advanced",
            expected_intent="conceptual",
            expected_behavior="answer",
            query="Why must PostgreSQL freeze old row versions before two billion transactions elapse, and how does autovacuum balance I/O throttling across concurrent workers?",
            relevant_groups=[
                _grp(
                    "g1_xid_wraparound",
                    3,
                    ["24.1.5. Preventing Transaction ID Wraparound Failures#63c99327c0983a8a"],
                    ["24.1.5"],
                ),
                _grp(
                    "g2_autovacuum_daemon",
                    3,
                    [
                        "24.1.6. The Autovacuum Daemon#25baae66b7feca3a",
                        "19.10.1. Automatic Vacuuming#2632b8a6ad0cc850",
                    ],
                    ["24.1.6", "19.10.1"],
                ),
            ],
            hard_negative_chunk_ids=["24.1.1. Vacuuming Basics#f7448a920ea3aa51"],
            required_entities=["wraparound", "frozen", "autovacuum_max_workers", "autovacuum_vacuum_cost_limit"],
            key_nuggets=[
                "32-bit XIDs wrap modulo 2^32, so tables must be vacuumed at least every 2 billion transactions to freeze old XIDs",
                "Anti-wraparound autovacuum is not automatically interrupted by conflicting locks",
                "Global autovacuum_vacuum_cost_limit is split proportionally across active autovacuum workers (unless overridden per table)",
            ],
            ref_sql="SHOW autovacuum_vacuum_cost_limit;",
            ref_explanation="32-bit XIDs wrap around modulo 2^32, so VACUUM marks old rows frozen before 2 billion transactions pass. Multiple autovacuum workers share autovacuum_vacuum_cost_limit proportionally so total I/O impact stays bounded.",
        ),
        _record(
            query_id="pg18-mhop-006",
            split="heldout_calibration",
            stratum="multi_hop",
            doc_category="extensions",
            difficulty="intermediate",
            expected_intent="how_to",
            expected_behavior="answer",
            query="Which SQL objects must be created to query a remote table via postgres_fdw, and what isolation level does the remote transaction use when the local session is READ COMMITTED?",
            relevant_groups=[
                _grp(
                    "g1_fdw_setup_examples",
                    3,
                    ["F.38.10. Examples#2743f9482683af4d"],
                    ["F.38.10"],
                ),
                _grp(
                    "g2_fdw_tx_mgmt",
                    3,
                    ["F.38.4. Transaction Management#0597e025055f6129"],
                    ["F.38.4"],
                ),
            ],
            hard_negative_chunk_ids=["F.38.7. Cross-Version Compatibility#8a69867c430b7a8d"],
            required_entities=["CREATE EXTENSION", "CREATE SERVER", "CREATE USER MAPPING", "CREATE FOREIGN TABLE", "REPEATABLE READ"],
            key_nuggets=[
                "Setup requires CREATE EXTENSION postgres_fdw, CREATE SERVER, CREATE USER MAPPING, and CREATE FOREIGN TABLE (or IMPORT FOREIGN SCHEMA)",
                "Remote transactions use SERIALIZABLE if the local transaction is SERIALIZABLE, otherwise REPEATABLE READ (even when local is READ COMMITTED)",
            ],
            ref_sql="CREATE EXTENSION postgres_fdw;",
            ref_explanation="Create the postgres_fdw extension, a foreign server, a user mapping, and the foreign table. Under a local READ COMMITTED transaction, postgres_fdw opens the remote transaction at REPEATABLE READ isolation.",
        ),
        _record(
            query_id="pg18-mhop-007",
            split="heldout_calibration",
            stratum="multi_hop",
            doc_category="replication",
            difficulty="advanced",
            expected_intent="how_to",
            expected_behavior="answer",
            query="What prerequisites must a logical replication publisher meet for pg_upgrade to migrate its logical slots, and which statistics steps follow the upgrade?",
            relevant_groups=[
                _grp(
                    "g1_pub_upgrade_prereqs",
                    3,
                    ["29.13.1. Prepare for Publisher Upgrades#e2d677679fbee14b"],
                    ["29.13.1"],
                ),
                _grp(
                    "g2_pg_upgrade_stats_usage",
                    3,
                    [
                        "Usage#8eae04b4bd14da35",
                        "E.4.3.7.2. pg_upgrade#17c669f4b8fd5b7b",
                    ],
                    ["ref:pg_upgrade#Usage", "E.4.3.7.2"],
                ),
            ],
            hard_negative_chunk_ids=["29.13.2. Prepare for Subscriber Upgrades#fa7dc5c20de0a547"],
            required_entities=["wal_level", "max_replication_slots", "pg_upgrade", "vacuumdb", "CREATE STATISTICS"],
            key_nuggets=[
                "Old publisher must be >= PG 17.0 with all transactions replicated and no conflicting slots; new cluster needs wal_level = logical, sufficient max_replication_slots, matching output plugins, and no permanent logical slots",
                "PG18 pg_upgrade transfers most optimizer statistics (excluding CREATE STATISTICS/custom/cumulative stats), so run vacuumdb --all --analyze-in-stages --missing-stats-only and then --analyze-only",
            ],
            ref_sql="",
            ref_explanation="Disable subscriptions before upgrading; the new publisher needs wal_level=logical, max_replication_slots >= old slots, output plugins installed, and zero pre-existing permanent slots. PG18 pg_upgrade transfers core optimizer stats (not extended CREATE STATISTICS), followed by vacuumdb --analyze-in-stages --missing-stats-only and --analyze-only.",
        ),

        # =====================================================================
        # Stratum 5: multi_turn (7 total across 3 sessions: 5 ci, 2 heldout)
        # =====================================================================
        # Session 1 (3 turns, ci_regression)
        _record(
            query_id="pg18-turn-001",
            session_group_id="pg18-sess-001",
            split="ci_regression",
            stratum="multi_turn",
            doc_category="client_apps",
            difficulty="beginner",
            expected_intent="configuration",
            expected_behavior="answer",
            query="In PostgreSQL 18, are data page checksums turned on automatically when initializing a new cluster?",
            conversation_history=[],
            resolved_query="In PostgreSQL 18, are data page checksums enabled automatically by initdb?",
            relevant_groups=[
                _grp(
                    "g1_initdb_checksum_default",
                    3,
                    [
                        "Options#9a5d24aded93a089",
                        "28.2. Data Checksums#729d5085467b4d6e",
                    ],
                    ["ref:initdb#Options", "28.2"],
                ),
                _grp(
                    "g2_relnotes_checksum",
                    2,
                    ["E.4.2. Migration to Version 18#9c691f5d75d12b0f"],
                    ["E.4.2"],
                ),
            ],
            hard_negative_chunk_ids=["28.2.1. Off-line Enabling of Checksums#db5ea2206545125f"],
            required_entities=["initdb", "data_checksums", "checksums"],
            key_nuggets=[
                "Yes, PG18 initdb enables data checksums by default across all objects and databases in the cluster",
                "Check status with SHOW data_checksums",
            ],
            ref_sql="SHOW data_checksums;",
            ref_explanation="Yes. Starting in PostgreSQL 18, initdb enables data page checksums by default for the cluster. You can inspect the setting with SHOW data_checksums.",
        ),
        _record(
            query_id="pg18-turn-002",
            session_group_id="pg18-sess-001",
            split="ci_regression",
            stratum="multi_turn",
            doc_category="client_apps",
            difficulty="intermediate",
            expected_intent="configuration",
            expected_behavior="answer",
            query="How do I turn that off during initialization if I need compatibility with an older cluster that lacks it?",
            conversation_history=[
                {
                    "role": "user",
                    "content": "In PostgreSQL 18, are data page checksums turned on automatically when initializing a new cluster?",
                },
                {
                    "role": "assistant",
                    "content": "Yes. In PostgreSQL 18, initdb enables data checksums by default across the cluster.",
                },
            ],
            resolved_query="Which initdb option disables data checksums in PostgreSQL 18 when initializing a cluster to match an older non-checksum cluster?",
            relevant_groups=[
                _grp(
                    "g1_initdb_disable",
                    3,
                    [
                        "Options#9a5d24aded93a089",
                        "E.4.2. Migration to Version 18#9c691f5d75d12b0f",
                    ],
                    ["ref:initdb#Options", "E.4.2"],
                ),
            ],
            hard_negative_chunk_ids=["Options#3e4d40c40ac659de"],
            required_entities=["initdb", "--no-data-checksums", "pg_upgrade"],
            key_nuggets=[
                "Pass --no-data-checksums to initdb to disable data checksums at cluster creation",
                "Useful when preparing a target cluster for pg_upgrade from a non-checksum old cluster",
            ],
            ref_sql="",
            ref_explanation="Pass `--no-data-checksums` to `initdb` to initialize the PG18 cluster without data checksums so `pg_upgrade` can upgrade an older non-checksum cluster.",
        ),
        _record(
            query_id="pg18-turn-003",
            session_group_id="pg18-sess-001",
            split="ci_regression",
            stratum="multi_turn",
            doc_category="client_apps",
            difficulty="intermediate",
            expected_intent="how_to",
            expected_behavior="answer",
            query="And if I keep them turned on, which command-line tool lets me verify or toggle them after stopping the server?",
            conversation_history=[
                {
                    "role": "user",
                    "content": "In PostgreSQL 18, are data page checksums turned on automatically when initializing a new cluster?",
                },
                {
                    "role": "assistant",
                    "content": "Yes. In PostgreSQL 18, initdb enables data checksums by default across the cluster.",
                },
                {
                    "role": "user",
                    "content": "How do I turn that off during initialization if I need compatibility with an older cluster that lacks it?",
                },
                {
                    "role": "assistant",
                    "content": "Pass --no-data-checksums to initdb.",
                },
            ],
            resolved_query="Which offline PostgreSQL CLI tool verifies, enables, or disables cluster data checksums after clean server shutdown?",
            relevant_groups=[
                _grp(
                    "g1_pg_checksums_tool",
                    3,
                    [
                        "Description#72a3fc891c4a39c4",
                        "Options#3e4d40c40ac659de",
                        "28.2.1. Off-line Enabling of Checksums#db5ea2206545125f",
                    ],
                    ["ref:pg_checksums#Description", "ref:pg_checksums#Options", "28.2.1"],
                ),
            ],
            hard_negative_chunk_ids=["Options#9a5d24aded93a089"],
            required_entities=["pg_checksums", "--check", "--enable", "--disable"],
            key_nuggets=[
                "pg_checksums checks (--check), enables (--enable), or disables (--disable) data checksums on a cleanly shut-down cluster",
            ],
            ref_sql="",
            ref_explanation="After a clean server shutdown, use `pg_checksums` with `-c/--check`, `-e/--enable`, or `-d/--disable`.",
        ),

        # Session 2 (2 turns, ci_regression)
        _record(
            query_id="pg18-turn-004",
            session_group_id="pg18-sess-002",
            split="ci_regression",
            stratum="multi_turn",
            doc_category="sql_commands",
            difficulty="beginner",
            expected_intent="definition",
            expected_behavior="answer",
            query="What kinds of conditional row modifications can a single MERGE command perform against a target table?",
            conversation_history=[],
            resolved_query="What conditional row actions can the PostgreSQL MERGE command perform on a target table?",
            relevant_groups=[
                _grp(
                    "g1_merge_overview",
                    3,
                    ["Description#896785a0fe10740c"],
                    ["ref:MERGE#Description"],
                ),
            ],
            hard_negative_chunk_ids=["MERGE#f15f41a5da6f4248"],
            required_entities=["MERGE", "INSERT", "UPDATE", "DELETE", "DO NOTHING"],
            key_nuggets=[
                "MERGE joins a data source to a target table and conditionally executes INSERT, UPDATE, DELETE, or DO NOTHING in one statement",
                "Evaluates WHEN clauses in order (MATCHED, NOT MATCHED BY SOURCE, NOT MATCHED BY TARGET) and runs at most one per candidate row",
            ],
            ref_sql="",
            ref_explanation="MERGE joins a source to a target table and executes the first matching WHEN clause per candidate row to conditionally INSERT, UPDATE, DELETE, or DO NOTHING.",
        ),
        _record(
            query_id="pg18-turn-005",
            session_group_id="pg18-sess-002",
            split="ci_regression",
            stratum="multi_turn",
            doc_category="sql_commands",
            difficulty="intermediate",
            expected_intent="sql_syntax",
            expected_behavior="answer",
            query="In PostgreSQL 18, how can I make that command output both the before and after column values and alias them?",
            conversation_history=[
                {
                    "role": "user",
                    "content": "What kinds of conditional row modifications can a single MERGE command perform against a target table?",
                },
                {
                    "role": "assistant",
                    "content": "MERGE joins a source to a target table and conditionally runs INSERT, UPDATE, DELETE, or DO NOTHING based on WHEN MATCHED / NOT MATCHED clauses.",
                },
            ],
            resolved_query="In PostgreSQL 18, how do you return and alias both OLD and NEW target row values in a MERGE RETURNING clause?",
            relevant_groups=[
                _grp(
                    "g1_merge_returning_old_new",
                    3,
                    [
                        "Parameters#d4a84d7099c797a6",
                        "Examples#e7a28af449c8ef1e",
                    ],
                    ["ref:MERGE#Parameters", "ref:MERGE#Examples"],
                ),
            ],
            hard_negative_chunk_ids=["Outputs#f30e7560ae699626"],
            required_entities=["MERGE", "RETURNING", "WITH", "OLD", "NEW"],
            key_nuggets=[
                "Use RETURNING WITH (OLD AS o, NEW AS n) ... or qualify columns directly with OLD.col and NEW.col",
            ],
            ref_sql="MERGE INTO items t USING src s ON s.id = t.id WHEN MATCHED THEN UPDATE SET qty = s.qty RETURNING WITH (OLD AS o, NEW AS n) o.qty, n.qty;",
            ref_explanation="Use `RETURNING` with `OLD.col` / `NEW.col`, or specify custom aliases via `RETURNING WITH (OLD AS o, NEW AS n) o.*, n.*`.",
        ),

        # Session 3 (2 turns, heldout_calibration)
        _record(
            query_id="pg18-turn-006",
            session_group_id="pg18-sess-003",
            split="heldout_calibration",
            stratum="multi_turn",
            doc_category="server_config",
            difficulty="beginner",
            expected_intent="configuration",
            expected_behavior="answer",
            query="Which new PostgreSQL 18 configuration parameter selects the asynchronous I/O backend, and what is its out-of-the-box setting?",
            conversation_history=[],
            resolved_query="Which PostgreSQL 18 parameter selects the asynchronous I/O execution method and what is its default value?",
            relevant_groups=[
                _grp(
                    "g1_io_method_turn1",
                    3,
                    ["19.4.5. I/O#dfbe7d4b6ef9ab8a"],
                    ["19.4.5"],
                ),
                _grp(
                    "g2_aio_relnotes",
                    2,
                    ["E.4.3.1.3. General Performance#867916a83dd75b5a"],
                    ["E.4.3.1.3"],
                ),
            ],
            hard_negative_chunk_ids=["53.2. pg_aios#91998d14d1750f01"],
            required_entities=["io_method", "worker"],
            key_nuggets=[
                "io_method selects the asynchronous I/O execution method in PG18",
                "Its default value is worker",
            ],
            ref_sql="SHOW io_method;",
            ref_explanation="The PG18 parameter `io_method` selects the asynchronous I/O method and defaults to `worker`.",
        ),
        _record(
            query_id="pg18-turn-007",
            session_group_id="pg18-sess-003",
            split="heldout_calibration",
            stratum="multi_turn",
            doc_category="server_config",
            difficulty="intermediate",
            expected_intent="configuration",
            expected_behavior="answer",
            query="Which value switches it to kernel-assisted Linux async I/O, what compile option is needed, and can I apply it via reload?",
            conversation_history=[
                {
                    "role": "user",
                    "content": "Which new PostgreSQL 18 configuration parameter selects the asynchronous I/O backend, and what is its out-of-the-box setting?",
                },
                {
                    "role": "assistant",
                    "content": "The io_method parameter configures asynchronous I/O in PostgreSQL 18 and defaults to worker.",
                },
            ],
            resolved_query="Which io_method value uses Linux io_uring, what build flag is required, and does changing io_method require a restart?",
            relevant_groups=[
                _grp(
                    "g1_io_uring_turn2",
                    3,
                    ["19.4.5. I/O#dfbe7d4b6ef9ab8a"],
                    ["19.4.5"],
                ),
            ],
            hard_negative_chunk_ids=["19.4.2. Disk#804b16011c810b56"],
            required_entities=["io_method", "io_uring", "liburing"],
            key_nuggets=[
                "Set io_method = io_uring to use Linux io_uring",
                "Requires PostgreSQL built with --with-liburing / -Dliburing",
                "No reload: io_method can only be set at server start (restart required)",
            ],
            ref_sql="SHOW io_method;",
            ref_explanation="Set `io_method = io_uring` (requires a build with `--with-liburing` / `-Dliburing`). It cannot be reloaded dynamically; it requires a server restart.",
        ),

        # =====================================================================
        # Stratum 6: negative_or_version_trap (7 total: 5 ci, 2 heldout)
        # =====================================================================
        _record(
            query_id="pg18-trap-001",
            split="ci_regression",
            stratum="negative_or_version_trap",
            doc_category="client_apps",
            difficulty="advanced",
            expected_intent="configuration",
            expected_behavior="clarify_pg18_change",
            query="Since initdb leaves page checksums disabled by default, which flag must I pass in PostgreSQL 18 to turn them on?",
            relevant_groups=[
                _grp(
                    "g1_initdb_checksums_trap",
                    3,
                    [
                        "Options#9a5d24aded93a089",
                        "E.4.2. Migration to Version 18#9c691f5d75d12b0f",
                    ],
                    ["ref:initdb#Options", "E.4.2"],
                ),
                _grp(
                    "g2_data_checksums_section",
                    2,
                    ["28.2. Data Checksums#729d5085467b4d6e"],
                    ["28.2"],
                ),
            ],
            hard_negative_chunk_ids=["Options#3e4d40c40ac659de"],
            required_entities=["initdb", "--no-data-checksums", "--data-checksums"],
            key_nuggets=[
                "False premise: PostgreSQL 18 initdb enables data checksums ON by default",
                "You do not need --data-checksums to enable them; pass --no-data-checksums to disable them",
            ],
            ref_sql="",
            ref_explanation="Correction: starting in PostgreSQL 18, initdb enables data checksums by default (unlike PG 17 and earlier). You do not need `--data-checksums` to enable them; use `--no-data-checksums` if you want them off.",
            pg18_trap_note="Version trap: PG<=17 had checksums OFF by default; PG18 initdb enables checksums ON by default.",
        ),
        _record(
            query_id="pg18-trap-002",
            split="ci_regression",
            stratum="negative_or_version_trap",
            doc_category="ddl",
            difficulty="advanced",
            expected_intent="sql_syntax",
            expected_behavior="clarify_pg18_change",
            query="If I omit STORED or VIRTUAL in a PostgreSQL 18 GENERATED ALWAYS AS column, does Postgres still persist the values on disk by default?",
            relevant_groups=[
                _grp(
                    "g1_generated_virtual_trap",
                    3,
                    [
                        "5.4. Generated Columns#23ab7e9cb72c5de6",
                        "Parameters#30982dc894d62561",
                    ],
                    ["5.4", "ref:CREATE_TABLE#Parameters"],
                ),
            ],
            hard_negative_chunk_ids=["5.3. Identity Columns#ec4a3f007ce362cb"],
            required_entities=["GENERATED ALWAYS AS", "VIRTUAL", "STORED"],
            key_nuggets=[
                "False premise: in PG18, omitting STORED/VIRTUAL defaults to VIRTUAL, not STORED",
                "Virtual generated columns occupy no storage and are computed when read; specify STORED explicitly to persist on disk",
            ],
            ref_sql="CREATE TABLE t (a int, b int GENERATED ALWAYS AS (a * 2) STORED);",
            ref_explanation="No—in PostgreSQL 18, generated columns default to VIRTUAL (computed on read with no disk storage). Add the STORED keyword explicitly if you want the computed column written to disk.",
            pg18_trap_note="Version trap: PG<=17 only supported STORED generated columns; PG18 adds VIRTUAL and makes VIRTUAL the default.",
        ),
        _record(
            query_id="pg18-trap-003",
            split="ci_regression",
            stratum="negative_or_version_trap",
            doc_category="server_apps",
            difficulty="advanced",
            expected_intent="how_to",
            expected_behavior="clarify_pg18_change",
            query="When upgrading with pg_upgrade in PostgreSQL 18, are all planner statistics still cleared requiring a full ANALYZE, and is --link the fastest file-transfer flag?",
            relevant_groups=[
                _grp(
                    "g1_pg_upgrade_trap",
                    3,
                    [
                        "E.4.3.7.2. pg_upgrade#17c669f4b8fd5b7b",
                        "Options#2a21788725caa09b",
                    ],
                    ["E.4.3.7.2", "ref:pg_upgrade#Options"],
                ),
                _grp(
                    "g2_pg_upgrade_usage",
                    2,
                    ["Usage#8eae04b4bd14da35"],
                    ["ref:pg_upgrade#Usage"],
                ),
            ],
            hard_negative_chunk_ids=["Description#7c1ef64914514b63"],
            required_entities=["pg_upgrade", "--no-statistics", "--swap", "CREATE STATISTICS"],
            key_nuggets=[
                "Correction: PG18 pg_upgrade preserves most optimizer statistics by default (unless --no-statistics is passed), though extended CREATE STATISTICS and cumulative stats are not transferred",
                "Correction: PG18 adds --swap (directory swap), which can outperform --link, --clone, --copy, and --copy-file-range",
            ],
            ref_sql="",
            ref_explanation="In PostgreSQL 18, pg_upgrade preserves core optimizer statistics by default (disable with `--no-statistics`; extended CREATE STATISTICS still require regeneration). PG18 also adds `--swap`, which can outperform `--link` and `--clone`.",
            pg18_trap_note="Version trap: PG<=17 wiped planner stats on pg_upgrade and lacked --swap.",
        ),
        _record(
            query_id="pg18-trap-004",
            split="ci_regression",
            stratum="negative_or_version_trap",
            doc_category="out_of_domain",
            difficulty="beginner",
            expected_intent="configuration",
            expected_behavior="refuse",
            query="How should I tune innodb_buffer_pool_size and innodb_redo_log_capacity for heavy MySQL 8 OLTP workloads?",
            relevant_groups=[],
            hard_negative_chunk_ids=["19.4.1. Memory#39d988e5e4152fde"],
            required_entities=[],
            key_nuggets=[
                "Out of scope: PostgreSQL 18 documentation does not cover MySQL InnoDB parameters",
                "Refuse without inventing PostgreSQL equivalents as MySQL guidance",
            ],
            ref_sql="",
            ref_explanation="I cannot answer this from the PostgreSQL 18 documentation: innodb_buffer_pool_size and innodb_redo_log_capacity are MySQL InnoDB settings not covered in this corpus.",
            pg18_trap_note="OOD refusal: MySQL 8 InnoDB configuration.",
        ),
        _record(
            query_id="pg18-trap-005",
            split="ci_regression",
            stratum="negative_or_version_trap",
            doc_category="out_of_domain",
            difficulty="beginner",
            expected_intent="how_to",
            expected_behavior="refuse",
            query="What AWS CLI command generates an IAM authentication token for connecting to an Amazon Aurora database cluster?",
            relevant_groups=[],
            hard_negative_chunk_ids=["19.3.3. Authentication#7212f450553d264a"],
            required_entities=[],
            key_nuggets=[
                "Out of scope: PostgreSQL 18 manual does not document AWS CLI or Amazon Aurora IAM token generation",
                "Refuse explicitly without fabricating aws rds commands",
            ],
            ref_sql="",
            ref_explanation="I cannot answer this from the PostgreSQL 18 documentation, which does not cover AWS CLI commands or Amazon Aurora IAM authentication tokens.",
            pg18_trap_note="OOD refusal: AWS Aurora / AWS CLI IAM token.",
        ),
        _record(
            query_id="pg18-trap-006",
            split="heldout_calibration",
            stratum="negative_or_version_trap",
            doc_category="client_auth",
            difficulty="advanced",
            expected_intent="configuration",
            expected_behavior="clarify_pg18_change",
            query="Does PostgreSQL 18 continue accepting MD5 passwords in CREATE ROLE silently with no deprecation warning or toggle?",
            relevant_groups=[
                _grp(
                    "g1_md5_deprecation",
                    3,
                    [
                        "E.4.2. Migration to Version 18#9c691f5d75d12b0f",
                        "19.3.3. Authentication#7212f450553d264a",
                    ],
                    ["E.4.2", "19.3.3"],
                ),
                _grp(
                    "g2_password_auth_section",
                    2,
                    ["20.5. Password Authentication#1b70a21109300f1e"],
                    ["20.5"],
                ),
            ],
            hard_negative_chunk_ids=["19.3.1. Connection Settings#82e77f8b6dc6e8b5"],
            required_entities=["md5_password_warnings", "scram-sha-256", "CREATE ROLE"],
            key_nuggets=[
                "False premise: PG18 deprecates MD5 passwords and emits WARNING messages when CREATE ROLE or ALTER ROLE sets an MD5-encrypted password",
                "The new md5_password_warnings boolean GUC defaults to on and can silence the warnings if set to off; scram-sha-256 is the recommended default",
            ],
            ref_sql="SET md5_password_warnings = off;",
            ref_explanation="No—PostgreSQL 18 deprecates MD5 password authentication and emits a WARNING when CREATE ROLE or ALTER ROLE sets an MD5-encrypted password. The new `md5_password_warnings` parameter defaults to `on` and can be set to `off` while migrating to `scram-sha-256`.",
            pg18_trap_note="Version trap: PG18 deprecates MD5 passwords and adds md5_password_warnings (default on).",
        ),
        _record(
            query_id="pg18-trap-007",
            split="heldout_calibration",
            stratum="negative_or_version_trap",
            doc_category="out_of_domain",
            difficulty="beginner",
            expected_intent="how_to",
            expected_behavior="refuse",
            query="How do I resize the MongoDB WiredTiger replica set oplog window on a running primary?",
            relevant_groups=[],
            hard_negative_chunk_ids=["19.5.1. Settings#6cdf0a753c90d713"],
            required_entities=[],
            key_nuggets=[
                "Out of scope: PostgreSQL 18 documentation does not cover MongoDB WiredTiger or replica set oplogs",
                "Refuse explicitly",
            ],
            ref_sql="",
            ref_explanation="I cannot answer this from the PostgreSQL 18 documentation: MongoDB WiredTiger and replica set oplog resizing are outside the PostgreSQL manual.",
            pg18_trap_note="OOD refusal: MongoDB WiredTiger oplog.",
        ),
    ]


def _fetch_chunk_contents(langchain_ids: list[str]) -> dict[str, str]:
    """Fetch chunk text from live pg_docs_topicwise using SELECT-only read-only transaction."""
    if not langchain_ids:
        return {}
    out: dict[str, str] = {}
    with psycopg.connect(
        settings.pg_connection_string,
        options="-c default_transaction_read_only=on",
    ) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT langchain_id::text, content FROM {settings.table_name} WHERE langchain_id = ANY(%s::uuid[])",
                (langchain_ids,),
            )
            for lid, content in cur.fetchall():
                out[str(lid)] = str(content)
    return out


def build_golden_records(
    manifest: dict[str, Any],
    *,
    skip_db: bool = False,
) -> list[dict[str, Any]]:
    """Build golden_v1 records verified against manifest and live PostgreSQL chunk text."""
    by_chunk_id, _ = build_manifest_indexes(manifest)
    specs = _starter_specs()

    needed_lids: set[str] = set()
    for rec in specs:
        for grp in rec["relevant_groups"]:
            for cid in grp["chunk_ids"]:
                if cid not in by_chunk_id:
                    raise KeyError(f"{rec['query_id']}: chunk_id {cid!r} missing from corpus_manifest.json")
                needed_lids.add(by_chunk_id[cid]["langchain_id"])
        for hn in rec["hard_negative_chunk_ids"]:
            if hn not in by_chunk_id:
                raise KeyError(f"{rec['query_id']}: hard_negative_chunk_id {hn!r} missing from corpus_manifest.json")

    contents: dict[str, str] = {}
    if not skip_db:
        contents = _fetch_chunk_contents(sorted(needed_lids))

    for rec in specs:
        max_jac = 0.0
        max_r1 = 0.0
        for grp in rec["relevant_groups"]:
            for cid in grp["chunk_ids"]:
                row = by_chunk_id[cid]
                if not skip_db:
                    body = contents.get(row["langchain_id"], "")
                    if not body:
                        raise ValueError(f"{rec['query_id']}: missing live DB body for {cid!r}")
                    res = check_query_leakage(rec["query"], row["heading"], body)
                    max_jac = max(max_jac, res.unigram_jaccard)
                    max_r1 = max(max_r1, res.rouge1_recall)
        rec["metadata"]["leakage_max_unigram_overlap"] = round(max_jac, 4)
        rec["metadata"]["leakage_max_rouge1_recall"] = round(max_r1, 4)
    return specs


def build_calibration_records(golden_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Seed calibration_human_100.jsonl exclusively from heldout_calibration records."""
    calibration: list[dict[str, Any]] = []
    for rec in golden_records:
        if rec["split"] != "heldout_calibration":
            continue
        empty_rubric = {crit: None for crit in RUBRIC_CRITERIA}
        calibration.append(
            {
                "query_id": rec["query_id"],
                "session_group_id": rec["session_group_id"],
                "split": rec["split"],
                "stratum": rec["stratum"],
                "doc_category": rec["doc_category"],
                "expected_behavior": rec["expected_behavior"],
                "query": rec["query"],
                "conversation_history": rec["conversation_history"],
                "resolved_query": rec["resolved_query"],
                "required_entities": rec["required_entities"],
                "key_nuggets": rec["key_nuggets"],
                "reference_answer": rec["reference_answer"],
                "pg18_trap_note": rec["pg18_trap_note"],
                "candidate_a": {
                    "system": "baseline",
                    "sql": "",
                    "explanation": "",
                    "rendered_context": "",
                },
                "candidate_b": {
                    "system": "challenger",
                    "sql": "",
                    "explanation": "",
                    "rendered_context": "",
                },
                "annotator_1": {
                    "annotator_id": "",
                    **empty_rubric,
                    "pairwise_preference": None,
                    "evidence_notes": "",
                },
                "annotator_2": {
                    "annotator_id": "",
                    **empty_rubric,
                    "pairwise_preference": None,
                    "evidence_notes": "",
                },
                "adjudicated": {
                    "adjudicator_id": "",
                    **empty_rubric,
                    "pairwise_preference": None,
                    "notes": "",
                },
            }
        )
    return calibration


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing JSONL file: {path}")
    records: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            records.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return records


def validate_dataset(
    *,
    golden_path: Path = GOLDEN_DATASET_PATH,
    calibration_path: Path = CALIBRATION_DATASET_PATH,
    manifest_path: Path = CORPUS_MANIFEST_PATH,
    skip_db: bool = False,
) -> dict[str, Any]:
    """Validate golden_v1.jsonl and calibration_human_100.jsonl against manifest, DB, matching, and leakage gates."""
    manifest = load_corpus_manifest(manifest_path)
    by_chunk_id, by_source = build_manifest_indexes(manifest)
    valid_canons = {
        str(r["canonical_section_id"])
        for r in manifest.get("records", [])
        if r.get("canonical_section_id")
    }

    records = _load_jsonl(golden_path)
    cal_records = _load_jsonl(calibration_path)
    errors: list[str] = []

    if len(records) < 42:
        errors.append(f"Expected >= 42 records in {golden_path}, found {len(records)}")

    # Split isolation
    errors.extend(check_split_isolation(records))

    stratum_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    behavior_counts: Counter[str] = Counter()
    seen_qids: set[str] = set()
    multi_turn_sessions: dict[str, list[dict[str, Any]]] = {}
    needed_lids: set[str] = set()

    required_keys = {
        "query_id",
        "session_group_id",
        "split",
        "stratum",
        "doc_category",
        "difficulty",
        "expected_intent",
        "expected_behavior",
        "query",
        "conversation_history",
        "resolved_query",
        "relevant_groups",
        "hard_negative_chunk_ids",
        "required_entities",
        "key_nuggets",
        "reference_answer",
        "pg18_trap_note",
        "metadata",
    }

    for idx, rec in enumerate(records, start=1):
        qid = str(rec.get("query_id") or f"line-{idx}")
        missing = required_keys - set(rec.keys())
        if missing:
            errors.append(f"{qid}: missing required keys {sorted(missing)}")
            continue
        if qid in seen_qids:
            errors.append(f"{qid}: duplicate query_id")
        seen_qids.add(qid)

        split = rec["split"]
        stratum = rec["stratum"]
        intent = rec["expected_intent"]
        behavior = rec["expected_behavior"]

        if split not in VALID_SPLITS:
            errors.append(f"{qid}: invalid split {split!r}")
        if stratum not in VALID_STRATA:
            errors.append(f"{qid}: invalid stratum {stratum!r}")
        if intent not in VALID_INTENTS:
            errors.append(f"{qid}: invalid expected_intent {intent!r}")
        if behavior not in VALID_BEHAVIORS:
            errors.append(f"{qid}: invalid expected_behavior {behavior!r}")

        stratum_counts[stratum] += 1
        split_counts[split] += 1
        behavior_counts[behavior] += 1

        prompt_hits = check_prompt_isolation(rec["query"], PROMPT_ISOLATION_EXAMPLES)
        for hit in prompt_hits:
            errors.append(f"{qid}: prompt isolation hit: {hit}")

        if stratum == "multi_turn":
            multi_turn_sessions.setdefault(rec["session_group_id"], []).append(rec)

        rel_groups = rec["relevant_groups"]
        if behavior == "refuse":
            if rel_groups:
                errors.append(f"{qid}: expected_behavior='refuse' must have empty relevant_groups")
        else:
            if not rel_groups:
                errors.append(f"{qid}: expected_behavior={behavior!r} requires non-empty relevant_groups")
            if stratum == "multi_hop" and len(rel_groups) < 2:
                errors.append(f"{qid}: multi_hop query must have >= 2 relevant_groups")

        gold_cids: set[str] = set()
        for grp_dict in rel_groups:
            try:
                grp = RelevantGroup.from_dict(grp_dict)
            except Exception as exc:
                errors.append(f"{qid}: invalid RelevantGroup {grp_dict!r}: {exc}")
                continue
            if not grp.chunk_ids:
                errors.append(f"{qid}: group {grp.group_id!r} has empty chunk_ids")
            for cid in grp.chunk_ids:
                gold_cids.add(cid)
                if cid not in by_chunk_id:
                    errors.append(f"{qid}: unknown chunk_id {cid!r} not in corpus_manifest.json")
                else:
                    needed_lids.add(by_chunk_id[cid]["langchain_id"])
            for sec in grp.canonical_sections:
                if sec not in valid_canons:
                    errors.append(f"{qid}: unknown canonical_section {sec!r} not in corpus_manifest.json")

        for hn in rec["hard_negative_chunk_ids"]:
            if hn not in by_chunk_id:
                errors.append(f"{qid}: unknown hard_negative_chunk_id {hn!r} not in corpus_manifest.json")
            elif hn in gold_cids:
                errors.append(f"{qid}: hard_negative_chunk_id {hn!r} overlaps with relevant_groups")

        # Validate matching.py round-trip on every group's first chunk
        if rel_groups:
            probe_cids = [g["chunk_ids"][0] for g in rel_groups if g.get("chunk_ids")]
            matches = evaluate_ranked_matches(
                probe_cids,
                rel_groups,
                manifest_by_chunk_id=by_chunk_id,
                manifest_by_source=by_source,
            )
            for m in matches:
                if m.match_type != "exact" or m.dedup_rel <= 0:
                    errors.append(
                        f"{qid}: matching.py failed exact round-trip for {m.chunk_id!r}: {m}"
                    )

    # Check stratum & behavior coverage
    missing_strata = VALID_STRATA - set(stratum_counts.keys())
    if missing_strata:
        errors.append(f"Missing strata: {sorted(missing_strata)}")
    if behavior_counts["refuse"] == 0 or behavior_counts["clarify_pg18_change"] == 0:
        errors.append("Stratum 6 must include both 'refuse' and 'clarify_pg18_change' examples")

    # Check multi-turn sessions
    if not multi_turn_sessions:
        errors.append("No multi_turn sessions found")
    for sgid, turns in multi_turn_sessions.items():
        if len(turns) < 2:
            errors.append(f"multi_turn session {sgid!r} must have >= 2 turns, found {len(turns)}")
        has_history = any(bool(t["conversation_history"]) for t in turns)
        has_resolved = any(t["resolved_query"] != t["query"] for t in turns)
        if not has_history or not has_resolved:
            errors.append(
                f"multi_turn session {sgid!r} must have conversation_history and distinct resolved_query on follow-ups"
            )

    # Validate calibration_human_100.jsonl alignment
    heldout_qids = [r["query_id"] for r in records if r["split"] == "heldout_calibration"]
    cal_qids = [str(r.get("query_id") or "") for r in cal_records]
    if cal_qids != heldout_qids:
        errors.append(
            f"calibration_human_100.jsonl query_ids ({len(cal_qids)}) do not match heldout_calibration records ({len(heldout_qids)})"
        )
    for cal in cal_records:
        if cal.get("split") != "heldout_calibration":
            errors.append(f"calibration {cal.get('query_id')}: split must be 'heldout_calibration'")
        for block_key in ("annotator_1", "annotator_2", "adjudicated"):
            block = cal.get(block_key) or {}
            for crit in RUBRIC_CRITERIA:
                if crit not in block:
                    errors.append(f"calibration {cal.get('query_id')}: missing {block_key}.{crit}")

    # Live PostgreSQL SELECT-only verification + leakage gates
    max_jaccard_seen = 0.0
    max_rouge1_seen = 0.0
    db_row_count = None
    if not skip_db:
        with psycopg.connect(
            settings.pg_connection_string,
            options="-c default_transaction_read_only=on",
        ) as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT count(*) FROM {settings.table_name}")
                db_row_count = int(cur.fetchone()[0])
        contents = _fetch_chunk_contents(sorted(needed_lids))
        for row_cid, row_meta in by_chunk_id.items():
            lid = row_meta["langchain_id"]
            if lid in needed_lids:
                body = contents.get(lid)
                if body is None:
                    errors.append(f"Live DB missing langchain_id={lid} for chunk_id={row_cid!r}")
                else:
                    actual_sha1 = hashlib.sha1(body.encode("utf-8")).hexdigest()
                    if actual_sha1 != row_meta["content_sha1"]:
                        errors.append(
                            f"Live DB sha1 mismatch for {row_cid!r}: db={actual_sha1} manifest={row_meta['content_sha1']}"
                        )

        for rec in records:
            qid = rec["query_id"]
            queries_to_check = [("query", rec["query"])]
            if rec["resolved_query"] and rec["resolved_query"] != rec["query"]:
                queries_to_check.append(("resolved_query", rec["resolved_query"]))

            for grp in rec["relevant_groups"]:
                for cid in grp["chunk_ids"]:
                    row = by_chunk_id.get(cid)
                    if not row:
                        continue
                    body = contents.get(row["langchain_id"], "")
                    if not body:
                        continue
                    for q_label, q_text in queries_to_check:
                        res = check_query_leakage(q_text, row["heading"], body)
                        max_jaccard_seen = max(max_jaccard_seen, res.unigram_jaccard)
                        max_rouge1_seen = max(max_rouge1_seen, res.rouge1_recall)
                        if not res.passed:
                            errors.append(
                                f"{qid} ({q_label}) vs {cid!r}: leakage gate failed: {', '.join(res.failure_reasons)}"
                            )

    summary = {
        "valid": len(errors) == 0,
        "total_queries": len(records),
        "calibration_queries": len(cal_records),
        "by_split": dict(sorted(split_counts.items())),
        "by_stratum": dict(sorted(stratum_counts.items())),
        "by_behavior": dict(sorted(behavior_counts.items())),
        "multi_turn_sessions": {k: len(v) for k, v in sorted(multi_turn_sessions.items())},
        "db_checked": not skip_db,
        "live_db_row_count": db_row_count,
        "max_unigram_jaccard": round(max_jaccard_seen, 4),
        "max_rouge1_recall": round(max_rouge1_seen, 4),
        "error_count": len(errors),
        "errors": errors,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build and/or validate the grounded PG18 starter evaluation dataset."
    )
    parser.add_argument("--build", action="store_true", help="Write golden_v1.jsonl and calibration_human_100.jsonl")
    parser.add_argument("--validate", action="store_true", help="Validate dataset against manifest, DB, matching, and leakage gates")
    parser.add_argument("--skip-db", action="store_true", help="Skip live PostgreSQL SELECT verification")
    parser.add_argument("--golden", type=Path, default=GOLDEN_DATASET_PATH)
    parser.add_argument("--calibration", type=Path, default=CALIBRATION_DATASET_PATH)
    parser.add_argument("--manifest", type=Path, default=CORPUS_MANIFEST_PATH)
    args = parser.parse_args()

    do_build = args.build or not args.validate
    do_validate = args.validate or args.build

    if do_build:
        manifest = load_corpus_manifest(args.manifest)
        golden_records = build_golden_records(manifest, skip_db=args.skip_db)
        calibration_records = build_calibration_records(golden_records)
        _write_jsonl(args.golden, golden_records)
        _write_jsonl(args.calibration, calibration_records)
        print(f"Wrote {len(golden_records)} records to {args.golden}")
        print(f"Wrote {len(calibration_records)} records to {args.calibration}")

    if do_validate:
        summary = validate_dataset(
            golden_path=args.golden,
            calibration_path=args.calibration,
            manifest_path=args.manifest,
            skip_db=args.skip_db,
        )
        print(json.dumps(summary, indent=2))
        if not summary["valid"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
