"""
SQL query runner for the fraud risk scoring platform.

Executes all analytical queries against the SQLite database
and logs results. Used to verify query outputs and produce
evidence for documentation.

Usage:
    python sql/run_queries.py
"""

import sqlite3
import os
import glob
from src.utils.logger import get_logger

logger = get_logger(__name__)

DB_PATH = "data/processed/fraud_risk.db"
QUERIES_DIR = "sql/queries"


def run_query(conn: sqlite3.Connection, sql: str, query_name: str) -> list:
    """
    Execute a single SQL query and log results.

    Args:
        conn: SQLite connection.
        sql: SQL query string.
        query_name: Name for logging.

    Returns:
        List of result rows.
    """
    cursor = conn.cursor()
    cursor.execute(sql)
    columns = [desc[0] for desc in cursor.description]
    rows = cursor.fetchall()

    logger.info(f"=== {query_name} ===")
    logger.info(f"Columns: {columns}")
    for row in rows:
        logger.info(f"  {dict(zip(columns, row))}")
    logger.info(f"Rows returned: {len(rows)}")

    return rows


def run_all_queries(db_path: str = DB_PATH) -> dict:
    """
    Run all SQL queries in the queries directory.

    Args:
        db_path: Path to SQLite database.

    Returns:
        dict: Query name to results mapping.
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(
            f"Database not found: {db_path}\n"
            "Run the transformation pipeline first."
        )

    query_files = sorted(glob.glob(os.path.join(QUERIES_DIR, "*.sql")))

    if not query_files:
        raise FileNotFoundError(
            f"No SQL files found in {QUERIES_DIR}"
        )

    logger.info(f"=== Running {len(query_files)} queries ===")
    logger.info(f"Database: {db_path}")

    results = {}

    with sqlite3.connect(db_path) as conn:
        for query_file in query_files:
            query_name = os.path.basename(query_file).replace(".sql", "")
            with open(query_file, "r") as f:
                sql = f.read()
            try:
                rows = run_query(conn, sql, query_name)
                results[query_name] = rows
            except Exception as e:
                logger.error(f"Query {query_name} failed: {e}")
                results[query_name] = None

    passed = sum(1 for v in results.values() if v is not None)
    failed = sum(1 for v in results.values() if v is None)

    logger.info(f"=== Query run complete ===")
    logger.info(f"Passed: {passed} / {len(query_files)}")
    if failed > 0:
        logger.error(f"Failed: {failed}")

    return results


if __name__ == "__main__":
    run_all_queries()
