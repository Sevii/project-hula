"""Single statement SQLite worker. Only run inside the isolated database image."""

import base64
import json
import sqlite3
import sys


def query(db, sql):
    allowed = {sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION}

    def authorize(action, first, second, *_):
        if action not in allowed or (second or "").lower() in {
            "load_extension",
            "writefile",
            "readfile",
        }:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    db.execute("PRAGMA query_only = ON")
    db.set_authorizer(authorize)
    db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 16384)
    db.set_progress_handler(lambda: 1, 2_000_000)
    cur = db.execute(sql)
    if not cur.description:
        raise ValueError("Expected a query")
    rows = cur.fetchmany(26)
    return {
        "columns": [c[0] for c in cur.description],
        "rows": rows[:25],
        "truncated": len(rows) > 25,
    }


if __name__ == "__main__":
    db = sqlite3.connect(":memory:")
    db.deserialize(base64.b64decode(sys.stdin.buffer.readline()))
    try:
        print(
            json.dumps(
                query(db, sys.stdin.buffer.read().decode()),
                allow_nan=False,
                separators=(",", ":"),
            )
        )
    except (sqlite3.Error, ValueError, TypeError) as exc:
        sys.exit(str(exc))
