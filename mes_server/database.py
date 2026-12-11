import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

DB_PATH = Path("mes_server/mes.db")


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                part_id TEXT UNIQUE NOT NULL,
                timestamp TEXT NOT NULL,
                verdict TEXT NOT NULL,
                anomaly_score REAL NOT NULL,
                threshold_review REAL NOT NULL,
                threshold_ng REAL NOT NULL,
                latency_ms REAL NOT NULL,
                defect_hint TEXT,
                raw_img_url TEXT,
                heatmap_url TEXT,
                operator_note TEXT DEFAULT ''
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS control_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                command TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def insert_inspection(item: dict[str, Any]) -> None:
    with _connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO inspections (
                part_id, timestamp, verdict, anomaly_score,
                threshold_review, threshold_ng, latency_ms,
                defect_hint, raw_img_url, heatmap_url
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item["part_id"],
                item["timestamp"],
                item["verdict"],
                float(item["anomaly_score"]),
                float(item.get("threshold_review", 0.0)),
                float(item.get("threshold_ng", 0.0)),
                float(item["latency_ms"]),
                item.get("defect_hint", ""),
                item.get("raw_img_url", ""),
                item.get("heatmap_url", ""),
            ),
        )
        conn.commit()


def update_operator_note(part_id: str, note: str, final_verdict: str | None = None) -> bool:
    with _connect() as conn:
        if final_verdict in {"OK", "REVIEW", "NG"}:
            cur = conn.execute(
                "UPDATE inspections SET operator_note = ?, verdict = ? WHERE part_id = ?",
                (note, final_verdict, part_id),
            )
        else:
            cur = conn.execute(
                "UPDATE inspections SET operator_note = ? WHERE part_id = ?",
                (note, part_id),
            )
        conn.commit()
        return cur.rowcount > 0


def insert_control_log(command: str, payload: dict[str, Any]) -> dict[str, Any]:
    ts = datetime.now().isoformat(timespec="seconds")
    payload_str = json.dumps(payload, ensure_ascii=False)
    with _connect() as conn:
        conn.execute(
            "INSERT INTO control_logs (timestamp, command, payload_json) VALUES (?, ?, ?)",
            (ts, command, payload_str),
        )
        conn.commit()
    return {"timestamp": ts, "command": command, "payload": payload}


def get_inspections(verdict: str = "ALL", limit: int = 50) -> list[dict[str, Any]]:
    with _connect() as conn:
        if verdict in {"OK", "REVIEW", "NG"}:
            rows = conn.execute(
                "SELECT * FROM inspections WHERE verdict = ? ORDER BY id DESC LIMIT ?",
                (verdict, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM inspections ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return [dict(r) for r in rows]


def get_control_logs(limit: int = 20) -> list[dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM control_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_summary() -> dict[str, Any]:
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN verdict = 'OK' THEN 1 ELSE 0 END) AS ok_count,
                SUM(CASE WHEN verdict = 'REVIEW' THEN 1 ELSE 0 END) AS review_count,
                SUM(CASE WHEN verdict = 'NG' THEN 1 ELSE 0 END) AS ng_count,
                COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms
            FROM inspections
            """
        ).fetchone()
        recent_rows = conn.execute(
            "SELECT part_id, timestamp, verdict, anomaly_score, latency_ms FROM inspections ORDER BY id DESC LIMIT 30"
        ).fetchall()

    total = int(row["total"] or 0)
    ok_c = int(row["ok_count"] or 0)
    rev_c = int(row["review_count"] or 0)
    ng_c = int(row["ng_count"] or 0)
    yield_rate = round((ok_c / total) * 100.0, 1) if total > 0 else 0.0

    return {
        "total": total,
        "ok_count": ok_c,
        "review_count": rev_c,
        "ng_count": ng_c,
        "yield_rate": yield_rate,
        "avg_latency_ms": round(float(row["avg_latency_ms"] or 0.0), 2),
        "recent_scores": [dict(r) for r in reversed(recent_rows)],
    }