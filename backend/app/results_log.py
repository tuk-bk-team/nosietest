"""
app/results_log.py
--------------------------------------------------------------------------
"엡실론별로 생성한 사진이 얼굴 인식 모델을 실제로 속였는지(성공/실패)"를
누적 기록하는 아주 작은 데이터 저장소입니다.

지금 단계에서는 별도 DB 서버(PostgreSQL 등)를 띄우지 않고, 파이썬 표준
라이브러리인 sqlite3로 backend/results/test_log.db 파일 하나에 기록합니다.
- 서버를 껐다 켜도 기록이 사라지지 않습니다 (파일로 저장되니까요).
- 나중에 진짜 DB(Postgres)로 옮기고 싶으면, 이 파일의 함수들만 그대로
  유지한 채 내부 구현만 psycopg2 등으로 바꾸면 되므로 프론트/다른 코드는
  건드릴 필요가 없습니다.
"""

import csv
import io
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = Path(__file__).resolve().parent.parent / "results" / "test_log.db"


def _get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """서버가 켜질 때 한 번 호출해서, 기록용 테이블이 없으면 만들어둡니다."""
    with _get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sweep_tests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at REAL NOT NULL,
                source_name TEXT,
                epsilon REAL,
                steps INTEGER,
                use_photoguard INTEGER,
                threshold REAL,
                psnr REAL,
                ssim REAL,
                cosine_before_json TEXT,
                cosine_after_json TEXT,
                success INTEGER,
                note TEXT
            )
            """
        )


def insert_test_record(
    *,
    source_name: str,
    epsilon: float,
    steps: int,
    use_photoguard: bool,
    threshold: float,
    psnr: float,
    ssim: float,
    cosine_before: Dict[str, float],
    cosine_after: Dict[str, float],
    success: bool,
    note: str = "",
) -> Dict[str, Any]:
    """테스트 결과 1건을 DB에 추가하고, 방금 추가된 행을 그대로 돌려줍니다."""
    created_at = time.time()
    with _get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO sweep_tests (
                created_at, source_name, epsilon, steps, use_photoguard, threshold,
                psnr, ssim, cosine_before_json, cosine_after_json, success, note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                source_name,
                epsilon,
                steps,
                1 if use_photoguard else 0,
                threshold,
                psnr,
                ssim,
                json.dumps(cosine_before),
                json.dumps(cosine_after),
                1 if success else 0,
                note,
            ),
        )
        row_id = cur.lastrowid
    return get_record(row_id)


def get_record(row_id: int) -> Optional[Dict[str, Any]]:
    with _get_connection() as conn:
        row = conn.execute("SELECT * FROM sweep_tests WHERE id = ?", (row_id,)).fetchone()
    return _row_to_dict(row) if row else None


def get_all_records() -> List[Dict[str, Any]]:
    """지금까지 쌓인 전체 테스트 기록을 최신순으로 돌려줍니다."""
    with _get_connection() as conn:
        rows = conn.execute("SELECT * FROM sweep_tests ORDER BY created_at DESC").fetchall()
    return [_row_to_dict(r) for r in rows]


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["use_photoguard"] = bool(d["use_photoguard"])
    d["success"] = bool(d["success"])
    d["cosine_before"] = json.loads(d.pop("cosine_before_json") or "{}")
    d["cosine_after"] = json.loads(d.pop("cosine_after_json") or "{}")
    return d


def export_csv() -> str:
    """누적 기록 전체를 CSV 문자열로 만들어줍니다 (발표/보고서용 다운로드)."""
    records = get_all_records()
    buf = io.StringIO()
    fieldnames = [
        "id", "created_at", "source_name", "epsilon", "steps", "use_photoguard",
        "threshold", "psnr", "ssim", "success", "cosine_before", "cosine_after", "note",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for r in records:
        row = dict(r)
        row["cosine_before"] = json.dumps(row["cosine_before"], ensure_ascii=False)
        row["cosine_after"] = json.dumps(row["cosine_after"], ensure_ascii=False)
        writer.writerow(row)
    return buf.getvalue()
