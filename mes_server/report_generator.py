import csv
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path("mes_server/mes.db")
REPORT_DIR = Path("reports")


def generate_daily_report() -> tuple[Path, Path]:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"데이터베이스를 찾을 수 없습니다: {DB_PATH}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y%m%d")
    md_path = REPORT_DIR / f"daily_quality_report_{today}.md"
    csv_path = REPORT_DIR / f"inspections_{today}.csv"

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM inspections ORDER BY id ASC").fetchall()
    conn.close()

    total = len(rows)
    ok_c = sum(1 for r in rows if r["verdict"] == "OK")
    rev_c = sum(1 for r in rows if r["verdict"] == "REVIEW")
    ng_c = sum(1 for r in rows if r["verdict"] == "NG")
    yield_rate = (ok_c / total * 100.0) if total else 0.0
    avg_latency = (sum(float(r["latency_ms"]) for r in rows) / total) if total else 0.0

    # 유형별 집계
    hint_stats: dict[str, dict[str, int]] = {}
    for r in rows:
        hint = r["defect_hint"] or "unknown"
        bucket = hint_stats.setdefault(hint, {"total": 0, "OK": 0, "REVIEW": 0, "NG": 0})
        bucket["total"] += 1
        bucket[r["verdict"]] += 1

    # 1) CSV 내보내기 (Excel 한글 호환 UTF-8-SIG)
    fieldnames = [
        "part_id", "timestamp", "verdict", "anomaly_score",
        "threshold_review", "threshold_ng", "latency_ms",
        "defect_hint", "operator_note",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})

    # 2) 마크다운 일일 품질 리포트 생성
    lines = [
        f"# 일일 외관 검사 품질 리포트 ({datetime.now().strftime('%Y-%m-%d %H:%M')})",
        "",
        "## 1. 전체 검사 요약",
        "",
        "| 항목 | 수치 |",
        "| --- | ---: |",
        f"| 총 검사 수량 | {total} 건 |",
        f"| 양품 (OK) | {ok_c} 건 |",
        f"| 재확인 (REVIEW) | {rev_c} 건 |",
        f"| 자동 배출 (NG) | {ng_c} 건 |",
        f"| 최종 양품률 | {yield_rate:.1f}% |",
        f"| 평균 추론 지연 | {avg_latency:.2f} ms |",
        "",
        "## 2. 결함 유형(힌트)별 분포",
        "",
        "| 유형 | 전체 | OK | REVIEW | NG |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for hint, st in sorted(hint_stats.items()):
        lines.append(f"| {hint} | {st['total']} | {st['OK']} | {st['REVIEW']} | {st['NG']} |")

    flagged = [r for r in rows if r["verdict"] in {"REVIEW", "NG"}][-20:]
    lines.extend([
        "",
        "## 3. 최근 REVIEW / NG 발생 이력 (최대 20건)",
        "",
        "| 부품 ID | 시각 | 판정 | 이상 점수 | 유형 | 작업자 메모 |",
        "| --- | --- | --- | ---: | --- | --- |",
    ])
    if flagged:
        for r in reversed(flagged):
            note = (r["operator_note"] or "-").replace("|", "/")
            lines.append(
                f"| {r['part_id']} | {r['timestamp']} | {r['verdict']} | "
                f"{float(r['anomaly_score']):.4f} | {r['defect_hint']} | {note} |"
            )
    else:
        lines.append("| - | - | - | - | - | 이상 발생 내역 없음 |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path, csv_path


if __name__ == "__main__":
    md_file, csv_file = generate_daily_report()
    print(f"일일 품질 리포트 생성 완료:\n - Markdown: {md_file}\n - CSV     : {csv_file}")