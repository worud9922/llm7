"""Create fictional ETF rows for a repeatable local demo."""
import sqlite3
from database import DB_PATH


def main():
    if DB_PATH.exists():
        raise SystemExit(f"Refusing to overwrite {DB_PATH}")
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute('''CREATE TABLE ETFs (
            종목코드 TEXT PRIMARY KEY, 종목명 TEXT, 분류체계 TEXT,
            운용사 TEXT, 기초지수 TEXT, 수익률_최근1년 REAL,
            변동성 REAL, 순자산총액 REAL, 총보수 REAL)''')
        connection.executemany("INSERT INTO ETFs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", [
            ("DEMO01", "샘플 IT", "주식 IT", "샘플운용", "샘플기술지수", 5.0, 12.0, 1000, 0.3),
            ("DEMO02", "샘플 채권", "채권", "샘플운용", "샘플채권지수", 2.0, 3.0, 2000, 0.1),
            ("DEMO03", "샘플 헬스케어", "주식 헬스케어", "샘플운용", "샘플의료지수", 4.0, 10.0, 1500, 0.2),
        ])
    print(f"Created fictional demo database: {DB_PATH}")


if __name__ == "__main__":
    main()
