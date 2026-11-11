"""실제 etf_database.db와 연동하는 ETF 정보용 커스텀 MCP 서버 (FastMCP, stdio transport)."""
import sqlite3
from mcp.server.fastmcp import FastMCP

# 서버 이름 지정
mcp = FastMCP("ETF-Info")

from database import connect_readonly

@mcp.tool()
def search_etf(keyword: str) -> list[dict]:
    """종목명 또는 분류체계에 키워드가 포함된 ETF 목록을 반환합니다."""
    conn = connect_readonly()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # 종목명 또는 분류체계에 키워드가 포함된 항목 검색
    query = """
        SELECT 종목코드, 종목명, 분류체계, 운용사, 수익률_최근1년 
        FROM ETFs 
        WHERE 종목명 LIKE ? OR 분류체계 LIKE ?
    """
    like_pattern = f"%{keyword}%"
    cursor.execute(query, (like_pattern, like_pattern))
    rows = cursor.fetchall()
    conn.close()

    return [dict(row) for row in rows]

@mcp.tool()
def top_etf_by_return(limit: int = 3) -> list[dict]:
    """최근 1년 수익률 상위 N개 ETF를 반환합니다."""
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    conn = connect_readonly()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # 수익률_최근1년 기준 내림차순 정렬하여 상위 N개 조회
    query = """
        SELECT 종목코드, 종목명, 분류체계, 운용사, 수익률_최근1년 
        FROM ETFs 
        WHERE 수익률_최근1년 IS NOT NULL 
        ORDER BY 수익률_최근1년 DESC 
        LIMIT ?
    """
    cursor.execute(query, (limit,))
    rows = cursor.fetchall()
    conn.close()

    return [dict(row) for row in rows]

if __name__ == "__main__":
    # stdio 전송 방식으로 서버 실행
    mcp.run(transport="stdio")
