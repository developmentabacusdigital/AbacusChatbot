import asyncio
from app.database import db

async def main():
    await db.connect()

    rows = await db._pool.fetch(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema='public' AND table_name LIKE '%document%' "
        "ORDER BY table_name"
    )

    print("\nDOCUMENT TABLES:")
    for row in rows:
        print(dict(row))

    await db.close()

asyncio.run(main())
