import asyncio
from app.database import db

async def main():
    await db.connect()
    try:
        print("DATABASE CONNECTED")
        print("SELECT 1 =", await db._pool.fetchval("SELECT 1"))
    finally:
        await db.disconnect()

asyncio.run(main())
