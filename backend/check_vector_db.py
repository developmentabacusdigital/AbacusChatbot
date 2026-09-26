import asyncio

from app.database import db


async def main():
    await db.connect()

    public_count = await db._pool.fetchval(
        "SELECT COUNT(*) FROM public_documents"
    )

    client_count = await db._pool.fetchval(
        "SELECT COUNT(*) FROM client_documents"
    )

    public_dim = await db._pool.fetchval(
        """
        SELECT atttypmod - 4
        FROM pg_attribute
        WHERE attrelid = 'public_documents'::regclass
          AND attname = 'embedding'
        """
    )

    print("DB CONNECTED")
    print("PUBLIC DOCUMENTS:", public_count)
    print("CLIENT DOCUMENTS:", client_count)
    print("PUBLIC VECTOR DIMENSION:", public_dim)

    await db.close()


if __name__ == "__main__":
    asyncio.run(main())