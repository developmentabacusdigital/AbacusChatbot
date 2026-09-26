import asyncio
import httpx

from app.config import settings


async def main():
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            "https://openrouter.ai/api/v1/embeddings",
            headers={
                "Authorization": f"Bearer {settings.openrouter_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "google/gemini-embedding-001",
                "input": "What does Abacus Digital do?",
            },
        )

        print("STATUS:", response.status_code)

        data = response.json()

        if response.status_code == 200:
            embedding = data["data"][0]["embedding"]
            print("SUCCESS")
            print("DIMENSION:", len(embedding))
            print("FIRST 5 VALUES:", embedding[:5])
        else:
            print("ERROR:", data)


if __name__ == "__main__":
    asyncio.run(main())