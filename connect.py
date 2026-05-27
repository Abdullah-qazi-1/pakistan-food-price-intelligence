from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv
import asyncio
import os

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")

async def test_connection():
    try:
        client = AsyncIOMotorClient(MONGO_URI)
        await client.admin.command('ping')
        print("✅ MongoDB se connection ho gaya!")
        print(f"📦 Database ready hai!")
        client.close()
    except Exception as e:
        print(f"❌ Connection fail hua: {e}")

asyncio.run(test_connection())