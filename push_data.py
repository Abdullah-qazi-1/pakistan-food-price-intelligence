import pandas as pd
import pymongo
from dotenv import load_dotenv
import os
import json

# .env file padho — MongoDB URL lao
load_dotenv()
MONGO_DB_URL = os.getenv("MONGO_DB_URL")

print("📂 CSV file padh raha hoon...")
df = pd.read_csv("pakistan_food_price_final.csv")
print(f"✅ CSV padh li — {len(df)} rows, {len(df.columns)} columns")

# Naye columns add karo
print("\n➕ Naye columns add ho rahe hain...")

df["food_basket_price"] = (
    df["ghee_price"] +
    df["lentils_price"] +
    df["rice_price"] +
    df["wheat_price"]
).round(2)

df["affordability_index"] = (
    df["food_basket_price"] / 40000 * 100
).round(2)

print(f"✅ food_basket_price add ho gaya")
print(f"✅ affordability_index add ho gaya")
print(f"✅ Total columns ab: {len(df.columns)}")

# MongoDB connect karo
print("\n🔗 MongoDB se connect ho raha hoon...")
client = pymongo.MongoClient(MONGO_DB_URL)
print("✅ Connect ho gaya!")

# Database aur Collection
db = client["PakistanFood"]
collection = db["food_prices"]

# Pehle se data hai toh delete karo
print("\n🗑️  Purana data saaf ho raha hai...")
collection.drop()
print("✅ Purana data saaf ho gaya!")

# DataFrame ko MongoDB format mein badlo
print("\n📤 Data upload ho raha hai...")
data = json.loads(df.to_json(orient="records"))

# MongoDB mein daalo
collection.insert_many(data)

print(f"\n✅ {len(data)} records MongoDB mein aa gaye!")
print(f"📁 Database:   PakistanFood")
print(f"📁 Collection: food_prices")
print(f"\n🎉 Done! MongoDB Atlas par data check karo!")