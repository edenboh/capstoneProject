import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import os

load_dotenv()
def get_database_url():
    try:
        import streamlit as st
        return st.secrets["DATABASE_URL"]
    except Exception:
        return os.getenv("DATABASE_URL")

engine = create_engine(get_database_url())

def create_tables():
    with engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY,
                name VARCHAR(100),
                age INTEGER,
                gender VARCHAR(10),
                weight_kg FLOAT,
                height_cm FLOAT,
                goal_weight_kg FLOAT,
                training_frequency INTEGER,
                allergies TEXT,
                created_at TIMESTAMP DEFAULT NOW()
            );
        """))

        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS daily_activity (
                id SERIAL PRIMARY KEY,
                user_id INTEGER,
                date DATE,
                steps INTEGER,
                calories_burned FLOAT,
                active_minutes INTEGER,
                distance_km FLOAT
            );
        """))

        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS weight_logs (
                id SERIAL PRIMARY KEY,
                user_id INTEGER,
                date DATE,
                weight_kg FLOAT,
                bmi FLOAT
            );
        """))
        conn.commit()
        print("✅ Tables créées avec succès !")

def load_datasets():
    # Charger dailyActivity
    df_activity = pd.read_csv("data/dailyActivity_merged.csv")
    df_activity.columns = df_activity.columns.str.lower()
    df_activity = df_activity.rename(columns={
        "totalsteps": "steps",
        "calories": "calories_burned",
        "veryactiveminutes": "active_minutes",
        "totaldistance": "distance_km"
    })
    df_activity = df_activity[["steps", "calories_burned", "active_minutes", "distance_km"]].copy()
    df_activity["user_id"] = 1
    df_activity["date"] = pd.to_datetime("today").date()
    df_activity.to_sql("daily_activity", engine, if_exists="append", index=False)
    print(f"✅ {len(df_activity)} lignes chargées dans daily_activity !")

    # Charger weightLog
    df_weight = pd.read_csv("data/weightLogInfo_merged.csv")
    df_weight.columns = df_weight.columns.str.lower()
    df_weight = df_weight.rename(columns={"weightkg": "weight_kg"})
    df_weight = df_weight[["weight_kg", "bmi"]].copy()
    df_weight["user_id"] = 1
    df_weight["date"] = pd.to_datetime("today").date()
    df_weight.to_sql("weight_logs", engine, if_exists="append", index=False)
    print(f"✅ {len(df_weight)} lignes chargées dans weight_logs !")

if __name__ == "__main__":
    create_tables()
    load_datasets()