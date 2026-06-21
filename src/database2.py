from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import os
import hashlib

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
        # Table utilisateurs
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY,
                email VARCHAR(255) UNIQUE NOT NULL,
                password_hash VARCHAR(255) NOT NULL,
                name VARCHAR(100),
                age INTEGER,
                gender VARCHAR(10),
                weight_kg FLOAT,
                height_cm FLOAT,
                goal_weight_kg FLOAT,
                training_frequency INTEGER,
                allergies TEXT,
                bmi FLOAT,
                tdee FLOAT,
                weeks_to_goal FLOAT,
                months_to_goal FLOAT,
                weight_to_lose FLOAT,
                created_at TIMESTAMP DEFAULT NOW()
            );
        """))

        # Table logs de poids
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS weight_logs (
                id SERIAL PRIMARY KEY,
                user_id INTEGER REFERENCES users(id),
                date DATE,
                weight_kg FLOAT,
                created_at TIMESTAMP DEFAULT NOW()
            );
        """))

        # Table journal alimentaire
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS food_logs (
                id SERIAL PRIMARY KEY,
                user_id INTEGER REFERENCES users(id),
                date DATE DEFAULT CURRENT_DATE,
                repas VARCHAR(50),
                aliment TEXT,
                quantite_g INTEGER,
                calories FLOAT,
                proteines FLOAT,
                glucides FLOAT,
                lipides FLOAT,
                created_at TIMESTAMP DEFAULT NOW()
            );
        """))

        # Table séances de sport
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS workout_logs (
                id SERIAL PRIMARY KEY,
                user_id INTEGER REFERENCES users(id),
                date DATE DEFAULT CURRENT_DATE,
                type VARCHAR(50),
                niveau VARCHAR(50),
                duree VARCHAR(50),
                calories FLOAT,
                created_at TIMESTAMP DEFAULT NOW()
            );
        """))

        conn.commit()
        print("✅ Tables créées avec succès !")

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def register_user(email, password, name):
    with engine.connect() as conn:
        # Vérifier si l'email existe déjà
        result = conn.execute(
            text("SELECT id FROM users WHERE email = :email"),
            {"email": email}
        ).fetchone()
        if result:
            return None, "Email déjà utilisé !"
        
        # Créer l'utilisateur
        result = conn.execute(
            text("""
                INSERT INTO users (email, password_hash, name)
                VALUES (:email, :password_hash, :name)
                RETURNING id
            """),
            {"email": email, "password_hash": hash_password(password), "name": name}
        )
        conn.commit()
        user_id = result.fetchone()[0]
        return user_id, "✅ Compte créé avec succès !"

def login_user(email, password):
    with engine.connect() as conn:
        result = conn.execute(
            text("SELECT * FROM users WHERE email = :email AND password_hash = :password_hash"),
            {"email": email, "password_hash": hash_password(password)}
        ).fetchone()
        if result:
            return dict(result._mapping)
        return None

def save_profile(user_id, profile):
    with engine.connect() as conn:
        conn.execute(text("""
            UPDATE users SET
                name = :name, age = :age, gender = :gender,
                weight_kg = :weight, height_cm = :height,
                goal_weight_kg = :goal_weight,
                training_frequency = :training_freq,
                allergies = :allergies, bmi = :bmi,
                tdee = :tdee, weeks_to_goal = :weeks,
                months_to_goal = :months,
                weight_to_lose = :weight_to_lose
            WHERE id = :user_id
        """), {**profile, "user_id": user_id})
        conn.commit()

def save_weight_log(user_id, date, weight):
    with engine.connect() as conn:
        conn.execute(text("""
            INSERT INTO weight_logs (user_id, date, weight_kg)
            VALUES (:user_id, :date, :weight)
        """), {"user_id": user_id, "date": date, "weight": weight})
        conn.commit()

def delete_food_log(user_id, repas, aliment):
    with engine.connect() as conn:
        conn.execute(text("""
            DELETE FROM food_logs WHERE id = (
                SELECT id FROM food_logs
                WHERE user_id = :user_id AND repas = :repas AND aliment = :aliment AND date = CURRENT_DATE
                LIMIT 1
            )
        """), {"user_id": user_id, "repas": repas, "aliment": aliment})
        conn.commit()

def save_food_log(user_id, repas, food_data):
    with engine.connect() as conn:
        conn.execute(text("""
            INSERT INTO food_logs 
            (user_id, repas, aliment, quantite_g, calories, proteines, glucides, lipides)
            VALUES (:user_id, :repas, :aliment, :quantite, :calories, :proteines, :glucides, :lipides)
        """), {"user_id": user_id, "repas": repas, **food_data})
        conn.commit()

def save_workout_log(user_id, workout):
    with engine.connect() as conn:
        conn.execute(text("""
            INSERT INTO workout_logs (user_id, type, niveau, duree, calories)
            VALUES (:user_id, :type, :niveau, :duree, :calories)
        """), {"user_id": user_id, **workout})
        conn.commit()

def load_user_data(user_id):
    with engine.connect() as conn:
        # Logs de poids
        weight_logs = conn.execute(
            text("SELECT date, weight_kg as weight FROM weight_logs WHERE user_id = :user_id ORDER BY date"),
            {"user_id": user_id}
        ).fetchall()

        # Journal alimentaire du jour
        food_logs = conn.execute(
            text("SELECT repas, aliment, quantite_g, calories, proteines, glucides, lipides FROM food_logs WHERE user_id = :user_id AND date = CURRENT_DATE"),
            {"user_id": user_id}
        ).fetchall()

        # Séances du jour
        workout_logs = conn.execute(
            text("SELECT type, niveau, duree, calories FROM workout_logs WHERE user_id = :user_id AND date = CURRENT_DATE"),
            {"user_id": user_id}
        ).fetchall()

    return {
        "weight_logs": [dict(r._mapping) for r in weight_logs],
        "food_logs": [dict(r._mapping) for r in food_logs],
        "workout_logs": [dict(r._mapping) for r in workout_logs]
    }

def load_food_logs_by_date(user_id, date):
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT repas, aliment, quantite_g, calories, proteines, glucides, lipides FROM food_logs WHERE user_id = :user_id AND date = :date ORDER BY repas, created_at"),
            {"user_id": user_id, "date": date}
        ).fetchall()
    return [dict(r._mapping) for r in rows]

def load_workout_logs_by_date(user_id, date):
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT type, niveau, duree, calories FROM workout_logs WHERE user_id = :user_id AND date = :date ORDER BY created_at"),
            {"user_id": user_id, "date": date}
        ).fetchall()
    return [dict(r._mapping) for r in rows]

if __name__ == "__main__":
    create_tables()