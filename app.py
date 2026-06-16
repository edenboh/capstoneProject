import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sqlalchemy import create_engine
from dotenv import load_dotenv
import os
import requests
from src.database2 import login_user, register_user, save_profile, save_weight_log, save_food_log, delete_food_log, save_workout_log, load_user_data, load_food_logs_by_date, load_workout_logs_by_date


load_dotenv()
USDA_API_KEY = os.getenv("USDA_API_KEY")

def search_food_usda(food_name, quantity):
    try:
        response = requests.get(
            "https://api.nal.usda.gov/fdc/v1/foods/search",
            params={
                "api_key": USDA_API_KEY,
                "query": food_name,
                "pageSize": 5,
                "dataType": "SR Legacy,Foundation"
            },
            timeout=10
        )
        data = response.json()
        if not data.get("foods"):
            return None
        for food in data["foods"]:
            nutrients = {n["nutrientName"]: n["value"]
                        for n in food.get("foodNutrients", [])}
            calories = nutrients.get("Energy", 0)
            proteins = nutrients.get("Protein", 0)
            carbs = nutrients.get("Carbohydrate, by difference", 0)
            fats = nutrients.get("Total lipids (fat)", 0)
            if calories > 0:
                return {
                    "name": food.get("description", food_name),
                    "calories": round(calories * quantity / 100, 1),
                    "proteines": round(proteins * quantity / 100, 1),
                    "glucides": round(carbs * quantity / 100, 1),
                    "lipides": round(fats * quantity / 100, 1)
                }
        return None
    except Exception:
        return None
engine = create_engine(os.getenv("DATABASE_URL"))

# Chargement des modèles
model_calories = joblib.load("src/model/model_calories.pkl")
scaler_calories = joblib.load("src/scaler.pkl")
label_encoder = joblib.load("src/label_encoder.pkl")
model_wl = joblib.load("src/model/model_weight_loss.pkl")
scaler_wl = joblib.load("src/scaler_weight_loss.pkl")

# Config de la page
st.set_page_config(
    page_title="AI Health & Fitness Coach",
    page_icon="💪",
    layout="wide"
)

# Sidebar — Navigation
st.sidebar.title("💪 AI Health Coach")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigation", [
    "👤 Mon Profil",
    "📈 Ma Progression",
    "🥗 Nutrition",
    "💪 Exercices",
    "📅 Mon Programme",
    "💬 Coach IA"
])

if "user_id" not in st.session_state:
    st.session_state.user_id = None

if "user_profile" not in st.session_state:
    st.session_state.user_profile = None

if "weight_logs" not in st.session_state:
    st.session_state.weight_logs = []

if "food_logs" not in st.session_state:
    st.session_state.food_logs = {"petit_dejeuner": [], "dejeuner": [], "diner": []}

if "workout_logs" not in st.session_state:
    st.session_state.workout_logs = []

# ============================================================
# PAGE LOGIN — si pas connecté
# ============================================================
if st.session_state.user_id is None:
    st.title("💪 AI Health & Fitness Coach")
    st.markdown("### Bienvenue ! Connecte-toi pour accéder à ton coach personnel.")
    st.markdown("---")

    tab1, tab2 = st.tabs(["🔑 Connexion", "📝 Inscription"])

    with tab1:
        st.subheader("Connexion")
        email = st.text_input("Email", key="login_email")
        password = st.text_input("Mot de passe", type="password", key="login_password")

        if st.button("Se connecter", use_container_width=True):
            user = login_user(email, password)
            if user:
                st.session_state.user_id = user["id"]
                st.session_state.user_profile = {
                    "name": user["name"],
                    "age": user["age"],
                    "gender": user["gender"],
                    "weight": user["weight_kg"],
                    "height": user["height_cm"],
                    "goal_weight": user["goal_weight_kg"],
                    "training_freq": user["training_frequency"],
                    "allergies": user["allergies"],
                    "bmi": user["bmi"],
                    "tdee": user["tdee"],
                    "weeks": user["weeks_to_goal"],
                    "months": user["months_to_goal"],
                    "weight_to_lose": user["weight_to_lose"]
                } if user["weight_kg"] else None

                # Charger les données depuis PostgreSQL
                data = load_user_data(st.session_state.user_id)
                st.session_state.weight_logs = data["weight_logs"]
                st.session_state.workout_logs = data["workout_logs"]

                # Charger food_logs par repas
                for log in data["food_logs"]:
                    repas = log["repas"]
                    if repas in st.session_state.food_logs:
                        st.session_state.food_logs[repas].append({
                            "aliment": log["aliment"],
                            "quantité (g)": log["quantite_g"],
                            "calories": log["calories"],
                            "protéines (g)": log["proteines"],
                            "glucides (g)": log["glucides"],
                            "lipides (g)": log["lipides"]
                        })

                st.success(f"✅ Bienvenue {user['name']} !")
                st.rerun()
            else:
                st.error("❌ Email ou mot de passe incorrect !")

    with tab2:
        st.subheader("Créer un compte")
        new_name = st.text_input("Prénom", key="reg_name")
        new_email = st.text_input("Email", key="reg_email")
        new_password = st.text_input("Mot de passe", type="password", key="reg_password")
        confirm_password = st.text_input("Confirmer le mot de passe", type="password", key="reg_confirm")

        if st.button("Créer mon compte", use_container_width=True):
            if new_password != confirm_password:
                st.error("❌ Les mots de passe ne correspondent pas !")
            elif len(new_password) < 6:
                st.error("❌ Le mot de passe doit contenir au moins 6 caractères !")
            else:
                user_id, message = register_user(new_email, new_password, new_name)
                if user_id:
                    st.success(message)
                    st.info("Tu peux maintenant te connecter !")
                else:
                    st.error(message)

    st.stop()

# Bouton déconnexion dans la sidebar
st.sidebar.markdown("---")
if st.sidebar.button("🚪 Se déconnecter"):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()

# ============================================================
# PAGE 1 — MON PROFIL
# ============================================================
if page == "👤 Mon Profil":
    st.title("👤 Mon Profil")
    st.markdown("Renseigne tes informations pour obtenir des prédictions personnalisées.")

    p = st.session_state.user_profile or {}

    with st.form("profile_form"):
        col1, col2 = st.columns(2)

        with col1:
            name = st.text_input("Prénom", value=p.get("name", ""))
            age = st.slider("Âge", 18, 80, int(p.get("age") or 30))
            gender = st.selectbox("Genre", ["Femme", "Homme"], index=0 if p.get("gender", "Femme") == "Femme" else 1)
            weight = st.number_input("Poids actuel (kg)", 40.0, 200.0, float(p.get("weight") or 70.0))

        with col2:
            height = st.number_input("Taille (cm)", 140.0, 220.0, float(p.get("height") or 165.0))
            goal_weight = st.number_input("Poids objectif (kg)", 40.0, 200.0, float(p.get("goal_weight") or 65.0))
            training_freq = st.slider("Séances de sport par semaine", 1, 7, int(p.get("training_freq") or 3))
            allergies = st.text_input("Allergies alimentaires (ex: gluten, lactose)", value=p.get("allergies") or "")

        submitted = st.form_submit_button("🚀 Calculer mon plan", use_container_width=True)

    if submitted:
        # Calcul BMI
        bmi = round(weight / (height / 100) ** 2, 2)

        # Calcul TDEE
        if gender == "Homme":
            bmr = 10 * weight + 6.25 * height - 5 * age + 5
        else:
            bmr = 10 * weight + 6.25 * height - 5 * age - 161
        activity_multiplier = 1.2 + (training_freq - 1) * 0.1
        tdee = round(bmr * activity_multiplier, 2)

        # Prédiction perte de poids
        weight_to_lose = round(weight - goal_weight, 2)
        profile_data = pd.DataFrame([{
            "age": age,
            "gender": 1 if gender == "Homme" else 0,
            "weight_kg": weight,
            "height_cm": height,
            "goal_weight_kg": goal_weight,
            "training_frequency": training_freq,
            "bmi": bmi,
            "tdee": tdee,
            "weight_to_lose": weight_to_lose
        }])
        weeks = round(model_wl.predict(scaler_wl.transform(profile_data))[0], 1)
        months = round(weeks / 4, 1)

        # Sauvegarder le profil
        st.session_state.user_profile = {
            "name": name, "age": age, "gender": gender,
            "weight": weight, "height": height,
            "goal_weight": goal_weight, "training_freq": training_freq,
            "allergies": allergies, "bmi": bmi, "tdee": tdee,
            "weeks": weeks, "months": months,
            "weight_to_lose": weight_to_lose
        }

        # Affichage résultats
        st.success(f"✅ Profil de {name} créé avec succès !")
        st.markdown("---")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("BMI", bmi)
        col2.metric("TDEE", f"{tdee} cal/jour")
        col3.metric("À perdre", f"{weight_to_lose} kg")
        col4.metric("Durée estimée", f"{weeks} semaines ({months} mois)")

        # Interprétation BMI
        if bmi < 18.5:
            st.info("⚠️ IMC : Insuffisance pondérale")
        elif bmi < 25:
            st.success("✅ IMC : Poids normal")
        elif bmi < 30:
            st.warning("⚠️ IMC : Surpoids")
        else:
            st.error("🚨 IMC : Obésité")

# ============================================================
# PAGE 2 — MA PROGRESSION
# ============================================================
elif page == "📈 Ma Progression":
    st.title("📈 Ma Progression")

    if st.session_state.user_profile is None:
        st.warning("⚠️ Remplis d'abord ton profil dans l'onglet 'Mon Profil' !")
        st.stop()

    profile = st.session_state.user_profile

    # Affichage résumé profil
    col1, col2, col3 = st.columns(3)
    col1.metric("Poids actuel", f"{profile['weight']} kg")
    col2.metric("Objectif", f"{profile['goal_weight']} kg")
    col3.metric("Durée estimée", f"{profile['weeks']} semaines")
    # Lien avec la nutrition
    if "food_logs" in st.session_state and isinstance(st.session_state.food_logs, dict):
        all_foods = []
        for repas in ["petit_dejeuner", "dejeuner", "diner"]:
            all_foods.extend(st.session_state.food_logs.get(repas, []))
        
        if all_foods:
            df_food = pd.DataFrame(all_foods)
            total_cal_consumed = df_food["calories"].sum()
            objectif_cal = int(profile['tdee'] - 500)
            deficit = round(objectif_cal - total_cal_consumed, 1)

            st.markdown("---")
            st.subheader("🍽️ Bilan calorique du jour")
            col1, col2, col3 = st.columns(3)
            col1.metric("Calories consommées", f"{total_cal_consumed} kcal")
            col2.metric("Objectif", f"{objectif_cal} kcal")
            col3.metric(
                "Déficit calorique",
                f"{deficit} kcal",
                delta=f"{deficit} kcal",
                delta_color="normal" if deficit > 0 else "inverse"
            )

    st.markdown("---")
    # Lien avec les exercices
    if "workout_logs" in st.session_state and st.session_state.workout_logs:
        df_workouts = pd.DataFrame(st.session_state.workout_logs)
        total_cal_burned = df_workouts["calories"].sum()

        st.markdown("---")
        st.subheader("🏋️ Activité physique du jour")
        col1, col2 = st.columns(2)
        col1.metric("Séances effectuées", f"{len(st.session_state.workout_logs)}")
        col2.metric("Calories brûlées (sport)", f"{total_cal_burned} kcal")

        # Bilan net
        if "food_logs" in st.session_state and isinstance(st.session_state.food_logs, dict):
            total_cal_consumed = sum(
                sum(log["calories"] for log in st.session_state.food_logs[repas])
                for repas in ["petit_dejeuner", "dejeuner", "diner"]
            )
            bilan_net = round(total_cal_burned - total_cal_consumed, 1)
            st.metric(
                "Bilan net (brûlées - consommées)",
                f"{bilan_net} kcal",
                delta_color="normal" if bilan_net > 0 else "inverse"
            )

    # Enregistrer un nouveau poids
    st.subheader("📝 Enregistrer mon poids aujourd'hui")
    col1, col2 = st.columns(2)
    with col1:
        new_weight = st.number_input("Mon poids aujourd'hui (kg)", 40.0, 200.0, profile['weight'])
    with col2:
        log_date = st.date_input("Date")

    if st.button("✅ Enregistrer", use_container_width=True):
        st.session_state.weight_logs.append({
            "date": str(log_date),
            "weight": new_weight
        })
        save_weight_log(st.session_state.user_id, str(log_date), new_weight)
        st.success(f"✅ Poids de {new_weight} kg enregistré pour le {log_date} !")
        st.rerun()

    st.markdown("---")

    # Courbe de progression
    st.subheader("📊 Courbe de progression")

    from datetime import datetime, timedelta
    import matplotlib.dates as mdates

    fig, ax = plt.subplots(figsize=(10, 5))

    if st.session_state.weight_logs:
        sorted_logs = sorted(
            st.session_state.weight_logs,
            key=lambda x: str(x['date'])
        )
        real_dates = [
            datetime.strptime(str(log['date']), "%Y-%m-%d")
            for log in sorted_logs
        ]
        real_weights = [log['weight'] for log in sorted_logs]

        # Courbe prédite ancrée à la première date réelle
        start_date = real_dates[0]
        pred_dates = [start_date + timedelta(weeks=w) for w in np.arange(0, profile['weeks'] + 1)]
        predicted_weights = [
            profile['weight'] - (profile['weight_to_lose'] / profile['weeks']) * w
            for w in np.arange(0, profile['weeks'] + 1)
        ]

        ax.plot(pred_dates, predicted_weights, "b--", label="Progression prédite", linewidth=2)
        ax.plot(real_dates, real_weights, "g-o", label="Progression réelle", linewidth=2)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m/%y'))
        fig.autofmt_xdate()
    else:
        weeks_range = np.arange(0, profile['weeks'] + 1)
        predicted_weights = [
            profile['weight'] - (profile['weight_to_lose'] / profile['weeks']) * w
            for w in weeks_range
        ]
        ax.plot(weeks_range, predicted_weights, "b--", label="Progression prédite", linewidth=2)
        ax.set_xlabel("Semaines")

    ax.axhline(y=profile['goal_weight'], color='r', linestyle=':', label=f"Objectif ({profile['goal_weight']} kg)")
    ax.set_ylabel("Poids (kg)")
    ax.set_title(f"Progression de {profile['name']} vers son objectif")
    ax.legend()
    ax.grid(True, alpha=0.3)

    st.pyplot(fig)

    if st.session_state.weight_logs:
        sorted_logs = sorted(st.session_state.weight_logs, key=lambda x: str(x['date']))
        last_weight = sorted_logs[-1]['weight']
        lost_so_far = round(profile['weight'] - last_weight, 1)
        remaining = round(last_weight - profile['goal_weight'], 1)
        progress_pct = round((lost_so_far / profile['weight_to_lose']) * 100, 1)

        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        col1.metric("Perdu jusqu'ici", f"{lost_so_far} kg")
        col2.metric("Reste à perdre", f"{remaining} kg")
        col3.metric("Objectif atteint", f"{progress_pct}%")

        if lost_so_far >= 5:
            st.markdown("---")
            st.info(f"🎉 Bravo ! Tu as perdu {lost_so_far} kg. Recalcule tes calories pour continuer à progresser avec ton nouveau poids.")
            if st.button("🔄 Mettre à jour ma progression", use_container_width=True):
                new_weight = last_weight
                age = profile['age']
                height = profile['height']
                gender = profile['gender']
                training_freq = profile['training_freq']
                goal_weight = profile['goal_weight']

                if gender == "Homme":
                    bmr = 10 * new_weight + 6.25 * height - 5 * age + 5
                else:
                    bmr = 10 * new_weight + 6.25 * height - 5 * age - 161
                activity_multiplier = 1.2 + (training_freq - 1) * 0.1
                new_tdee = round(bmr * activity_multiplier, 2)
                new_objectif_cal = int(new_tdee - 500)

                weight_to_lose = round(new_weight - goal_weight, 2)
                profile_data = pd.DataFrame([{
                    "age": age,
                    "gender": 1 if gender == "Homme" else 0,
                    "weight_kg": new_weight,
                    "height_cm": height,
                    "goal_weight_kg": goal_weight,
                    "training_frequency": training_freq,
                    "bmi": round(new_weight / (height / 100) ** 2, 2),
                    "tdee": new_tdee,
                    "weight_to_lose": weight_to_lose
                }])
                new_weeks = round(model_wl.predict(scaler_wl.transform(profile_data))[0], 1)
                new_months = round(new_weeks / 4, 1)

                st.session_state.user_profile.update({
                    "weight": new_weight,
                    "tdee": new_tdee,
                    "weeks": new_weeks,
                    "months": new_months,
                    "weight_to_lose": weight_to_lose,
                    "bmi": round(new_weight / (height / 100) ** 2, 2)
                })

                save_profile(st.session_state.user_id, {
                    **st.session_state.user_profile,
                    "weeks": float(new_weeks),
                    "months": float(new_months)
                })

                st.success(f"✅ Profil mis à jour ! Nouveau TDEE : **{new_tdee} kcal/jour** → Objectif : **{new_objectif_cal} kcal/jour**")
                st.rerun()

# ============================================================
# PAGE 3 — NUTRITION
# ============================================================
elif page == "🥗 Nutrition":
    st.title("🥗 Nutrition")

    if st.session_state.user_profile is None:
        st.warning("⚠️ Remplis d'abord ton profil dans l'onglet 'Mon Profil' !")
        st.stop()
    profile_to_save = {
    **st.session_state.user_profile,
    "weeks": float(st.session_state.user_profile["weeks"]),
    "months": float(st.session_state.user_profile["months"])
    }
    save_profile(st.session_state.user_id, profile_to_save)



    profile = st.session_state.user_profile
    objectif_cal = int(profile['tdee'] - 500)

    st.markdown(f"**TDEE de {profile['name']}** : {profile['tdee']} cal/jour")
    st.markdown(f"**Objectif calorique** : {objectif_cal} cal/jour")

    # Répartition calorique par repas
    st.markdown("### 🕐 Répartition calorique recommandée")
    col1, col2, col3 = st.columns(3)
    col1.metric("🌅 Petit déjeuner (25%)", f"{int(objectif_cal * 0.25)} kcal")
    col2.metric("☀️ Déjeuner (40%)", f"{int(objectif_cal * 0.40)} kcal")
    col3.metric("🌙 Dîner (35%)", f"{int(objectif_cal * 0.35)} kcal")

    st.markdown("---")
    st.subheader("📝 Mon journal alimentaire")

    if "food_logs" not in st.session_state:
        st.session_state.food_logs = {"petit_dejeuner": [], "dejeuner": [], "diner": []}

    col1, col2, col3 = st.columns(3)

    repas_config = {
        "petit_dejeuner": ("🌅 Petit déjeuner", col1, int(objectif_cal * 0.25)),
        "dejeuner": ("☀️ Déjeuner", col2, int(objectif_cal * 0.40)),
        "diner": ("🌙 Dîner", col3, int(objectif_cal * 0.35))
    }

    for repas_key, (repas_name, col, repas_objectif) in repas_config.items():
        with col:
            st.markdown(f"**{repas_name}**")
            st.caption(f"Objectif : {repas_objectif} kcal")

            food_name = st.text_input("Aliment", placeholder="ex: chicken...", key=f"food_{repas_key}")
            food_quantity = st.number_input("Quantité (g)", 0, 1000, 100, key=f"qty_{repas_key}")

            if st.button(f"➕ Ajouter", key=f"btn_{repas_key}", use_container_width=True):
                if food_name:
                    with st.spinner("Recherche..."):
                        result = search_food_usda(food_name, food_quantity)
                    if result:
                        st.session_state.food_logs[repas_key].append({
                            "aliment": result["name"],
                            "quantité (g)": food_quantity,
                            "calories": result["calories"],
                            "protéines (g)": result["proteines"],
                            "glucides (g)": result["glucides"],
                            "lipides (g)": result["lipides"]
                        })
                        save_food_log(st.session_state.user_id, repas_key, {
                            "aliment": result["name"],
                            "quantite": food_quantity,
                            "calories": result["calories"],
                            "proteines": result["proteines"],
                            "glucides": result["glucides"],
                            "lipides": result["lipides"]
                        })
                        st.success(f"✅ {result['calories']} kcal ajoutés !")
                    else:
                        st.error("❌ Non trouvé. Essaie en anglais.")

            if st.session_state.food_logs[repas_key]:
                for i, item in enumerate(st.session_state.food_logs[repas_key]):
                    c1, c2 = st.columns([5, 1])
                    c1.write(f"**{item['aliment']}** — {item['calories']} kcal")
                    if c2.button("🗑️", key=f"del_{repas_key}_{i}"):
                        delete_food_log(st.session_state.user_id, repas_key, item['aliment'])
                        st.session_state.food_logs[repas_key].pop(i)
                        st.rerun()
                total_repas = sum(log["calories"] for log in st.session_state.food_logs[repas_key])
                restant_repas = repas_objectif - total_repas
                st.metric("Total", f"{round(total_repas, 1)} kcal")
                st.metric("Restant", f"{round(restant_repas, 1)} kcal",
                         delta_color="normal" if restant_repas > 0 else "inverse")

    # Bilan total
    st.markdown("---")
    st.subheader("📊 Bilan de la journée")

    total_jour = sum(
        sum(log["calories"] for log in st.session_state.food_logs[repas])
        for repas in ["petit_dejeuner", "dejeuner", "diner"]
    )
    total_proteines = sum(
        sum(log["protéines (g)"] for log in st.session_state.food_logs[repas])
        for repas in ["petit_dejeuner", "dejeuner", "diner"]
    )
    restant_jour = objectif_cal - total_jour

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total calories", f"{round(total_jour, 1)} kcal")
    col2.metric("Objectif", f"{objectif_cal} kcal")
    col3.metric("Restant", f"{round(restant_jour, 1)} kcal",
                delta_color="normal" if restant_jour > 0 else "inverse")
    col4.metric("Protéines totales", f"{round(total_proteines, 1)}g")

    # Historique par date
    st.markdown("---")
    st.subheader("📅 Consulter un autre jour")
    import datetime
    hist_date = st.date_input("Choisir une date", value=datetime.date.today(), key="hist_food_date")
    if st.button("🔍 Voir ce jour", key="btn_hist_food"):
        hist_logs = load_food_logs_by_date(st.session_state.user_id, hist_date)
        if hist_logs:
            repas_labels_hist = {"petit_dejeuner": "🌅 Petit déjeuner", "dejeuner": "☀️ Déjeuner", "diner": "🌙 Dîner"}
            grouped = {}
            for row in hist_logs:
                grouped.setdefault(row["repas"], []).append(row)
            total_hist = 0
            for repas_key, items in grouped.items():
                st.markdown(f"**{repas_labels_hist.get(repas_key, repas_key)}**")
                for item in items:
                    st.write(f"- {item['aliment']} ({item['quantite_g']}g) — {item['calories']} kcal | P: {item['proteines']}g | G: {item['glucides']}g | L: {item['lipides']}g")
                    total_hist += item['calories']
            st.metric("Total calories ce jour", f"{round(total_hist, 1)} kcal")
        else:
            st.info(f"Aucun aliment enregistré le {hist_date.strftime('%d/%m/%Y')}.")

    # Générateur de recettes IA
    st.markdown("---")
    st.subheader("👨‍🍳 Recette générée par l'IA")

    repas_labels = {
        "petit_dejeuner": ("🌅 Petit déjeuner", int(objectif_cal * 0.25)),
        "dejeuner": ("☀️ Déjeuner", int(objectif_cal * 0.40)),
        "diner": ("🌙 Dîner", int(objectif_cal * 0.35))
    }

    col1, col2 = st.columns(2)
    with col1:
        repas_choix = st.selectbox(
            "Pour quel repas ?",
            list(repas_labels.keys()),
            format_func=lambda k: repas_labels[k][0]
        )
    with col2:
        cuisine_type = st.selectbox("Type de cuisine", ["Équilibrée", "Végétarienne", "Protéinée", "Légère"])

    ingredients = st.text_area(
        "Ingrédients disponibles (optionnel — laisse vide pour laisser l'IA choisir)",
        placeholder="ex: oeufs, tomates, fromage, poulet...",
        height=80
    )

    if st.button("🤖 Générer une recette", use_container_width=True):
        repas_nom, repas_cal = repas_labels[repas_choix]
        allergies_txt = profile.get("allergies") or "aucune"

        if ingredients.strip():
            ingredients_prompt = f"Utilise UNIQUEMENT ces ingrédients disponibles : {ingredients.strip()}. Tu peux supposer que sel, poivre et huile basique sont disponibles."
        else:
            ingredients_prompt = "Choisis librement les ingrédients qui correspondent au type de cuisine."

        prompt = f"""Tu es un nutritionniste et chef cuisinier. Génère une recette saine pour {repas_nom}.

Contraintes :
- Objectif calorique pour ce repas : ~{repas_cal} kcal
- Type de cuisine : {cuisine_type}
- Allergies à éviter absolument : {allergies_txt}
- {ingredients_prompt}

Structure ta réponse ainsi :
1. Nom de la recette
2. Ingrédients (avec quantités en grammes)
3. Préparation (étapes courtes)
4. Valeurs nutritionnelles estimées (calories, protéines, glucides, lipides)

Réponds en français, sois précis et appétissant."""

        with st.spinner("🤖 Génération de la recette..."):
            from groq import Groq
            client = Groq(api_key=os.getenv("GROQ_API_KEY"))
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=800
            )
            st.session_state["recette_generee"] = response.choices[0].message.content

    if "recette_generee" in st.session_state:
        st.markdown("---")
        st.markdown(st.session_state["recette_generee"])

# ============================================================
# PAGE 4 — EXERCICES
# ============================================================
elif page == "💪 Exercices":
    st.title("💪 Exercices")

    if st.session_state.user_profile is None:
        st.warning("⚠️ Remplis d'abord ton profil dans l'onglet 'Mon Profil' !")
        st.stop()

    profile = st.session_state.user_profile
    objectif_cal = int(profile['tdee'] - 500) 

    df_exercise = pd.read_sql("SELECT * FROM exercise_data", engine)

    st.markdown("---")
    st.subheader("🔥 Calories brûlées aujourd'hui")

    if "daily_exercises" not in st.session_state:
        st.session_state.daily_exercises = []

    tab1, tab2 = st.tabs(["📝 Entrer mes exercices", "🤖 Générer une séance IA"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            exercise_search = st.text_input("Exercice", placeholder="ex: running, cycling...")
            if exercise_search:
                matches = df_exercise[
                    df_exercise["activity"].str.contains(exercise_search, case=False, na=False)
                ]["activity"].head(5).tolist()
                exercise_choice = st.selectbox("Sélectionne l'exercice", matches) if matches else None
            else:
                exercise_choice = None
        with col2:
            exercise_duration = st.number_input("Durée (minutes)", 1, 180, 30)

        if st.button("➕ Ajouter cet exercice", use_container_width=True):
            if exercise_choice:
                row = df_exercise[df_exercise["activity"] == exercise_choice].iloc[0]
                weight_lbs = profile['weight'] * 2.205

                if weight_lbs <= 130:
                    cal_per_hour = row["calories_130lb"]
                elif weight_lbs <= 155:
                    ratio = (weight_lbs - 130) / 25
                    cal_per_hour = row["calories_130lb"] + ratio * (row["calories_155lb"] - row["calories_130lb"])
                elif weight_lbs <= 180:
                    ratio = (weight_lbs - 155) / 25
                    cal_per_hour = row["calories_155lb"] + ratio * (row["calories_180lb"] - row["calories_155lb"])
                elif weight_lbs <= 205:
                    ratio = (weight_lbs - 180) / 25
                    cal_per_hour = row["calories_180lb"] + ratio * (row["calories_205lb"] - row["calories_180lb"])
                else:
                    cal_per_hour = row["calories_205lb"]

                calories = round(cal_per_hour * exercise_duration / 60, 1)
                st.session_state.daily_exercises.append({
                    "exercice": exercise_choice,
                    "durée (min)": exercise_duration,
                    "calories": calories
                })
                st.success(f"✅ {exercise_choice} — {calories} kcal ajoutés !")

    with tab2:
        col1, col2, col3 = st.columns(3)
        with col1:
            ia_duration = st.selectbox("Durée", ["20 minutes", "30 minutes", "45 minutes", "1 heure"], key="ia_dur")
        with col2:
            ia_level = st.selectbox("Niveau", ["Débutant", "Intermédiaire", "Avancé"], key="ia_lvl")
        with col3:
            ia_type = st.selectbox("Type", ["Cardio", "Musculation", "Mixte"], key="ia_type")

        if st.button("🤖 Générer et calculer", use_container_width=True):
            from groq import Groq
            client = Groq(api_key=os.getenv("GROQ_API_KEY"))

            prompt = f"""Tu es un coach sportif. Génère une séance de {ia_duration} de type {ia_type} niveau {ia_level}.
Liste UNIQUEMENT les exercices sous ce format exact (rien d'autre) :
- nom_exercice_en_anglais: durée_en_minutes

Exemple:
- running: 15
- cycling: 10
- jumping jacks: 5

Réponds UNIQUEMENT avec la liste, pas d'explication."""

            with st.spinner("🤖 Génération de la séance..."):
                response = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=200
                )
                ia_response = response.choices[0].message.content

            total_ia_calories = 0
            exercises_added = []
            for line in ia_response.strip().split("\n"):
                if ":" in line:
                    parts = line.replace("-", "").strip().split(":")
                    if len(parts) == 2:
                        ex_name = parts[0].strip()
                        try:
                            ex_duration = int(parts[1].strip())
                        except:
                            ex_duration = 10

                        matches = df_exercise[
                            df_exercise["activity"].str.contains(ex_name, case=False, na=False)
                        ]
                        if not matches.empty:
                            row = matches.iloc[0]
                            weight_lbs = profile['weight'] * 2.205
                            if weight_lbs <= 130:
                                cal_per_hour = row["calories_130lb"]
                            elif weight_lbs <= 155:
                                ratio = (weight_lbs - 130) / 25
                                cal_per_hour = row["calories_130lb"] + ratio * (row["calories_155lb"] - row["calories_130lb"])
                            elif weight_lbs <= 180:
                                ratio = (weight_lbs - 155) / 25
                                cal_per_hour = row["calories_155lb"] + ratio * (row["calories_180lb"] - row["calories_155lb"])
                            elif weight_lbs <= 205:
                                ratio = (weight_lbs - 180) / 25
                                cal_per_hour = row["calories_180lb"] + ratio * (row["calories_205lb"] - row["calories_180lb"])
                            else:
                                cal_per_hour = row["calories_205lb"]
                            calories = round(cal_per_hour * ex_duration / 60, 1)
                        else:
                            calories = round(6 * profile['weight'] * ex_duration / 60, 1)

                        st.session_state.daily_exercises.append({
                            "exercice": ex_name,
                            "durée (min)": ex_duration,
                            "calories": calories
                        })
                        exercises_added.append(ex_name)
                        total_ia_calories += calories

            st.success(f"✅ Séance générée ! {len(exercises_added)} exercices ajoutés")

    if st.session_state.daily_exercises:
        st.markdown("---")
        df_daily = pd.DataFrame(st.session_state.daily_exercises)
        st.dataframe(df_daily, use_container_width=True)

        total_calories_day = round(df_daily["calories"].sum(), 1)
        col1, col2, col3 = st.columns(3)
        col1.metric("Total calories brûlées", f"{total_calories_day} kcal")
        col2.metric("TDEE", f"{profile['tdee']} kcal")
        deficit = round(profile['tdee'] - total_calories_day, 1)
        col3.metric("Reste à brûler", f"{deficit} kcal",
                   delta_color="normal" if deficit > 0 else "inverse")

        if st.button("🗑️ Réinitialiser", use_container_width=True):
            st.session_state.daily_exercises = []
            st.rerun()

    # Historique par date
    st.markdown("---")
    st.subheader("📅 Consulter un autre jour")
    import datetime
    hist_workout_date = st.date_input("Choisir une date", value=datetime.date.today(), key="hist_workout_date")
    if st.button("🔍 Voir ce jour", key="btn_hist_workout"):
        hist_workouts = load_workout_logs_by_date(st.session_state.user_id, hist_workout_date)
        if hist_workouts:
            total_cal = 0
            for w in hist_workouts:
                st.write(f"- **{w['type']}** ({w['niveau']}) — {w['duree']} → {w['calories']} kcal")
                total_cal += w['calories']
            st.metric("Total calories brûlées ce jour", f"{round(total_cal, 1)} kcal")
        else:
            st.info(f"Aucune séance enregistrée le {hist_workout_date.strftime('%d/%m/%Y')}.")

# ============================================================
# PAGE 5 — MON PROGRAMME
# ============================================================
elif page == "📅 Mon Programme":
    st.title("📅 Mon Programme")

    if st.session_state.user_profile is None:
        st.warning("⚠️ Remplis d'abord ton profil dans l'onglet 'Mon Profil' !")
        st.stop()

    profile = st.session_state.user_profile

    # Résumé du profil
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Objectif", f"-{profile['weight_to_lose']} kg")
    col2.metric("Durée estimée", f"{profile['weeks']} semaines")
    col3.metric("Sport", f"{profile['training_freq']}x/semaine")
    col4.metric("Calories/jour", f"{int(profile['tdee'] - 500)} kcal")

    st.markdown("---")

    # Génération du programme
    st.subheader("🗓️ Générer mon programme personnalisé")

    col1, col2 = st.columns(2)
    with col1:
        program_duration = st.selectbox("Durée du programme", ["4 semaines", "6 semaines", "8 semaines"])
    with col2:
        program_goal = st.selectbox("Objectif principal", ["Perte de poids", "Remise en forme", "Perte de poids + Muscle"])

    if st.button("🚀 Générer mon programme IA", use_container_width=True):
        prompt = f"""Tu es un coach sportif et nutritionniste expert. 
Génère un programme complet et détaillé de {program_duration} pour cet utilisateur.

Profil :
- Prénom : {profile['name']}
- Âge : {profile['age']} ans
- Poids actuel : {profile['weight']} kg
- Objectif : {profile['goal_weight']} kg (perdre {profile['weight_to_lose']} kg)
- Durée estimée par l'IA : {profile['weeks']} semaines
- Fréquence sport : {profile['training_freq']} séances/semaine
- Calories journalières recommandées : {int(profile['tdee'] - 500)} kcal
- Allergies : {profile['allergies'] if profile['allergies'] else 'aucune'}
- Objectif : {program_goal}

Structure le programme semaine par semaine avec :
1. Les séances de sport (jour, type, durée, exercices)
2. Les conseils nutritionnels (objectif calorique, répartition macros)
3. Un conseil motivation pour chaque semaine

Augmente progressivement l'intensité semaine après semaine.
Réponds en français, sois précis et motivant."""

        with st.spinner("🤖 Ton coach IA génère ton programme personnalisé..."):
            from groq import Groq
            client = Groq(api_key=os.getenv("GROQ_API_KEY"))
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2000
            )
            program = response.choices[0].message.content

        st.session_state.generated_program = program
        st.success("✅ Programme généré !")

    # Affichage du programme
    if "generated_program" in st.session_state:
        st.markdown("---")
        st.subheader("📋 Ton programme personnalisé")
        st.markdown(st.session_state.generated_program)

        st.markdown("---")

        # Récap activité
        if "workout_logs" in st.session_state and st.session_state.workout_logs:
            st.subheader("📊 Tes séances cette semaine")
            df_workouts = pd.DataFrame(st.session_state.workout_logs)
            st.dataframe(df_workouts, use_container_width=True)
            total_calories_sport = df_workouts["calories"].sum()
            st.metric("Total calories brûlées", f"{total_calories_sport} kcal")

        # Export PDF
        st.markdown("---")
        st.subheader("📥 Exporter mon programme")
        if st.button("📄 Télécharger en PDF", use_container_width=True):
            st.info("💡 Fonctionnalité PDF à venir — pour l'instant copie le texte ci-dessus !")
# ============================================================
# PAGE 6 — COACH IA
# ============================================================
elif page == "💬 Coach IA":
    st.title("💬 Coach IA")

    if st.session_state.user_profile is None:
        st.warning("⚠️ Remplis d'abord ton profil dans l'onglet 'Mon Profil' !")
        st.stop()

    profile = st.session_state.user_profile

    st.markdown(f"Bonjour **{profile['name']}** ! Je suis ton coach personnel. Pose-moi n'importe quelle question sur ta nutrition, tes entraînements ou ta progression. 💪")
    st.markdown("---")

    # Initialisation du RAG et de l'historique
    if "rag_chain" not in st.session_state:
        with st.spinner("🔄 Initialisation de ton coach personnalisé..."):
            from src.rag import create_rag_chain
            st.session_state.rag_chain = create_rag_chain(
                profile=profile,
                food_logs=st.session_state.food_logs,
                workout_logs=st.session_state.workout_logs,
                weight_logs=st.session_state.weight_logs
            )
        st.success("✅ Coach IA prêt !")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Affichage de l'historique
    for message in st.session_state.chat_history:
        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(message["content"])
        else:
            with st.chat_message("assistant"):
                st.markdown(message["content"])

    # Input utilisateur
    user_input = st.chat_input("Pose ta question à ton coach...")

    if user_input:
        # Afficher le message utilisateur
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Générer la réponse
        with st.chat_message("assistant"):
            with st.spinner("🤔 Ton coach réfléchit..."):
                from src.rag import ask_coach
                response = ask_coach(
                    st.session_state.rag_chain,
                    user_input,
                    profile
                )
            st.markdown(response)
            st.session_state.chat_history.append({"role": "assistant", "content": response})

    # Suggestions de questions
    st.markdown("---")
    st.markdown("**💡 Questions suggérées :**")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🥗 Que manger ce soir ?"):
            st.session_state.suggested_question = "Que devrais-je manger ce soir selon mon objectif et mes allergies ?"
    with col2:
        if st.button("💪 Quel exercice faire ?"):
            st.session_state.suggested_question = "Quel exercice me recommandes-tu aujourd'hui ?"
    with col3:
        if st.button("📈 Suis-je en bonne progression ?"):
            st.session_state.suggested_question = "Est-ce que je suis en bonne progression vers mon objectif ?"