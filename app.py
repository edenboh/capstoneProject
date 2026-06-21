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
def get_secret(key):
    try:
        return st.secrets[key]
    except:
        return os.getenv(key)
USDA_API_KEY = get_secret("USDA_API_KEY")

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

engine = create_engine(get_secret("DATABASE_URL"))

# Load models
model_calories = joblib.load("src/model/model_calories.pkl")
scaler_calories = joblib.load("src/scaler.pkl")
label_encoder = joblib.load("src/label_encoder.pkl")
model_wl = joblib.load("src/model/model_weight_loss.pkl")
scaler_wl = joblib.load("src/scaler_weight_loss.pkl")

# Page config
st.set_page_config(
    page_title="AI Health & Fitness Coach",
    page_icon="💪",
    layout="wide"
)

# Sidebar — Navigation
st.sidebar.title("💪 AI Health Coach")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigation", [
    "👤 My Profile",
    "📈 My Progress",
    "🥗 Nutrition",
    "💪 Exercises",
    "📅 My Program",
    "💬 AI Coach"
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
# LOGIN PAGE — if not connected
# ============================================================
if st.session_state.user_id is None:
    st.title("💪 AI Health & Fitness Coach")
    st.markdown("### Welcome! Log in to access your personal coach.")
    st.markdown("---")

    tab1, tab2 = st.tabs(["🔑 Login", "📝 Sign up"])

    with tab1:
        st.subheader("Login")
        email = st.text_input("Email", key="login_email")
        password = st.text_input("Password", type="password", key="login_password")

        if st.button("Log in", use_container_width=True):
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

                # Load data from PostgreSQL
                data = load_user_data(st.session_state.user_id)
                st.session_state.weight_logs = data["weight_logs"]
                st.session_state.workout_logs = data["workout_logs"]

                # Load food_logs by meal
                for log in data["food_logs"]:
                    repas = log["repas"]
                    if repas in st.session_state.food_logs:
                        st.session_state.food_logs[repas].append({
                            "food": log["aliment"],
                            "quantity (g)": log["quantite_g"],
                            "calories": log["calories"],
                            "protein (g)": log["proteines"],
                            "carbs (g)": log["glucides"],
                            "fat (g)": log["lipides"]
                        })

                st.success(f"✅ Welcome {user['name']}!")
                st.rerun()
            else:
                st.error("❌ Invalid email or password!")

    with tab2:
        st.subheader("Create an account")
        new_name = st.text_input("First name", key="reg_name")
        new_email = st.text_input("Email", key="reg_email")
        new_password = st.text_input("Password", type="password", key="reg_password")
        confirm_password = st.text_input("Confirm password", type="password", key="reg_confirm")

        if st.button("Create my account", use_container_width=True):
            if new_password != confirm_password:
                st.error("❌ Passwords do not match!")
            elif len(new_password) < 6:
                st.error("❌ Password must be at least 6 characters!")
            else:
                user_id, message = register_user(new_email, new_password, new_name)
                if user_id:
                    st.success(message)
                    st.info("You can now log in!")
                else:
                    st.error(message)

    st.stop()

# Logout button in sidebar
st.sidebar.markdown("---")
if st.sidebar.button("🚪 Log out"):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()

# ============================================================
# PAGE 1 — MY PROFILE
# ============================================================
if page == "👤 My Profile":
    st.title("👤 My Profile")
    st.markdown("Fill in your information to get personalized predictions.")

    p = st.session_state.user_profile or {}

    with st.form("profile_form"):
        col1, col2 = st.columns(2)

        with col1:
            name = st.text_input("First name", value=p.get("name", ""))
            age = st.slider("Age", 18, 80, int(p.get("age") or 30))
            gender = st.selectbox("Gender", ["Female", "Male"], index=0 if p.get("gender", "Female") == "Female" else 1)
            weight = st.number_input("Current weight (kg)", 40.0, 200.0, float(p.get("weight") or 70.0))

        with col2:
            height = st.number_input("Height (cm)", 140.0, 220.0, float(p.get("height") or 165.0))
            goal_weight = st.number_input("Goal weight (kg)", 40.0, 200.0, float(p.get("goal_weight") or 65.0))
            training_freq = st.slider("Workout sessions per week", 1, 7, int(p.get("training_freq") or 3))
            allergies = st.text_input("Food allergies (e.g.: gluten, lactose)", value=p.get("allergies") or "")

        submitted = st.form_submit_button("🚀 Calculate my plan", use_container_width=True)

    if submitted:
        # BMI calculation
        bmi = round(weight / (height / 100) ** 2, 2)

        # TDEE calculation
        if gender == "Male":
            bmr = 10 * weight + 6.25 * height - 5 * age + 5
        else:
            bmr = 10 * weight + 6.25 * height - 5 * age - 161
        activity_multiplier = 1.2 + (training_freq - 1) * 0.1
        tdee = round(bmr * activity_multiplier, 2)

        # Weight loss prediction
        weight_to_lose = round(weight - goal_weight, 2)
        profile_data = pd.DataFrame([{
            "age": age,
            "gender": 1 if gender == "Male" else 0,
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

        # Save profile
        st.session_state.user_profile = {
            "name": name, "age": age, "gender": gender,
            "weight": weight, "height": height,
            "goal_weight": goal_weight, "training_freq": training_freq,
            "allergies": allergies, "bmi": bmi, "tdee": tdee,
            "weeks": weeks, "months": months,
            "weight_to_lose": weight_to_lose
        }

        # Display results
        st.success(f"✅ Profile for {name} created successfully!")
        st.markdown("---")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("BMI", bmi)
        col2.metric("TDEE", f"{tdee} cal/day")
        col3.metric("To lose", f"{weight_to_lose} kg")
        col4.metric("Estimated duration", f"{weeks} weeks ({months} months)")

        # BMI interpretation
        if bmi < 18.5:
            st.info("⚠️ BMI: Underweight")
        elif bmi < 25:
            st.success("✅ BMI: Normal weight")
        elif bmi < 30:
            st.warning("⚠️ BMI: Overweight")
        else:
            st.error("🚨 BMI: Obesity")

# ============================================================
# PAGE 2 — MY PROGRESS
# ============================================================
elif page == "📈 My Progress":
    st.title("📈 My Progress")

    if st.session_state.user_profile is None:
        st.warning("⚠️ Please fill in your profile in the 'My Profile' tab first!")
        st.stop()

    profile = st.session_state.user_profile

    # Profile summary
    col1, col2, col3 = st.columns(3)
    col1.metric("Current weight", f"{profile['weight']} kg")
    col2.metric("Goal", f"{profile['goal_weight']} kg")
    col3.metric("Estimated duration", f"{profile['weeks']} weeks")

    # Link with nutrition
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
            st.subheader("🍽️ Daily Calorie Summary")
            col1, col2, col3 = st.columns(3)
            col1.metric("Calories consumed", f"{total_cal_consumed} kcal")
            col2.metric("Goal", f"{objectif_cal} kcal")
            col3.metric(
                "Calorie deficit",
                f"{deficit} kcal",
                delta=f"{deficit} kcal",
                delta_color="normal" if deficit > 0 else "inverse"
            )

    st.markdown("---")
    # Link with exercises
    if "workout_logs" in st.session_state and st.session_state.workout_logs:
        df_workouts = pd.DataFrame(st.session_state.workout_logs)
        total_cal_burned = df_workouts["calories"].sum()

        st.markdown("---")
        st.subheader("🏋️ Today's Physical Activity")
        col1, col2 = st.columns(2)
        col1.metric("Sessions completed", f"{len(st.session_state.workout_logs)}")
        col2.metric("Calories burned (exercise)", f"{total_cal_burned} kcal")

        # Net balance
        if "food_logs" in st.session_state and isinstance(st.session_state.food_logs, dict):
            total_cal_consumed = sum(
                sum(log["calories"] for log in st.session_state.food_logs[repas])
                for repas in ["petit_dejeuner", "dejeuner", "diner"]
            )
            bilan_net = round(total_cal_burned - total_cal_consumed, 1)
            st.metric(
                "Net balance (burned - consumed)",
                f"{bilan_net} kcal",
                delta_color="normal" if bilan_net > 0 else "inverse"
            )

    # Log a new weight
    st.subheader("📝 Log my weight today")
    col1, col2 = st.columns(2)
    with col1:
        new_weight = st.number_input("My weight today (kg)", 40.0, 200.0, profile['weight'])
    with col2:
        log_date = st.date_input("Date")

    if st.button("✅ Save", use_container_width=True):
        st.session_state.weight_logs.append({
            "date": str(log_date),
            "weight": new_weight
        })
        save_weight_log(st.session_state.user_id, str(log_date), new_weight)
        st.success(f"✅ Weight of {new_weight} kg saved for {log_date}!")
        st.rerun()

    st.markdown("---")

    # Progress chart
    st.subheader("📊 Progress Chart")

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

        # Predicted curve anchored to first real date
        start_date = real_dates[0]
        pred_dates = [start_date + timedelta(weeks=w) for w in np.arange(0, profile['weeks'] + 1)]
        predicted_weights = [
            profile['weight'] - (profile['weight_to_lose'] / profile['weeks']) * w
            for w in np.arange(0, profile['weeks'] + 1)
        ]

        ax.plot(pred_dates, predicted_weights, "b--", label="Predicted progress", linewidth=2)
        ax.plot(real_dates, real_weights, "g-o", label="Actual progress", linewidth=2)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d/%y'))
        fig.autofmt_xdate()
    else:
        weeks_range = np.arange(0, profile['weeks'] + 1)
        predicted_weights = [
            profile['weight'] - (profile['weight_to_lose'] / profile['weeks']) * w
            for w in weeks_range
        ]
        ax.plot(weeks_range, predicted_weights, "b--", label="Predicted progress", linewidth=2)
        ax.set_xlabel("Weeks")

    ax.axhline(y=profile['goal_weight'], color='r', linestyle=':', label=f"Goal ({profile['goal_weight']} kg)")
    ax.set_ylabel("Weight (kg)")
    ax.set_title(f"{profile['name']}'s progress toward goal")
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
        col1.metric("Lost so far", f"{lost_so_far} kg")
        col2.metric("Left to lose", f"{remaining} kg")
        col3.metric("Goal reached", f"{progress_pct}%")

        if lost_so_far >= 5:
            st.markdown("---")
            st.info(f"🎉 Great job! You've lost {lost_so_far} kg. Recalculate your calories to keep progressing with your new weight.")
            if st.button("🔄 Update my progress", use_container_width=True):
                new_weight = last_weight
                age = profile['age']
                height = profile['height']
                gender = profile['gender']
                training_freq = profile['training_freq']
                goal_weight = profile['goal_weight']

                if gender == "Male":
                    bmr = 10 * new_weight + 6.25 * height - 5 * age + 5
                else:
                    bmr = 10 * new_weight + 6.25 * height - 5 * age - 161
                activity_multiplier = 1.2 + (training_freq - 1) * 0.1
                new_tdee = round(bmr * activity_multiplier, 2)
                new_objectif_cal = int(new_tdee - 500)

                weight_to_lose = round(new_weight - goal_weight, 2)
                profile_data = pd.DataFrame([{
                    "age": age,
                    "gender": 1 if gender == "Male" else 0,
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

                st.success(f"✅ Profile updated! New TDEE: **{new_tdee} kcal/day** → Goal: **{new_objectif_cal} kcal/day**")
                st.rerun()

# ============================================================
# PAGE 3 — NUTRITION
# ============================================================
elif page == "🥗 Nutrition":
    st.title("🥗 Nutrition")

    if st.session_state.user_profile is None:
        st.warning("⚠️ Please fill in your profile in the 'My Profile' tab first!")
        st.stop()
    profile_to_save = {
    **st.session_state.user_profile,
    "weeks": float(st.session_state.user_profile["weeks"]),
    "months": float(st.session_state.user_profile["months"])
    }
    save_profile(st.session_state.user_id, profile_to_save)

    profile = st.session_state.user_profile
    objectif_cal = int(profile['tdee'] - 500)

    st.markdown(f"**{profile['name']}'s TDEE**: {profile['tdee']} cal/day")
    st.markdown(f"**Calorie goal**: {objectif_cal} cal/day")

    # Calorie distribution by meal
    st.markdown("### 🕐 Recommended calorie distribution")
    col1, col2, col3 = st.columns(3)
    col1.metric("🌅 Breakfast (25%)", f"{int(objectif_cal * 0.25)} kcal")
    col2.metric("☀️ Lunch (40%)", f"{int(objectif_cal * 0.40)} kcal")
    col3.metric("🌙 Dinner (35%)", f"{int(objectif_cal * 0.35)} kcal")

    st.markdown("---")
    st.subheader("📝 My food journal")

    if "food_logs" not in st.session_state:
        st.session_state.food_logs = {"petit_dejeuner": [], "dejeuner": [], "diner": []}

    col1, col2, col3 = st.columns(3)

    repas_config = {
        "petit_dejeuner": ("🌅 Breakfast", col1, int(objectif_cal * 0.25)),
        "dejeuner": ("☀️ Lunch", col2, int(objectif_cal * 0.40)),
        "diner": ("🌙 Dinner", col3, int(objectif_cal * 0.35))
    }

    for repas_key, (repas_name, col, repas_objectif) in repas_config.items():
        with col:
            st.markdown(f"**{repas_name}**")
            st.caption(f"Goal: {repas_objectif} kcal")

            food_name = st.text_input("Food", placeholder="e.g.: chicken, rice...", key=f"food_{repas_key}")
            food_quantity = st.number_input("Quantity (g)", 0, 1000, 100, key=f"qty_{repas_key}")

            if st.button(f"➕ Add", key=f"btn_{repas_key}", use_container_width=True):
                if food_name:
                    with st.spinner("Searching..."):
                        result = search_food_usda(food_name, food_quantity)
                    if result:
                        st.session_state.food_logs[repas_key].append({
                            "food": result["name"],
                            "quantity (g)": food_quantity,
                            "calories": result["calories"],
                            "protein (g)": result["proteines"],
                            "carbs (g)": result["glucides"],
                            "fat (g)": result["lipides"]
                        })
                        save_food_log(st.session_state.user_id, repas_key, {
                            "aliment": result["name"],
                            "quantite": food_quantity,
                            "calories": result["calories"],
                            "proteines": result["proteines"],
                            "glucides": result["glucides"],
                            "lipides": result["lipides"]
                        })
                        st.success(f"✅ {result['calories']} kcal added!")
                    else:
                        st.error("❌ Not found. Try searching in English.")

            if st.session_state.food_logs[repas_key]:
                for i, item in enumerate(st.session_state.food_logs[repas_key]):
                    c1, c2 = st.columns([5, 1])
                    c1.write(f"**{item['food']}** — {item['calories']} kcal")
                    if c2.button("🗑️", key=f"del_{repas_key}_{i}"):
                        delete_food_log(st.session_state.user_id, repas_key, item['food'])
                        st.session_state.food_logs[repas_key].pop(i)
                        st.rerun()
                total_repas = sum(log["calories"] for log in st.session_state.food_logs[repas_key])
                restant_repas = repas_objectif - total_repas
                st.metric("Total", f"{round(total_repas, 1)} kcal")
                st.metric("Remaining", f"{round(restant_repas, 1)} kcal",
                         delta_color="normal" if restant_repas > 0 else "inverse")

    # Daily summary
    st.markdown("---")
    st.subheader("📊 Daily summary")

    total_jour = sum(
        sum(log["calories"] for log in st.session_state.food_logs[repas])
        for repas in ["petit_dejeuner", "dejeuner", "diner"]
    )
    total_proteines = sum(
        sum(log["protein (g)"] for log in st.session_state.food_logs[repas])
        for repas in ["petit_dejeuner", "dejeuner", "diner"]
    )
    restant_jour = objectif_cal - total_jour

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total calories", f"{round(total_jour, 1)} kcal")
    col2.metric("Goal", f"{objectif_cal} kcal")
    col3.metric("Remaining", f"{round(restant_jour, 1)} kcal",
                delta_color="normal" if restant_jour > 0 else "inverse")
    col4.metric("Total protein", f"{round(total_proteines, 1)}g")

    # History by date
    st.markdown("---")
    st.subheader("📅 View another day")
    import datetime
    hist_date = st.date_input("Choose a date", value=datetime.date.today(), key="hist_food_date")
    if st.button("🔍 View this day", key="btn_hist_food"):
        hist_logs = load_food_logs_by_date(st.session_state.user_id, hist_date)
        if hist_logs:
            repas_labels_hist = {"petit_dejeuner": "🌅 Breakfast", "dejeuner": "☀️ Lunch", "diner": "🌙 Dinner"}
            grouped = {}
            for row in hist_logs:
                grouped.setdefault(row["repas"], []).append(row)
            total_hist = 0
            for repas_key, items in grouped.items():
                st.markdown(f"**{repas_labels_hist.get(repas_key, repas_key)}**")
                for item in items:
                    st.write(f"- {item['aliment']} ({item['quantite_g']}g) — {item['calories']} kcal | P: {item['proteines']}g | C: {item['glucides']}g | F: {item['lipides']}g")
                    total_hist += item['calories']
            st.metric("Total calories this day", f"{round(total_hist, 1)} kcal")
        else:
            st.info(f"No food logged on {hist_date.strftime('%m/%d/%Y')}.")

    # AI Recipe Generator
    st.markdown("---")
    st.subheader("👨‍🍳 AI-Generated Recipe")

    repas_labels = {
        "petit_dejeuner": ("🌅 Breakfast", int(objectif_cal * 0.25)),
        "dejeuner": ("☀️ Lunch", int(objectif_cal * 0.40)),
        "diner": ("🌙 Dinner", int(objectif_cal * 0.35))
    }

    col1, col2 = st.columns(2)
    with col1:
        repas_choix = st.selectbox(
            "For which meal?",
            list(repas_labels.keys()),
            format_func=lambda k: repas_labels[k][0]
        )
    with col2:
        cuisine_type = st.selectbox("Cuisine type", ["Balanced", "Vegetarian", "High-protein", "Light"])

    ingredients = st.text_area(
        "Available ingredients (optional — leave empty to let AI choose)",
        placeholder="e.g.: eggs, tomatoes, cheese, chicken...",
        height=80
    )

    if st.button("🤖 Generate a recipe", use_container_width=True):
        repas_nom, repas_cal = repas_labels[repas_choix]
        allergies_txt = profile.get("allergies") or "none"

        if ingredients.strip():
            ingredients_prompt = f"Use ONLY these available ingredients: {ingredients.strip()}. You may assume salt, pepper, and basic oil are available."
        else:
            ingredients_prompt = "Freely choose ingredients that match the cuisine type."

        prompt = f"""You are a nutritionist and chef. Generate a healthy recipe for {repas_nom}.

Constraints:
- Calorie goal for this meal: ~{repas_cal} kcal
- Cuisine type: {cuisine_type}
- Allergies to strictly avoid: {allergies_txt}
- {ingredients_prompt}

Structure your response as follows:
1. Recipe name
2. Ingredients (with quantities in grams)
3. Preparation (short steps)
4. Estimated nutritional values (calories, protein, carbs, fat)

Respond in English, be precise and appetizing."""

        with st.spinner("🤖 Generating recipe..."):
            from groq import Groq
            client = Groq(api_key=get_secret("GROQ_API_KEY"))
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
# PAGE 4 — EXERCISES
# ============================================================
elif page == "💪 Exercises":
    st.title("💪 Exercises")

    if st.session_state.user_profile is None:
        st.warning("⚠️ Please fill in your profile in the 'My Profile' tab first!")
        st.stop()

    profile = st.session_state.user_profile
    objectif_cal = int(profile['tdee'] - 500)

    df_exercise = pd.read_sql("SELECT * FROM exercise_data", engine)

    st.markdown("---")
    st.subheader("🔥 Calories burned today")

    if "daily_exercises" not in st.session_state:
        st.session_state.daily_exercises = []

    tab1, tab2 = st.tabs(["📝 Log my exercises", "🤖 AI-Generated Workout"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            exercise_search = st.text_input("Exercise", placeholder="e.g.: running, cycling...")
            if exercise_search:
                matches = df_exercise[
                    df_exercise["activity"].str.contains(exercise_search, case=False, na=False)
                ]["activity"].head(5).tolist()
                exercise_choice = st.selectbox("Select exercise", matches) if matches else None
            else:
                exercise_choice = None
        with col2:
            exercise_duration = st.number_input("Duration (minutes)", 1, 180, 30)

        if st.button("➕ Add this exercise", use_container_width=True):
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
                    "exercise": exercise_choice,
                    "duration (min)": exercise_duration,
                    "calories": calories
                })
                st.success(f"✅ {exercise_choice} — {calories} kcal added!")

    with tab2:
        col1, col2, col3 = st.columns(3)
        with col1:
            ia_duration = st.selectbox("Duration", ["20 minutes", "30 minutes", "45 minutes", "1 hour"], key="ia_dur")
        with col2:
            ia_level = st.selectbox("Level", ["Beginner", "Intermediate", "Advanced"], key="ia_lvl")
        with col3:
            ia_type = st.selectbox("Type", ["Cardio", "Strength", "Mixed"], key="ia_type")

        if st.button("🤖 Generate and calculate", use_container_width=True):
            from groq import Groq
            client = Groq(api_key=get_secret("GROQ_API_KEY"))

            prompt = f"""You are a fitness coach. Generate a {ia_duration} workout of type {ia_type} at {ia_level} level.
List ONLY the exercises in this exact format (nothing else):
- exercise_name_in_english: duration_in_minutes

Example:
- running: 15
- cycling: 10
- jumping jacks: 5

Respond ONLY with the list, no explanation."""

            with st.spinner("🤖 Generating workout..."):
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
                            "exercise": ex_name,
                            "duration (min)": ex_duration,
                            "calories": calories
                        })
                        exercises_added.append(ex_name)
                        total_ia_calories += calories

            st.success(f"✅ Workout generated! {len(exercises_added)} exercises added")

    if st.session_state.daily_exercises:
        st.markdown("---")
        df_daily = pd.DataFrame(st.session_state.daily_exercises)
        st.dataframe(df_daily, use_container_width=True)

        total_calories_day = round(df_daily["calories"].sum(), 1)
        col1, col2, col3 = st.columns(3)
        col1.metric("Total calories burned", f"{total_calories_day} kcal")
        col2.metric("TDEE", f"{profile['tdee']} kcal")
        deficit = round(profile['tdee'] - total_calories_day, 1)
        col3.metric("Still to burn", f"{deficit} kcal",
                   delta_color="normal" if deficit > 0 else "inverse")

        if st.button("🗑️ Reset", use_container_width=True):
            st.session_state.daily_exercises = []
            st.rerun()

    # History by date
    st.markdown("---")
    st.subheader("📅 View another day")
    import datetime
    hist_workout_date = st.date_input("Choose a date", value=datetime.date.today(), key="hist_workout_date")
    if st.button("🔍 View this day", key="btn_hist_workout"):
        hist_workouts = load_workout_logs_by_date(st.session_state.user_id, hist_workout_date)
        if hist_workouts:
            total_cal = 0
            for w in hist_workouts:
                st.write(f"- **{w['type']}** ({w['niveau']}) — {w['duree']} → {w['calories']} kcal")
                total_cal += w['calories']
            st.metric("Total calories burned this day", f"{round(total_cal, 1)} kcal")
        else:
            st.info(f"No workout logged on {hist_workout_date.strftime('%m/%d/%Y')}.")

# ============================================================
# PAGE 5 — MY PROGRAM
# ============================================================
elif page == "📅 My Program":
    st.title("📅 My Program")

    if st.session_state.user_profile is None:
        st.warning("⚠️ Please fill in your profile in the 'My Profile' tab first!")
        st.stop()

    profile = st.session_state.user_profile

    # Profile summary
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Goal", f"-{profile['weight_to_lose']} kg")
    col2.metric("Estimated duration", f"{profile['weeks']} weeks")
    col3.metric("Workouts", f"{profile['training_freq']}x/week")
    col4.metric("Calories/day", f"{int(profile['tdee'] - 500)} kcal")

    st.markdown("---")

    # Program generation
    st.subheader("🗓️ Generate my personalized program")

    col1, col2 = st.columns(2)
    with col1:
        program_duration = st.selectbox("Program duration", ["4 weeks", "6 weeks", "8 weeks"])
    with col2:
        program_goal = st.selectbox("Main goal", ["Weight loss", "Get fit", "Weight loss + Muscle"])

    if st.button("🚀 Generate my AI program", use_container_width=True):
        prompt = f"""You are an expert fitness coach and nutritionist.
Generate a complete and detailed {program_duration} program for this user.

Profile:
- Name: {profile['name']}
- Age: {profile['age']} years old
- Current weight: {profile['weight']} kg
- Goal: {profile['goal_weight']} kg (lose {profile['weight_to_lose']} kg)
- Estimated duration by AI: {profile['weeks']} weeks
- Workout frequency: {profile['training_freq']} sessions/week
- Recommended daily calories: {int(profile['tdee'] - 500)} kcal
- Allergies: {profile['allergies'] if profile['allergies'] else 'none'}
- Goal: {program_goal}

Structure the program week by week with:
1. Workout sessions (day, type, duration, exercises)
2. Nutrition tips (calorie goal, macro breakdown)
3. A motivation tip for each week

Progressively increase intensity week after week.
Respond in English, be precise and motivating."""

        with st.spinner("🤖 Your AI coach is generating your personalized program..."):
            from groq import Groq
            client = Groq(api_key=get_secret("GROQ_API_KEY"))
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2000
            )
            program = response.choices[0].message.content

        st.session_state.generated_program = program
        st.success("✅ Program generated!")

    # Display program
    if "generated_program" in st.session_state:
        st.markdown("---")
        st.subheader("📋 Your personalized program")
        st.markdown(st.session_state.generated_program)

        st.markdown("---")

        # Activity recap
        if "workout_logs" in st.session_state and st.session_state.workout_logs:
            st.subheader("📊 Your workouts this week")
            df_workouts = pd.DataFrame(st.session_state.workout_logs)
            st.dataframe(df_workouts, use_container_width=True)
            total_calories_sport = df_workouts["calories"].sum()
            st.metric("Total calories burned", f"{total_calories_sport} kcal")

        # PDF export
        st.markdown("---")
        st.subheader("📥 Export my program")
        if st.button("📄 Download as PDF", use_container_width=True):
            st.info("💡 PDF feature coming soon — copy the text above for now!")

# ============================================================
# PAGE 6 — AI COACH
# ============================================================
elif page == "💬 AI Coach":
    st.title("💬 AI Coach")

    if st.session_state.user_profile is None:
        st.warning("⚠️ Please fill in your profile in the 'My Profile' tab first!")
        st.stop()

    profile = st.session_state.user_profile

    st.markdown(f"Hello **{profile['name']}**! I'm your personal coach. Ask me anything about your nutrition, workouts, or progress. 💪")
    st.markdown("---")

    # RAG and history initialization
    if "rag_chain" not in st.session_state:
        with st.spinner("🔄 Setting up your personalized coach..."):
            from src.rag import create_rag_chain
            st.session_state.rag_chain = create_rag_chain(
                profile=profile,
                food_logs=st.session_state.food_logs,
                workout_logs=st.session_state.workout_logs,
                weight_logs=st.session_state.weight_logs
            )
        st.success("✅ AI Coach ready!")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display chat history
    for message in st.session_state.chat_history:
        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(message["content"])
        else:
            with st.chat_message("assistant"):
                st.markdown(message["content"])

    # User input
    user_input = st.chat_input("Ask your coach a question...")

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("🤔 Your coach is thinking..."):
                from src.rag import ask_coach
                response = ask_coach(
                    st.session_state.rag_chain,
                    user_input,
                    profile
                )
            st.markdown(response)
            st.session_state.chat_history.append({"role": "assistant", "content": response})

    # Suggested questions
    st.markdown("---")
    st.markdown("**💡 Suggested questions:**")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🥗 What to eat tonight?"):
            st.session_state.suggested_question = "What should I eat tonight based on my goal and allergies?"
    with col2:
        if st.button("💪 What exercise to do?"):
            st.session_state.suggested_question = "What exercise do you recommend for me today?"
    with col3:
        if st.button("📈 Am I on track?"):
            st.session_state.suggested_question = "Am I on track toward my weight loss goal?"
