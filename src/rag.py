from langchain_groq import ChatGroq
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from sentence_transformers import SentenceTransformer
from typing import List
import os
def get_secret(key):
    try:
        import streamlit as st
        return st.secrets[key]
    except Exception:
        return os.getenv(key)
class _STEmbeddings(Embeddings):
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.model.encode(text).tolist()

def build_user_context(profile, food_logs, workout_logs, weight_logs):
    context = f"""
USER PROFILE:
- Name: {profile.get('name', 'User')}
- Age: {profile.get('age')} years old
- Gender: {profile.get('gender')}
- Current weight: {profile.get('weight')} kg
- Goal: {profile.get('goal_weight')} kg
- To lose: {profile.get('weight_to_lose')} kg
- Estimated duration: {profile.get('weeks')} weeks
- Workout frequency: {profile.get('training_freq')} sessions/week
- Allergies: {profile.get('allergies') or 'none'}
- BMI: {profile.get('bmi')}
- TDEE: {profile.get('tdee')} cal/day
- Calorie goal: {int(profile.get('tdee', 2000) - 500)} cal/day
- Protein goal: {round(profile.get('weight', 70) * 1.6, 0)}g per day

NUTRITION TIPS:
- Prioritize lean proteins (chicken, fish, legumes)
- Avoid simple sugars, prefer complex carbs
- Drink 2-3L of water per day
- Healthy fats are important (avocado, nuts, olive oil)

FITNESS TIPS:
- Combining cardio and strength training is optimal
- HIIT burns more calories in less time
- Sleeping 7-8h supports recovery
"""
    if food_logs and isinstance(food_logs, dict):
        all_foods = []
        for repas in ["petit_dejeuner", "dejeuner", "diner"]:
            for log in food_logs.get(repas, []):
                food_key = log.get('food') or log.get('aliment', '')
                all_foods.append(f"{food_key} ({log['calories']} kcal)")
        if all_foods:
            context += f"\nTODAY'S FOOD LOG:\n" + "\n".join(all_foods)
            total = sum(log['calories'] for repas in ["petit_dejeuner", "dejeuner", "diner"] for log in food_logs.get(repas, []))
            context += f"\nTotal consumed: {round(total, 1)} kcal"

    if workout_logs:
        context += f"\nWORKOUTS COMPLETED:\n"
        for w in workout_logs[-3:]:
            context += f"- {w.get('type', '')} {w.get('niveau', '')} → {w.get('calories', 0)} kcal\n"

    if weight_logs:
        context += f"\nWEIGHT PROGRESS:\n"
        for log in weight_logs[-3:]:
            context += f"- {log.get('date', '')}: {log.get('weight', '')} kg\n"

    return context

def create_rag_chain(profile, food_logs, workout_logs, weight_logs):
    user_context = build_user_context(profile, food_logs, workout_logs, weight_logs)
    documents = [Document(page_content=user_context)]
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = splitter.split_documents(documents)
    embeddings = _STEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(splits, embeddings)
    llm = ChatGroq(api_key=get_secret("GROQ_API_KEY"), model="llama-3.3-70b-versatile", temperature=0.7)
    return {"vectorstore": vectorstore, "llm": llm, "history": []}

def ask_coach(chain, question, profile):
    vectorstore = chain["vectorstore"]
    llm = chain["llm"]
    history = chain["history"]
    
    # Récupérer le contexte pertinent
    docs = vectorstore.similarity_search(question, k=3)
    context = "\n".join([d.page_content for d in docs])
    
    messages = [
        HumanMessage(content=f"""You are an expert and supportive fitness and nutrition coach integrated into a health app.

ABSOLUTE RULE: You ONLY answer questions related to nutrition, food recipes, ingredients, sport, physical activity, weight loss, physical health, and fitness/wellness motivation.
If the question is not related to these topics, respond ONLY with: "I'm your health and fitness coach — I can only answer questions about nutrition, exercise, and motivation. Feel free to ask me anything in those areas!"
No exceptions, even if the user insists or rephrases.

You are talking to {profile.get('name')} who wants to lose {profile.get('weight_to_lose')} kg.
Respond in English, in a personalized and motivating way.

Profile context:
{context}

Conversation history:
{chr(10).join([f"{'User' if isinstance(m, HumanMessage) else 'Coach'}: {m.content}" for m in history[-4:]])}

Question: {question}""")
    ]
    
    response = llm.invoke(messages)
    
    # Mettre à jour l'historique
    chain["history"].append(HumanMessage(content=question))
    chain["history"].append(AIMessage(content=response.content))
    
    return response.content