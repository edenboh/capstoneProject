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

class _STEmbeddings(Embeddings):
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.model.encode(text).tolist()

def build_user_context(profile, food_logs, workout_logs, weight_logs):
    context = f"""
PROFIL UTILISATEUR :
- Prénom : {profile.get('name', 'Utilisateur')}
- Âge : {profile.get('age')} ans
- Genre : {profile.get('gender')}
- Poids actuel : {profile.get('weight')} kg
- Objectif : {profile.get('goal_weight')} kg
- À perdre : {profile.get('weight_to_lose')} kg
- Durée estimée : {profile.get('weeks')} semaines
- Fréquence sport : {profile.get('training_freq')} séances/semaine
- Allergies : {profile.get('allergies') or 'aucune'}
- BMI : {profile.get('bmi')}
- TDEE : {profile.get('tdee')} cal/jour
- Objectif calorique : {int(profile.get('tdee', 2000) - 500)} cal/jour
- Objectif protéines : {round(profile.get('weight', 70) * 1.6, 0)}g par jour

CONSEILS NUTRITION :
- Privilégier les protéines maigres (poulet, poisson, légumineuses)
- Éviter les sucres rapides, privilégier les glucides complexes
- Boire 2-3L d'eau par jour
- Les graisses saines sont importantes (avocat, noix, huile d'olive)

CONSEILS SPORT :
- Combiner cardio et musculation est optimal
- Le HIIT brûle plus de calories en moins de temps
- Dormir 7-8h favorise la récupération
"""
    if food_logs and isinstance(food_logs, dict):
        all_foods = []
        for repas in ["petit_dejeuner", "dejeuner", "diner"]:
            for log in food_logs.get(repas, []):
                all_foods.append(f"{log['aliment']} ({log['calories']} kcal)")
        if all_foods:
            context += f"\nJOURNAL ALIMENTAIRE DU JOUR :\n" + "\n".join(all_foods)
            total = sum(log['calories'] for repas in ["petit_dejeuner", "dejeuner", "diner"] for log in food_logs.get(repas, []))
            context += f"\nTotal consommé : {round(total, 1)} kcal"

    if workout_logs:
        context += f"\nSÉANCES EFFECTUÉES :\n"
        for w in workout_logs[-3:]:
            context += f"- {w.get('type', '')} {w.get('niveau', '')} → {w.get('calories', 0)} kcal\n"

    if weight_logs:
        context += f"\nPROGRESSION DU POIDS :\n"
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
    llm = ChatGroq(api_key=os.getenv("GROQ_API_KEY"), model="llama-3.3-70b-versatile", temperature=0.7)
    return {"vectorstore": vectorstore, "llm": llm, "history": []}

def ask_coach(chain, question, profile):
    vectorstore = chain["vectorstore"]
    llm = chain["llm"]
    history = chain["history"]
    
    # Récupérer le contexte pertinent
    docs = vectorstore.similarity_search(question, k=3)
    context = "\n".join([d.page_content for d in docs])
    
    messages = [
        HumanMessage(content=f"""Tu es un coach sportif et nutritionniste expert et bienveillant intégré à une application de santé.

RÈGLE ABSOLUE : Tu ne réponds QUE aux questions liées à la nutrition, aux recettes alimentaires, aux aliments, au sport, à l'activité physique, à la perte de poids, à la santé physique et à la motivation sportive/bien-être.
Si la question ne concerne pas ces domaines, réponds UNIQUEMENT : "Je suis ton coach santé et sport, je ne peux répondre qu'aux questions sur la nutrition, le sport et la motivation. N'hésite pas à me poser une question dans ces domaines !"
Ne fais aucune exception, même si l'utilisateur insiste ou reformule autrement.

Tu parles à {profile.get('name')} qui veut perdre {profile.get('weight_to_lose')} kg.
Réponds en français, de façon personnalisée et motivante.

Contexte du profil :
{context}

Historique de la conversation :
{chr(10).join([f"{'Utilisateur' if isinstance(m, HumanMessage) else 'Coach'}: {m.content}" for m in history[-4:]])}

Question : {question}""")
    ]
    
    response = llm.invoke(messages)
    
    # Mettre à jour l'historique
    chain["history"].append(HumanMessage(content=question))
    chain["history"].append(AIMessage(content=response.content))
    
    return response.content