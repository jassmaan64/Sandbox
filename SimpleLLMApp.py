import os
from dotenv import find_dotenv, load_dotenv
from langchain_groq import ChatGroq

load_dotenv(find_dotenv())
api_key = str(os.getenv("GROQ_API_KEY"))

model = ChatGroq(
    temperature = 0.5,
    groq_api_key = api_key,
    model_name = "llama3-70b-8192"
)
print(model.invoke("What is Retrival Augmented Generation or RAG of AI?"))