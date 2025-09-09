# import json

# print("Hello World")

# json_data = '{"name": "Alice", "age": 25, "city": "New York"}'
# print(json_data)
# data = json.loads(json_data)
# name = data['name']
# print(name)
# import os
# from groq import Groq
# from dotenv import find_dotenv, load_dotenv

# load_dotenv(find_dotenv())
# client = Groq(
#     # api_key="",
#     api_key= str(os.getenv("GROQ_API_KEY")),
# )
# chat_completion = client.chat.completions.create(
#     messages= [
#         {
#             "role": "user",
#             "content": "What is AI?"
#         }
#     ],
#     model = "llama3-70b-8192"
# )

# result = chat_completion.choices[0].message.content
# print(result)

import nltk
import gensim
from gensim.models import Word2Vec
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
# from nltk.tokenize import word_tokenize
import string

nltk.download('punkt')
nltk.download('stopwords')

sample_text = """
Generative AI is future. Everyone should knoe Gen AI.
There are multiple open source technologies to learn e.g RAG, Langchain, NLTK.
King and ueen receives royalty"""

def preprocess_text(text):
    #tokenization
    tokens = word_tokenize(text.lower(), language='english')
    tokens = [word for word in tokens if word.isalnum()]
    stop_words = set(stopwords.words('english'))
    filtered_words = [word for word in tokens if word not in stop_words]
    return filtered_words

cleaned_word = preprocess_text(sample_text)

model = Word2Vec([cleaned_word], vector_size=100, window=5, min_count=1, workers=4)

word = 'rag'
if word in model.wv:
    print(f"Embedding for '{word}' :\n", model.wv[word])
