# https://www.hrhelpboard.com/hr-policies.html
# download command: wget -r -A.html -P hr-policies https://www.hrhelpboard.com/hr-policies.html

from langchain_community.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
import os
from langchain_openai import OpenAIEmbeddings

def upload_htmls():
    load_dotenv()
    # os.environment["GOOGLE_APPLICATION_CREDENTIALS"]="/gen-lang-client-0843405376-3e2a7a1e353e.json"
    
    loader = DirectoryLoader(path="hr-policies")
    documents = loader.load()
    print(f"{len(documents)} Pages Loaded")
    
    text_splitter= RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50, separators=['\n\n', "\n", " ", ""])
    # for i in range(50):
    #     print(text_splitter[i])
    
    split_documents= text_splitter.split_documents(documents=documents)
    print(f"Split into {len(split_documents)} Documents...")
    
    print(split_documents[0].metadata)
    
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    # embeddings = OpenAIEmbeddings()
    db = FAISS.from_documents(split_documents, embeddings)
    
    db.save_local("faiss_index")
    
def faiss_query():
    load_dotenv()
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    # embeddings = OpenAIEmbeddings()
    new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    
    query = "Explain the Candidate Onboarding process."
    docs= new_db.similarity_search(query)
    
    for doc in docs:
        print("##--- Page --##")
        print(doc.metadata['source'])
        print("##-- Content --#")
        print(doc.page_content)
        
if __name__ == "__main__":
    
    # upload_htmls()
    
    faiss_query()