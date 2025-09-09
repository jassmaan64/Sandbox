

from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.prompts import ChatPromptTemplate
# from langchain_openai import ChatOpenAI
from langchain.chains import create_retrieval_chain
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import requests
import os


load_dotenv()
# loader = PyPDFLoader("https://www.flmd.uscourts.gov/sites/flmd/files/forms/mdfl-civil-script-goldilocks-v-the-three-bears.pdf")
# pages=loader.load_and_split()
# print(len(pages), " pages loaded.")

# # Download PDF locally
# pdf_url = "https://www.flmd.uscourts.gov/sites/flmd/files/forms/mdfl-civil-script-goldilocks-v-the-three-bears.pdf"
# # local_pdf_path = "court_order.pdf"
# local_pdf_path ="resume.pdf"

# headers = {
#     "User-Agent": "Mozilla/5.0"
# }
# response = requests.get(pdf_url, headers=headers)
# with open(local_pdf_path, 'wb') as f:
#     f.write(response.content)

# # print(type(response))
# # print(len(response))
# # Load and split pages
# loader = PyPDFLoader(local_pdf_path)
loader= PyPDFLoader("https://www.courthousenews.com/wp-content/uploads/2023/11/diddy-cassie.pdf")
# print(len(loader), " Yes/No.")
# print(type(loader))
pages = loader.load_and_split()
# print(type(pages))
print(len(pages), " pages loaded.")

# # Check if pages loaded
# if not pages:
#     raise ValueError("No pages loaded from the PDF. Please verify the PDF file.")


# llm= ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))
llm= ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", google_api_key=os.getenv("GOOGLE_API_KEY"), temperature= 0.5)

# embeddings = OpenAIEmbeddings()
embeddings= GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

vector = FAISS.from_documents(pages, embeddings)

prompt = ChatPromptTemplate.from_template("""Answer the following question based only on the provided context:
                                           
                                           <context>
                                           {context}
                                           </context>
                                           
                                           Question:{input}""")
document_chain= create_stuff_documents_chain(llm,prompt)

retriever= vector.as_retriever()
retrieval_chain= create_retrieval_chain(retriever, document_chain)

response = retrieval_chain.invoke(
    {"context": "You are a lawyer who is creating an the gist for the given Court order in the context.",
     "input":
         """Please list down the key points from the order.
         Please mention the Cae Title, Petitioner and Defendant names at the top.
         """})

print(response["answer"])