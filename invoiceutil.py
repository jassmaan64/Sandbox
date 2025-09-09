

from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.prompts import PromptTemplate
from langchain.chains import create_retrieval_chain
import os
from dotenv import load_dotenv

def create_docs(user_pdf_list):
    load_dotenv()
    
    for filename in user_pdf_list:
        
        print("Processing -", filename.name)
        loader = PyPDFLoader(filename.name)
        pages=loader.load_and_split()
        
        embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
        vector = FAISS.from_documents(pages, embeddings)
        
        template = '''Extract all the following values: invoice no., Description, Quantity, date, Unit price, Amount, Total, email, phone number and address from the following Invoice content(create a JSON output with the extracted fields only):
        {context}
        The fields and values in the above content may be jumbled as they are extracted from a PDF. Please the fields and values correctly based on the fields asked for in the question above.
        {{'Invoice no.': xxxxxxxx', 'Description': 'xxxxxxxx', 'Quantity': 'x', 'Date': 'dd/mm/yyyy', 'Unit Price': 'xxx.xx', 'Amount': 'xxx.xx', 'Total': xxx,xx, 'Email': 'xxx@xxx.xxx', 'Phone number': 'xxxxxxxxxx'}}
        Remove any dollar  symbols or currency symbols from the extracted values.
        '''
        
        prompt= PromptTemplate.from_template(template)
        
        llm= ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", google_api_key = os.getenv("GOOGLE_API_KEY"), temperature= 0.5)
        retriever = vector.as_retriever()
        deocument_chain= create_stuff_documents_chain(llm, prompt)
        retrieval_chain= create_retrieval_chain(retriever, deocument_chain)
        response = retrieval_chain.invoke({"input": ""})
        answer_content= response['answer']
        print("Extracted Data:")
        print(answer_content)
        
        print("****************DONE****************")
        
    return answer_content
        
        