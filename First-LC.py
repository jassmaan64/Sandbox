
from langchain_core.prompts import ChatPromptTemplate
# from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()

def main():
    
    print(demosimple.__doc__)
    demosimple()
    
def demosimple():
    
    prompt = ChatPromptTemplate.from_template("Tell me a few key achievemnts of {name}")
    
    # model = ChatOpenAI(model="gpt-4.1", openai_api_key=os.getenv("OPENAI_API_KEY"), temperature= 0.5)
    model = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", google_api_key=os.getenv("GOOGLE_API_KEY"), temperature= 0.5)
    
    chain = prompt | model
    
    print(chain.invoke({"name": "Abraham Lincoln"}).content)
    
    
if __name__ == "__main__":
    main()
    