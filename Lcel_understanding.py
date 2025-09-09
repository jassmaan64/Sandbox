from langchain_groq import ChatGroq
from dotenv import find_dotenv, load_dotenv
import os
from typing import List
#LCEL
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser



load_dotenv(find_dotenv())
api_key = str(os.getenv("GROQ_API_KEY"))

model = ChatGroq(temperature = 0.5,groq_api_key=api_key,model_name="llama3-70b-8192")

class PostProcessOutput(RunnablePassthrough):
    def invoke(self, response, run_manager = None):
        if hasattr(response, "content"):
            formatted_responses = response.content
        else:
            formatted_responses = response

        with open("output_response.txt", "w") as file:
            file.write(formatted_responses)
        return formatted_responses

def without_lcel():
    prompt_template = "Tell me joke about {topic}"

    query = "Generative_AI"
    prompt_value = prompt_template.format(topic = query)

    message = [
        {
            "role" : "user",
            "content": prompt_value
        }
    ]

    respone = model.invoke(message)
    print(respone.content)

def with_lcel():
    prompt = ChatPromptTemplate.from_template("Tell me a joke about {topic}")
    chain = (
        {"topic" : RunnablePassthrough()}
        | prompt
        | model
        | PostProcessOutput()
    )
    final_response = chain.invoke("Generative_AI")
    print(final_response)

print("********Without LCEL ********")
without_lcel()
print("********With LCEL ********")
without_lcel()
