

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.chains import create_retrieval_chain, create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
import os

import streamlit as st
from dotenv import load_dotenv
load_dotenv()

def build_chat_history(chat_history_list):
    
    chat_history =[]
    for message in chat_history_list:
        chat_history.append(HumanMessage(content=message[0]))
        chat_history.append(AIMessage(content=message[1]))
        
    return chat_history

def query(question, chat_history):
    
    chat_history = build_chat_history(chat_history)
    embeddings=GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    new_db = FAISS.load_local("HR-ChatBot/faiss_index", embeddings, allow_dangerous_deserialization=True)
    llm=ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", google_api_key= os.getenv("GOOGLE_API_KEY"), temperature= 0.5)
    
    condense_question_system_template = ( 
                                         "Given a chat history and the latest user question which might reference context in chat history, formulate a standalone question which can be understood without the chat history. Do NOT answer the question, just reformulate it if needed and otherwise return it as is."
                                         )
    condensed_question_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", condense_question_system_template),
            ("placeholder", "{chat_history}"), 
            ("human", "{input}"),
        ]
    )
    history_aware_retriever = create_history_aware_retriever(llm, new_db.as_retriever(), condensed_question_prompt)
    system_prompt = (
        "You are an assistant for question-answering tasks on HR policy. "
        "Use the following pieces of retrieved context to answer "
        "the question. If you don't know the answer say that you "
        "don't know. Use three sentences maximum and keep the "
        "answer concise."
        "\n\n"
        "{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("placeholder", "{chat_history}"),
            ("human", "{input}")
        ]
    )
    qa_chain = create_stuff_documents_chain(llm, qa_prompt)
    
    convo_qa_chain = create_retrieval_chain(history_aware_retriever, qa_chain)
    
    return convo_qa_chain.invoke(
        {
            "input": question,
            "chat_history": chat_history
        }
    )
    
def show_ui():
    
    st.title("Yours truly Human resources Chatbot")
    st.image("HR-ChatBot/c4x-cbt.png")
    st.subheader("Please enter your HR Query ")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
        st.session_state.chat_history=[]
    
    for messages in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
    if prompt := st.chat_input("Enter your HR policy related Query: "):
        
        with st.spinner("Working on your quesry..."):
            response = query(question= prompt, chat_history=st.session_state.chat_history)
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                st.markdown(response["answer"])
                
            
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.session_state.messages.append({"role": "assistant", "content": response["answer"]})
            st.session_state.chat_history.extend([(prompt, response["answer"])])
                
    if __name__ == "__main__":
        show_ui()