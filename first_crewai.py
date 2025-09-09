import os
import streamlit as st
from dotenv import find_dotenv, load_dotenv
from langchain_groq import ChatGroq
from crewai import Agent, Task, Crew

load_dotenv(find_dotenv())
llm = ChatGroq(temperature = 0.5,groq_api_key=os.getenv("GROQ_API_KEY"),model_name="llama3-70b-8192")
# llm = ChatGroq(temperature = 0.5,groq_api_key=os.getenv("GROQ_API_KEY"),model_name="Huggingface")

def simple_agent():
    st.title("Fist Crew AI code")

    travel_agent = Agent(
        role = "Local expert of {location}'",
        goal = "Generate 5 lines about the {location}",
        backstory = "You are a local expert of {location}.",
        llm = llm,
    )

    task1 = Task(
        description = "Gather information about location",
        agent = travel_agent,
        expected_output = "Generate 5 lines about the location",
    )

    travel_crew =  Crew(
        agents= [travel_agent],
        tasks= [task1],
        llm = llm,
    )

    if location := st.chat_input("Enter location name"):
        result = travel_crew.kickoff(inputs={"location": location})
        st.write(result)

simple_agent()