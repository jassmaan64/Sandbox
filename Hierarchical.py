from langchain_openai import ChatOpenAI
from crewai import Crew, Process, Agent, Task
from langchain_groq import ChatGroq
import openai
from dotenv import load_dotenv, find_dotenv
import os
# import streamlit as st


load_dotenv(find_dotenv())
llm = ChatGroq(temperature = 0.5,groq_api_key=os.getenv("GROQ_API_KEY"),model_name="groq/llama3-70b-8192")
# llm = ChatOpenAI(temperature = 0.5,openai_api_key=os.getenv("OPENAI_API_KEY"))

def hierarchical_agent():

    # st.title("Hierarchical Agent Crew AI")

        # Agents are defined with attributes for backstory, cache, and verbose mode
    topic = input("What topic do you have in mind: ")
    researcher = Agent(
        role='Researcher',
        goal='Conduct 7 lines in-depth analysis on {topic}.',
        backstory='Experienced data analyst with a knack for uncovering hidden trends.',
        cache=True, #Cache : Determines whether the agent should use a cache for tool usage. Default true
        verbose=False, #Enables detailed logging of an agent's actions, useful for debugging and optimization
        # tools=[]  # This can be optionally specified; defaults to an empty list
        llm = llm,
    )

    writer = Agent(
        role='Writer',
        goal='Create 5 lines engaging content on {topic}',
        backstory='Creative writer passionate about storytelling in technical domains.',
        cache=True,
        verbose=False,
        # tools=[]  # Optionally specify tools; defaults to an empty list
        llm = llm,
    )

    writing_task = Task(description='A 5 line essay on {topic}',agent = writer,
                            expected_output='Final Report')
        
    project_crew = Crew(
        tasks=[writing_task],  # Tasks to be delegated and executed under the manager's supervision
        agents=[researcher, writer],
        manager_llm= llm,  # Mandatory if manager_agent is not set
        process=Process.hierarchical,  # Specifies the hierarchical management approach
        memory=False,  # Enable memory usage for enhanced task execution
        #manager_agent=None,  # Optional: explicitly set a specific agent as manager instead of the manager_llm
        #planning= False      
    )
    
    if topic_name := st.chat_input("Enter research topic name"):
        result1 = project_crew.kickoff(inputs={"topic": topic_name})
        st.write(result1)
    # project_crew.kickoff(inputs ={"topic": topic})

hierarchical_agent()