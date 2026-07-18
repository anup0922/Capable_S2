import os 
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import create_agent

import gradio as gr

load_dotenv()
WEATHERSTACK_API_KEY = os.getenv("WEATHER_STACK_API")

@tool
def get_weather_data(city:str) -> str:
    """This tool fetches the current weather data for a given city"""
    url = f"https://api.weatherstack.com/current?access_key={WEATHERSTACK_API_KEY}&query={city}"
    response = requests.get(url)
    return response.json()

class SmartAgent():
    def __init__(self):
        print("Initializing agent...")
        self.groq_key=os.getenv("GROQ_API_KEY")
        self.search_tool = DuckDuckGoSearchRun()

        self.llm = ChatGroq(
            model = "openai/gpt-oss-20b",
            temperature=0,
            api_key = self.groq_key
        )

        template_string = '''Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}'''
        self.agent = create_agent(
            model = self.llm,
            tools = [self.search_tool,get_weather_data],
            system_prompt=template_string
        )
        print("Agent is ready")

    def run_query(self,query):
        print(f"Query:{query}")
        response = self.agent.invoke({"messages":[{"role":"user","content":query}]})
        return response["messages"][-1].content

def launch_ui():
    print("Booting local web interface.....")

    agent_system = SmartAgent()

    iface = gr.Interface(
        fn = agent_system.run_query,
        inputs = gr.Textbox(
            label="Ask anything to the agent",
            placeholder="e.g What is the temperature at Hyderabad?",
            lines = 2
        ),
        outputs = gr.Textbox(label="respose",lines = 10),
        title = "Ai Agent demo in web",
        description = "A local web server"
    )
    iface.launch(share=True)

if __name__=="__main__":
    launch_ui()


