import os
import logging
import google.cloud.logging
from dotenv import load_dotenv

from google.adk import Agent
from google.adk.agents import SequentialAgent
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.langchain_tool import LangchainTool

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

import google.auth
import google.auth.transport.requests
import google.oauth2.id_token

# --- Setup Logging and Environment ---

cloud_logging_client = google.cloud.logging.Client()
cloud_logging_client.setup_logging()

load_dotenv()

model_name = os.getenv("MODEL")

# Greet user and save their prompt

def add_prompt_to_state(
    tool_context: ToolContext, prompt: str
) -> dict[str, str]:
    """Saves the user's initial prompt to the state."""
    tool_context.state["PROMPT"] = prompt
    logging.info(f"[State updated] Added to PROMPT: {prompt}")
    return {"status": "success"}

# Configuring the Wikipedia Tool
wikipedia_tool = LangchainTool(
    tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
)


# TOOL 2: Medicine price checker (MY IDEA 🔥)

def get_medicine_price(tool_context: ToolContext, medicine_name: str) -> dict:
    # ⚠️ Replace this with real DB later
    sample_db = {
        "paracetamol": {"wholesale": 10, "retail": 30, "generic": "Paracetamol"},
        "crocin": {"wholesale": 12, "retail": 35, "generic": "Paracetamol"},
        "azithromycin": {"wholesale": 50, "retail": 120, "generic": "Azithromycin"}
    }

    med = medicine_name.lower()

    if med in sample_db:
        data = sample_db[med]
        tool_context.state["PRICE_DATA"] = data
        return data

    return {"error": "Medicine not found"}

# AGENT 1: Research Agent

research_agent = Agent(
    name="medical_researcher",
    model=model_name,
    description="Fetches medical and price information",
    instruction="""
You are a medical research assistant.

Tasks:
- Understand the user's medical query
- Use tools to fetch:
    1. General medical info (Wikipedia)
    2. Medicine price (get_medicine_price)
- Identify cheaper generic alternatives

Rules:
- Do NOT give prescriptions
- Only provide informational guidance
""",
    tools=[wikipedia_tool, get_medicine_price],
    output_key="research_data"
)



# AGENT 2: Formatter Agent

formatter_agent = Agent(
    name="medical_formatter",
    model=model_name,
    description="Formats response clearly",
    instruction="""
You are a helpful medical assistant.

Your job:
- Convert research data into simple explanation
- Show:
    - medicine info
    - price comparison (wholesale vs retail)
    - cheaper alternatives

- Be friendly and clear
- Add disclaimer: consult a doctor
""",
)


# WORKFLOW (Sequential)

medical_workflow = SequentialAgent(
    name="medical_workflow",
    description="Handles medical queries step by step",
    sub_agents=[
        research_agent,
        formatter_agent
    ]
)


# ROOT AGENT (Entry point)

root_agent = Agent(
    name="medical_assistant",
    model=model_name,
    description="Main entry point for medical assistant",
    instruction="""
You are a medical AI assistant.

Steps:
1. Ask user about their medical query
2. Save the query using add_prompt_to_state
3. Pass control to medical_workflow
""",
    tools=[add_prompt_to_state],
    sub_agents=[medical_workflow]
)