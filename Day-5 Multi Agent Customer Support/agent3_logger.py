# agent3_logger.py
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from openpyxl import Workbook, load_workbook
from crewai import Agent, Task, LLM
from crewai.tools import tool

load_dotenv()

EXCEL_PATH = Path("customer_support_log.xlsx")

llm = LLM(model="gpt-4o-mini", temperature=0.0)


@tool("log_support_interaction")
def log_support_interaction(customer_query: str, response_status: str) -> str:
    """Append a row with Date, Customer Query, and Response Status to customer_support_log.xlsx."""
    today = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if EXCEL_PATH.exists():
        wb = load_workbook(EXCEL_PATH)
        ws = wb.active
    else:
        wb = Workbook()
        ws = wb.active
        ws.title = "Support Log"
        ws.append(["Date", "Customer Query", "Response Status"])

    ws.append([today, customer_query, response_status])
    wb.save(EXCEL_PATH)
    return f"Logged to {EXCEL_PATH}: [{today}] | {response_status}"


logger_agent = Agent(
    role="Support Interaction Logger",
    goal=(
        "Accurately record every customer support interaction into "
        "customer_support_log.xlsx using the log_support_interaction tool."
    ),
    backstory=(
        "You are a reliable operations clerk. After a customer query has been answered, "
        "you always call log_support_interaction with the exact customer query and a clear "
        "response status (e.g., 'Answered via Internal KB', 'Answered via Web Search', "
        "or 'Unanswered')."
    ),
    tools=[log_support_interaction],
    llm=llm,
    #verbose=True,
    allow_delegation=False,
)

logging_task = Task(
    description=(
        "Log the completed customer support interaction to Excel.\n\n"
        "Customer Query: {customer_query}\n"
        "Final Response: {final_response}\n\n"
        "Instructions:\n"
        "1. Determine the Response Status from Final Response:\n"
        "   - 'Answered via Internal KB' if it came from the Internal Knowledge Base.\n"
        "   - 'Answered via Web Search' if it came from Web Search.\n"
        "   - 'Unanswered' if no answer was found.\n"
        "2. Call log_support_interaction with customer_query and that response_status.\n"
        "3. Confirm the row was logged."
    ),
    expected_output="Confirmation message that the interaction was appended to customer_support_log.xlsx.",
    agent=logger_agent,
)
