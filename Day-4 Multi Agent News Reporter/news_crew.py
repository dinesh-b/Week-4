import os
from datetime import date
from dotenv import load_dotenv
from crewai import Agent, Crew, LLM, Process, Task
from crewai_tools import SerperDevTool

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")
serper_api_key = os.getenv("SERPER_API_KEY")

if not openai_api_key:
    raise RuntimeError(
        "OPENAI_API_KEY is not set. Set it in your environment or .env file."
    )

if not serper_api_key:
    raise RuntimeError(
        "SERPER_API_KEY is not set. Set it in your environment or .env file."
    )

today = date.today().isoformat()

llm = LLM(
    model="openai/gpt-4o-mini",
    api_key=openai_api_key,
    temperature=0,
)

search_tool = SerperDevTool()

researcher = Agent(
    role="You are a sharp technology news researcher who finds verified, current stories from the web.",
    goal="Find today's top 3 technology news stories with accurate summaries and source links.",
    backstory=(
        "You have spent years tracking AI, hardware, software, and policy releases across "
        "reputable outlets. You always search first and never invent headlines or dates."
    ),
    tools=[search_tool],
    llm=llm,
    #verbose=True,
)

research_task = Task(
    description=(
        f"Search the web for today's ({today}) top 3 technology news stories. "
        "Return each story's headline, a 1-2 sentence summary, and its source URL."
    ),
    expected_output=(
        "A numbered list of exactly 3 tech news stories from today, each with a headline, "
        "a brief factual summary, and a source URL."
    ),
    agent=researcher,
)

writer = Agent(
    role="You are a concise newsletter editor who turns research briefs into crisp, scannable digests.",
    goal="Transform the Researcher's 3 tech stories into a tight, engaging 5-line newsletter without web access.",
    backstory=(
        "You specialize in morning briefings for busy engineers and founders. You rely strictly "
        "on the research handed to you and enforce strict line-count limits."
    ),
    tools=[],
    llm=llm,
    verbose=True,
)

write_task = Task(
    description=(
        "Using only the research provided in context, write a 5-line tech newsletter "
        "covering those 3 stories. Put EACH story on its own separate bullet-point line "
        "starting with '- '. Do NOT combine multiple stories into a paragraph. "
        "Do not add blank lines, markdown bolding, or extra text."
    ),
    expected_output=(
        "EXACTLY 5 lines of plain text, separated by single newline characters (no blank lines):\n"
        "Line 1: Newsletter subject/header with today's date\n"
        "Line 2: Summary of story 1 only\n"
        "Line 3: Summary of story 2 only\n"
        "Line 4: Summary of story 3 only\n"
        "Line 5: One short closing takeaway line"
    ),
    agent=writer,
    #context=[research_task], #Not mandatory but good to give when we have multiple Tasks and Agents
)

news_crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    process=Process.sequential, #No need to give for sequential. Default is Sequential in CrewAI
    verbose=True,
)

result = news_crew.kickoff()

print("\n=== Final Newsletter ===")
print(result)

