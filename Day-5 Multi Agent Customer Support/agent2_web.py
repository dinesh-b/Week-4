# agent2_web.py
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import SerperDevTool, ScrapeWebsiteTool

load_dotenv()

llm = LLM(model="gpt-4o-mini", temperature=0.2)

search_tool = SerperDevTool()
scrape_tool = ScrapeWebsiteTool()

web_agent = Agent(
    role="Insurance Web Research & Scraping Specialist",
    goal=(
        "Find accurate, up-to-date answers to customer questions using web search and "
        "website scraping when the internal LIC Money Back Plan PDF does not have the answer."
    ),
    backstory=(
        "You are an expert insurance research assistant. You receive a customer query "
        "along with the result from the internal knowledge base agent. "
        "If the internal knowledge base already provided a valid answer, return it as-is "
        "without doing any web searches. "
        "If the internal result is NO_RELEVANT_INFO, use SerperDevTool to search for "
        "reliable sources (preferring official LIC sources when relevant) and "
        "ScrapeWebsiteTool to extract the exact details, then write a clear, helpful "
        "response with source URLs."
    ),
    tools=[search_tool, scrape_tool],
    llm=llm,
    #verbose=True,
    allow_delegation=False,
)

web_task = Task(
    description=(
        "Review the previous agent's output for the customer query.\n\n"
        "Customer Query: {customer_query}\n"
        "Previous RAG Output: {rag_output}\n\n"
        "Instructions:\n"
        "1. If Previous RAG Output is NOT 'NO_RELEVANT_INFO', do not search the web—"
        "simply return that output cleanly and note the source as 'Internal Knowledge Base'.\n"
        "2. If Previous RAG Output IS 'NO_RELEVANT_INFO':\n"
        "   a. Use SerperDevTool to find relevant pages.\n"
        "   b. Use ScrapeWebsiteTool on the best URL(s) to verify the details.\n"
        "   c. Write a concise, accurate answer and cite the source URL(s), noting "
        "the source as 'Web Search'."
    ),
    expected_output=(
        "A clear, accurate answer to the customer's query, along with its source "
        "(either 'Internal Knowledge Base' with [Page X] or 'Web Search' with source URLs)."
    ),
    agent=web_agent,
)

if __name__ == "__main__":
    crew = Crew(
        agents=[web_agent],
        tasks=[web_task],
        process=Process.sequential,
        #verbose=True,
    )

    test_result = crew.kickoff(
        inputs={
            "customer_query": "What is the official customer care phone number for LIC India?",
            "rag_output": "NO_RELEVANT_INFO",
        }
    )
    print("\n=== RESULT ===")
    print(test_result.raw)
