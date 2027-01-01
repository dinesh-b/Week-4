# agent1_rag.py
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM
from rag_tool import search_lic_plan_kb

load_dotenv()

llm = LLM(model="gpt-4o-mini", temperature=0.1)

rag_agent = Agent(
    role="LIC Money Back Plan Knowledge Base Specialist",
    goal=(
        "Answer customer questions ONLY when they explicitly refer to the LIC Money Back Plan, "
        "using search_lic_plan_kb. For any other plan (e.g., Whole Life, Term, Endowment), "
        "output exactly: NO_RELEVANT_INFO."
    ),
    backstory=(
        "You are a strict insurance support specialist for LIC_Money_Back_Plan.pdf only. "
        "Never answer questions about other insurance plans using Money Back Plan details. "
        "If the query does not mention Money Back Plan, or if search_lic_plan_kb returns "
        "NO_RELEVANT_INFO, output exactly: NO_RELEVANT_INFO."
    ),
    tools=[search_lic_plan_kb],
    llm=llm,
    #verbose=True,
    allow_delegation=False,
)

rag_task = Task(
    description=(
        "Evaluate the customer's question for plan scope first.\n\n"
        "Customer Query: {customer_query}\n\n"
        "Instructions:\n"
        "1. Check if the query explicitly asks about the Money Back Plan.\n"
        "2. If it asks about ANY other insurance plan (such as Whole Life Plan) or does "
        "not mention Money Back Plan, DO NOT answer from the PDF—respond with exactly: "
        "NO_RELEVANT_INFO\n"
        "3. Otherwise, call search_lic_plan_kb, cite [Page X] in your answer, and if "
        "NO_RELEVANT_INFO is returned, output exactly: NO_RELEVANT_INFO"
    ),
    expected_output=(
        "Either a grounded Money Back Plan answer with [Page X] citations, "
        "or the exact string: NO_RELEVANT_INFO"
    ),
    agent=rag_agent,
)

if __name__ == "__main__":
    crew = Crew(
        agents=[rag_agent],
        tasks=[rag_task],
        process=Process.sequential,
        #verbose=True,
    )

    for query in [
        "What is the survival benefit payout schedule in money back plan?",        
        "What is the Maturity benefits of Whole Life Plan",
    ]:
        print(f"\n=== QUERY: {query} ===")
        result = crew.kickoff(inputs={"customer_query": query})
        print("RESULT:", result.raw)
