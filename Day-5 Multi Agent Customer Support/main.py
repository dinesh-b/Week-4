# main.py
from dotenv import load_dotenv
from crewai import Crew, Process
from agent1_rag import rag_agent, rag_task
from agent2_web import web_agent, web_task
from agent3_logger import logger_agent, logging_task

load_dotenv()


def handle_customer_query(customer_query: str) -> str:
    # Step 1: Agent 1 checks LIC Money Back Plan PDF via FAISS RAG
    rag_crew = Crew(
        agents=[rag_agent],
        tasks=[rag_task],
        process=Process.sequential,
        #verbose=True,
    )
    rag_result = rag_crew.kickoff(inputs={"customer_query": customer_query}).raw.strip()

    # Step 2: If not found in PDF, Agent 2 searches & scrapes the web
    if "NO_RELEVANT_INFO" in rag_result:
        web_crew = Crew(
            agents=[web_agent],
            tasks=[web_task],
            process=Process.sequential,
            #verbose=True,
        )
        final_response = web_crew.kickoff(
            inputs={
                "customer_query": customer_query,
                "rag_output": rag_result,
            }
        ).raw.strip()
    else:
        final_response = f"{rag_result}\n\nSource: Internal Knowledge Base"

    # Step 3: Agent 3 logs Date, Query, and Status to Excel
    logger_crew = Crew(
        agents=[logger_agent],
        tasks=[logging_task],
        process=Process.sequential,
        #verbose=True,
    )
    logger_crew.kickoff(
        inputs={
            "customer_query": customer_query,
            "final_response": final_response,
        }
    )

    return final_response


if __name__ == "__main__":
    test_queries = [
        "What is the survival benefit payout schedule for the LIC Money Back Plan?",
        "What are the maturity benefits of the LIC Whole Life Plan?",
    ]

    for query in test_queries:
        print(f"\n====================\nQUERY: {query}\n====================")
        answer = handle_customer_query(query)
        print(f"\nFINAL ANSWER:\n{answer}\n")
