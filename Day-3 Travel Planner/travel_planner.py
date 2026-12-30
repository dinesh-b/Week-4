import os
from dotenv import load_dotenv
from crewai import Agent, Crew, Task, LLM

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError(
        "OPENAI_API_KEY is not set. Set it in your environment or .env file before running."
    )

city = input("Enter a city name: ").strip()
if not city:
    raise ValueError("City name cannot be empty.")


llm = LLM(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0,
)

travel_planner = Agent(
    role="You are an experienced local travel planner with deep expertise in Indian cities who crafts concise, memorable city recommendations.",
    goal="Recommend exactly 3 standout places worth visiting in {city} so the traveler gets a well-rounded mix of experiences.",
    backstory=(
        "You have spent over a decade exploring cities around the world and helping first-time "
        "visitors discover the highlights that truly capture a place's character. You prioritize "
        "practical, specific picks over generic tourist lists."
    ),
    llm=llm,
    verbose=True,
)

recommend_places_task = Task(
    description=(
        "Suggest exactly 3 must-visit places in {city}. "
        "For each place, explain why it is worth visiting and share one practical tip for travelers."
    ),
    expected_output=(
        "A numbered list of exactly 3 places in {city}. Each item must include:\n"
        "- The place name\n"
        "- A 2-sentence description of what makes it special\n"
        "- One short practical tip (such as best time to visit or what to look for)"
    ),
    agent=travel_planner,
)

travel_crew = Crew(
    agents=[travel_planner],
    tasks=[recommend_places_task],
    verbose=True,
)

result = travel_crew.kickoff(inputs={"city": city})

print("\n=== Recommended Places ===")
print(result)



