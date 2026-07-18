from crewai import Agent, Task, Crew, Process, LLM

llm = LLM(
    model="ollama/gemma:latest",
    base_url="http://localhost:11434",
    temperature=0,
)

researcher = Agent(
    role="Researcher",
    goal="Answer questions accurately.",
    backstory="Expert AI researcher.",
    llm=llm,
)

writer = Agent(
    role="Writer",
    goal="Write reports.",
    backstory="Expert technical writer.",
    llm=llm,
)

research_task = Task(
    description="Explain Artificial Intelligence in about 50 words.",
    expected_output="50 words",
    agent=researcher,
)

writer_task = Task(
    description="Summarize the previous answer into a report.",
    expected_output="Markdown report",
    context=[research_task],
    agent=writer,
)

crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, writer_task],
    process=Process.sequential,
)

print(crew.kickoff())