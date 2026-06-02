import requests
import random
import string
from dotenv import load_dotenv
import os
from pathlib import Path

type skill = str
type individual = list[skill]
type population = list[individual]

seed = random.randint(0, 999999)
print(f"Seed: {seed}")
random.seed(seed)

load_dotenv()

skills_dir = Path("skills")

skills = [
    skill_file.read_text(encoding="utf-8")
    for skill_file in skills_dir.rglob("SKILL.md")
]

def prompt_llm(prompt: str) -> str:
    response = requests.post("https://api.groq.com/openai/v1/chat/completions",
    headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ['GROQ_API_KEY']}",
    },
    json={
        "messages": [{"role": "user", "content": prompt}],
        "model": "llama-3.1-8b-instant",
        "temperature": 1,
        "max_completion_tokens": 400,
        "top_p": 1,
        "stream": False,
        "stop": None,
    })

    return response.json()["choices"][0]["message"]["content"]

def create_individual() -> individual:
    individual = []
    for skillmd in skills:
        skill = prompt_llm(f'Create a variant of this skill:\n\n{skillmd}')
        individual.append(skill)
    return individual

def generate_population(n: int) -> population:
    population = []
    for i in range(n):
        population.append(create_individual())
    return population

def fitness(x: individual) -> int:
    fitness = 0
    for skill in x:
        fitness += int(prompt_llm(f'On a scale from 0-9, how good is this skill (reply only with a single score number):\n\n{skill}'))
    return fitness

def crossover(x1: individual, x2: individual) -> tuple[individual, individual]:
    y1 = []
    y2 = []
    for x1_skill, x2_skill in zip(x1, x2):
        y1_skill = prompt_llm(f'Merge the following two skills, with a tendency toward the first skill:\n\nFirst skill: {x1_skill}\n\nSecond skill: {x2_skill}')
        y2_skill = prompt_llm(f'Merge the following two skills, with a tendency toward the second skill:\n\nFirst skill: {x1_skill}\n\nSecond skill: {x2_skill}')
        y1.append(' '.join(y1_skill))
        y2.append(' '.join(y2_skill))
    return (y1, y2)

def mutation(x: individual, rate: float) -> individual:
    y = []
    for x_skill in x:
        y_skill = x_skill if random.random() > rate else prompt_llm(f'Replace existing ideas in this skill with novel ideas:\n\n{x_skill}')
        y.append(y_skill)
    return y

def tournament_selection(population: population, tournament_size: int) -> individual:
    contestants = random.sample(population, tournament_size)
    return max(contestants, key=fitness)

def run_evolution(population_size: int, generation_limit: int, tournament_size: int, mutation_rate: float) -> individual:
    population = generate_population(population_size)
    for gen in range(generation_limit):
        fittest = max(population, key=lambda x: fitness(x))
        print(f'Gen{gen}', end=' | ')
        print(f'Most fit individual: {fittest}', end=' | ')
        print(f'Fitness: {fitness(fittest)}', end='')

        new_population = []
        while len(new_population) < population_size:
            parent1 = tournament_selection(population, tournament_size)
            parent2 = tournament_selection(population, tournament_size)
            child1, child2 = crossover(parent1, parent2)
            child1 = mutation(child1, mutation_rate)
            child2 = mutation(child2, mutation_rate)
            new_population.extend([child1, child2])
        population = new_population
        print('')
        input('Press Enter to continue...')

run_evolution(
    population_size=4,
    generation_limit=100,
    tournament_size=2,
    mutation_rate=0.01
)

print(f"Seed: {seed}")
