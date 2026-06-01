import requests
import random
import string

type skill = str
type individual = list[skill]
type population = list[individual]

seed = random.randint(0, 999999)
print(f"Seed: {seed}")
random.seed(seed)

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
    for i in range(2): # 2 SKILL.md files for every individual
        skill = ' '.join(random.sample(words, 5))
        individual.append(skill)
    return individual

def generate_population(n: int) -> population:
    population = []
    for i in range(n):
        population.append(create_individual())
    return population

def fitness(x: individual) -> int:
    x = x.copy()
    fitness = 0
    while x != []:
        skill = x.pop() # pop a SKILL.md file content
        fitness += skill.count('to')
    return fitness

def single_point_crossover(x1: individual, x2: individual) -> tuple[individual, individual]:
    x1 = x1.copy()
    x2 = x2.copy()
    y1 = []
    y2 = []
    while x1 != []:
        x1_skill = x1.pop(random.randint(0, len(x1) - 1)).split(' ')
        x2_skill = x2.pop(random.randint(0, len(x2) - 1)).split(' ')
        cut_point = random.randint(0, len(x1_skill))
        y1_skill = x1_skill[:cut_point] + x2_skill[cut_point:]
        y2_skill = x1_skill[cut_point:] + x2_skill[:cut_point]
        y1.append(' '.join(y1_skill))
        y2.append(' '.join(y2_skill))
    return (y1, y2)

def mutation(x: individual, rate: float) -> individual:
    x = x.copy()
    y = []
    while x != []:
        x_skill = x.pop()
        y_skill = ''
        for c in x_skill:
            y_skill += c if random.random() > rate or c == ' ' else random.choice(string.ascii_lowercase)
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
            child1, child2 = single_point_crossover(parent1, parent2)
            child1 = mutation(child1, mutation_rate)
            child2 = mutation(child2, mutation_rate)
            new_population.extend([child1, child2])
        population = new_population
        print('')

run_evolution(
    population_size=4,
    generation_limit=100,
    tournament_size=2,
    mutation_rate=0.01
)

print(f"Seed: {seed}")
