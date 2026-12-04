import os
import json
import programasweights as paw
from dotenv import load_dotenv

# Load environment variables from .env.local
load_dotenv(os.path.join(os.path.dirname(__file__), '../../config/.env.local'))

# Path to the programs registry JSON file
REGISTRY_FILE = os.path.normpath(os.path.join(os.path.dirname(__file__), '../../config/paw_programs.json'))

# TODO: extend the examples for the stat orchestrator, with also wrong entries?

def load_registry():
    """Load the existing programs registry from JSON file."""
    if os.path.exists(REGISTRY_FILE):
        with open(REGISTRY_FILE, 'r') as f:
            return json.load(f)
    return {}


def save_registry(registry):
    """Save the programs registry to JSON file."""
    # Ensure the directory exists
    registry_dir = os.path.dirname(REGISTRY_FILE)
    if registry_dir and not os.path.exists(registry_dir):
        os.makedirs(registry_dir, exist_ok=True)
    
    with open(REGISTRY_FILE, 'w') as f:
        json.dump(registry, f, indent=2)


def register_program(program_id, program_name):
    """Register a new program in the registry."""
    registry = load_registry()
    registry[program_id] = {
        'name': program_name,
        'id': program_id
    }
    save_registry(registry)
    print(f"Program '{program_name}' (ID: {program_id}) registered in {REGISTRY_FILE}")


program_name = input("Which program do you need to compile: 'run_qa' or 'stats_orchestrator'? ").strip()

if program_name == "run_qa":

    name = "NectarCAM Run QA"
    program_just_compiled = paw.compile(
        "Answer questions about the current run: " \
        "its trigger mode, who conducted it, its date, "
        "and similar run properties.",
        public=False,
        name=name,
    )

    # Register the program
    register_program(program_just_compiled.id, name)

    try:
        paw.function(program_just_compiled.id)
    except Exception as e:
        print(f"Warning: Could not load function runtime (this is expected on some systems): {e}")
        print("The program was still compiled successfully.")

    print("New program compiled with ID:", program_just_compiled.id)

elif program_name == "stats_orchestrator":

    name = "NectarCAM stats orchestrator"
    ORCHESTRATOR_SPEC = """
    You are an agent orchestrator that has to decide which agent 
    to execute depending on the user query.
    Queries are short keyword phrases that ask for some basic statistics 
    that will be computed with data from a database.
    The queries may contain typos, and you should be able to understand them.
    
    Match semantically, not just literally, and tolerate typos and singular/plural
    differences ("How much runs" means "How many runs").

    You are provided with a list of agents that can compute statistics, 
    each with a name and a description.
    Depending on the query, you must decide which agent 
    is the best fit to answer it.
    
    Return ONLY one of the following agent names (and exactly the agent name), 
    based on the best match to the query:
    - count_entries_after_date
    - count_entries_before_date
    - count_entries_by_category_after_date
    - count_entries_by_category_before_date
    - count_number_of_entries
    - filter_entries_after_date
    - filter_entries_before_date
    - filter_entries_by_category_after_date
    - filter_entries_by_category_before_date

    Query: How many runs were conducted after 2023-01-01?
    Output: count_entries_after_date

    Query: How many runs were conducted before 2023-01-01?
    Output: count_entries_before_date

    Query: How much runs with the Camera2 setup were conducted after 2023-01-01?
    Output: count_entries_by_category_after_date

    Query: How many runs with the Camera2 were taken before 2023-01-01?
    Output: count_entries_by_category_before_date
    """

    program_just_compiled = paw.compile(
        ORCHESTRATOR_SPEC,
        public=False,
        name=name,
    )

    # Register the program
    register_program(program_just_compiled.id, name)

    try:
        paw.function(program_just_compiled.id)
    except Exception as e:
        print(f"Warning: Could not load function runtime (this is expected on some systems): {e}")
        print("The program was still compiled successfully.")

    print("New program compiled with ID:", program_just_compiled.id)

else:
    raise ValueError("Invalid program name. Please choose 'run_qa' or 'stats_orchestrator'.")