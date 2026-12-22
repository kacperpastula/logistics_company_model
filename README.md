# logistics_company_model
Fleet route optimization and freight order selection solved using the Simulated Annealing (SA) metaheuristic. An Operations Research project maximizing net transport profit under vehicle capacity and driver working-time constraints.

## Project Structure

```text
logistics_company_project/
├── pyproject.toml      # Project dependencies
├── uv.lock             # Locked dependency versions for reproducibility
├── .python-version     # Pinned Python version
└── src/
    ├── data.py         # Cost matrix (C), order rates (S), and fleet constraints
    ├── sa_transport.py # Simulated Annealing algorithm & neighborhood operators
    └── main.py         # Experiment runner and convergence visualization
```
## Installation & Usage

This project uses uv for fast and reproducible dependency management.

1. Clone the repository:
```
git clone <your-repo-url>
cd logistics_company_project
```
2. Install dependencies and set up the virtual environment:
```
uv sync
```
3. Run the optimization:
```
uv run python src/main.py
```