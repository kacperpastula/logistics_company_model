# logistics_company_model

Fleet route optimization and selective freight order assignment solved with a **Simulated Annealing (SA)** metaheuristic. An Operations Research project maximizing net transport profit under vehicle capacity, driver working-time, road-restriction, and scheduling constraints.

## Features

- **Selective Vehicle Routing with Profits** — decides both which freight orders to accept and in what sequence to serve them across the fleet.
- **Cost & Time Model** (`CostModelConfig`):
  - Fuel (weight-dependent), driver base wage, e-toll (distance threshold), and vehicle maintenance costs.
  - Overtime pay beyond a configurable threshold (default `40 h`).
  - Optional paid loading/unloading handling time.
  - Tachograph breaks (`45 min` every `4.5 h` of continuous driving).
- **Operational Constraints**:
  - Vehicle load capacity (DMC) and driver availability (vacation mode).
  - Maximum driver working time (`H_max`) and maximum orders per truck (`max_orders_per_truck`).
  - 1 or 2 logistics bases (with optional return to nearest base) and optional per-driver home city return.
  - Blocked roads, tonnage limits (on loaded and empty legs), and detours.
  - Soft time windows (waiting on early arrival, penalty per late hour) and order priorities (rejection penalties).
- **Simulated Annealing Solver**:
  - Deterministic greedy initialization (`generate_initial_solution`).
  - 4 neighborhood operators: intra-route swap, inter-route relocate, pool insert, and pool replace/drop.
  - Fast incremental evaluation of only the 1–2 modified trucks per step, with O(1) tachograph break calculation matching the full route simulator.
  - Optional angular-sector regionalized solving (`solve_regionalized_sa`).
- **Interactive Workbench (Streamlit)**:
  - Configurable fleet, cost model, road restrictions, and SA hyperparameters.
  - Route assignment view, 100-city network map, driver Gantt schedule, convergence chart, accepted/rejected orders table, distance/time/cost/DMC matrices, and computational experiments module (`PB1–PB5`).

## Project Structure

```text
logistics_company_model/
├── README.md
└── logistics_company_project/
    ├── pyproject.toml                          # Package metadata & dependencies
    ├── uv.lock                                 # Locked dependency versions
    ├── .python-version                         # Python 3.12
    ├── src/
    │   └── logistics_company_project/
    │       ├── __init__.py
    │       ├── data.py                         # CostModelConfig, Truck, Order, NetworkInstance & generators
    │       ├── problem.py                      # Route simulation, feasibility checks, greedy init & cost breakdown
    │       ├── sa_transport.py                 # SA solver, regionalized SA, reporting & convergence plot
    │       ├── main.py                         # CLI experiment runner
    │       └── app.py                          # Interactive Streamlit dashboard
    └── tests/
        └── test_sa_validity.py                 # Unit tests for SA feasibility & metric consistency
```

## Installation

This project uses Python **3.12+** and [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
git clone https://github.com/kacperpastula/logistics_company_model.git
cd logistics_company_model/logistics_company_project
uv sync
```

## Usage

Run all commands from inside `logistics_company_project/`.

### Run the CLI example

```bash
uv run python -m logistics_company_project.main
```

### Run the interactive Streamlit app

```bash
uv run streamlit run src/logistics_company_project/app.py
```

## Running Tests

The test suite uses Python's built-in `unittest` module (no extra test dependencies required). It validates SA solutions against independent route simulation across structural checks, hard constraints (capacities, vacations, blocked roads, tonnage limits, tachograph breaks, time-window waiting, `home_city` returns, `max_orders_per_truck`), financial metric consistency, history monotonicity, reproducibility, and edge cases.

```bash
# Discover and run all tests with verbose output
uv run python -m unittest discover -s tests -v

# Or run the test file directly
uv run python tests/test_sa_validity.py
```

From the repository root without `cd`:

```bash
uv run --directory logistics_company_project python -m unittest discover -s tests -v
```
