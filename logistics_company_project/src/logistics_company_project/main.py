"""Entry point for running the Simulated Annealing fleet optimization experiment.

Loads problem instances, executes the SA_Transport solver, prints the optimized
truck routes with constraint utilization, and plots the objective function convergence.
"""
from logistics_company_project import data, sa_transport
def main() -> None:
    print("Hello from logistics-company-project!")
    cost_matrix, time_matrix, orders, fleet = data.generate_sample_instance()

    print("\nFleet:")
    for truck in fleet:
        print(truck)

    print("\nOrders:")
    for order in orders:
        print(order)

    print("\nCost matrix:")
    print(cost_matrix)

    print("\nTime matrix:")
    print(time_matrix)
    
if __name__ == "__main__":
    main()