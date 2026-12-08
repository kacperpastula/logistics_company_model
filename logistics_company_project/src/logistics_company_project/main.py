"""Entry point for running the Simulated Annealing fleet optimization experiment.

Loads problem instances, executes the SA_Transport solver, prints the optimized
truck routes with constraint utilization, and plots the objective function convergence.
"""
from logistics_company_project import data, sa_transport


def main() -> None:
    print("Hello from logistics-company-project!")
    cost_matrix, time_matrix, orders, fleet = data.generate_sample_instance(
        num_trucks=3,
        num_orders=20,
        seed=42,
    )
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

    result = sa_transport.sa_transport(
        cost_matrix=cost_matrix,
        time_matrix=time_matrix,
        orders=orders,
        fleet=fleet,
        t0=600.0,
        t_min=0.001,
        alpha=0.999,
        l_steps=3,
        seed=42,
    )

    sa_transport.print_solution_report(result, fleet, len(orders))
    sa_transport.plot_convergence(result)
    
if __name__ == "__main__":
    main()