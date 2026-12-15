"""Simulated Annealing (SA) solver for the selective Transportation / Fleet Routing Problem."""

from __future__ import annotations

import copy
import math
import time 
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

from logistics_company_project.data import Order, Truck
from logistics_company_project.problem import (
    evaluate_single_route,
    evaluate_solution,
    generate_initial_solution,
    generate_neighbor,
)


@dataclass
class SAResult:
    """Stores the outcome of the Simulated Annealing optimization."""
    routes: list[list[int]]               # Wektory tras dla każdej ciężarówki (ID zleceń)
    total_profit: float                   # Całkowity zysk netto floty [PLN]
    truck_profits: list[float]            # Zysk netto wygenerowany przez każdą ciężarówkę [PLN]
    truck_times: list[float]              # Całkowity czas pracy na trasie każdej ciężarówki [h]
    truck_max_weights: list[float]        # Maksymalny przewieziony tonaż na trasie [t]
    best_history: list[float]             # Historia najlepszego zysku (do wykresu)
    current_history: list[float]          # Historia bieżącego zysku (do wykresu)
    # [ZMIANA] Nowe metryki przebiegu i czasu zgodnie z sekcjami 1.3 i 4.3 koncepcji:
    accepted_better: int = 0              # Liczba zaakceptowanych ruchów poprawiających (delta >= 0)
    accepted_worse: int = 0               # Liczba zaakceptowanych ruchów pogarszających (Metropolis)
    rejected_worse: int = 0               # Liczba odrzuconych ruchów pogarszających
    elapsed_time_sec: float = 0.0         # Czas wykonania obliczeń [s]


def sa_transport(
    cost_matrix: np.ndarray,
    time_matrix: np.ndarray,
    orders: list[Order],
    fleet: list[Truck],
    t0: float = 600.0,
    t_min: float = 0.001,
    alpha: float = 0.999,
    l_steps: int = 3,
    seed: int = 42,
) -> SAResult:
    """Runs the Simulated Annealing optimization algorithm for the fleet routing problem."""
    start_time = time.perf_counter()  # [ZMIANA] Start pomiaru czasu

    rng = np.random.default_rng(seed)
    orders_map = {o.id: o for o in orders}
    all_order_ids = set(orders_map.keys())

    # Krok 1: Inicjalizacja deterministyczna (x_start)
    current_routes = generate_initial_solution(
        orders, fleet, orders_map, cost_matrix, time_matrix
    )
    _, current_profit = evaluate_solution(
        current_routes, fleet, orders_map, cost_matrix, time_matrix
    )

    best_routes = copy.deepcopy(current_routes)
    best_profit = current_profit

    best_history: list[float] = [best_profit]
    current_history: list[float] = [current_profit]

    # [ZMIANA] Inicjalizacja liczników ruchów SA
    accepted_better = 0
    accepted_worse = 0
    rejected_worse = 0
    temperature = t0

    # Krok 2: Główna pętla wyżarzania (schładzanie geometryczne)
    while temperature > t_min:
        for _ in range(l_steps):
            neighbor_routes = generate_neighbor(
                current_routes,
                all_order_ids,
                fleet,
                orders_map,
                cost_matrix,
                time_matrix,
                rng,
            )
            _, neighbor_profit = evaluate_solution(
                neighbor_routes, fleet, orders_map, cost_matrix, time_matrix
            )

            # Maksymalizacja zysku: delta > 0 oznacza poprawę
            delta = neighbor_profit - current_profit

            if delta >= 0:
                current_routes = neighbor_routes
                current_profit = neighbor_profit
                accepted_better += 1  # [ZMIANA] Zliczenie ruchu niepogarszającego
                if current_profit > best_profit:
                    best_routes = copy.deepcopy(current_routes)
                    best_profit = current_profit
            else:
                # Kryterium Metropolisa dla ruchów pogarszających (delta < 0)
                acceptance_prob = math.exp(delta / temperature)
                if rng.random() < acceptance_prob:
                    current_routes = neighbor_routes
                    current_profit = neighbor_profit
                    accepted_worse += 1  # [ZMIANA] Zliczenie akceptacji Metropolisa
                else:
                    rejected_worse += 1  # [ZMIANA] Zliczenie odrzucenia

        best_history.append(best_profit)
        current_history.append(current_profit)
        temperature *= alpha

    elapsed_time = time.perf_counter() - start_time  # [ZMIANA] Koniec pomiaru czasu

    # Zbieranie szczegółowych statystyk dla najlepszego znalezionego rozwiązania x*
    truck_profits: list[float] = []
    truck_times: list[float] = []
    truck_max_weights: list[float] = []

    for truck, route in zip(fleet, best_routes):
        _, profit, t_time, max_w = evaluate_single_route(
            route, truck, orders_map, cost_matrix, time_matrix
        )
        truck_profits.append(round(profit, 2))
        truck_times.append(round(t_time, 2))
        truck_max_weights.append(round(max_w, 2))

    return SAResult(
        routes=best_routes,
        total_profit=round(best_profit, 2),
        truck_profits=truck_profits,
        truck_times=truck_times,
        truck_max_weights=truck_max_weights,
        best_history=best_history,
        current_history=current_history,
        accepted_better=accepted_better,          # [ZMIANA]
        accepted_worse=accepted_worse,            # [ZMIANA]
        rejected_worse=rejected_worse,            # [ZMIANA]
        elapsed_time_sec=round(elapsed_time, 4),  # [ZMIANA]
    )


def print_solution_report(
    result: SAResult, fleet: list[Truck], total_orders_count: int
) -> None:
    """Prints a formatted summary matching the presentation output format."""
    print("\n" + "=" * 60)
    print("WYNIK DZIAŁANIA MODELU Z ALGORYTMEM SYMULOWANEGO WYŻARZANIA")
    print("=" * 60)

    completed_orders = 0
    for idx, (truck, route) in enumerate(zip(fleet, result.routes)):
        completed_orders += len(route)
        seq_str = " -> ".join(["Baza"] + [f"Z{oid}" for oid in route] + ["Baza"])
        print(f"ciężarówka_{truck.id} = {route}")
        print(
            f"  Kierowca {truck.name} | "
            f"Czas pracy: {result.truck_times[idx]}h / {truck.max_time}h | "
            f"Max tonaż: {result.truck_max_weights[idx]}t / {truck.max_capacity}t"
        )
        print(f"  Sekwencja: {seq_str}")
        print(f"  Zysk: {result.truck_profits[idx]:+.2f} PLN\n")

    rejected = total_orders_count - completed_orders
    print(f"Zrealizowane zlecenia: {completed_orders} / {total_orders_count} (odrzucono {rejected})")
    print(f"CAŁKOWITY ZYSK NETTO: {result.total_profit:+.2f} PLN")
    print("=" * 60)


def plot_convergence(result: SAResult) -> None:
    """Plots the objective function value across iterations."""
    plt.figure(figsize=(10, 5))
    plt.plot(result.current_history, label="Bieżący stan Φ(x_a)", alpha=0.5, linewidth=0.8)
    plt.plot(
        result.best_history,
        label="Rekord globalny Φ(x*)",
        linestyle="--",
        color="darkorange",
        linewidth=2.0,
    )
    plt.title("Zbieżność funkcji celu w kolejnych krokach chłodzenia (SA)")
    plt.xlabel("Krok chłodzenia (iteracja temperatury)")
    plt.ylabel("Całkowity zysk netto floty [PLN]")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.show()