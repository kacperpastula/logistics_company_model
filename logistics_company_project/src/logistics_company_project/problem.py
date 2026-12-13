"""Model matematyczny i logika domenowa Selektywnego Problemu Trasowania Floty
(Selective Vehicle Routing Problem with Profits / Fleet Scheduling).

Moduł odwzorowuje sformułowanie zadania z prezentacji projektowej BO2:
1. Reprezentacja rozwiązania (wektorowa / permutacyjna):
   Zamiast rzadkich macierzy binarnych x_i oraz y_{j,k}, rozwiązanie kodowane jest
   jako lista M sekwencji tras: Pi = [pi^1, pi^2, ..., pi^M], gdzie pi^j to
   uporządkowany ciąg identyfikatorów zleceń przypisanych do j-tej ciężarówki.
   Zlecenia niewystępujące w żadnej sekwencji tworzą pulę zleceń odrzuconych
   (nieprzydzielonych z giełdy transportowej). Harmonogram czasowy (t_i^A, t_i^B)
   jest wyznaczany deterministycznie na podstawie kolejności zleceń w pi^j.

2. Funkcja celu F(Pi) -> max:
   Maksymalizacja całkowitego zysku netto firmy, definiowanego jako różnica
   sumy stawek frachtowych S_i przyjętych zleceń oraz całkowitych kosztów
   operacyjnych obejmujących 4 etapy trasy każdej ciężarówki:
     - Etap 1: Pusty dojazd z Bazy (węzeł 0) do pierwszego załadunku,
     - Etap 2: Przejazdy z ładunkiem (koszt paliwa zależny od tonażu + czas pracy),
     - Etap 3: Puste przebiegi między rozładunkiem zlecenia p a załadunkiem p+1,
     - Etap 4: Pusty powrót z ostatniego rozładunku na Bazę (węzeł 0).

3. Ograniczenia twarde (Dopuszczalność rozwiązania):
   - Jednokrotność realizacji (wzór 5): każde zlecenie występuje w Pi co najwyżej raz.
   - Limit serwisowy (wzór 6): liczba zleceń na trasie n_j <= 10.
   - Ograniczenie ładowności DMC (wzór 7): waga każdego ładunku W_i <= Q_j.
   - Maksymalny czas pracy kierowcy (wzór 10): łączny czas jazdy z ładunkiem,
     załadunku/rozładunku, przerw tachografu oraz pustych dojazdów <= H_max (45h).
   - Przypisanie kierowców 1:1 (wzór 11): każda ciężarówka j ma przypisanego
     dokładnie jednego kierowcę (obiekt Truck łączy pojazd i limit czasu pracy).

4. Struktura sąsiedztwa N(Pi):
   Generuje sąsiednie rozwiązania dopuszczalne za pomocą 4 operatorów ruchu:
   - Intra-route Swap (zamiana kolejności dwóch zleceń w ramach jednej ciężarówki),
   - Inter-route Relocate (przeniesienie zlecenia do innej ciężarówki),
   - Pool Insert (dobranie nieprzydzielonego zlecenia z giełdy),
   - Pool Replace / Drop (wymiana zlecenia na inne z giełdy lub jego odrzucenie).
"""

from __future__ import annotations

import copy
import math
import numpy as np

from logistics_company_project.data import Order, Truck


def evaluate_single_route(
    route: list[int],
    truck: Truck,
    orders_map: dict[int, Order],
    cost_matrix: np.ndarray,
    time_matrix: np.ndarray,
    max_orders_per_truck: int = 10,) -> tuple[bool, float, float, float]:

    # Pusta trasa (ciężarówka zostaje w bazie) jest dopuszczalna i generuje zerowy wynik
    if not route:
        return True, 0.0, 0.0, 0.0

    # Ograniczenie (6): Obowiązki serwisowe i zjazdy na bazę (n_j <= 10)
    if len(route) > max_orders_per_truck:
        return False, -math.inf, 0.0, 0.0

    total_time = 0.0
    total_cost = 0.0
    total_revenue = 0.0
    max_weight = 0.0

    prev_node = 0  # Węzeł startowy: Baza macierzysta (indeks 0)

    for order_id in route:
        order = orders_map[order_id]

        # Ograniczenie (7): Dopuszczalna masa całkowita / ładowność (W_i <= Q_j)
        if order.weight > truck.max_capacity:
            return False, -math.inf, 0.0, 0.0

        if order.weight > max_weight:
            max_weight = order.weight

        # Etap 1 (dla p=1) lub Etap 3 (dla p>1): Pusty dojazd do punktu załadunku L_i^A
        total_time += float(time_matrix[prev_node, order_id])
        total_cost += float(cost_matrix[prev_node, order_id])

        # Etap 2: Realizacja zlecenia z ładunkiem (L_i^A -> L_i^B) + obsługa załadunku/rozładunku
        total_time += order.loaded_time
        total_cost += order.loaded_cost
        total_revenue += order.revenue

        prev_node = order_id

    # Etap 4: Pusty powrót z ostatniego rozładunku na Bazę końcową (indeks 0)
    total_time += float(time_matrix[prev_node, 0])
    total_cost += float(cost_matrix[prev_node, 0])

    # Ograniczenie (10): Maksymalny łączny czas pracy kierowcy (H_max)
    if total_time > truck.max_time:
        return False, -math.inf, total_time, max_weight

    net_profit = total_revenue - total_cost
    return True, net_profit, total_time, max_weight


def evaluate_solution(
    routes: list[list[int]],
    fleet: list[Truck],
    orders_map: dict[int, Order],
    cost_matrix: np.ndarray,
    time_matrix: np.ndarray,) -> tuple[bool, float]:

    # Ograniczenie (5): Jednokrotność realizacji każdego zlecenia w całej flocie
    all_assigned = [oid for route in routes for oid in route]
    if len(all_assigned) != len(set(all_assigned)):
        return False, -math.inf

    total_profit = 0.0
    for truck, route in zip(fleet, routes):
        feasible, profit, _, _ = evaluate_single_route(
            route, truck, orders_map, cost_matrix, time_matrix
        )
        if not feasible:
            return False, -math.inf
        total_profit += profit

    return True, total_profit


def generate_initial_solution(
    orders: list[Order],
    fleet: list[Truck],
    orders_map: dict[int, Order],
    cost_matrix: np.ndarray,
    time_matrix: np.ndarray,) -> list[list[int]]:

    routes: list[list[int]] = [[] for _ in fleet]
    sorted_orders = sorted(
        orders, key=lambda o: (o.revenue - o.loaded_cost), reverse=True
    )

    for order in sorted_orders:
        best_truck_idx = -1
        best_gain = 0.0

        for idx, truck in enumerate(fleet):
            _, current_profit, _, _ = evaluate_single_route(
                routes[idx], truck, orders_map, cost_matrix, time_matrix
            )
            candidate_route = routes[idx] + [order.id]
            feasible, new_profit, _, _ = evaluate_single_route(
                candidate_route, truck, orders_map, cost_matrix, time_matrix
            )
            gain = new_profit - current_profit
            if feasible and gain > best_gain:
                best_gain = gain
                best_truck_idx = idx

        if best_truck_idx != -1:
            routes[best_truck_idx].append(order.id)

    return routes


def generate_neighbor(
    current_routes: list[list[int]],
    all_order_ids: set[int],
    fleet: list[Truck],
    orders_map: dict[int, Order],
    cost_matrix: np.ndarray,
    time_matrix: np.ndarray,
    rng: np.random.Generator,
    max_attempts: int = 20,) -> list[list[int]]:

    num_trucks = len(fleet)

    for _ in range(max_attempts):
        candidate = copy.deepcopy(current_routes)
        assigned = {oid for r in candidate for oid in r}
        unassigned = list(all_order_ids - assigned)

        op = int(rng.integers(0, 4))

        if op == 0:
            # 1. Intra-route swap (zamiana kolejności w trasie jednej ciężarówki)
            non_empty = [i for i, r in enumerate(candidate) if len(r) >= 2]
            if not non_empty:
                continue
            t_idx = int(rng.choice(non_empty))
            i, j = rng.choice(len(candidate[t_idx]), size=2, replace=False)
            candidate[t_idx][i], candidate[t_idx][j] = (
                candidate[t_idx][j],
                candidate[t_idx][i],
            )

        elif op == 1:
            # 2. Inter-route relocate (przeniesienie zlecenia między ciężarówkami)
            if num_trucks < 2:
                continue
            non_empty = [i for i, r in enumerate(candidate) if len(r) >= 1]
            if not non_empty:
                continue
            src = int(rng.choice(non_empty))
            dst_choices = [i for i in range(num_trucks) if i != src]
            dst = int(rng.choice(dst_choices))

            order_pos = int(rng.integers(0, len(candidate[src])))
            order_id = candidate[src].pop(order_pos)
            insert_pos = int(rng.integers(0, len(candidate[dst]) + 1))
            candidate[dst].insert(insert_pos, order_id)

        elif op == 2:
            # 3. Insert z puli (dodanie nowego zlecenia z giełdy)
            if not unassigned:
                continue
            order_id = int(rng.choice(unassigned))
            t_idx = int(rng.integers(0, num_trucks))
            insert_pos = int(rng.integers(0, len(candidate[t_idx]) + 1))
            candidate[t_idx].insert(insert_pos, order_id)

        else:
            # 4. Replace z pulą lub Drop (wymiana zlecenia na inne z giełdy / usunięcie)
            non_empty = [i for i, r in enumerate(candidate) if len(r) >= 1]
            if not non_empty:
                continue
            t_idx = int(rng.choice(non_empty))
            pos = int(rng.integers(0, len(candidate[t_idx])))

            if unassigned and rng.random() < 0.75:
                candidate[t_idx][pos] = int(rng.choice(unassigned))
            else:
                candidate[t_idx].pop(pos)

        feasible, _ = evaluate_solution(
            candidate, fleet, orders_map, cost_matrix, time_matrix
        )
        if feasible:
            return candidate

    return current_routes


def get_route_cost_breakdown(
    route: list[int],
    orders_map: dict[int, Order],
    cost_matrix: np.ndarray,
) -> dict[str, float]:
    """Zwraca rozbicie przychodów i 4 etapów kosztów dla pojedynczej trasy ciężarówki."""
    if not route:
        return {
            "revenue": 0.0,
            "base_out_cost": 0.0,
            "loaded_cost": 0.0,
            "empty_between_cost": 0.0,
            "base_return_cost": 0.0,
            "net_profit": 0.0,
        }

    base_out = float(cost_matrix[0, route[0]])
    loaded = sum(orders_map[oid].loaded_cost for oid in route)
    revenue = sum(orders_map[oid].revenue for oid in route)
    empty_between = sum(
        float(cost_matrix[route[i], route[i + 1]]) for i in range(len(route) - 1)
    )
    base_return = float(cost_matrix[route[-1], 0])
    net_profit = revenue - (base_out + loaded + empty_between + base_return)

    return {
        "revenue": round(revenue, 2),
        "base_out_cost": round(base_out, 2),
        "loaded_cost": round(loaded, 2),
        "empty_between_cost": round(empty_between, 2),
        "base_return_cost": round(base_return, 2),
        "net_profit": round(net_profit, 2),
    }