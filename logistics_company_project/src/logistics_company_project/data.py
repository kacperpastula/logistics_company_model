"""Input data and fleet configuration for the Transportation Problem.

Defines the travel/operational cost matrix (C), freight order revenue rates (S),
order weights and durations, as well as fleet parameters.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Truck:
    """Represents a single vehicle in the fleet."""
    id: int
    name: str
    max_capacity: float  # Maksymalny tonaż [t]
    max_time: float      # Maksymalny czas pracy kierowcy [h]


@dataclass(frozen=True)
class Order:
    """Represents a single freight order from the exchange."""
    id: int               # 1..N (0 jest zarezerwowane dla Bazy)
    revenue: float        # Stawka brutto S_i za realizację zlecenia [PLN]
    weight: float         # Waga ładunku [t]
    loaded_cost: float    # Koszt przejazdu z ładunkiem [PLN]
    loaded_time: float    # Łączny czas realizacji zlecenia (jazda z ładunkiem + załadunek/rozładunek) [h]

def generate_sample_instance(
    num_trucks: int = 3,
    num_orders: int = 20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[Order], list[Truck]]:
    """Generates a reproducible pickup-and-delivery test instance.

    Returns:
        empty_cost_matrix (C): Asymmetric matrix [PLN] where C[i][j] is the empty-run
                               cost from dropoff of order i to pickup of order j (0 = Base).
        empty_time_matrix:     Asymmetric matrix [h] of empty-run driving times.
        orders:                List of Order objects (IDs 1..num_orders).
        fleet:                 List of Truck objects.
    """
    if num_trucks < 1 or num_orders < 1:
        raise ValueError("num_trucks and num_orders must be at least 1.")

    rng = np.random.default_rng(seed)

    cost_per_km = 4.5   # Koszt paliwa i eksploatacji [PLN/km]
    avg_speed = 65.0    # Średnia prędkość ciężarówki [km/h]

    # 1. Definicja floty — losowanie ładowności z dyskretnego zbioru wartości [t]
    available_capacities = [18.0, 20.0, 22.0, 24.0]
    fleet: list[Truck] = [
        Truck(
            id=i + 1,
            name=f"K_{i + 1}",
            max_capacity=float(rng.choice(available_capacities)),
            max_time=45.0, # maksymalny możliwy czas jazdy kierowcy bez powrotu do bazy
        )
        for i in range(num_trucks)
    ]

    # 2. Współrzędne punktów załadunku (pickups) i rozładunku (dropoffs) na mapie 
    # Indeks 0 = Baza (punkt startu i powrotu)
    pickups = rng.uniform(0, 300, size=(num_orders + 1, 2))
    dropoffs = rng.uniform(0, 300, size=(num_orders + 1, 2))
    pickups[0] = [150.0, 150.0]
    dropoffs[0] = [150.0, 150.0]

    # 3. Generowanie zleceń na podstawie dystansu (pickup[i] -> dropoff[i])
    orders: list[Order] = []
    for order_id in range(1, num_orders + 1):
        loaded_dist = float(np.linalg.norm(dropoffs[order_id] - pickups[order_id]))
        loaded_cost = round(loaded_dist * cost_per_km, 2)

        # Czas jazdy z ładunkiem + 2h łącznie na załadunek i rozładunek
        handling_time = float(rng.choice([1.5, 2.0, 2.5]))
        loaded_time = round((loaded_dist / avg_speed) + handling_time, 2)

        # Stawka frachtowa S_i = koszt z ładunkiem + marża (np. 3.5 - 6.5 PLN/km + baza)
        margin_rate = float(rng.uniform(3.5, 6.5))
        revenue = round(loaded_cost + loaded_dist * margin_rate + float(rng.uniform(300, 800)), 2)

        weight = float(rng.integers(4, 12))  # Waga pojedynczego zlecenia: 4-11 ton
        orders.append(
            Order(
                id=order_id,
                revenue=revenue,
                weight=weight,
                loaded_cost=loaded_cost,
                loaded_time=loaded_time, 
            )
        )

    # 4. Asymetryczne macierze pustych przebiegów (N+1 x N+1):
    # Przejazd z punktu rozładunku zlecenia i (dropoffs[i]) do punktu załadunku zlecenia j (pickups[j])
    diff = dropoffs[:, np.newaxis, :] - pickups[np.newaxis, :, :]
    empty_distances = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(empty_distances, 0.0)

    empty_cost_matrix = np.round(empty_distances * cost_per_km, 2)   # Macierz C [PLN]
    empty_time_matrix = np.round(empty_distances / avg_speed, 2)     # Czas pustych dojazdów [h]
 
    return empty_cost_matrix, empty_time_matrix, orders, fleet