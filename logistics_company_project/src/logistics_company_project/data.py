"""Input data and fleet configuration for the Transportation Problem.

Defines the travel/operational cost matrix (C), freight order revenue rates (S),
order weights and durations, as well as fleet parameters (maximum payload capacity
and driver working-time limits).
"""
from dataclasses import dataclass # easier to define data structures
import numpy as np

@dataclass(frozen=True)
class Truck:
    """Single vahicle in the fleet"""
    id: int
    name: str
    max_capacity: float  # maximum payload capacity in kg
    max_time: float  # maximum working time (of driver) in hours

@dataclass(frozen=True)
class Order:
    """Single freight order avaliable"""
    id: int
    revenue: float
    weight: float
    service_time: float  # time to load/unload in hours

def generate_sample_instance(seed = 15, num_trucks = 3, num_orders = 20) -> tuple[np.ndarray, np.ndarray, list[Order], list[Truck]]:
    """Generates a reproducible test instance matching the model."""
    if num_trucks < 1 or num_orders < 1:
        raise ValueError("num_trucks and num_orders must be at least 1.")
    
    rng = np.random.default_rng(seed)

    # 1. Definicja floty
    available_capacities = [18.0, 20.0, 22.0, 24.0] # dostępne pojemności w tonach
    fleet: list[Truck] = [
        Truck(
            id=i + 1,
            name=f"K_{i + 1}",
            max_capacity=float(rng.choice(available_capacities)),
            max_time=45.0, # maksymalny czas pracy kierowcy w godzinach (może zmienimy to w zależności od potrzeb)
        )
        for i in range(num_trucks)
    ]

    # 2. Definicja N zleceń 
    orders: list[Order] = []
    for order_id in range(1, num_orders + 1):
        weight = float(rng.integers(3, 10))             # Waga ładunku: 3-9 ton
        revenue = float(rng.integers(1800, 10000))      # Stawka S_i: 1800-10 000 PLN
        service_time = float(rng.choice([1.0, 1.5, 2.0])) # Czas obsługi: 1, 1.5 lub 2 godziny
        orders.append(
            Order(id=order_id, revenue=revenue, weight=weight, service_time=service_time)
        )

    # 3. Macierze przejazdów o wymiarze (num_orders + 1) x (num_orders + 1)
    # Indeks 0 = Baza, 1..num_orders = Zlecenia
    coords = rng.uniform(0, 300, size=(num_orders + 1, 2))
    coords[0] = [150.0, 150.0]  # Baza w centrum regionu

    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    distances = np.linalg.norm(diff, axis=-1)

    cost_per_km = 4.5   # Koszt paliwa i eksploatacji [PLN/km]
    avg_speed = 65.0    # Średnia prędkość ciężarówki [km/h]

    cost_matrix = np.round(distances * cost_per_km, 2)   # Macierz C [PLN]
    time_matrix = np.round(distances / avg_speed, 2)     # Macierz czasów przejazdu [h]

    return cost_matrix, time_matrix, orders, fleet
    