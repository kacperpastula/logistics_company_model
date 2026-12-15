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
            max_time=45.0,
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


@dataclass(frozen=True)
class MapOrder(Order):
    """Rozszerzenie zlecenia o informacje geograficzne dla wizualizacji na mapie."""
    pickup_city: int = 0
    dropoff_city: int = 0
    pickup_coords: tuple[float, float] = (0.0, 0.0)
    dropoff_coords: tuple[float, float] = (0.0, 0.0)


def generate_city_network_instance(
    num_cities: int = 100,
    num_trucks: int = 5,
    num_orders: int = 40,
    custom_capacities: list[float] | None = None,
    max_driver_time: float = 45.0,
    blocked_prob: float = 0.0,  # [ZMIANA] Prawdopodobieństwo zamknięcia odcinka (I_{a,b} = 0)
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[MapOrder], list[Truck], np.ndarray]:
    """Generuje sieć 100 miast z bazą (0) oraz pulę zleceń z rozkładu normalnego (0.75-1.25)."""
    rng = np.random.default_rng(seed)

    # Parametry fizyczne i ekonomiczne ze wzoru K_trasy(a, b, w)
    gamma_0 = 0.28       # Bazowe spalanie pustej ciężarówki [l/km]
    eta = 0.008          # Wzrost spalania na tonę ładunku [l/(km * t)]
    fuel_price = 6.50    # Cena paliwa [PLN/l]
    driver_rate = 65.0   # Stawka kierowcy [PLN/h]
    avg_speed = 65.0     # Średnia prędkość z uwzględnieniem przerw tachografu [km/h]

    # 1. Flota ciężarówek
    default_caps = [18.0, 20.0, 22.0, 24.0]
    fleet: list[Truck] = []
    for i in range(num_trucks):
        cap = (
            custom_capacities[i]
            if custom_capacities and i < len(custom_capacities)
            else float(rng.choice(default_caps))
        )
        fleet.append(
            Truck(id=i + 1, name=f"K_{i + 1}", max_capacity=cap, max_time=max_driver_time)
        )

    # 2. Współrzędne 100 miast (indeks 0 = Baza w centrum mapy [150, 150])
    cities_coords = rng.uniform(10, 290, size=(num_cities + 1, 2))
    cities_coords[0] = [150.0, 150.0]

    def segment_cost_and_time(p1: np.ndarray, p2: np.ndarray, weight: float) -> tuple[float, float]:
        dist = float(np.linalg.norm(p2 - p1))
        drive_time = dist / avg_speed
        fuel_cost = (gamma_0 + eta * weight) * fuel_price * dist
        labor_cost = driver_rate * drive_time
        toll_cost = 0.35 * dist if dist > 120.0 else 0.0
        return round(fuel_cost + labor_cost + toll_cost, 2), round(drive_time, 2)

    # 3. Generowanie zleceń pomiędzy losowymi parami ze 100 miast
    orders: list[MapOrder] = []
    pickups = np.zeros((num_orders + 1, 2))
    dropoffs = np.zeros((num_orders + 1, 2))
    pickups[0] = cities_coords[0]
    dropoffs[0] = cities_coords[0]

    for oid in range(1, num_orders + 1):
        c_from, c_to = rng.choice(np.arange(1, num_cities + 1), size=2, replace=False)
        p_from, p_to = cities_coords[int(c_from)], cities_coords[int(c_to)]
        pickups[oid] = p_from
        dropoffs[oid] = p_to

        weight = float(rng.integers(4, 24))
        loaded_cost, drive_t = segment_cost_and_time(p_from, p_to, weight)
        handling_t = float(rng.choice([1.0, 1.5, 2.0]))
        loaded_time = round(drive_t + handling_t, 2)

        factor = float(np.clip(rng.normal(loc=1.08, scale=0.14), 0.75, 1.25))
        revenue = round(loaded_cost * factor + 350.0, 2)

        orders.append(
            MapOrder(
                id=oid,
                revenue=revenue,
                weight=weight,
                loaded_cost=loaded_cost,
                loaded_time=loaded_time,
                pickup_city=int(c_from),
                dropoff_city=int(c_to),
                pickup_coords=(float(p_from[0]), float(p_from[1])),
                dropoff_coords=(float(p_to[0]), float(p_to[1])),
            )
        )

    # 4. Macierze pustych przejazdów (w = 0) + obsługa blokad dróg (I_{a,b} = 0)
    empty_cost_matrix = np.zeros((num_orders + 1, num_orders + 1))
    empty_time_matrix = np.zeros((num_orders + 1, num_orders + 1))

    for i in range(num_orders + 1):
        for j in range(num_orders + 1):
            if i != j:
                # [ZMIANA] Symulacja zamkniętych odcinków (nie blokujemy wyjazdów/powrotów z bazy 0, tylko relacje między zleceniami)
                if blocked_prob > 0.0 and i > 0 and j > 0 and rng.random() < blocked_prob:
                    empty_cost_matrix[i, j] = np.inf
                    empty_time_matrix[i, j] = np.inf
                else:
                    c, t = segment_cost_and_time(dropoffs[i], pickups[j], weight=0.0)
                    empty_cost_matrix[i, j] = c
                    empty_time_matrix[i, j] = t

    return empty_cost_matrix, empty_time_matrix, orders, fleet, cities_coords

    