"""Input data and fleet configuration for the Transportation Problem.

Defines the travel/operational cost matrices, distance/time matrices,
freight order revenue rates (S), road restrictions, time windows,
priorities, bases, and fleet parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
import numpy as np


# [ZMIANA] Centralna konfiguracja modelu kosztów, czasu pracy i kar (nadgodziny, eksploatacja, tachograf, objazdy)
@dataclass(frozen=True)
class CostModelConfig:
    """Parametry ekonomiczne i prawne modelu transportowego."""
    gamma_0: float = 0.28                 # Bazowe spalanie pustej ciężarówki [l/km]
    eta: float = 0.008                    # Wzrost spalania na tonę ładunku [l/(km * t)]
    fuel_price: float = 6.50              # Cena paliwa [PLN/l]
    driver_rate: float = 65.0             # Bazowa stawka kierowcy [PLN/h]
    avg_speed: float = 65.0               # Średnia prędkość jazdy [km/h]
    toll_rate: float = 0.35               # Stawka e-myta / autostrad [PLN/km]
    toll_dist_threshold: float = 120.0    # Próg dystansu naliczania e-myta [km]
    maintenance_rate: float = 0.45        # [ZMIANA] Koszt eksploatacji, opon i napraw [PLN/km]
    overtime_threshold: float = 40.0      # [ZMIANA] Próg nadgodzin kierowcy [h]
    overtime_rate: float = 100.0          # [ZMIANA] Dopłata za każdą nadgodzinę ponad próg [PLN/h]
    pay_handling_time: bool = True        # [ZMIANA] Czy kierowca otrzymuje stawkę za załadunek/rozładunek
    enable_tachograph_breaks: bool = True # [ZMIANA] Jawna przerwa 45 min co 4.5 h jazdy
    drive_limit_before_break: float = 4.5 # Limit ciągłej jazdy przed przerwą [h]
    break_duration: float = 0.75          # Czas przerwy tachografu (45 min) [h]
    late_penalty_per_hour: float = 120.0  # [ZMIANA] Miękka kara za spóźnienie na awizację [PLN/h]
    detour_multiplier: float = 1.4        # [ZMIANA] Mnożnik dystansu/czasu przy objeździe
    return_to_nearest_base: bool = False  # [ZMIANA] Przy 2 bazach: powrót do bliższej zamiast macierzystej


@dataclass(frozen=True)
class Truck:
    """Represents a single vehicle (paired 1:1 with a driver) in the fleet."""
    id: int
    name: str
    max_capacity: float        # Maksymalny tonaż DMC [t]
    max_time: float            # Maksymalny czas pracy kierowcy H_max [h]
    # [ZMIANA] Urlop / niedostępność, baza macierzysta oraz opcjonalne miasto powrotu kierowcy
    is_available: bool = True
    home_base_idx: int = 0
    home_city: int | None = None


@dataclass(frozen=True)
class Order:
    """Represents a single freight order from the exchange."""
    id: int               # 1..N (0 jest zarezerwowane dla Bazy A)
    revenue: float        # Stawka brutto S_i za realizację zlecenia [PLN]
    weight: float         # Waga ładunku [t]
    loaded_cost: float    # Łączny koszt przejazdu z ładunkiem [PLN]
    loaded_time: float    # Łączny czas realizacji zlecenia (jazda + obsługa) [h]
    # [ZMIANA] Dystans, składowe czasu i kosztów, awizacje, priorytety i warunki drogowe
    loaded_distance: float = 0.0
    loaded_drive_time: float = 0.0
    handling_time: float = 0.0
    loaded_fuel_cost: float = 0.0
    loaded_driver_cost: float = 0.0
    loaded_toll_cost: float = 0.0
    loaded_maintenance_cost: float = 0.0
    time_window_start: float = 0.0
    time_window_end: float = 9999.0
    priority: int = 1
    rejection_penalty: float = 0.0
    loaded_weight_limit: float = math.inf
    has_detour: bool = False
    base_distance: float = 0.0


@dataclass(frozen=True)
class MapOrder(Order):
    """Rozszerzenie zlecenia o informacje geograficzne dla wizualizacji na mapie."""
    pickup_city: int = 0
    dropoff_city: int = 0
    pickup_coords: tuple[float, float] = (0.0, 0.0)
    dropoff_coords: tuple[float, float] = (0.0, 0.0)


# [ZMIANA] Kompletny obiekt instancji sieciowej (macierze dystansów, składowych kosztów, bazy, blokady, zakazy tonażowe, objazdy)
@dataclass
class NetworkInstance:
    """Pełna struktura danych wygenerowanej sieci miast i ograniczeń drogowych."""
    cost_matrix: np.ndarray            # (N+1, N+1) koszt pustych przejazdów [PLN] (0 = Baza A)
    time_matrix: np.ndarray            # (N+1, N+1) czas pustych przejazdów [h]
    distance_matrix: np.ndarray        # (N+1, N+1) dystans pustych przejazdów [km]
    fuel_matrix: np.ndarray            # (N+1, N+1) paliwo pustych przejazdów [PLN]
    driver_matrix: np.ndarray          # (N+1, N+1) koszt kierowcy pustych przejazdów [PLN]
    toll_matrix: np.ndarray            # (N+1, N+1) e-myto pustych przejazdów [PLN]
    maintenance_matrix: np.ndarray     # (N+1, N+1) eksploatacja pustych przejazdów [PLN]
    blocked_matrix: np.ndarray         # (N+1, N+1) bool: odcinki zablokowane (I_ab = 0)
    weight_limit_matrix: np.ndarray    # (N+1, N+1) limit DMC [t], inf = brak zakazu
    detour_matrix: np.ndarray          # (N+1, N+1) bool: odcinki z objazdem
    orders: list[MapOrder]
    fleet: list[Truck]
    cities_coords: np.ndarray          # (num_cities + 1, 2), indeks 0 = Baza A
    bases_coords: np.ndarray           # (num_bases, 2)
    base_out_cost: np.ndarray          # (num_bases, N+1)
    base_out_time: np.ndarray
    base_out_dist: np.ndarray
    base_out_fuel: np.ndarray
    base_out_driver: np.ndarray
    base_out_toll: np.ndarray
    base_out_maint: np.ndarray
    base_return_cost: np.ndarray       # (num_bases, N+1)
    base_return_time: np.ndarray
    base_return_dist: np.ndarray
    base_return_fuel: np.ndarray
    base_return_driver: np.ndarray
    base_return_toll: np.ndarray
    base_return_maint: np.ndarray
    home_return_cost: np.ndarray       # (M, N+1) powrót do home_city kierowcy (lub bazy macierzystej)
    home_return_time: np.ndarray
    home_return_dist: np.ndarray
    home_return_fuel: np.ndarray
    home_return_driver: np.ndarray
    home_return_toll: np.ndarray
    home_return_maint: np.ndarray
    truck_id_to_idx: dict[int, int] = field(default_factory=dict)
    cost_config: CostModelConfig = field(default_factory=CostModelConfig)


def _compute_segment(
    p1: np.ndarray,
    p2: np.ndarray,
    weight: float,
    cfg: CostModelConfig,
    is_detour: bool = False,
) -> dict[str, float]:
    """Oblicza dystans, czas oraz składowe kosztów dla pojedynczego odcinka."""
    base_dist = float(np.linalg.norm(p2 - p1))
    dist = base_dist * cfg.detour_multiplier if is_detour else base_dist
    drive_time = dist / cfg.avg_speed
    fuel_cost = (cfg.gamma_0 + cfg.eta * weight) * cfg.fuel_price * dist
    driver_cost = cfg.driver_rate * drive_time
    toll_cost = cfg.toll_rate * dist if dist > cfg.toll_dist_threshold else 0.0
    maint_cost = cfg.maintenance_rate * dist
    total_cost = fuel_cost + driver_cost + toll_cost + maint_cost
    return {
        "base_dist": base_dist,
        "dist": round(dist, 2),
        "drive_time": round(drive_time, 2),
        "fuel_cost": round(fuel_cost, 2),
        "driver_cost": round(driver_cost, 2),
        "toll_cost": round(toll_cost, 2),
        "maint_cost": round(maint_cost, 2),
        "total_cost": round(total_cost, 2),
    }


def generate_sample_instance(
    num_trucks: int = 3,
    num_orders: int = 20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[Order], list[Truck]]:
    """Zachowana dla wstecznej kompatybilności z main.py funkcja testowa."""
    if num_trucks < 1 or num_orders < 1:
        raise ValueError("num_trucks and num_orders must be at least 1.")

    rng = np.random.default_rng(seed)
    cost_per_km = 4.5
    avg_speed = 65.0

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

    pickups = rng.uniform(0, 300, size=(num_orders + 1, 2))
    dropoffs = rng.uniform(0, 300, size=(num_orders + 1, 2))
    pickups[0] = [150.0, 150.0]
    dropoffs[0] = [150.0, 150.0]

    orders: list[Order] = []
    for order_id in range(1, num_orders + 1):
        loaded_dist = float(np.linalg.norm(dropoffs[order_id] - pickups[order_id]))
        loaded_cost = round(loaded_dist * cost_per_km, 2)
        handling_time = float(rng.choice([1.5, 2.0, 2.5]))
        drive_time = round(loaded_dist / avg_speed, 2)
        loaded_time = round(drive_time + handling_time, 2)
        margin_rate = float(rng.uniform(3.5, 6.5))
        revenue = round(loaded_cost + loaded_dist * margin_rate + float(rng.uniform(300, 800)), 2)
        weight = float(rng.integers(4, 12))
        orders.append(
            Order(
                id=order_id,
                revenue=revenue,
                weight=weight,
                loaded_cost=loaded_cost,
                loaded_time=loaded_time,
                loaded_distance=round(loaded_dist, 2),
                loaded_drive_time=drive_time,
                handling_time=handling_time,
                base_distance=round(loaded_dist, 2),
            )
        )

    diff = dropoffs[:, np.newaxis, :] - pickups[np.newaxis, :, :]
    empty_distances = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(empty_distances, 0.0)

    empty_cost_matrix = np.round(empty_distances * cost_per_km, 2)
    empty_time_matrix = np.round(empty_distances / avg_speed, 2)

    return empty_cost_matrix, empty_time_matrix, orders, fleet


def generate_city_network_instance(
    num_cities: int = 100,
    num_trucks: int = 5,
    num_orders: int = 40,
    custom_capacities: list[float] | None = None,
    custom_availability: list[bool] | None = None,     # [ZMIANA] Urlopy kierowców
    custom_home_bases: list[int] | None = None,        # [ZMIANA] Przypisanie do Bazy A / B
    custom_home_cities: list[int | None] | None = None,# [ZMIANA] Miasto zameldowania kierowcy
    max_driver_time: float = 45.0,
    num_bases: int = 1,                                # [ZMIANA] 1 lub 2 bazy logistyczne
    blocked_prob: float = 0.0,
    tonnage_limit_prob: float = 0.0,                   # [ZMIANA] Zakazy tonażowe na odcinkach
    detour_prob: float = 0.0,                          # [ZMIANA] Objazdy / roboty drogowe
    enable_time_windows: bool = False,                 # [ZMIANA] Awizacje (okna czasowe)
    enable_priorities: bool = False,                   # [ZMIANA] Priorytety zleceń
    cost_config: CostModelConfig | None = None,        # [ZMIANA] Konfigurowalny model kosztów
    seed: int = 42,
) -> NetworkInstance:
    """Generuje sieć 100 miast z 1–2 bazami, pełnymi macierzami i opcjonalnymi ograniczeniami."""
    cfg = cost_config if cost_config is not None else CostModelConfig()
    num_bases = 2 if num_bases >= 2 else 1

    rng = np.random.default_rng(seed)
    # [ZMIANA] Oddzielny generator dla opcjonalnych ograniczeń, aby ich włączenie nie zmieniało mapy miast i bazowych zleceń
    opt_rng = np.random.default_rng(seed + 10_000)

    # 1. Współrzędne 100 miast + 1 lub 2 bazy logistyczne
    cities_coords = rng.uniform(10, 290, size=(num_cities + 1, 2))
    if num_bases == 1:
        cities_coords[0] = [150.0, 150.0]
        bases_coords = np.array([[150.0, 150.0]], dtype=float)
    else:
        cities_coords[0] = [90.0, 150.0]
        bases_coords = np.array([[90.0, 150.0], [210.0, 150.0]], dtype=float)

    # 2. Flota ciężarówek (dowolny tonaż, urlopy, baza macierzysta, miasto zameldowania)
    default_caps = [18.0, 20.0, 22.0, 24.0]
    fleet: list[Truck] = []
    truck_id_to_idx: dict[int, int] = {}
    for i in range(num_trucks):
        cap = (
            float(custom_capacities[i])
            if custom_capacities is not None and i < len(custom_capacities)
            else float(rng.choice(default_caps))
        )
        avail = (
            bool(custom_availability[i])
            if custom_availability is not None and i < len(custom_availability)
            else True
        )
        base_idx = (
            int(custom_home_bases[i])
            if custom_home_bases is not None and i < len(custom_home_bases)
            else (i % num_bases)
        )
        base_idx = max(0, min(base_idx, num_bases - 1))

        home_city_val: int | None = None
        if custom_home_cities is not None and i < len(custom_home_cities):
            raw_hc = custom_home_cities[i]
            if raw_hc is not None and 1 <= int(raw_hc) <= num_cities:
                home_city_val = int(raw_hc)

        tid = i + 1
        fleet.append(
            Truck(
                id=tid,
                name=f"K_{tid}",
                max_capacity=cap,
                max_time=max_driver_time,
                is_available=avail,
                home_base_idx=base_idx,
                home_city=home_city_val,
            )
        )
        truck_id_to_idx[tid] = i

    # 3. Generowanie zleceń pomiędzy losowymi parami ze 100 miast
    orders: list[MapOrder] = []
    pickups = np.zeros((num_orders + 1, 2))
    dropoffs = np.zeros((num_orders + 1, 2))
    pickups[0] = bases_coords[0]
    dropoffs[0] = bases_coords[0]

    for oid in range(1, num_orders + 1):
        c_from, c_to = rng.choice(np.arange(1, num_cities + 1), size=2, replace=False)
        p_from, p_to = cities_coords[int(c_from)], cities_coords[int(c_to)]
        pickups[oid] = p_from
        dropoffs[oid] = p_to

        weight = float(rng.integers(4, 24))
        handling_t = float(rng.choice([1.0, 1.5, 2.0]))

        # Bazowy koszt bez objazdu służy do wyznaczenia rynkowej stawki z giełdy
        base_seg = _compute_segment(p_from, p_to, weight, cfg, is_detour=False)
        handling_driver_cost = round(cfg.driver_rate * handling_t, 2) if cfg.pay_handling_time else 0.0
        base_loaded_cost_for_price = base_seg["total_cost"] + handling_driver_cost

        factor = float(np.clip(rng.normal(loc=1.08, scale=0.14), 0.75, 1.25))
        revenue = round(base_loaded_cost_for_price * factor + 350.0, 2)

        # [ZMIANA] Opcjonalny objazd i zakaz tonażowy na odcinku ładunkowym
        has_detour = bool(detour_prob > 0.0 and opt_rng.random() < detour_prob)
        seg = _compute_segment(p_from, p_to, weight, cfg, is_detour=has_detour)

        loaded_driver_cost = round(seg["driver_cost"] + handling_driver_cost, 2)
        loaded_cost = round(
            seg["fuel_cost"] + loaded_driver_cost + seg["toll_cost"] + seg["maint_cost"], 2
        )
        loaded_time = round(seg["drive_time"] + handling_t, 2)

        loaded_weight_limit = math.inf
        if tonnage_limit_prob > 0.0 and opt_rng.random() < tonnage_limit_prob:
            possible_limits = [lim for lim in (12.0, 15.0, 16.0, 18.0, 20.0) if lim >= weight]
            if possible_limits:
                loaded_weight_limit = float(opt_rng.choice(possible_limits))

        # [ZMIANA] Opcjonalne okna czasowe (awizacje)
        if enable_time_windows:
            tw_start = round(float(opt_rng.uniform(0.0, max(2.0, max_driver_time * 0.60))), 1)
            tw_width = round(float(opt_rng.uniform(6.0, 14.0)), 1)
            tw_end = round(tw_start + tw_width, 1)
        else:
            tw_start = 0.0
            tw_end = 9999.0

        # [ZMIANA] Opcjonalne priorytety zleceń i kary za odrzucenie
        if enable_priorities:
            prio = int(opt_rng.choice([1, 2, 3], p=[0.65, 0.25, 0.10]))
            rej_pen = 0.0 if prio == 1 else (250.0 if prio == 2 else 600.0)
        else:
            prio = 1
            rej_pen = 0.0

        orders.append(
            MapOrder(
                id=oid,
                revenue=revenue,
                weight=weight,
                loaded_cost=loaded_cost,
                loaded_time=loaded_time,
                loaded_distance=seg["dist"],
                loaded_drive_time=seg["drive_time"],
                handling_time=handling_t,
                loaded_fuel_cost=seg["fuel_cost"],
                loaded_driver_cost=loaded_driver_cost,
                loaded_toll_cost=seg["toll_cost"],
                loaded_maintenance_cost=seg["maint_cost"],
                time_window_start=tw_start,
                time_window_end=tw_end,
                priority=prio,
                rejection_penalty=rej_pen,
                loaded_weight_limit=loaded_weight_limit,
                has_detour=has_detour,
                base_distance=round(base_seg["base_dist"], 2),
                pickup_city=int(c_from),
                dropoff_city=int(c_to),
                pickup_coords=(float(p_from[0]), float(p_from[1])),
                dropoff_coords=(float(p_to[0]), float(p_to[1])),
            )
        )

    # 4. Macierze pustych przejazdów (w = 0): koszt, czas, dystans, składowe, blokady, zakazy tonażowe, objazdy
    n_nodes = num_orders + 1
    empty_cost = np.zeros((n_nodes, n_nodes))
    empty_time = np.zeros((n_nodes, n_nodes))
    empty_dist = np.zeros((n_nodes, n_nodes))
    empty_fuel = np.zeros((n_nodes, n_nodes))
    empty_driver = np.zeros((n_nodes, n_nodes))
    empty_toll = np.zeros((n_nodes, n_nodes))
    empty_maint = np.zeros((n_nodes, n_nodes))
    blocked_matrix = np.zeros((n_nodes, n_nodes), dtype=bool)
    weight_limit_matrix = np.full((n_nodes, n_nodes), np.inf)
    detour_matrix = np.zeros((n_nodes, n_nodes), dtype=bool)

    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                continue
            if blocked_prob > 0.0 and i > 0 and j > 0 and rng.random() < blocked_prob:
                blocked_matrix[i, j] = True
                empty_cost[i, j] = np.inf
                empty_time[i, j] = np.inf
                empty_dist[i, j] = np.inf
                empty_fuel[i, j] = np.inf
                empty_driver[i, j] = np.inf
                empty_toll[i, j] = np.inf
                empty_maint[i, j] = np.inf
            else:
                is_det = bool(detour_prob > 0.0 and i > 0 and j > 0 and opt_rng.random() < detour_prob)
                if tonnage_limit_prob > 0.0 and i > 0 and j > 0 and opt_rng.random() < tonnage_limit_prob:
                    weight_limit_matrix[i, j] = float(opt_rng.choice([12.0, 15.0, 16.0, 18.0]))

                seg = _compute_segment(dropoffs[i], pickups[j], weight=0.0, cfg=cfg, is_detour=is_det)
                detour_matrix[i, j] = is_det
                empty_cost[i, j] = seg["total_cost"]
                empty_time[i, j] = seg["drive_time"]
                empty_dist[i, j] = seg["dist"]
                empty_fuel[i, j] = seg["fuel_cost"]
                empty_driver[i, j] = seg["driver_cost"]
                empty_toll[i, j] = seg["toll_cost"]
                empty_maint[i, j] = seg["maint_cost"]

    # 5. [ZMIANA] Macierze wyjazdów i powrotów dla 1 lub 2 baz logistycznych
    base_out_cost = np.zeros((num_bases, n_nodes))
    base_out_time = np.zeros((num_bases, n_nodes))
    base_out_dist = np.zeros((num_bases, n_nodes))
    base_out_fuel = np.zeros((num_bases, n_nodes))
    base_out_driver = np.zeros((num_bases, n_nodes))
    base_out_toll = np.zeros((num_bases, n_nodes))
    base_out_maint = np.zeros((num_bases, n_nodes))

    base_ret_cost = np.zeros((num_bases, n_nodes))
    base_ret_time = np.zeros((num_bases, n_nodes))
    base_ret_dist = np.zeros((num_bases, n_nodes))
    base_ret_fuel = np.zeros((num_bases, n_nodes))
    base_ret_driver = np.zeros((num_bases, n_nodes))
    base_ret_toll = np.zeros((num_bases, n_nodes))
    base_ret_maint = np.zeros((num_bases, n_nodes))

    for b in range(num_bases):
        b_coord = bases_coords[b]
        for oid in range(1, n_nodes):
            s_out = _compute_segment(b_coord, pickups[oid], weight=0.0, cfg=cfg, is_detour=False)
            base_out_cost[b, oid] = s_out["total_cost"]
            base_out_time[b, oid] = s_out["drive_time"]
            base_out_dist[b, oid] = s_out["dist"]
            base_out_fuel[b, oid] = s_out["fuel_cost"]
            base_out_driver[b, oid] = s_out["driver_cost"]
            base_out_toll[b, oid] = s_out["toll_cost"]
            base_out_maint[b, oid] = s_out["maint_cost"]

            s_ret = _compute_segment(dropoffs[oid], b_coord, weight=0.0, cfg=cfg, is_detour=False)
            base_ret_cost[b, oid] = s_ret["total_cost"]
            base_ret_time[b, oid] = s_ret["drive_time"]
            base_ret_dist[b, oid] = s_ret["dist"]
            base_ret_fuel[b, oid] = s_ret["fuel_cost"]
            base_ret_driver[b, oid] = s_ret["driver_cost"]
            base_ret_toll[b, oid] = s_ret["toll_cost"]
            base_ret_maint[b, oid] = s_ret["maint_cost"]

    # 6. [ZMIANA] Macierze powrotu do miasta zameldowania kierowcy (jeśli podano home_city)
    home_ret_cost = np.zeros((num_trucks, n_nodes))
    home_ret_time = np.zeros((num_trucks, n_nodes))
    home_ret_dist = np.zeros((num_trucks, n_nodes))
    home_ret_fuel = np.zeros((num_trucks, n_nodes))
    home_ret_driver = np.zeros((num_trucks, n_nodes))
    home_ret_toll = np.zeros((num_trucks, n_nodes))
    home_ret_maint = np.zeros((num_trucks, n_nodes))

    for t_idx, truck in enumerate(fleet):
        if truck.home_city is None:
            b = truck.home_base_idx
            home_ret_cost[t_idx] = base_ret_cost[b]
            home_ret_time[t_idx] = base_ret_time[b]
            home_ret_dist[t_idx] = base_ret_dist[b]
            home_ret_fuel[t_idx] = base_ret_fuel[b]
            home_ret_driver[t_idx] = base_ret_driver[b]
            home_ret_toll[t_idx] = base_ret_toll[b]
            home_ret_maint[t_idx] = base_ret_maint[b]
        else:
            hc_coord = cities_coords[truck.home_city]
            for oid in range(1, n_nodes):
                s_h = _compute_segment(dropoffs[oid], hc_coord, weight=0.0, cfg=cfg, is_detour=False)
                home_ret_cost[t_idx, oid] = s_h["total_cost"]
                home_ret_time[t_idx, oid] = s_h["drive_time"]
                home_ret_dist[t_idx, oid] = s_h["dist"]
                home_ret_fuel[t_idx, oid] = s_h["fuel_cost"]
                home_ret_driver[t_idx, oid] = s_h["driver_cost"]
                home_ret_toll[t_idx, oid] = s_h["toll_cost"]
                home_ret_maint[t_idx, oid] = s_h["maint_cost"]

    return NetworkInstance(
        cost_matrix=empty_cost,
        time_matrix=empty_time,
        distance_matrix=empty_dist,
        fuel_matrix=empty_fuel,
        driver_matrix=empty_driver,
        toll_matrix=empty_toll,
        maintenance_matrix=empty_maint,
        blocked_matrix=blocked_matrix,
        weight_limit_matrix=weight_limit_matrix,
        detour_matrix=detour_matrix,
        orders=orders,
        fleet=fleet,
        cities_coords=cities_coords,
        bases_coords=bases_coords,
        base_out_cost=base_out_cost,
        base_out_time=base_out_time,
        base_out_dist=base_out_dist,
        base_out_fuel=base_out_fuel,
        base_out_driver=base_out_driver,
        base_out_toll=base_out_toll,
        base_out_maint=base_out_maint,
        base_return_cost=base_ret_cost,
        base_return_time=base_ret_time,
        base_return_dist=base_ret_dist,
        base_return_fuel=base_ret_fuel,
        base_return_driver=base_ret_driver,
        base_return_toll=base_ret_toll,
        base_return_maint=base_ret_maint,
        home_return_cost=home_ret_cost,
        home_return_time=home_ret_time,
        home_return_dist=home_ret_dist,
        home_return_fuel=home_ret_fuel,
        home_return_driver=home_ret_driver,
        home_return_toll=home_ret_toll,
        home_return_maint=home_ret_maint,
        truck_id_to_idx=truck_id_to_idx,
        cost_config=cfg,
    )
