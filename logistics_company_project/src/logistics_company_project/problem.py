"""Model matematyczny i logika domenowa Selektywnego Problemu Trasowania Floty
(Selective Vehicle Routing Problem with Profits / Fleet Scheduling).

Zawiera obsługę:
- 4 etapów kosztów trasy + składowych (paliwo, kierowca, e-myto, eksploatacja, nadgodziny > 40 h),
- przerw tachografu (45 min co 4.5 h jazdy),
- okien czasowych (awizacji) i priorytetów zleceń,
- urlopów kierowców, 1–2 baz logistycznych oraz miast powrotu kierowców,
- blokad dróg, zakazów tonażowych i objazdów,
- szczegółowej symulacji trasy krok po kroku (tabela + wykres Gantta).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
import numpy as np

from logistics_company_project.data import CostModelConfig, MapOrder, NetworkInstance, Order, Truck


# [ZMIANA] Bogaty wynik symulacji pojedynczej trasy (bez duplikacji logiki między SA, kosztorysem i Ganttem)
@dataclass
class RouteEvaluation:
    feasible: bool
    objective_value: float = 0.0     # Zysk netto minus kary za spóźnienia (to maksymalizuje SA)
    net_profit: float = 0.0          # Rzeczywisty zysk operacyjny netto (po nadgodzinach)
    revenue: float = 0.0
    base_out_cost: float = 0.0
    loaded_cost: float = 0.0
    empty_between_cost: float = 0.0
    base_return_cost: float = 0.0
    overtime_hours: float = 0.0
    overtime_cost: float = 0.0
    fuel_cost: float = 0.0
    driver_cost: float = 0.0
    toll_cost: float = 0.0
    maintenance_cost: float = 0.0
    total_time: float = 0.0
    break_time: float = 0.0
    waiting_time: float = 0.0
    lateness_hours: float = 0.0
    lateness_penalty: float = 0.0
    max_weight: float = 0.0
    loaded_distance: float = 0.0
    empty_distance: float = 0.0
    start_base_label: str = "Baza A"
    end_target_label: str = "Baza A"
    steps: list[dict] = field(default_factory=list)


def _base_label(base_idx: int, num_bases: int) -> str:
    if num_bases <= 1:
        return "Baza"
    return f"Baza {'A' if base_idx == 0 else 'B'}"


def _order_city_labels(order: Order) -> tuple[str, str]:
    if isinstance(order, MapOrder):
        return f"M{order.pickup_city}", f"M{order.dropoff_city}"
    return f"P(Z{order.id})", f"R(Z{order.id})"


# [ZMIANA] Główny silnik symulacji trasy z przerwami tachografu, nadgodzinami, awizacjami, bazami i zakazami tonażowymi
def simulate_single_route(
    route: list[int],
    truck: Truck,
    orders_map: dict[int, Order],
    cost_matrix: np.ndarray,
    time_matrix: np.ndarray,
    max_orders_per_truck: int = 10,
    network: NetworkInstance | None = None,
    cost_config: CostModelConfig | None = None,
    record_steps: bool = False,
) -> RouteEvaluation:
    cfg = cost_config or (network.cost_config if network is not None else CostModelConfig())

    num_bases = len(network.bases_coords) if network is not None else 1
    start_base = max(0, min(truck.home_base_idx, num_bases - 1))
    start_label = _base_label(start_base, num_bases)

    # [ZMIANA] Urlop / niedostępność kierowcy
    if not truck.is_available:
        if not route:
            return RouteEvaluation(feasible=True, start_base_label=start_label, end_target_label=start_label)
        return RouteEvaluation(feasible=False, objective_value=-math.inf, net_profit=-math.inf)

    if not route:
        return RouteEvaluation(feasible=True, start_base_label=start_label, end_target_label=start_label)

    # Ograniczenie (6): Limit serwisowy liczby zleceń (n_j <= 10)
    if len(route) > max_orders_per_truck:
        return RouteEvaluation(feasible=False, objective_value=-math.inf, net_profit=-math.inf)

    current_time = 0.0
    drive_since_break = 0.0
    break_time = 0.0
    waiting_time = 0.0
    lateness_hours = 0.0
    max_weight = 0.0

    revenue = 0.0
    base_out_cost = 0.0
    loaded_cost = 0.0
    empty_between_cost = 0.0
    base_return_cost = 0.0
    fuel_cost = 0.0
    driver_cost = 0.0
    toll_cost = 0.0
    maintenance_cost = 0.0
    loaded_distance = 0.0
    empty_distance = 0.0
    steps: list[dict] = []

    def add_driving(
        duration: float,
        leg_type: str,
        from_lbl: str,
        to_lbl: str,
        order_label: str,
        dist: float,
        leg_cost: float,
        leg_revenue: float,
        weight_val: float,
        note: str = "",
    ) -> None:
        nonlocal current_time, drive_since_break, break_time

        if duration <= 1e-9:
            if record_steps:
                steps.append(
                    {
                        "Typ odcinka": leg_type,
                        "Odcinek": f"{from_lbl} → {to_lbl}",
                        "Zlecenie": order_label,
                        "Start [h]": round(current_time, 2),
                        "Koniec [h]": round(current_time, 2),
                        "Czas [h]": 0.0,
                        "Dystans [km]": round(dist, 1),
                        "Tonaż [t]": weight_val,
                        "Przychód [PLN]": round(leg_revenue, 2),
                        "Koszt [PLN]": round(leg_cost, 2),
                        "Bilans [PLN]": round(leg_revenue - leg_cost, 2),
                        "Uwagi": note,
                    }
                )
            return

        if not cfg.enable_tachograph_breaks or cfg.drive_limit_before_break <= 0.0:
            t_start = current_time
            current_time += duration
            if record_steps:
                steps.append(
                    {
                        "Typ odcinka": leg_type,
                        "Odcinek": f"{from_lbl} → {to_lbl}",
                        "Zlecenie": order_label,
                        "Start [h]": round(t_start, 2),
                        "Koniec [h]": round(current_time, 2),
                        "Czas [h]": round(duration, 2),
                        "Dystans [km]": round(dist, 1),
                        "Tonaż [t]": weight_val,
                        "Przychód [PLN]": round(leg_revenue, 2),
                        "Koszt [PLN]": round(leg_cost, 2),
                        "Bilans [PLN]": round(leg_revenue - leg_cost, 2),
                        "Uwagi": note,
                    }
                )
            return

        remaining = duration
        first_chunk = True
        while remaining > 1e-9:
            avail_drive = cfg.drive_limit_before_break - drive_since_break
            if avail_drive <= 1e-9:
                # [ZMIANA] Obowiązkowa przerwa tachografu (45 min po 4.5 h jazdy)
                b_start = current_time
                current_time += cfg.break_duration
                break_time += cfg.break_duration
                drive_since_break = 0.0
                if record_steps:
                    steps.append(
                        {
                            "Typ odcinka": "PRZERWA (Tachograf)",
                            "Odcinek": "Postój w trasie",
                            "Zlecenie": "-",
                            "Start [h]": round(b_start, 2),
                            "Koniec [h]": round(current_time, 2),
                            "Czas [h]": round(cfg.break_duration, 2),
                            "Dystans [km]": 0.0,
                            "Tonaż [t]": 0.0,
                            "Przychód [PLN]": 0.0,
                            "Koszt [PLN]": 0.0,
                            "Bilans [PLN]": 0.0,
                            "Uwagi": "Odpoczynek 45 min (po 4.5 h jazdy)",
                        }
                    )
                avail_drive = cfg.drive_limit_before_break

            chunk = min(remaining, avail_drive)
            ratio = chunk / duration
            t_start = current_time
            current_time += chunk
            drive_since_break += chunk
            remaining -= chunk

            if record_steps:
                c_rev = leg_revenue if first_chunk else 0.0
                c_cost = leg_cost * ratio
                c_dist = dist * ratio
                chunk_note = note if first_chunk else f"Kontynuacja ({note})" if note else "Kontynuacja po przerwie"
                steps.append(
                    {
                        "Typ odcinka": leg_type,
                        "Odcinek": f"{from_lbl} → {to_lbl}",
                        "Zlecenie": order_label,
                        "Start [h]": round(t_start, 2),
                        "Koniec [h]": round(current_time, 2),
                        "Czas [h]": round(chunk, 2),
                        "Dystans [km]": round(c_dist, 1),
                        "Tonaż [t]": weight_val,
                        "Przychód [PLN]": round(c_rev, 2),
                        "Koszt [PLN]": round(c_cost, 2),
                        "Bilans [PLN]": round(c_rev - c_cost, 2),
                        "Uwagi": chunk_note,
                    }
                )
            first_chunk = False

    prev_node = 0
    prev_city_lbl = start_label

    for step_idx, order_id in enumerate(route):
        order = orders_map[order_id]

        # Ograniczenie (7): Ładowność DMC
        if order.weight > truck.max_capacity:
            return RouteEvaluation(feasible=False, objective_value=-math.inf, net_profit=-math.inf)

        # [ZMIANA] Zakaz tonażowy na odcinku ładunkowym
        if truck.max_capacity > order.loaded_weight_limit:
            return RouteEvaluation(feasible=False, objective_value=-math.inf, net_profit=-math.inf)

        if order.weight > max_weight:
            max_weight = order.weight

        pick_lbl, drop_lbl = _order_city_labels(order)

        # Etap 1 (wyjazd z bazy) lub Etap 3 (pusty przejazd między zleceniami)
        if step_idx == 0:
            if network is not None:
                e_cost = float(network.base_out_cost[start_base, order_id])
                e_time = float(network.base_out_time[start_base, order_id])
                e_dist = float(network.base_out_dist[start_base, order_id])
                e_fuel = float(network.base_out_fuel[start_base, order_id])
                e_drv = float(network.base_out_driver[start_base, order_id])
                e_toll = float(network.base_out_toll[start_base, order_id])
                e_maint = float(network.base_out_maint[start_base, order_id])
            else:
                e_cost = float(cost_matrix[0, order_id])
                e_time = float(time_matrix[0, order_id])
                e_dist = e_time * cfg.avg_speed
                e_fuel = e_drv = e_toll = e_maint = 0.0

            if math.isinf(e_cost) or math.isinf(e_time):
                return RouteEvaluation(feasible=False, objective_value=-math.inf, net_profit=-math.inf)

            base_out_cost += e_cost
            empty_distance += e_dist
            fuel_cost += e_fuel
            driver_cost += e_drv
            toll_cost += e_toll
            maintenance_cost += e_maint

            add_driving(
                duration=e_time,
                leg_type="PUSTY WYJAZD Z BAZY",
                from_lbl=start_label,
                to_lbl=pick_lbl,
                order_label=f"do Z{order_id}",
                dist=e_dist,
                leg_cost=e_cost,
                leg_revenue=0.0,
                weight_val=0.0,
                note="Wyjazd na pusto",
            )
        else:
            if network is not None:
                # [ZMIANA] Weryfikacja blokady oraz zakazu tonażowego na pustej relacji
                if network.blocked_matrix[prev_node, order_id]:
                    return RouteEvaluation(feasible=False, objective_value=-math.inf, net_profit=-math.inf)
                if truck.max_capacity > float(network.weight_limit_matrix[prev_node, order_id]):
                    return RouteEvaluation(feasible=False, objective_value=-math.inf, net_profit=-math.inf)

                e_cost = float(network.cost_matrix[prev_node, order_id])
                e_time = float(network.time_matrix[prev_node, order_id])
                e_dist = float(network.distance_matrix[prev_node, order_id])
                e_fuel = float(network.fuel_matrix[prev_node, order_id])
                e_drv = float(network.driver_matrix[prev_node, order_id])
                e_toll = float(network.toll_matrix[prev_node, order_id])
                e_maint = float(network.maintenance_matrix[prev_node, order_id])
                is_det = bool(network.detour_matrix[prev_node, order_id])
                w_lim = float(network.weight_limit_matrix[prev_node, order_id])
            else:
                e_cost = float(cost_matrix[prev_node, order_id])
                e_time = float(time_matrix[prev_node, order_id])
                e_dist = e_time * cfg.avg_speed
                e_fuel = e_drv = e_toll = e_maint = 0.0
                is_det = False
                w_lim = math.inf

            if math.isinf(e_cost) or math.isinf(e_time):
                return RouteEvaluation(feasible=False, objective_value=-math.inf, net_profit=-math.inf)

            empty_between_cost += e_cost
            empty_distance += e_dist
            fuel_cost += e_fuel
            driver_cost += e_drv
            toll_cost += e_toll
            maintenance_cost += e_maint

            e_notes = []
            if is_det:
                e_notes.append(f"Objazd ×{cfg.detour_multiplier:.1f}")
            if not math.isinf(w_lim):
                e_notes.append(f"Limit {w_lim:.0f} t")

            add_driving(
                duration=e_time,
                leg_type="PUSTY MIĘDZY ZLECENIAMI",
                from_lbl=prev_city_lbl,
                to_lbl=pick_lbl,
                order_label=f"do Z{order_id}",
                dist=e_dist,
                leg_cost=e_cost,
                leg_revenue=0.0,
                weight_val=0.0,
                note=", ".join(e_notes) if e_notes else "Dojazd bez ładunku",
            )

        # [ZMIANA] Okna czasowe (awizacje): oczekiwanie przed otwarciem lub miękka kara za spóźnienie
        late_note = ""
        if current_time < order.time_window_start - 1e-9:
            w_h = order.time_window_start - current_time
            w_start = current_time
            current_time = order.time_window_start
            waiting_time += w_h
            if record_steps:
                steps.append(
                    {
                        "Typ odcinka": "OCZEKIWANIE (Awizacja)",
                        "Odcinek": pick_lbl,
                        "Zlecenie": f"Z{order_id}",
                        "Start [h]": round(w_start, 2),
                        "Koniec [h]": round(current_time, 2),
                        "Czas [h]": round(w_h, 2),
                        "Dystans [km]": 0.0,
                        "Tonaż [t]": 0.0,
                        "Przychód [PLN]": 0.0,
                        "Koszt [PLN]": 0.0,
                        "Bilans [PLN]": 0.0,
                        "Uwagi": f"Okno od {order.time_window_start:.1f} h",
                    }
                )
        elif current_time > order.time_window_end + 1e-9:
            late_h = current_time - order.time_window_end
            lateness_hours += late_h
            late_note = f"Spóźnienie +{late_h:.2f} h"

        # Etap 2: Przejazd z ładunkiem + obsługa załadunku/rozładunku
        if order.loaded_drive_time > 0.0 or order.handling_time > 0.0:
            l_drive = order.loaded_drive_time
            l_hand = order.handling_time
        else:
            l_drive = order.loaded_time
            l_hand = 0.0

        handling_driver_cost = (cfg.driver_rate * l_hand) if (cfg.pay_handling_time and l_hand > 0.0 and network is not None) else 0.0
        loaded_drive_leg_cost = order.loaded_cost - handling_driver_cost

        loaded_cost += order.loaded_cost
        revenue += order.revenue
        loaded_distance += order.loaded_distance
        fuel_cost += order.loaded_fuel_cost
        driver_cost += order.loaded_driver_cost
        toll_cost += order.loaded_toll_cost
        maintenance_cost += order.loaded_maintenance_cost

        o_notes = []
        if order.priority > 1:
            o_notes.append(f"Priorytet P{order.priority}")
        if order.has_detour:
            o_notes.append(f"Objazd ×{cfg.detour_multiplier:.1f}")
        if not math.isinf(order.loaded_weight_limit):
            o_notes.append(f"Limit {order.loaded_weight_limit:.0f} t")
        if late_note:
            o_notes.append(late_note)

        add_driving(
            duration=l_drive,
            leg_type="Z ŁADUNKIEM",
            from_lbl=pick_lbl,
            to_lbl=drop_lbl,
            order_label=f"Z{order_id} ({order.weight:.0f}t)",
            dist=order.loaded_distance,
            leg_cost=loaded_drive_leg_cost,
            leg_revenue=order.revenue,
            weight_val=order.weight,
            note=", ".join(o_notes),
        )

        if l_hand > 1e-9:
            h_start = current_time
            current_time += l_hand
            if record_steps:
                steps.append(
                    {
                        "Typ odcinka": "ZAŁADUNEK / ROZŁADUNEK",
                        "Odcinek": f"{pick_lbl} / {drop_lbl}",
                        "Zlecenie": f"Z{order_id}",
                        "Start [h]": round(h_start, 2),
                        "Koniec [h]": round(current_time, 2),
                        "Czas [h]": round(l_hand, 2),
                        "Dystans [km]": 0.0,
                        "Tonaż [t]": order.weight,
                        "Przychód [PLN]": 0.0,
                        "Koszt [PLN]": round(handling_driver_cost, 2),
                        "Bilans [PLN]": round(-handling_driver_cost, 2),
                        "Uwagi": "Obsługa ładunku" + (" (płatny czas pracy)" if handling_driver_cost > 0 else ""),
                    }
                )

        prev_node = order_id
        prev_city_lbl = drop_lbl

    # Etap 4: Pusty powrót (do miasta zameldowania kierowcy, bliższej bazy lub bazy macierzystej)
    if network is not None:
        if truck.home_city is not None:
            t_idx = network.truck_id_to_idx.get(truck.id, 0)
            r_cost = float(network.home_return_cost[t_idx, prev_node])
            r_time = float(network.home_return_time[t_idx, prev_node])
            r_dist = float(network.home_return_dist[t_idx, prev_node])
            r_fuel = float(network.home_return_fuel[t_idx, prev_node])
            r_drv = float(network.home_return_driver[t_idx, prev_node])
            r_toll = float(network.home_return_toll[t_idx, prev_node])
            r_maint = float(network.home_return_maint[t_idx, prev_node])
            end_label = f"Dom (M{truck.home_city})"
        else:
            if num_bases > 1 and cfg.return_to_nearest_base:
                end_base = int(np.argmin(network.base_return_cost[:, prev_node]))
            else:
                end_base = start_base
            r_cost = float(network.base_return_cost[end_base, prev_node])
            r_time = float(network.base_return_time[end_base, prev_node])
            r_dist = float(network.base_return_dist[end_base, prev_node])
            r_fuel = float(network.base_return_fuel[end_base, prev_node])
            r_drv = float(network.base_return_driver[end_base, prev_node])
            r_toll = float(network.base_return_toll[end_base, prev_node])
            r_maint = float(network.base_return_maint[end_base, prev_node])
            end_label = _base_label(end_base, num_bases)
    else:
        r_cost = float(cost_matrix[prev_node, 0])
        r_time = float(time_matrix[prev_node, 0])
        r_dist = r_time * cfg.avg_speed
        r_fuel = r_drv = r_toll = r_maint = 0.0
        end_label = "Baza"

    if math.isinf(r_cost) or math.isinf(r_time):
        return RouteEvaluation(feasible=False, objective_value=-math.inf, net_profit=-math.inf)

    base_return_cost += r_cost
    empty_distance += r_dist
    fuel_cost += r_fuel
    driver_cost += r_drv
    toll_cost += r_toll
    maintenance_cost += r_maint

    add_driving(
        duration=r_time,
        leg_type="POWRÓT PUSTY",
        from_lbl=prev_city_lbl,
        to_lbl=end_label,
        order_label="-",
        dist=r_dist,
        leg_cost=r_cost,
        leg_revenue=0.0,
        weight_val=0.0,
        note="Powrót bez ładunku",
    )

    total_time = current_time

    # Ograniczenie (10): Maksymalny łączny czas pracy kierowcy (H_max)
    if total_time > truck.max_time + 1e-9:
        return RouteEvaluation(
            feasible=False,
            objective_value=-math.inf,
            net_profit=-math.inf,
            total_time=total_time,
            max_weight=max_weight,
        )

    # [ZMIANA] Nadgodziny powyżej progu (domyślnie 40 h)
    overtime_hours = max(0.0, total_time - cfg.overtime_threshold)
    overtime_cost = overtime_hours * cfg.overtime_rate

    if record_steps and overtime_cost > 1e-9:
        steps.append(
            {
                "Typ odcinka": f"NADGODZINY (>{cfg.overtime_threshold:.0f} h)",
                "Odcinek": "Rozliczenie czasu",
                "Zlecenie": "-",
                "Start [h]": round(cfg.overtime_threshold, 2),
                "Koniec [h]": round(total_time, 2),
                "Czas [h]": round(overtime_hours, 2),
                "Dystans [km]": 0.0,
                "Tonaż [t]": 0.0,
                "Przychód [PLN]": 0.0,
                "Koszt [PLN]": round(overtime_cost, 2),
                "Bilans [PLN]": round(-overtime_cost, 2),
                "Uwagi": f"Dopłata +{cfg.overtime_rate:.0f} PLN/h",
            }
        )

    lateness_penalty = lateness_hours * cfg.late_penalty_per_hour
    total_operating_cost = base_out_cost + loaded_cost + empty_between_cost + base_return_cost + overtime_cost
    net_profit = revenue - total_operating_cost
    objective_value = net_profit - lateness_penalty

    return RouteEvaluation(
        feasible=True,
        objective_value=objective_value,
        net_profit=net_profit,
        revenue=revenue,
        base_out_cost=base_out_cost,
        loaded_cost=loaded_cost,
        empty_between_cost=empty_between_cost,
        base_return_cost=base_return_cost,
        overtime_hours=overtime_hours,
        overtime_cost=overtime_cost,
        fuel_cost=fuel_cost,
        driver_cost=driver_cost,
        toll_cost=toll_cost,
        maintenance_cost=maintenance_cost,
        total_time=total_time,
        break_time=break_time,
        waiting_time=waiting_time,
        lateness_hours=lateness_hours,
        lateness_penalty=lateness_penalty,
        max_weight=max_weight,
        loaded_distance=loaded_distance,
        empty_distance=empty_distance,
        start_base_label=start_label,
        end_target_label=end_label,
        steps=steps,
    )


def evaluate_single_route(
    route: list[int],
    truck: Truck,
    orders_map: dict[int, Order],
    cost_matrix: np.ndarray,
    time_matrix: np.ndarray,
    max_orders_per_truck: int = 10,
    network: NetworkInstance | None = None,
    cost_config: CostModelConfig | None = None,
) -> tuple[bool, float, float, float]:
    """Zwraca (feasible, objective_value, total_time, max_weight)."""
    ev = simulate_single_route(
        route=route,
        truck=truck,
        orders_map=orders_map,
        cost_matrix=cost_matrix,
        time_matrix=time_matrix,
        max_orders_per_truck=max_orders_per_truck,
        network=network,
        cost_config=cost_config,
        record_steps=False,
    )
    return ev.feasible, ev.objective_value, ev.total_time, ev.max_weight


def evaluate_solution(
    routes: list[list[int]],
    fleet: list[Truck],
    orders_map: dict[int, Order],
    cost_matrix: np.ndarray,
    time_matrix: np.ndarray,
    network: NetworkInstance | None = None,
    cost_config: CostModelConfig | None = None,
    max_orders_per_truck: int = 10,
) -> tuple[bool, float]:
    """Ocenia całe rozwiązanie floty (wraz z karami za nieprzyjęte zlecenia priorytetowe)."""
    all_assigned = [oid for route in routes for oid in route]
    if len(all_assigned) != len(set(all_assigned)):
        return False, -math.inf

    total_obj = 0.0
    for truck, route in zip(fleet, routes):
        ev = simulate_single_route(
            route=route,
            truck=truck,
            orders_map=orders_map,
            cost_matrix=cost_matrix,
            time_matrix=time_matrix,
            max_orders_per_truck=max_orders_per_truck,
            network=network,
            cost_config=cost_config,
            record_steps=False,
        )
        if not ev.feasible:
            return False, -math.inf
        total_obj += ev.objective_value

    # [ZMIANA] Kary za odrzucenie zleceń priorytetowych (P2/P3)
    assigned_set = set(all_assigned)
    rejection_penalty = sum(
        o.rejection_penalty for oid, o in orders_map.items() if oid not in assigned_set
    )
    total_obj -= rejection_penalty
    return True, total_obj


def generate_initial_solution(
    orders: list[Order],
    fleet: list[Truck],
    orders_map: dict[int, Order],
    cost_matrix: np.ndarray,
    time_matrix: np.ndarray,
    network: NetworkInstance | None = None,
    cost_config: CostModelConfig | None = None,
    max_orders_per_truck: int = 10,
) -> list[list[int]]:
    """Deterministyczna heurystyka zachłanna z uwzględnieniem priorytetów i urlopów."""
    routes: list[list[int]] = [[] for _ in fleet]
    sorted_orders = sorted(
        orders,
        key=lambda o: (o.revenue - o.loaded_cost + o.rejection_penalty),
        reverse=True,
    )

    for order in sorted_orders:
        best_truck_idx = -1
        best_gain = 0.0

        for idx, truck in enumerate(fleet):
            if not truck.is_available:
                continue
            _, current_obj, _, _ = evaluate_single_route(
                routes[idx], truck, orders_map, cost_matrix, time_matrix,
                max_orders_per_truck=max_orders_per_truck,
                network=network, cost_config=cost_config,
            )
            candidate_route = routes[idx] + [order.id]
            feasible, new_obj, _, _ = evaluate_single_route(
                candidate_route, truck, orders_map, cost_matrix, time_matrix,
                max_orders_per_truck=max_orders_per_truck,
                network=network, cost_config=cost_config,
            )
            # Przyjęcie zlecenia znosi jego karę odrzucenia
            gain = (new_obj - current_obj) + order.rejection_penalty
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
    max_attempts: int = 20,
    network: NetworkInstance | None = None,
    cost_config: CostModelConfig | None = None,
) -> list[list[int]]:
    """Generuje sąsiednie rozwiązanie za pomocą 4 operatorów (pomijając auta na urlopie)."""
    # [ZMIANA] Wybieramy wyłącznie dostępnych kierowców (brak urlopu)
    available_trucks = [i for i, t in enumerate(fleet) if t.is_available]
    if not available_trucks:
        return current_routes

    for _ in range(max_attempts):
        # [ZMIANA] Szybsze płytkie kopiowanie list tras zamiast copy.deepcopy
        candidate = [r[:] for r in current_routes]
        assigned = {oid for r in candidate for oid in r}
        unassigned = list(all_order_ids - assigned)

        op = int(rng.integers(0, 4))

        if op == 0:
            # 1. Intra-route swap
            non_empty = [i for i in available_trucks if len(candidate[i]) >= 2]
            if not non_empty:
                continue
            t_idx = int(rng.choice(non_empty))
            i, j = rng.choice(len(candidate[t_idx]), size=2, replace=False)
            candidate[t_idx][i], candidate[t_idx][j] = (
                candidate[t_idx][j],
                candidate[t_idx][i],
            )

        elif op == 1:
            # 2. Inter-route relocate
            if len(available_trucks) < 2:
                continue
            non_empty = [i for i in available_trucks if len(candidate[i]) >= 1]
            if not non_empty:
                continue
            src = int(rng.choice(non_empty))
            dst_choices = [i for i in available_trucks if i != src]
            dst = int(rng.choice(dst_choices))

            order_pos = int(rng.integers(0, len(candidate[src])))
            order_id = candidate[src].pop(order_pos)
            insert_pos = int(rng.integers(0, len(candidate[dst]) + 1))
            candidate[dst].insert(insert_pos, order_id)

        elif op == 2:
            # 3. Pool insert
            if not unassigned:
                continue
            order_id = int(rng.choice(unassigned))
            t_idx = int(rng.choice(available_trucks))
            insert_pos = int(rng.integers(0, len(candidate[t_idx]) + 1))
            candidate[t_idx].insert(insert_pos, order_id)

        else:
            # 4. Pool replace (75%) / drop (25%)
            non_empty = [i for i in available_trucks if len(candidate[i]) >= 1]
            if not non_empty:
                continue
            t_idx = int(rng.choice(non_empty))
            pos = int(rng.integers(0, len(candidate[t_idx])))

            if unassigned and rng.random() < 0.75:
                candidate[t_idx][pos] = int(rng.choice(unassigned))
            else:
                candidate[t_idx].pop(pos)

        feasible, _ = evaluate_solution(
            candidate, fleet, orders_map, cost_matrix, time_matrix,
            network=network, cost_config=cost_config,
        )
        if feasible:
            return candidate

    return current_routes


def get_route_cost_breakdown(
    route: list[int],
    orders_map: dict[int, Order],
    cost_matrix: np.ndarray,
    time_matrix: np.ndarray | None = None,
    truck: Truck | None = None,
    network: NetworkInstance | None = None,
    cost_config: CostModelConfig | None = None,
) -> dict:
    """Zwraca pełne rozbicie kosztów, dystansów, nadgodzin oraz listę kroków trasy."""
    if truck is None:
        truck = Truck(id=1, name="K_1", max_capacity=1e9, max_time=1e9)
    if time_matrix is None:
        time_matrix = np.zeros_like(cost_matrix)

    ev = simulate_single_route(
        route=route,
        truck=truck,
        orders_map=orders_map,
        cost_matrix=cost_matrix,
        time_matrix=time_matrix,
        network=network,
        cost_config=cost_config,
        record_steps=True,
    )
    return {
        "revenue": round(ev.revenue, 2),
        "base_out_cost": round(ev.base_out_cost, 2),
        "loaded_cost": round(ev.loaded_cost, 2),
        "empty_between_cost": round(ev.empty_between_cost, 2),
        "base_return_cost": round(ev.base_return_cost, 2),
        "overtime_hours": round(ev.overtime_hours, 2),
        "overtime_cost": round(ev.overtime_cost, 2),
        "fuel_cost": round(ev.fuel_cost, 2),
        "driver_cost": round(ev.driver_cost, 2),
        "toll_cost": round(ev.toll_cost, 2),
        "maintenance_cost": round(ev.maintenance_cost, 2),
        "loaded_distance": round(ev.loaded_distance, 1),
        "empty_distance": round(ev.empty_distance, 1),
        "total_distance": round(ev.loaded_distance + ev.empty_distance, 1),
        "total_time": round(ev.total_time, 2),
        "break_time": round(ev.break_time, 2),
        "waiting_time": round(ev.waiting_time, 2),
        "lateness_hours": round(ev.lateness_hours, 2),
        "lateness_penalty": round(ev.lateness_penalty, 2),
        "net_profit": round(ev.net_profit, 2),
        "objective_value": round(ev.objective_value, 2),
        "start_base_label": ev.start_base_label,
        "end_target_label": ev.end_target_label,
        "steps": ev.steps,
    }
