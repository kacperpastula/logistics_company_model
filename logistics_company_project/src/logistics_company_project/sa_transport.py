"""Simulated Annealing (SA) solver for the selective Transportation / Fleet Routing Problem.

Zoptymalizowana wersja:
- szybka ewaluacja tras w pętli SA na zwykłych listach float i random.Random,
- przeliczanie tylko 1–2 zmienionych ciężarówek zamiast całej floty,
- wzór O(1) dla przerw tachografu (zgodny z simulate_single_route),
- pełna symulacja simulate_single_route uruchamiana wyłącznie raz dla wyniku końcowego.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np

from logistics_company_project.data import CostModelConfig, MapOrder, NetworkInstance, Order, Truck
from logistics_company_project.problem import (
    generate_initial_solution,
    simulate_single_route,
)


@dataclass
class SAResult:
    """Stores the outcome of the Simulated Annealing optimization."""
    routes: list[list[int]]
    total_profit: float
    truck_profits: list[float]
    truck_times: list[float]
    truck_max_weights: list[float]
    best_history: list[float]
    current_history: list[float]
    accepted_better: int = 0
    accepted_worse: int = 0
    rejected_worse: int = 0
    elapsed_time_sec: float = 0.0
    neutral_or_stuck: int = 0
    temp_history: list[float] = field(default_factory=list)
    total_objective: float = 0.0
    total_lateness_penalty: float = 0.0
    total_rejection_penalty: float = 0.0
    total_overtime_cost: float = 0.0
    total_overtime_hours: float = 0.0
    last_best_step: int = 0
    zone_assignments: dict[int, int] | None = None
    truck_zones: list[int] | None = None


def _summarize_routes(
    routes: list[list[int]],
    fleet: list[Truck],
    orders_map: dict[int, Order],
    cost_matrix: np.ndarray,
    time_matrix: np.ndarray,
    network: NetworkInstance | None,
    cost_config: CostModelConfig | None,
    max_orders_per_truck: int = 10,
) -> dict:
    """Wyznacza spójne metryki finansowe i czasowe dla końcowego rozwiązania."""
    truck_profits: list[float] = []
    truck_times: list[float] = []
    truck_max_weights: list[float] = []
    total_net_profit = 0.0
    total_lateness_pen = 0.0
    total_ot_cost = 0.0
    total_ot_hours = 0.0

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
        truck_profits.append(round(ev.net_profit, 2))
        truck_times.append(round(ev.total_time, 2))
        truck_max_weights.append(round(ev.max_weight, 2))
        total_net_profit += ev.net_profit
        total_lateness_pen += ev.lateness_penalty
        total_ot_cost += ev.overtime_cost
        total_ot_hours += ev.overtime_hours

    assigned = {oid for r in routes for oid in r}
    total_rej_pen = sum(o.rejection_penalty for oid, o in orders_map.items() if oid not in assigned)
    total_obj = total_net_profit - total_lateness_pen - total_rej_pen

    return {
        "truck_profits": truck_profits,
        "truck_times": truck_times,
        "truck_max_weights": truck_max_weights,
        "total_profit": round(total_net_profit, 2),
        "total_objective": round(total_obj, 2),
        "total_lateness_penalty": round(total_lateness_pen, 2),
        "total_rejection_penalty": round(total_rej_pen, 2),
        "total_overtime_cost": round(total_ot_cost, 2),
        "total_overtime_hours": round(total_ot_hours, 2),
    }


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
    network: NetworkInstance | None = None,
    cost_config: CostModelConfig | None = None,
    max_attempts: int = 20,
    max_orders_per_truck: int = 10,
) -> SAResult:
    """Uruchamia zoptymalizowane Symulowane Wyżarzanie dla problemu trasowania floty."""
    start_time = time.perf_counter()

    cfg = cost_config or (network.cost_config if network is not None else CostModelConfig())
    py_rng = random.Random(seed)
    orders_map = {o.id: o for o in orders}
    all_order_ids = list(orders_map.keys())

    # Krok 1: Inicjalizacja deterministyczna (x_start)
    current_routes = generate_initial_solution(
        orders, fleet, orders_map, cost_matrix, time_matrix,
        network=network, cost_config=cfg,
        max_orders_per_truck=max_orders_per_truck,
    )

    # [ZMIANA] Konwersja macierzy do list Pythona (znacznie szybsze indeksowanie niż NumPy)
    c_list: list[list[float]] = cost_matrix.tolist()
    t_list: list[list[float]] = time_matrix.tolist()
    blocked_list: list[list[bool]] | None = None
    w_lim_list: list[list[float]] | None = None

    truck_avail = [t.is_available for t in fleet]
    truck_caps = [t.max_capacity for t in fleet]
    truck_max_times = [t.max_time for t in fleet]

    b_out_c: list[list[float]] = []
    b_out_t: list[list[float]] = []
    ret_c: list[list[float]] = []
    ret_t: list[list[float]] = []

    if network is not None:
        num_bases = len(network.bases_coords)
        blocked_list = network.blocked_matrix.tolist()
        w_lim_list = network.weight_limit_matrix.tolist()
        base_out_c_all = network.base_out_cost.tolist()
        base_out_t_all = network.base_out_time.tolist()
        base_ret_c_all = network.base_return_cost.tolist()
        base_ret_t_all = network.base_return_time.tolist()
        home_ret_c_all = network.home_return_cost.tolist()
        home_ret_t_all = network.home_return_time.tolist()

        nearest_ret_c: list[float] | None = None
        nearest_ret_t: list[float] | None = None
        if num_bases > 1 and cfg.return_to_nearest_base:
            n_cols = network.base_return_cost.shape[1]
            best_bases = np.argmin(network.base_return_cost, axis=0).tolist()
            nearest_ret_c = [base_ret_c_all[best_bases[j]][j] for j in range(n_cols)]
            nearest_ret_t = [base_ret_t_all[best_bases[j]][j] for j in range(n_cols)]

        for truck in fleet:
            sb = max(0, min(truck.home_base_idx, num_bases - 1))
            b_out_c.append(base_out_c_all[sb])
            b_out_t.append(base_out_t_all[sb])
            if truck.home_city is not None:
                nt_idx = network.truck_id_to_idx.get(truck.id, 0)
                ret_c.append(home_ret_c_all[nt_idx])
                ret_t.append(home_ret_t_all[nt_idx])
            elif nearest_ret_c is not None and nearest_ret_t is not None:
                ret_c.append(nearest_ret_c)
                ret_t.append(nearest_ret_t)
            else:
                ret_c.append(base_ret_c_all[sb])
                ret_t.append(base_ret_t_all[sb])
    else:
        ret0_c = [row[0] for row in c_list]
        ret0_t = [row[0] for row in t_list]
        for _ in fleet:
            b_out_c.append(c_list[0])
            b_out_t.append(t_list[0])
            ret_c.append(ret0_c)
            ret_t.append(ret0_t)

    # Spłaszczone krotki zleceń: (weight, w_lim, loaded_cost, revenue, l_drive, l_hand, tw_start, tw_end, rej_pen)
    order_data: dict[int, tuple[float, float, float, float, float, float, float, float, float]] = {}
    for o in orders:
        if o.loaded_drive_time > 0.0 or o.handling_time > 0.0:
            l_drive = o.loaded_drive_time
            l_hand = o.handling_time
        else:
            l_drive = o.loaded_time
            l_hand = 0.0
        order_data[o.id] = (
            o.weight,
            o.loaded_weight_limit,
            o.loaded_cost,
            o.revenue,
            l_drive,
            l_hand,
            o.time_window_start,
            o.time_window_end,
            o.rejection_penalty,
        )

    use_breaks = cfg.enable_tachograph_breaks and cfg.drive_limit_before_break > 0.0
    drive_lim = cfg.drive_limit_before_break
    break_dur = cfg.break_duration
    ot_thr = cfg.overtime_threshold
    ot_rate = cfg.overtime_rate
    late_pen_rate = cfg.late_penalty_per_hour
    is_inf = math.isinf

    def fast_eval_route(route: list[int], t_idx: int) -> tuple[bool, float]:
        if not truck_avail[t_idx]:
            return (True, 0.0) if not route else (False, -math.inf)
        r_len = len(route)
        if r_len == 0:
            return True, 0.0
        if r_len > max_orders_per_truck:
            return False, -math.inf

        cap = truck_caps[t_idx]
        max_t = truck_max_times[t_idx]
        out_c_row = b_out_c[t_idx]
        out_t_row = b_out_t[t_idx]

        cur_t = 0.0
        drive_since = 0.0
        late_h = 0.0
        tot_cost = 0.0
        tot_rev = 0.0
        prev = 0

        for step_i in range(r_len):
            oid = route[step_i]
            w, w_lim_o, l_cost, rev, l_drive, l_hand, tw_s, tw_e, _ = order_data[oid]
            if w > cap or cap > w_lim_o:
                return False, -math.inf

            if step_i == 0:
                e_c = out_c_row[oid]
                e_t = out_t_row[oid]
            else:
                if blocked_list is not None and blocked_list[prev][oid]:
                    return False, -math.inf
                if w_lim_list is not None and cap > w_lim_list[prev][oid]:
                    return False, -math.inf
                e_c = c_list[prev][oid]
                e_t = t_list[prev][oid]

            if is_inf(e_c) or is_inf(e_t):
                return False, -math.inf

            tot_cost += e_c
            if e_t > 1e-9:
                if use_breaks:
                    tot_d = drive_since + e_t
                    if tot_d <= drive_lim + 1e-9:
                        cur_t += e_t
                        drive_since = tot_d
                    else:
                        nb = int((tot_d - 1e-9) // drive_lim)
                        cur_t += e_t + nb * break_dur
                        drive_since = tot_d - nb * drive_lim
                else:
                    cur_t += e_t

            if cur_t < tw_s - 1e-9:
                cur_t = tw_s
            elif cur_t > tw_e + 1e-9:
                late_h += cur_t - tw_e

            tot_cost += l_cost
            tot_rev += rev
            if l_drive > 1e-9:
                if use_breaks:
                    tot_d = drive_since + l_drive
                    if tot_d <= drive_lim + 1e-9:
                        cur_t += l_drive
                        drive_since = tot_d
                    else:
                        nb = int((tot_d - 1e-9) // drive_lim)
                        cur_t += l_drive + nb * break_dur
                        drive_since = tot_d - nb * drive_lim
                else:
                    cur_t += l_drive

            if l_hand > 1e-9:
                cur_t += l_hand

            prev = oid

        r_c = ret_c[t_idx][prev]
        r_t = ret_t[t_idx][prev]
        if is_inf(r_c) or is_inf(r_t):
            return False, -math.inf

        tot_cost += r_c
        if r_t > 1e-9:
            if use_breaks:
                tot_d = drive_since + r_t
                if tot_d <= drive_lim + 1e-9:
                    cur_t += r_t
                    drive_since = tot_d
                else:
                    nb = int((tot_d - 1e-9) // drive_lim)
                    cur_t += r_t + nb * break_dur
                    drive_since = tot_d - nb * drive_lim
            else:
                cur_t += r_t

        if cur_t > max_t + 1e-9:
            return False, -math.inf

        if cur_t > ot_thr:
            tot_cost += (cur_t - ot_thr) * ot_rate

        return True, (tot_rev - tot_cost) - late_h * late_pen_rate

    # Stan początkowy z buforowanymi wartościami per ciężarówka
    truck_objs: list[float] = []
    for t_idx, r in enumerate(current_routes):
        _, t_obj = fast_eval_route(r, t_idx)
        truck_objs.append(t_obj)

    assigned_init = {oid for r in current_routes for oid in r}
    unassigned = [oid for oid in all_order_ids if oid not in assigned_init]
    rej_penalty_init = sum(order_data[oid][8] for oid in unassigned)
    current_obj = sum(truck_objs) - rej_penalty_init

    best_routes = [r[:] for r in current_routes]
    best_obj = current_obj

    best_history: list[float] = [best_obj]
    current_history: list[float] = [current_obj]
    temp_history: list[float] = [t0]

    accepted_better = 0
    neutral_or_stuck = 0
    accepted_worse = 0
    rejected_worse = 0
    last_best_step = 0
    temperature = t0
    step_idx = 0

    available_trucks = [i for i, av in enumerate(truck_avail) if av]
    n_avail = len(available_trucks)
    has_orders = bool(orders)
    randrange = py_rng.randrange
    rand_float = py_rng.random
    exp = math.exp

    # Krok 2: Główna pętla wyżarzania (ewaluacja tylko 1–2 zmienionych tras na próbę)
    while temperature > t_min:
        step_idx += 1
        if n_avail > 0 and has_orders:
            for _ in range(l_steps):
                moved = False
                for _attempt in range(max_attempts):
                    op = randrange(4)

                    if op == 0:
                        non_empty_swap = [i for i in available_trucks if len(current_routes[i]) >= 2]
                        if not non_empty_swap:
                            continue
                        t_idx = non_empty_swap[randrange(len(non_empty_swap))]
                        cand_r = current_routes[t_idx][:]
                        n_r = len(cand_r)
                        i = randrange(n_r)
                        j = randrange(n_r - 1)
                        if j >= i:
                            j += 1
                        cand_r[i], cand_r[j] = cand_r[j], cand_r[i]

                        feas, new_t_obj = fast_eval_route(cand_r, t_idx)
                        if not feas:
                            continue

                        delta = new_t_obj - truck_objs[t_idx]
                        moved = True
                        if delta > 1e-9:
                            current_routes[t_idx] = cand_r
                            truck_objs[t_idx] = new_t_obj
                            current_obj += delta
                            accepted_better += 1
                            if current_obj > best_obj + 1e-9:
                                best_routes = [r[:] for r in current_routes]
                                best_obj = current_obj
                                last_best_step = step_idx
                        elif delta >= -1e-9:
                            current_routes[t_idx] = cand_r
                            truck_objs[t_idx] = new_t_obj
                            current_obj += delta
                            neutral_or_stuck += 1
                        elif rand_float() < exp(delta / temperature):
                            current_routes[t_idx] = cand_r
                            truck_objs[t_idx] = new_t_obj
                            current_obj += delta
                            accepted_worse += 1
                        else:
                            rejected_worse += 1
                        break

                    elif op == 1:
                        if n_avail < 2:
                            continue
                        non_empty = [i for i in available_trucks if current_routes[i]]
                        if not non_empty:
                            continue
                        src = non_empty[randrange(len(non_empty))]
                        dst = available_trucks[randrange(n_avail)]
                        while dst == src:
                            dst = available_trucks[randrange(n_avail)]

                        src_r = current_routes[src][:]
                        order_id = src_r.pop(randrange(len(src_r)))
                        dst_r = current_routes[dst][:]
                        dst_r.insert(randrange(len(dst_r) + 1), order_id)

                        f_src, o_src = fast_eval_route(src_r, src)
                        if not f_src:
                            continue
                        f_dst, o_dst = fast_eval_route(dst_r, dst)
                        if not f_dst:
                            continue

                        delta = (o_src + o_dst) - (truck_objs[src] + truck_objs[dst])
                        moved = True
                        if delta > 1e-9:
                            current_routes[src] = src_r
                            current_routes[dst] = dst_r
                            truck_objs[src] = o_src
                            truck_objs[dst] = o_dst
                            current_obj += delta
                            accepted_better += 1
                            if current_obj > best_obj + 1e-9:
                                best_routes = [r[:] for r in current_routes]
                                best_obj = current_obj
                                last_best_step = step_idx
                        elif delta >= -1e-9:
                            current_routes[src] = src_r
                            current_routes[dst] = dst_r
                            truck_objs[src] = o_src
                            truck_objs[dst] = o_dst
                            current_obj += delta
                            neutral_or_stuck += 1
                        elif rand_float() < exp(delta / temperature):
                            current_routes[src] = src_r
                            current_routes[dst] = dst_r
                            truck_objs[src] = o_src
                            truck_objs[dst] = o_dst
                            current_obj += delta
                            accepted_worse += 1
                        else:
                            rejected_worse += 1
                        break

                    elif op == 2:
                        if not unassigned:
                            continue
                        u_pos = randrange(len(unassigned))
                        order_id = unassigned[u_pos]
                        t_idx = available_trucks[randrange(n_avail)]
                        cand_r = current_routes[t_idx][:]
                        cand_r.insert(randrange(len(cand_r) + 1), order_id)

                        feas, new_t_obj = fast_eval_route(cand_r, t_idx)
                        if not feas:
                            continue

                        delta = (new_t_obj - truck_objs[t_idx]) + order_data[order_id][8]
                        moved = True
                        accept = False
                        if delta > 1e-9:
                            accept = True
                            accepted_better += 1
                        elif delta >= -1e-9:
                            accept = True
                            neutral_or_stuck += 1
                        elif rand_float() < exp(delta / temperature):
                            accept = True
                            accepted_worse += 1
                        else:
                            rejected_worse += 1

                        if accept:
                            current_routes[t_idx] = cand_r
                            truck_objs[t_idx] = new_t_obj
                            current_obj += delta
                            last_u = unassigned.pop()
                            if u_pos < len(unassigned):
                                unassigned[u_pos] = last_u
                            if current_obj > best_obj + 1e-9:
                                best_routes = [r[:] for r in current_routes]
                                best_obj = current_obj
                                last_best_step = step_idx
                        break

                    else:
                        non_empty = [i for i in available_trucks if current_routes[i]]
                        if not non_empty:
                            continue
                        t_idx = non_empty[randrange(len(non_empty))]
                        cand_r = current_routes[t_idx][:]
                        pos = randrange(len(cand_r))
                        old_oid = cand_r[pos]

                        if unassigned and rand_float() < 0.75:
                            u_pos = randrange(len(unassigned))
                            new_oid = unassigned[u_pos]
                            cand_r[pos] = new_oid
                            feas, new_t_obj = fast_eval_route(cand_r, t_idx)
                            if not feas:
                                continue

                            delta = (new_t_obj - truck_objs[t_idx]) + order_data[new_oid][8] - order_data[old_oid][8]
                            moved = True
                            accept = False
                            if delta > 1e-9:
                                accept = True
                                accepted_better += 1
                            elif delta >= -1e-9:
                                accept = True
                                neutral_or_stuck += 1
                            elif rand_float() < exp(delta / temperature):
                                accept = True
                                accepted_worse += 1
                            else:
                                rejected_worse += 1

                            if accept:
                                current_routes[t_idx] = cand_r
                                truck_objs[t_idx] = new_t_obj
                                current_obj += delta
                                unassigned[u_pos] = old_oid
                                if current_obj > best_obj + 1e-9:
                                    best_routes = [r[:] for r in current_routes]
                                    best_obj = current_obj
                                    last_best_step = step_idx
                            break
                        else:
                            cand_r.pop(pos)
                            feas, new_t_obj = fast_eval_route(cand_r, t_idx)
                            if not feas:
                                continue

                            delta = (new_t_obj - truck_objs[t_idx]) - order_data[old_oid][8]
                            moved = True
                            accept = False
                            if delta > 1e-9:
                                accept = True
                                accepted_better += 1
                            elif delta >= -1e-9:
                                accept = True
                                neutral_or_stuck += 1
                            elif rand_float() < exp(delta / temperature):
                                accept = True
                                accepted_worse += 1
                            else:
                                rejected_worse += 1

                            if accept:
                                current_routes[t_idx] = cand_r
                                truck_objs[t_idx] = new_t_obj
                                current_obj += delta
                                unassigned.append(old_oid)
                                if current_obj > best_obj + 1e-9:
                                    best_routes = [r[:] for r in current_routes]
                                    best_obj = current_obj
                                    last_best_step = step_idx
                            break

                if not moved:
                    neutral_or_stuck += 1

        best_history.append(best_obj)
        current_history.append(current_obj)
        temp_history.append(temperature)
        temperature *= alpha

    elapsed_time = time.perf_counter() - start_time
    stats = _summarize_routes(
        best_routes, fleet, orders_map, cost_matrix, time_matrix, network, cfg,
        max_orders_per_truck=max_orders_per_truck,
    )

    return SAResult(
        routes=best_routes,
        total_profit=stats["total_profit"],
        truck_profits=stats["truck_profits"],
        truck_times=stats["truck_times"],
        truck_max_weights=stats["truck_max_weights"],
        best_history=best_history,
        current_history=current_history,
        accepted_better=accepted_better,
        accepted_worse=accepted_worse,
        rejected_worse=rejected_worse,
        elapsed_time_sec=round(elapsed_time, 4),
        neutral_or_stuck=neutral_or_stuck,
        temp_history=temp_history,
        total_objective=stats["total_objective"],
        total_lateness_penalty=stats["total_lateness_penalty"],
        total_rejection_penalty=stats["total_rejection_penalty"],
        total_overtime_cost=stats["total_overtime_cost"],
        total_overtime_hours=stats["total_overtime_hours"],
        last_best_step=last_best_step,
    )


def solve_regionalized_sa(
    network: NetworkInstance,
    num_zones: int = 2,
    t0: float = 600.0,
    t_min: float = 0.001,
    alpha: float = 0.999,
    l_steps: int = 3,
    seed: int = 42,
    cost_config: CostModelConfig | None = None,
    max_orders_per_truck: int = 10,
) -> SAResult:
    """Dzieli zlecenia i dostępną flotę na sektory kątowe względem Bazy A i uruchamia SA per rejon."""
    start_time = time.perf_counter()
    cfg = cost_config or network.cost_config
    fleet = network.fleet
    orders = network.orders
    orders_map = {o.id: o for o in orders}

    num_zones = max(1, int(num_zones))
    if num_zones == 1:
        res = sa_transport(
            cost_matrix=network.cost_matrix,
            time_matrix=network.time_matrix,
            orders=orders,
            fleet=fleet,
            t0=t0,
            t_min=t_min,
            alpha=alpha,
            l_steps=l_steps,
            seed=seed,
            network=network,
            cost_config=cfg,
            max_orders_per_truck=max_orders_per_truck,
        )
        res.zone_assignments = {o.id: 0 for o in orders}
        res.truck_zones = [0 for _ in fleet]
        return res

    available_indices = [i for i, t in enumerate(fleet) if t.is_available]
    if not available_indices or not orders:
        stats = _summarize_routes(
            [[] for _ in fleet], fleet, orders_map, network.cost_matrix, network.time_matrix, network, cfg,
            max_orders_per_truck=max_orders_per_truck,
        )
        return SAResult(
            routes=[[] for _ in fleet],
            total_profit=stats["total_profit"],
            truck_profits=stats["truck_profits"],
            truck_times=stats["truck_times"],
            truck_max_weights=stats["truck_max_weights"],
            best_history=[stats["total_objective"]],
            current_history=[stats["total_objective"]],
            temp_history=[t0],
            elapsed_time_sec=round(time.perf_counter() - start_time, 4),
            total_objective=stats["total_objective"],
            total_lateness_penalty=stats["total_lateness_penalty"],
            total_rejection_penalty=stats["total_rejection_penalty"],
            total_overtime_cost=stats["total_overtime_cost"],
            total_overtime_hours=stats["total_overtime_hours"],
            zone_assignments={o.id: 0 for o in orders},
            truck_zones=[-1 for _ in fleet],
        )

    eff_zones = min(num_zones, len(available_indices))
    center = network.cities_coords[0]
    sector_size = (2.0 * math.pi) / eff_zones

    zone_orders_map: dict[int, list[MapOrder]] = {z: [] for z in range(eff_zones)}
    order_zone: dict[int, int] = {}

    for o in orders:
        mid_x = 0.5 * (o.pickup_coords[0] + o.dropoff_coords[0])
        mid_y = 0.5 * (o.pickup_coords[1] + o.dropoff_coords[1])
        angle = math.atan2(mid_y - center[1], mid_x - center[0]) + math.pi
        z_idx = min(eff_zones - 1, int(angle / sector_size))
        zone_orders_map[z_idx].append(o)
        order_zone[o.id] = z_idx

    zone_trucks: dict[int, list[int]] = {z: [] for z in range(eff_zones)}
    truck_zones = [-1 for _ in fleet]
    for k, global_t_idx in enumerate(available_indices):
        if k < eff_zones:
            target_z = k
        else:
            target_z = max(
                range(eff_zones),
                key=lambda z: len(zone_orders_map[z]) / max(1, len(zone_trucks[z])),
            )
        zone_trucks[target_z].append(global_t_idx)
        truck_zones[global_t_idx] = target_z

    merged_routes: list[list[int]] = [[] for _ in fleet]
    zone_results: list[SAResult] = []

    for z_idx in range(eff_zones):
        z_orders = zone_orders_map[z_idx]
        z_truck_indices = zone_trucks[z_idx]
        z_fleet = [fleet[i] for i in z_truck_indices]

        z_res = sa_transport(
            cost_matrix=network.cost_matrix,
            time_matrix=network.time_matrix,
            orders=z_orders,
            fleet=z_fleet,
            t0=t0,
            t_min=t_min,
            alpha=alpha,
            l_steps=l_steps,
            seed=seed + z_idx * 101,
            network=network,
            cost_config=cfg,
            max_orders_per_truck=max_orders_per_truck,
        )
        zone_results.append(z_res)

        for local_i, global_i in enumerate(z_truck_indices):
            merged_routes[global_i] = z_res.routes[local_i]

    max_len = max(len(r.best_history) for r in zone_results)
    merged_best = np.zeros(max_len)
    merged_curr = np.zeros(max_len)
    longest_res = max(zone_results, key=lambda r: len(r.temp_history))

    for r in zone_results:
        bh = r.best_history + [r.best_history[-1]] * (max_len - len(r.best_history))
        ch = r.current_history + [r.current_history[-1]] * (max_len - len(r.current_history))
        merged_best += np.array(bh)
        merged_curr += np.array(ch)

    stats = _summarize_routes(
        merged_routes, fleet, orders_map, network.cost_matrix, network.time_matrix, network, cfg,
        max_orders_per_truck=max_orders_per_truck,
    )
    elapsed_time = time.perf_counter() - start_time
    last_best = int(np.argmax(merged_best))

    return SAResult(
        routes=merged_routes,
        total_profit=stats["total_profit"],
        truck_profits=stats["truck_profits"],
        truck_times=stats["truck_times"],
        truck_max_weights=stats["truck_max_weights"],
        best_history=merged_best.tolist(),
        current_history=merged_curr.tolist(),
        accepted_better=sum(r.accepted_better for r in zone_results),
        accepted_worse=sum(r.accepted_worse for r in zone_results),
        rejected_worse=sum(r.rejected_worse for r in zone_results),
        elapsed_time_sec=round(elapsed_time, 4),
        neutral_or_stuck=sum(r.neutral_or_stuck for r in zone_results),
        temp_history=list(longest_res.temp_history),
        total_objective=stats["total_objective"],
        total_lateness_penalty=stats["total_lateness_penalty"],
        total_rejection_penalty=stats["total_rejection_penalty"],
        total_overtime_cost=stats["total_overtime_cost"],
        total_overtime_hours=stats["total_overtime_hours"],
        last_best_step=last_best,
        zone_assignments=order_zone,
        truck_zones=truck_zones,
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
        avail_txt = "" if truck.is_available else " [URLOP]"
        print(f"ciężarówka_{truck.id} = {route}{avail_txt}")
        print(
            f"  Kierowca {truck.name} | "
            f"Czas pracy: {result.truck_times[idx]}h / {truck.max_time}h | "
            f"Max tonaż: {result.truck_max_weights[idx]}t / {truck.max_capacity}t"
        )
        print(f"  Sekwencja: {seq_str}")
        print(f"  Zysk: {result.truck_profits[idx]:+.2f} PLN\n")

    rejected = total_orders_count - completed_orders
    print(f"Zrealizowane zlecenia: {completed_orders} / {total_orders_count} (odrzucono {rejected})")
    print(f"Nadgodziny łącznie: {result.total_overtime_hours:.2f} h ({result.total_overtime_cost:.2f} PLN)")
    print(f"CAŁKOWITY ZYSK NETTO: {result.total_profit:+.2f} PLN")
    print(
        f"Ruchy SA: Δ więcej 0: {result.accepted_better} | Δ równe 0: {result.neutral_or_stuck} | "
        f"Metropolis: {result.accepted_worse} | odrzucone: {result.rejected_worse}"
    )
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
    plt.ylabel("Całkowita wartość funkcji celu [PLN]")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.show()
