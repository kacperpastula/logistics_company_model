"""Interaktywne stanowisko badawcze (Streamlit) dla problemu trasowania floty z SA."""

from __future__ import annotations

import math

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from logistics_company_project import data, problem, sa_transport

st.set_page_config(
    page_title="Optymalizacja Floty Transportowej (SA)",
    layout="wide",
)

st.title("Stanowisko badawcze: Symulowane Wyżarzanie (SA) w Problemie Transportowym")

# =====================================================================
# 1. MENU GŁÓWNE (SIDEBAR) - KONFIGURACJA FLOTY, KOSZTÓW, DRÓG I SA
# =====================================================================
with st.sidebar:
    st.header("1. Parametry floty i giełdy")
    num_trucks = st.slider("Liczba ciężarówek (M)", min_value=1, max_value=12, value=5)
    max_driver_time = st.number_input(
        "Maks. czas pracy kierowcy H_max [h]", min_value=10.0, max_value=90.0, value=45.0, step=1.0
    )
    num_orders = st.slider("Liczba zleceń na giełdzie (N)", min_value=5, max_value=100, value=40)

    # [ZMIANA] Wybór 1 lub 2 baz logistycznych
    num_bases = st.radio(
        "Liczba baz logistycznych",
        options=[1, 2],
        index=0,
        horizontal=True,
        help="1 baza centralna [150, 150] lub 2 bazy: Baza A [90, 150] i Baza B [210, 150].",
    )
    return_to_nearest_base = False
    if num_bases == 2:
        return_to_nearest_base = st.checkbox(
            "Powrót do bliższej bazy (zamiast macierzystej)",
            value=True,
            help="Gdy zaznaczone, ciężarówka po ostatnim zleceniu zjeżdża do tańszej/bliższej bazy (A lub B).",
        )

    # [ZMIANA] Tooltip wyjaśniający działanie data_seed
    data_seed = st.number_input(
        "Ziarno losowości danych (data_seed)",
        min_value=0,
        value=42,
        step=1,
        help=(
            "Steruje generatorem pseudolosowym mapy i giełdy: rozmieszczeniem 100 miast, "
            "parami miast w zleceniach, wagą (4–23 t), czasem obsługi (1–2 h), stawką frachtową "
            "oraz listą blokad. Ten sam data_seed daje zawsze identyczny problem wejściowy."
        ),
    )

    # [ZMIANA] Dowolny tonaż (także nieparzysty), urlop kierowcy, baza macierzysta i miasto zameldowania
    with st.expander("Konfiguracja floty (tonaż, urlop, baza, dom)"):
        custom_caps: list[float] = []
        custom_avail: list[bool] = []
        custom_bases: list[int] = []
        custom_home_cities: list[int | None] = []

        default_odd_even = [22.0, 15.0, 19.0, 24.0, 17.0, 21.0, 13.0, 23.0, 16.0, 20.0, 18.0, 14.0]
        for i in range(num_trucks):
            st.markdown(f"**Ciężarówka K_{i + 1}**")
            c1, c2 = st.columns([1.15, 1.0])
            with c1:
                cap = st.number_input(
                    f"DMC [t] (K_{i + 1})",
                    min_value=1.0,
                    max_value=40.0,
                    value=default_odd_even[i % len(default_odd_even)],
                    step=1.0,
                    key=f"cap_{i}",
                )
            with c2:
                avail = st.checkbox("Dostępny", value=True, key=f"avail_{i}", help="Odznacz, aby ustawić urlop kierowcy.")

            base_choice = 0
            if num_bases == 2:
                b_lbl = st.selectbox(
                    f"Baza macierzysta (K_{i + 1})",
                    options=["Baza A", "Baza B"],
                    index=i % 2,
                    key=f"base_{i}",
                )
                base_choice = 0 if b_lbl == "Baza A" else 1

            hc_raw = st.number_input(
                f"Miasto powrotu kierowcy (K_{i + 1}, 0=baza)",
                min_value=0,
                max_value=100,
                value=0,
                step=1,
                key=f"hc_{i}",
                help="Opcjonalny adres zameldowania kierowcy (nr miasta 1–100). 0 oznacza powrót do bazy.",
            )
            custom_caps.append(float(cap))
            custom_avail.append(bool(avail))
            custom_bases.append(base_choice)
            custom_home_cities.append(None if hc_raw == 0 else int(hc_raw))

    # [ZMIANA] Sekcja kosztów operacyjnych, nadgodzin (>40h) i tachografu
    with st.expander("2. Koszty, nadgodziny i tachograf"):
        overtime_threshold = st.number_input(
            "Próg nadgodzin [h]", min_value=1.0, max_value=80.0, value=40.0, step=1.0
        )
        overtime_rate = st.number_input(
            "Dopłata za nadgodziny [PLN/h]",
            min_value=0.0,
            max_value=1000.0,
            value=100.0,
            step=10.0,
            help="Dodatkowy koszt za każdą godzinę pracy kierowcy powyżej progu (np. >40 h).",
        )
        maintenance_rate = st.number_input(
            "Eksploatacja i naprawy [PLN/km]", min_value=0.0, max_value=5.0, value=0.45, step=0.05
        )
        toll_rate = st.number_input(
            "Stawka e-myta / autostrad (>120 km) [PLN/km]", min_value=0.0, max_value=3.0, value=0.35, step=0.05
        )
        pay_handling_time = st.checkbox(
            "Płatny czas załadunku/rozładunku", value=True
        )
        enable_tachograph_breaks = st.checkbox(
            "Jawne przerwy tachografu (45 min co 4.5 h jazdy)",
            value=True,
            help="Wlicza obowiązkowe przerwy w trasie i pokazuje je na harmonogramie Gantta.",
        )

    # [ZMIANA] Sekcja warunków drogowych, okien czasowych (awizacji) i priorytetów
    with st.expander("3. Warunki drogowe, awizacje i priorytety"):
        blocked_prob = st.slider(
            "Blokada odcinka (I_ab = 0)",
            min_value=0.0,
            max_value=0.30,
            value=0.0,
            step=0.05,
            help=(
                "Prawdopodobieństwo zamknięcia pustego odcinka między rozładunkiem zlecenia i "
                "a załadunkiem j (asymetrycznie). Wpisuje nieskończony koszt/czas do macierzy, "
                "wymuszając odrzucenie takiej kolejności. Wyjazdy/powroty z bazy nie są blokowane."
            ),
        )
        tonnage_limit_prob = st.slider(
            "Zakazy tonażowe (prawdop.)",
            min_value=0.0,
            max_value=0.30,
            value=0.0,
            step=0.05,
            help="Wybrane odcinki dostają limit DMC (12–20 t). Cięższe ciężarówki nie mogą nimi przejechać.",
        )
        detour_prob = st.slider(
            "Objazdy / roboty drogowe (prawdop.)",
            min_value=0.0,
            max_value=0.30,
            value=0.0,
            step=0.05,
            help="Wydłuża dystans, czas i koszty wybranych odcinków zamiast całkowicie je zamykać.",
        )
        detour_multiplier = st.number_input(
            "Mnożnik długości objazdu", min_value=1.1, max_value=2.5, value=1.4, step=0.1
        )
        enable_time_windows = st.checkbox(
            "Włącz okna czasowe (awizacje)",
            value=False,
            help="Zbyt wczesny przyjazd oznacza oczekiwanie, spóźnienie nalicza miękką karę.",
        )
        late_penalty_per_hour = st.number_input(
            "Kara za spóźnienie [PLN/h]",
            min_value=0.0,
            max_value=1000.0,
            value=120.0,
            step=20.0,
            disabled=not enable_time_windows,
        )
        enable_priorities = st.checkbox(
            "Włącz priorytety zleceń (P1/P2/P3)",
            value=False,
            help="Odrzucenie zlecenia wysokiego (P2) daje karę 250 PLN, krytycznego (P3) — 600 PLN.",
        )

    st.divider()
    st.header("4. Parametry algorytmu SA")

    # [ZMIANA] Tryb globalny vs rejonizacja (dekompozycja kierunkowa)
    opt_mode = st.radio(
        "Tryb optymalizacji",
        options=["Globalne SA (cała flota)", "Rejonizacja (sektory)"],
        index=0,
    )
    num_zones = 1
    if opt_mode.startswith("Rejonizacja"):
        num_zones = st.slider("Liczba sektorów (rejonów)", min_value=2, max_value=4, value=2)

    t0 = st.number_input("Temperatura początkowa (T0)", min_value=10.0, max_value=5000.0, value=600.0, step=50.0)
    alpha = st.select_slider(
        "Współczynnik schładzania (α)",
        options=[0.90, 0.95, 0.98, 0.99, 0.995, 0.999],
        value=0.999,
    )
    l_steps = st.slider("Liczba prób na temperaturę (L)", min_value=1, max_value=25, value=3)
    t_min = st.number_input(
        "Temperatura końcowa (T_min)", min_value=0.0001, max_value=10.0, value=0.001, format="%.4f"
    )

    # [ZMIANA] Ukrycie/opisanie sa_seed z wyjaśnieniem jego roli w badaniach
    with st.expander("Zaawansowane (powtarzalność SA)"):
        sa_seed = st.number_input(
            "Ziarno losowości SA (sa_seed)",
            min_value=0,
            value=42,
            step=1,
            help=(
                "SA jest algorytmem losowym (losuje operator ruchu, zlecenia i akceptację Metropolisa). "
                "sa_seed gwarantuje pełną powtarzalność przebiegu (np. do porównań T0 i obrony projektu). "
                "W eksperymentach PB1–PB5 uruchamiamy SA dla sa_seed = 1..30."
            ),
        )

    run_btn = st.button("Uruchom optymalizację SA", type="primary", use_container_width=True)


def build_cost_config() -> data.CostModelConfig:
    return data.CostModelConfig(
        toll_rate=float(toll_rate),
        maintenance_rate=float(maintenance_rate),
        overtime_threshold=float(overtime_threshold),
        overtime_rate=float(overtime_rate),
        pay_handling_time=bool(pay_handling_time),
        enable_tachograph_breaks=bool(enable_tachograph_breaks),
        late_penalty_per_hour=float(late_penalty_per_hour),
        detour_multiplier=float(detour_multiplier),
        return_to_nearest_base=bool(return_to_nearest_base),
    )


def compute_empty_shares(
    routes: list[list[int]],
    fleet: list[data.Truck],
    orders_map: dict[int, data.MapOrder],
    network: data.NetworkInstance,
    cfg: data.CostModelConfig,
) -> tuple[float, float, float, float]:
    """Zwraca (udział_pustych_koszt_%, udział_pustych_km_%, puste_km, łączne_km)."""
    total_empty_cost = 0.0
    total_all_cost = 0.0
    total_empty_km = 0.0
    total_all_km = 0.0

    for truck, route in zip(fleet, routes):
        bd = problem.get_route_cost_breakdown(
            route, orders_map, network.cost_matrix, network.time_matrix,
            truck=truck, network=network, cost_config=cfg,
        )
        empty_c = bd["base_out_cost"] + bd["empty_between_cost"] + bd["base_return_cost"]
        total_empty_cost += empty_c
        total_all_cost += empty_c + bd["loaded_cost"] + bd["overtime_cost"]
        total_empty_km += bd["empty_distance"]
        total_all_km += bd["total_distance"]

    cost_pct = (total_empty_cost / total_all_cost * 100.0) if total_all_cost > 0 else 0.0
    km_pct = (total_empty_km / total_all_km * 100.0) if total_all_km > 0 else 0.0
    return cost_pct, km_pct, total_empty_km, total_all_km


# =====================================================================
# GŁÓWNE ZAKŁADKI STANOWISKA BADAWCZEGO
# =====================================================================
tab_single, tab_experiments = st.tabs(
    ["Symulacja pojedyncza (Mapa, Trasy i Harmonogram)", "Eksperymenty masowe (PB1–PB5, 30 powtórzeń)"]
)

# ---------------------------------------------------------------------
# ZAKŁADKA 1: SYMULACJA POJEDYNCZA
# ---------------------------------------------------------------------
with tab_single:
    if "sa_state" not in st.session_state or run_btn:
        with st.spinner("Trwa optymalizacja tras algorytmem SA..."):
            cfg_now = build_cost_config()
        network = data.generate_city_network_instance(
            num_cities=100,
            num_trucks=num_trucks,
            num_orders=num_orders,
            custom_capacities=custom_caps,
            custom_availability=custom_avail,
            custom_home_bases=custom_bases,
            custom_home_cities=custom_home_cities,
            max_driver_time=max_driver_time,
            num_bases=num_bases,
            blocked_prob=float(blocked_prob),
            tonnage_limit_prob=float(tonnage_limit_prob),
            detour_prob=float(detour_prob),
            enable_time_windows=bool(enable_time_windows),
            enable_priorities=bool(enable_priorities),
            cost_config=cfg_now,
            seed=int(data_seed),
        )

        orders_map = {o.id: o for o in network.orders}
        greedy_routes = problem.generate_initial_solution(
            network.orders, network.fleet, orders_map,
            network.cost_matrix, network.time_matrix,
            network=network, cost_config=cfg_now,
        )
        greedy_stats = sa_transport._summarize_routes(
            greedy_routes, network.fleet, orders_map,
            network.cost_matrix, network.time_matrix, network, cfg_now,
        )

        if opt_mode.startswith("Rejonizacja"):
            result = sa_transport.solve_regionalized_sa(
                network=network,
                num_zones=num_zones,
                t0=float(t0),
                t_min=float(t_min),
                alpha=float(alpha),
                l_steps=int(l_steps),
                seed=int(sa_seed),
                cost_config=cfg_now,
            )
        else:
            result = sa_transport.sa_transport(
                cost_matrix=network.cost_matrix,
                time_matrix=network.time_matrix,
                orders=network.orders,
                fleet=network.fleet,
                t0=float(t0),
                t_min=float(t_min),
                alpha=float(alpha),
                l_steps=int(l_steps),
                seed=int(sa_seed),
                network=network,
                cost_config=cfg_now,
            )

        is_valid, _ = problem.evaluate_solution(
            result.routes, network.fleet, orders_map,
            network.cost_matrix, network.time_matrix,
            network=network, cost_config=cfg_now,
        )

        st.session_state["sa_state"] = {
            "network": network,
            "cost_config": cfg_now,
            "orders_map": orders_map,
            "greedy_profit": greedy_stats["total_profit"],
            "result": result,
            "is_valid": is_valid,
            "opt_mode": opt_mode,
            "num_zones": num_zones,
            "t0": float(t0),
        }

    state = st.session_state["sa_state"]
    network: data.NetworkInstance = state["network"]
    cfg: data.CostModelConfig = state["cost_config"]
    result: sa_transport.SAResult = state["result"]
    fleet: list[data.Truck] = network.fleet
    orders: list[data.MapOrder] = network.orders
    orders_map: dict[int, data.MapOrder] = state["orders_map"]
    cities_coords: np.ndarray = network.cities_coords

    empty_cost_pct, empty_km_pct, empty_km_val, all_km_val = compute_empty_shares(
        result.routes, fleet, orders_map, network, cfg
    )
    completed_ids = {oid for route in result.routes for oid in route}
    improvement_pct = (
        ((result.total_profit - state["greedy_profit"]) / abs(state["greedy_profit"]) * 100.0)
        if state["greedy_profit"] != 0
        else 0.0
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Zysk netto floty", f"{result.total_profit:,.2f} PLN", f"{improvement_pct:+.1f}% vs zachłanny")
    k2.metric("Start (zachłanny)", f"{state['greedy_profit']:,.2f} PLN")
    k3.metric("Zrealizowane zlecenia", f"{len(completed_ids)} / {len(orders)}", f"Odrzucono: {len(orders) - len(completed_ids)}")
    k4.metric("Puste przebiegi (koszt)", f"{empty_cost_pct:.1f}%", f"Puste km: {empty_km_pct:.1f}% ({empty_km_val:.0f}/{all_km_val:.0f} km)")
    k5.metric("Nadgodziny", f"{result.total_overtime_cost:,.2f} PLN", f"{result.total_overtime_hours:.2f} h > {cfg.overtime_threshold:.0f} h")
    k6.metric("Ograniczenia twarde", "SPEŁNIONE" if state["is_valid"] else "BŁĄD", f"Czas SA: {result.elapsed_time_sec:.3f} s")

    if result.total_lateness_penalty > 0 or result.total_rejection_penalty > 0:
        st.info(
            f"Kary miękkie / priorytety uwzględnione w funkcji celu SA: "
            f"spóźnienia na awizacje = **-{result.total_lateness_penalty:.2f} PLN** | "
            f"odrzucenia P2/P3 = **-{result.total_rejection_penalty:.2f} PLN** | "
            f"wartość funkcji celu Φ(x*) = **{result.total_objective:,.2f} PLN**"
        )

    st.divider()

    col_map, col_trucks = st.columns([1.4, 1.05])

    with col_trucks:
        st.subheader("Przydział tras do floty")
        truck_options = ["Wszystkie ciężarówki"] + [
            (
                f"Ciężarówka {t.id} ({t.name}) [URLOP]"
                if not t.is_available
                else f"Ciężarówka {t.id} ({t.name}) | Zysk: {result.truck_profits[idx]:+.2f} PLN"
            )
            for idx, t in enumerate(fleet)
        ]
        selected_label = st.selectbox("Podświetl na mapie i pokaż szczegóły:", truck_options)
        selected_idx = truck_options.index(selected_label) - 1

        for idx, (truck, route) in enumerate(zip(fleet, result.routes)):
            with st.container(border=True):
                bd = problem.get_route_cost_breakdown(
                    route, orders_map, network.cost_matrix, network.time_matrix,
                    truck=truck, network=network, cost_config=cfg,
                )

                badges = []
                if not truck.is_available:
                    badges.append("URLOP")
                if len(network.bases_coords) > 1:
                    badges.append(bd["start_base_label"])
                if truck.home_city is not None:
                    badges.append(f"Dom: M{truck.home_city}")
                if result.truck_zones is not None and result.truck_zones[idx] >= 0:
                    badges.append(f"Rejon {result.truck_zones[idx] + 1}")
                badge_str = f" `[{', '.join(badges)}]`" if badges else ""

                st.markdown(
                    f"**Ciężarówka {truck.id} ({truck.name})**{badge_str} | "
                    f"Zysk: **`{result.truck_profits[idx]:+.2f} PLN`**"
                )
                st.caption(
                    f"Czas: {bd['total_time']:.2f}h / {truck.max_time:.0f}h (przerwy: {bd['break_time']:.2f}h) | "
                    f"Max tonaż: {result.truck_max_weights[idx]:.0f}t / {truck.max_capacity:.0f}t | "
                    f"Dystans: {bd['total_distance']:.0f} km (puste: {bd['empty_distance']:.0f} km) | "
                    f"Zlecenia: {len(route)} / 10"
                )

                if bd["overtime_hours"] > 0:
                    st.caption(
                        f":orange[Nadgodziny: +{bd['overtime_hours']:.2f} h powyżej {cfg.overtime_threshold:.0f} h "
                        f"(dopłata: -{bd['overtime_cost']:.2f} PLN)]"
                    )

                seq_txt = " → ".join([bd["start_base_label"]] + [f"Z{oid}" for oid in route] + [bd["end_target_label"]])
                st.code(seq_txt, language=None)

                # [ZMIANA] Szczegółowe rozbicie kosztów i tabela trasy krok po kroku po wybraniu ciężarówki
                if selected_idx == idx:
                    st.markdown("**Rozbicie finansowe trasy:**")
                    st.write(
                        f"- Przychód ze stawek frachtowych: **+{bd['revenue']:.2f} PLN**\n"
                        f"- 1. Pusty wyjazd ({bd['start_base_label']}): **-{bd['base_out_cost']:.2f} PLN**\n"
                        f"- 2. Przejazdy z ładunkiem ({bd['loaded_distance']:.1f} km): **-{bd['loaded_cost']:.2f} PLN**\n"
                        f"- 3. Puste przejazdy między zleceniami: **-{bd['empty_between_cost']:.2f} PLN**\n"
                        f"- 4. Pusty powrót ({bd['end_target_label']}): **-{bd['base_return_cost']:.2f} PLN**\n"
                        f"- 5. Nadgodziny ({bd['overtime_hours']:.2f} h): **-{bd['overtime_cost']:.2f} PLN**\n"
                        f"- *W rozbiciu rodzajowym: paliwo {bd['fuel_cost']:.2f} | kierowca {bd['driver_cost']:.2f} | "
                        f"e-myto {bd['toll_cost']:.2f} | eksploatacja {bd['maintenance_cost']:.2f} PLN*"
                    )
                    if bd["lateness_penalty"] > 0:
                        st.caption(f"Spóźnienia na awizacje: {bd['lateness_hours']:.2f} h (kara: -{bd['lateness_penalty']:.2f} PLN)")

                    if bd["steps"]:
                        st.markdown("**Szczegółowy przebieg trasy (krok po kroku):**")
                        st.dataframe(
                            pd.DataFrame(bd["steps"]),
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.caption("Ciężarówka pozostaje w bazie (brak przydzielonych zleceń).")

    with col_map:
        st.subheader("Mapa sieci 100 miast i tras floty")

        # [ZMIANA] Filtry czytelności mapy
        mc1, mc2, mc3, mc4 = st.columns(4)
        show_empty_all = mc1.checkbox("Puste (wszystkie)", value=False, help="Dla pojedynczej ciężarówki puste przebiegi są zawsze widoczne.")
        show_labels_all = mc2.checkbox("Etykiety Z_i", value=False, help="Dla pojedynczej ciężarówki etykiety są zawsze widoczne.")
        show_road_issues = mc3.checkbox("Blokady / zakazy", value=False, help="Pokazuje wybrane blokady dróg, zakazy tonażowe i objazdy.")
        show_zones = mc4.checkbox(
            "Sektory rejonów",
            value=(result.zone_assignments is not None),
            disabled=(result.zone_assignments is None),
        )

        fig_map, ax = plt.subplots(figsize=(8.2, 6.6))

        # Sektory rejonizacji
        if show_zones and result.zone_assignments is not None and state["opt_mode"].startswith("Rejonizacja"):
            eff_z = max(result.zone_assignments.values()) + 1 if result.zone_assignments else 1
            if eff_z >= 2:
                cx, cy = cities_coords[0]
                for z_i in range(eff_z):
                    ang = -math.pi + z_i * (2.0 * math.pi / eff_z)
                    ax.plot(
                        [cx, cx + 240 * math.cos(ang)],
                        [cy, cy + 240 * math.sin(ang)],
                        linestyle=":",
                        color="slategray",
                        linewidth=1.4,
                        zorder=0,
                    )
                    mid_ang = ang + math.pi / eff_z
                    tx = np.clip(cx + 125 * math.cos(mid_ang), 18, 282)
                    ty = np.clip(cy + 125 * math.sin(mid_ang), 18, 282)
                    ax.text(
                        tx, ty, f"Rejon {z_i + 1}",
                        fontsize=9, color="slategray", ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.65, edgecolor="none"),
                    )

        # Miasta tła
        ax.scatter(
            cities_coords[1:, 0],
            cities_coords[1:, 1],
            c="#cbd5e1",
            s=18,
            zorder=1,
            label="Miasta (100)",
        )

        # [ZMIANA] Wizualizacja blokad, zakazów tonażowych i objazdów (limit próbek dla czytelności)
        if show_road_issues:
            drawn_blocks = 0
            drawn_limits = 0
            drawn_detours = 0
            n_ord = len(orders)
            for i in range(1, n_ord + 1):
                p_drop = orders_map[i].dropoff_coords
                for j in range(1, n_ord + 1):
                    if i == j:
                        continue
                    p_pick = orders_map[j].pickup_coords
                    if network.blocked_matrix[i, j] and drawn_blocks < 40:
                        ax.plot([p_drop[0], p_pick[0]], [p_drop[1], p_pick[1]], color="red", linestyle=":", alpha=0.35, linewidth=0.9, zorder=1)
                        drawn_blocks += 1
                    elif not math.isinf(network.weight_limit_matrix[i, j]) and drawn_limits < 40:
                        ax.plot([p_drop[0], p_pick[0]], [p_drop[1], p_pick[1]], color="purple", linestyle="-.", alpha=0.3, linewidth=0.9, zorder=1)
                        drawn_limits += 1
                    elif network.detour_matrix[i, j] and drawn_detours < 40:
                        ax.plot([p_drop[0], p_pick[0]], [p_drop[1], p_pick[1]], color="goldenrod", linestyle=":", alpha=0.35, linewidth=0.9, zorder=1)
                        drawn_detours += 1

        # Bazy logistyczne (1 lub 2)
        ax.scatter(
            network.bases_coords[0, 0], network.bases_coords[0, 1],
            c="black", marker="s", s=120, zorder=6,
            label="Baza" if len(network.bases_coords) == 1 else "Baza A",
        )
        if len(network.bases_coords) > 1:
            ax.scatter(
                network.bases_coords[1, 0], network.bases_coords[1, 1],
                c="navy", marker="s", s=120, zorder=6,
                label="Baza B",
            )

        colors = plt.cm.tab10.colors
        for idx, (truck, route) in enumerate(zip(fleet, result.routes)):
            if not route:
                continue
            if selected_idx != -1 and selected_idx != idx:
                continue

            color = colors[idx % len(colors)]
            bd = problem.get_route_cost_breakdown(
                route, orders_map, network.cost_matrix, network.time_matrix,
                truck=truck, network=network, cost_config=cfg,
            )
            start_b_idx = 0 if bd["start_base_label"] in ("Baza", "Baza A") else 1
            curr_pos = network.bases_coords[start_b_idx]

            draw_empty = (selected_idx == idx) or show_empty_all
            draw_labels = (selected_idx == idx) or show_labels_all

            for step_i, oid in enumerate(route):
                order = orders_map[oid]
                p_start = np.array(order.pickup_coords)
                p_end = np.array(order.dropoff_coords)

                if draw_empty:
                    ax.plot(
                        [curr_pos[0], p_start[0]],
                        [curr_pos[1], p_start[1]],
                        linestyle="--",
                        color=color,
                        alpha=0.55,
                        linewidth=1.25,
                        zorder=2,
                    )

                lbl = f"K_{idx + 1}" if step_i == 0 else None
                ax.plot(
                    [p_start[0], p_end[0]],
                    [p_start[1], p_end[1]],
                    linestyle="-",
                    color=color,
                    linewidth=2.5 if selected_idx == idx else 2.0,
                    alpha=0.95 if selected_idx == idx else 0.85,
                    zorder=3,
                    label=lbl,
                )
                # Strzałka kierunku przy widoku pojedynczej ciężarówki
                if selected_idx == idx:
                    mid = 0.5 * (p_start + p_end)
                    vec = p_end - p_start
                    norm = np.linalg.norm(vec)
                    if norm > 5.0:
                        ax.annotate(
                            "",
                            xy=mid + 0.08 * vec,
                            xytext=mid - 0.08 * vec,
                            arrowprops=dict(arrowstyle="->", color=color, lw=2.0),
                            zorder=4,
                        )

                ax.scatter([p_start[0]], [p_start[1]], color=color, s=30, zorder=4)
                if draw_labels:
                    ax.annotate(
                        f"Z{oid}",
                        (p_start[0] + 2, p_start[1] + 2),
                        fontsize=7.5,
                        fontweight="bold",
                        zorder=5,
                    )
                curr_pos = p_end

            # Odcinek powrotny (do domu kierowcy lub bazy)
            if truck.home_city is not None:
                ret_pos = cities_coords[truck.home_city]
                ax.scatter([ret_pos[0]], [ret_pos[1]], color=color, marker="D", s=65, edgecolor="black", zorder=6)
                if draw_labels:
                    ax.annotate(f"Dom K_{truck.id}", (ret_pos[0] + 3, ret_pos[1] - 4), fontsize=7.5)
            else:
                end_b_idx = 0 if bd["end_target_label"] in ("Baza", "Baza A") else 1
                ret_pos = network.bases_coords[end_b_idx]

            if draw_empty:
                ax.plot(
                    [curr_pos[0], ret_pos[0]],
                    [curr_pos[1], ret_pos[1]],
                    linestyle="--",
                    color=color,
                    alpha=0.55,
                    linewidth=1.25,
                    zorder=2,
                )

        ax.set_xlim(0, 300)
        ax.set_ylim(0, 300)
        ax.set_xlabel("Współrzędna X [km]")
        ax.set_ylabel("Współrzędna Y [km]")
        ax.set_title("Ciągła linia = przejazd z ładunkiem | Przerywana = pusty przebieg")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=5, fontsize=8, frameon=False)
        fig_map.tight_layout()
        st.pyplot(fig_map)
        plt.close(fig_map)

    st.divider()

    # [ZMIANA] Wykres Gantta — harmonogram pracy kierowców (jazda, obsługa, puste przejazdy, przerwy, awizacje)
    st.subheader("Harmonogram pracy kierowców (wykres Gantta)")
    gantt_indices = [selected_idx] if selected_idx != -1 else [i for i, r in enumerate(result.routes) if r]
    if not gantt_indices:
        st.info("Brak aktywnych tras do wyświetlenia na harmonogramie.")
    else:
        fig_g, ax_g = plt.subplots(figsize=(12, max(2.8, 0.72 * len(gantt_indices) + 1.4)))
        color_map = {
            "Z ŁADUNKIEM": "#16a34a",
            "ZAŁADUNEK / ROZŁADUNEK": "#2563eb",
            "PUSTY WYJAZD Z BAZY": "#94a3b8",
            "PUSTY MIĘDZY ZLECENIAMI": "#64748b",
            "POWRÓT PUSTY": "#94a3b8",
            "PRZERWA (Tachograf)": "#f59e0b",
            "OCZEKIWANIE (Awizacja)": "#8b5cf6",
        }
        y_labels = []
        max_end = cfg.overtime_threshold + 2.0
        for row_i, t_idx in enumerate(gantt_indices):
            truck = fleet[t_idx]
            route = result.routes[t_idx]
            bd = problem.get_route_cost_breakdown(
                route, orders_map, network.cost_matrix, network.time_matrix,
                truck=truck, network=network, cost_config=cfg,
            )
            y_labels.append(f"K_{truck.id} ({bd['total_time']:.1f} h)")
            for st_item in bd["steps"]:
                s_type = st_item["Typ odcinka"]
                if s_type.startswith("NADGODZINY"):
                    continue
                s_start = st_item["Start [h]"]
                s_dur = st_item["Czas [h]"]
                if s_dur <= 0:
                    continue
                max_end = max(max_end, s_start + s_dur + 1.0, truck.max_time + 1.0)
                c = color_map.get(s_type, "#cbd5e1")
                ax_g.broken_barh([(s_start, s_dur)], (row_i - 0.34, 0.68), facecolors=c, edgecolor="white", linewidth=0.5)
                if s_type == "Z ŁADUNKIEM" and s_dur >= 1.4:
                    z_short = st_item["Zlecenie"].split(" ")[0]
                    ax_g.text(
                        s_start + s_dur / 2.0, row_i, z_short,
                        ha="center", va="center", color="white", fontsize=7, fontweight="bold",
                    )

        ax_g.axvline(cfg.overtime_threshold, color="darkorange", linestyle="--", linewidth=1.6, label=f"Próg nadgodzin ({cfg.overtime_threshold:.0f} h)")
        ax_g.axvline(fleet[gantt_indices[0]].max_time, color="crimson", linestyle=":", linewidth=1.6, label=f"Limit H_max ({fleet[gantt_indices[0]].max_time:.0f} h)")
        ax_g.set_yticks(range(len(gantt_indices)))
        ax_g.set_yticklabels(y_labels)
        ax_g.invert_yaxis()
        ax_g.set_xlim(0, max_end)
        ax_g.set_xlabel("Czas pracy od startu zmiany [h]")
        ax_g.grid(True, axis="x", linestyle=":", alpha=0.5)

        legend_patches = [
            mpatches.Patch(color="#16a34a", label="Z ładunkiem"),
            mpatches.Patch(color="#2563eb", label="Załadunek / rozładunek"),
            mpatches.Patch(color="#64748b", label="Pusty przebieg"),
            mpatches.Patch(color="#f59e0b", label="Przerwa tachografu (45 min)"),
            mpatches.Patch(color="#8b5cf6", label="Oczekiwanie (awizacja)"),
            plt.Line2D([0], [0], color="darkorange", linestyle="--", lw=1.6, label=f"Próg nadgodzin ({cfg.overtime_threshold:.0f} h)"),
            plt.Line2D([0], [0], color="crimson", linestyle=":", lw=1.6, label=f"H_max ({fleet[gantt_indices[0]].max_time:.0f} h)"),
        ]
        ax_g.legend(handles=legend_patches, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=8, frameon=False)
        fig_g.tight_layout()
        st.pyplot(fig_g)
        plt.close(fig_g)

    st.divider()

    col_chart, col_orders = st.columns([1.05, 1.15])

    with col_chart:
        st.subheader("Przebieg optymalizacji SA (fazy wg temperatury)")
        fig_conv, ax_c = plt.subplots(figsize=(7.2, 4.4))
        ax_c.plot(result.current_history, label="Bieżący stan Φ(x_a)", alpha=0.5, linewidth=0.85)
        ax_c.plot(
            result.best_history,
            label="Rekord globalny Φ(x*)",
            linestyle="--",
            color="darkorange",
            linewidth=2.0,
        )

        # [ZMIANA] Fazy wyznaczane na podstawie rzeczywistej temperatury T względem T0 (zamiast sztywnego 1/3)
        if result.temp_history and len(result.temp_history) == len(result.best_history):
            temps = np.array(result.temp_history)
            t0_ref = float(temps[0])
            p1_candidates = np.where(temps <= 0.25 * t0_ref)[0]
            p2_candidates = np.where(temps <= 0.03 * t0_ref)[0]
            p1 = int(p1_candidates[0]) if len(p1_candidates) > 0 else len(temps) // 3
            p2 = int(p2_candidates[0]) if len(p2_candidates) > 0 else 2 * len(temps) // 3

            if 0 < p1 < p2 < len(temps):
                ax_c.axvline(p1, color="gray", linestyle=":", alpha=0.7)
                ax_c.axvline(p2, color="gray", linestyle=":", alpha=0.7)
                y_top = max(result.best_history)
                ax_c.text(p1 * 0.5, y_top, "Faza I:\nWysoka T", ha="center", va="top", fontsize=7.5, color="dimgray")
                ax_c.text((p1 + p2) * 0.5, y_top, "Faza II:\nSchładzanie", ha="center", va="top", fontsize=7.5, color="dimgray")
                ax_c.text((p2 + len(temps)) * 0.5, y_top, "Faza III:\nKrystalizacja", ha="center", va="top", fontsize=7.5, color="dimgray")

            ax_t = ax_c.twinx()
            ax_t.plot(result.temp_history, color="gray", linestyle=":", alpha=0.45, linewidth=1.0, label="Temperatura T")
            ax_t.set_ylabel("Temperatura T", color="gray")
            ax_t.tick_params(axis="y", labelcolor="gray")

        # Linia ostatniej poprawy rekordu
        if result.last_best_step > 0:
            ax_c.axvline(
                result.last_best_step,
                color="green",
                linestyle="-.",
                alpha=0.65,
                linewidth=1.1,
                label=f"Ostatnia poprawa (krok {result.last_best_step})",
            )

        ax_c.set_xlabel("Krok chłodzenia")
        ax_c.set_ylabel("Wartość funkcji celu Φ [PLN]")
        ax_c.legend(loc="lower right", fontsize=8)
        ax_c.grid(True, linestyle=":", alpha=0.55)
        fig_conv.tight_layout()
        st.pyplot(fig_conv)
        plt.close(fig_conv)

        total_worse = result.accepted_worse + result.rejected_worse
        acc_worse_pct = (result.accepted_worse / total_worse * 100.0) if total_worse > 0 else 0.0
        st.caption(
            f"Ruchy SA: poprawiające (Δ>0) = {result.accepted_better} | "
            f"neutralne/brak ruchu (Δ=0) = {result.neutral_or_stuck} | "
            f"Metropolis (Δ<0, przyj.) = {result.accepted_worse} ({acc_worse_pct:.1f}%) | "
            f"odrzucone (Δ<0) = {result.rejected_worse}"
        )

    with col_orders:
        st.subheader("Pula zleceń z giełdy (Przyjęte vs Odrzucone)")
        order_to_truck = {
            oid: f"Ciężarówka {fleet[t_idx].id} ({fleet[t_idx].name})"
            for t_idx, route in enumerate(result.routes)
            for oid in route
        }

        rows = []
        for o in orders:
            assigned_to = order_to_truck.get(o.id, "ODRZUCONE (Giełda)")
            flags = []
            if not math.isinf(o.loaded_weight_limit):
                flags.append(f"Limit {o.loaded_weight_limit:.0f}t")
            if o.has_detour:
                flags.append("Objazd")

            row_dict = {
                "ID": f"Z{o.id}",
                "Status": "Przyjęte" if o.id in order_to_truck else "Odrzucone",
                "Przypisanie": assigned_to,
                "Trasa": f"M{o.pickup_city} → M{o.dropoff_city}",
                # [ZMIANA] Dodanie dystansu [km] oraz rozbitego czasu jazdy/obsługi
                "Dystans [km]": o.loaded_distance,
                "Jazda [h]": o.loaded_drive_time,
                "Obsługa [h]": o.handling_time,
                "Waga [t]": o.weight,
                "Stawka [PLN]": o.revenue,
                "Koszt ład. [PLN]": o.loaded_cost,
                "Marża baz. [PLN]": round(o.revenue - o.loaded_cost, 2),
            }
            if result.zone_assignments is not None:
                row_dict["Rejon"] = result.zone_assignments.get(o.id, 0) + 1
            if enable_priorities or any(ord_i.priority > 1 for ord_i in orders):
                row_dict["Prio"] = f"P{o.priority}"
                row_dict["Kara odrz."] = o.rejection_penalty
            if enable_time_windows or any(ord_i.time_window_end < 9000 for ord_i in orders):
                row_dict["Awizacja [h]"] = f"{o.time_window_start:.1f}–{o.time_window_end:.1f}"
            if flags:
                row_dict["Warunki"] = ", ".join(flags)
            rows.append(row_dict)

        df_orders = pd.DataFrame(rows)
        tab_all, tab_acc, tab_rej = st.tabs(["Wszystkie", "Przyjęte", "Odrzucone"])
        with tab_all:
            st.dataframe(df_orders, use_container_width=True, height=340, hide_index=True)
        with tab_acc:
            st.dataframe(df_orders[df_orders["Status"] == "Przyjęte"], use_container_width=True, height=340, hide_index=True)
        with tab_rej:
            st.dataframe(df_orders[df_orders["Status"] == "Odrzucone"], use_container_width=True, height=340, hide_index=True)

    # [ZMIANA] Bezpośredni podgląd osobnych macierzy: odległości [km], czasów [h] i kosztów [PLN]
    with st.expander("Podgląd macierzy pustych przejazdów (Odległości [km] / Czasy [h] / Koszty [PLN])"):
        m_tab1, m_tab2, m_tab3, m_tab4 = st.tabs(["Dystans [km]", "Czas [h]", "Koszt [PLN]", "Limit DMC [t]"])
        node_names = ["BazaA"] + [f"Z{i}" for i in range(1, len(orders) + 1)]
        with m_tab1:
            st.dataframe(pd.DataFrame(network.distance_matrix, index=node_names, columns=node_names).round(1), use_container_width=True, height=280)
        with m_tab2:
            st.dataframe(pd.DataFrame(network.time_matrix, index=node_names, columns=node_names).round(2), use_container_width=True, height=280)
        with m_tab3:
            st.dataframe(pd.DataFrame(network.cost_matrix, index=node_names, columns=node_names).round(2), use_container_width=True, height=280)
        with m_tab4:
            st.dataframe(pd.DataFrame(network.weight_limit_matrix, index=node_names, columns=node_names).round(1), use_container_width=True, height=280)

# ---------------------------------------------------------------------
# ZAKŁADKA 2: EKSPERYMENTY MASOWE (PB1 - PB5, 30 POWTÓRZEŃ)
# ---------------------------------------------------------------------
with tab_experiments:
    st.subheader("Moduł eksperymentów obliczeniowych (PB1–PB5)")
    st.markdown(
        "Automatyczne uruchamianie serii wielokrotnych powtórzeń algorytmu SA dla różnych ziaren losowości (`sa_seed`) "
        "na ustalonej instancji sieci 100 miast (`data_seed`), z uwzględnieniem bieżących ustawień kosztów i ograniczeń z panelu bocznego."
    )

    exp_col1, exp_col2 = st.columns([1.25, 1.0])
    with exp_col1:
        pb_choice = st.selectbox(
            "Wybierz problem badawczy:",
            [
                "PB1: Wpływ współczynnika schładzania α ∈ {0.90, 0.95, 0.99, 0.999}",
                "PB2: Wpływ temperatury początkowej T0 ∈ {50, 300, 600, 2000}",
                "PB3: Wpływ liczby prób na poziom temperatury L ∈ {1, 3, 10, 25}",
                "PB4: Porównanie SA vs Zachłanny dla skali instancji (Mała / Średnia / Duża)",
                "PB5: Dekompozycja — SA globalne vs Rejonizacja (2, 3, 4 sektory)",
            ],
        )
    with exp_col2:
        n_repeats = st.slider("Liczba niezależnych powtórzeń (ziaren SA)", min_value=5, max_value=30, value=30)

    run_exp_btn = st.button("Uruchom serię eksperymentów", type="primary")

    if run_exp_btn:
        raw_records = []
        progress_bar = st.progress(0.0, text="Trwa wykonywanie eksperymentów...")
        exp_cfg = build_cost_config()

        if pb_choice.startswith("PB1"):
            param_values = [0.90, 0.95, 0.99, 0.999]
            display_labels = [str(v) for v in param_values]
            param_label = "alpha"
        elif pb_choice.startswith("PB2"):
            param_values = [50.0, 300.0, 600.0, 2000.0]
            display_labels = [str(v) for v in param_values]
            param_label = "T0"
        elif pb_choice.startswith("PB3"):
            param_values = [1, 3, 10, 25]
            display_labels = [str(v) for v in param_values]
            param_label = "L"
        elif pb_choice.startswith("PB4"):
            param_values = [
                ("Mała (M=2, N=15)", 2, 15),
                ("Średnia (M=5, N=40)", 5, 40),
                ("Duża (M=12, N=100)", 12, 100),
            ]
            display_labels = [v[0] for v in param_values]
            param_label = "Instancja"
        else:
            param_values = [
                ("Globalne (1)", 1),
                ("Rejony (2)", 2),
                ("Rejony (3)", 3),
                ("Rejony (4)", 4),
            ]
            display_labels = [v[0] for v in param_values]
            param_label = "Tryb"

        total_runs = len(param_values) * n_repeats
        done_runs = 0

        if not pb_choice.startswith("PB4"):
            base_net = data.generate_city_network_instance(
                num_cities=100,
                num_trucks=num_trucks,
                num_orders=num_orders,
                custom_capacities=custom_caps,
                custom_availability=custom_avail,
                custom_home_bases=custom_bases,
                custom_home_cities=custom_home_cities,
                max_driver_time=max_driver_time,
                num_bases=num_bases,
                blocked_prob=float(blocked_prob),
                tonnage_limit_prob=float(tonnage_limit_prob),
                detour_prob=float(detour_prob),
                enable_time_windows=bool(enable_time_windows),
                enable_priorities=bool(enable_priorities),
                cost_config=exp_cfg,
                seed=int(data_seed),
            )
            base_omap = {o.id: o for o in base_net.orders}
            base_g_routes = problem.generate_initial_solution(
                base_net.orders, base_net.fleet, base_omap,
                base_net.cost_matrix, base_net.time_matrix,
                network=base_net, cost_config=exp_cfg,
            )
            base_g_stats = sa_transport._summarize_routes(
                base_g_routes, base_net.fleet, base_omap,
                base_net.cost_matrix, base_net.time_matrix, base_net, exp_cfg,
            )
            g_profit = base_g_stats["total_profit"]

        for val, display_val in zip(param_values, display_labels):
            if pb_choice.startswith("PB4"):
                _, m_val, n_val = val
                cur_net = data.generate_city_network_instance(
                    num_cities=100,
                    num_trucks=m_val,
                    num_orders=n_val,
                    max_driver_time=max_driver_time,
                    num_bases=num_bases,
                    blocked_prob=float(blocked_prob),
                    tonnage_limit_prob=float(tonnage_limit_prob),
                    detour_prob=float(detour_prob),
                    enable_time_windows=bool(enable_time_windows),
                    enable_priorities=bool(enable_priorities),
                    cost_config=exp_cfg,
                    seed=int(data_seed),
                )
                cur_omap = {o.id: o for o in cur_net.orders}
                g_routes = problem.generate_initial_solution(
                    cur_net.orders, cur_net.fleet, cur_omap,
                    cur_net.cost_matrix, cur_net.time_matrix,
                    network=cur_net, cost_config=exp_cfg,
                )
                g_stats = sa_transport._summarize_routes(
                    g_routes, cur_net.fleet, cur_omap,
                    cur_net.cost_matrix, cur_net.time_matrix, cur_net, exp_cfg,
                )
                g_profit = g_stats["total_profit"]
            else:
                cur_net = base_net
                cur_omap = base_omap

            for rep in range(1, n_repeats + 1):
                cur_t0 = float(val) if pb_choice.startswith("PB2") else float(t0)
                cur_alpha = float(val) if pb_choice.startswith("PB1") else float(alpha)
                cur_l = int(val) if pb_choice.startswith("PB3") else int(l_steps)

                if pb_choice.startswith("PB5"):
                    _, z_cnt = val
                    res = sa_transport.solve_regionalized_sa(
                        network=cur_net,
                        num_zones=z_cnt,
                        t0=cur_t0,
                        t_min=float(t_min),
                        alpha=cur_alpha,
                        l_steps=cur_l,
                        seed=rep,
                        cost_config=exp_cfg,
                    )
                else:
                    res = sa_transport.sa_transport(
                        cost_matrix=cur_net.cost_matrix,
                        time_matrix=cur_net.time_matrix,
                        orders=cur_net.orders,
                        fleet=cur_net.fleet,
                        t0=cur_t0,
                        t_min=float(t_min),
                        alpha=cur_alpha,
                        l_steps=cur_l,
                        seed=rep,
                        network=cur_net,
                        cost_config=exp_cfg,
                    )

                _, e_km_pct, _, _ = compute_empty_shares(res.routes, cur_net.fleet, cur_omap, cur_net, exp_cfg)
                tot_worse = res.accepted_worse + res.rejected_worse
                metropolis_pct = (res.accepted_worse / tot_worse * 100.0) if tot_worse > 0 else 0.0

                raw_records.append(
                    {
                        param_label: display_val,
                        "Powtórzenie": rep,
                        "Zysk_SA [PLN]": res.total_profit,
                        "Zysk_Zachłanny [PLN]": round(g_profit, 2),
                        "Poprawa [%]": round((res.total_profit - g_profit) / abs(g_profit) * 100.0, 2) if g_profit != 0 else 0.0,
                        "Puste_km [%]": round(e_km_pct, 2),
                        "Nadgodziny [PLN]": round(res.total_overtime_cost, 2),
                        "Czas [s]": res.elapsed_time_sec,
                        "Akceptacja_Metropolis [%]": round(metropolis_pct, 2),
                    }
                )
                done_runs += 1
                progress_bar.progress(done_runs / total_runs, text=f"Wykonano {done_runs} / {total_runs} przebiegów...")

        progress_bar.empty()
        df_raw = pd.DataFrame(raw_records)

        df_summary = (
            df_raw.groupby(param_label, sort=False)
            .agg(
                Średni_zysk_SA=("Zysk_SA [PLN]", "mean"),
                Odch_std_zysku=("Zysk_SA [PLN]", "std"),
                Min_zysk=("Zysk_SA [PLN]", "min"),
                Max_zysk=("Zysk_SA [PLN]", "max"),
                Zysk_zachłanny=("Zysk_Zachłanny [PLN]", "mean"),
                Średnia_poprawa_pct=("Poprawa [%]", "mean"),
                Średnie_puste_km_pct=("Puste_km [%]", "mean"),
                Średnie_nadgodziny_PLN=("Nadgodziny [PLN]", "mean"),
                Średni_czas_s=("Czas [s]", "mean"),
                Akceptacja_Metropolis_pct=("Akceptacja_Metropolis [%]", "mean"),
            )
            .reset_index()
            .round(2)
        )

        st.markdown("### Tabela zbiorcza wyników (statystyki z serii powtórzeń)")
        st.dataframe(df_summary, use_container_width=True, hide_index=True)

        st.markdown("### Wizualizacja wyników eksperymentu")
        fig_exp, ax1 = plt.subplots(figsize=(8.8, 4.6))

        if pb_choice.startswith("PB4"):
            x_pos = np.arange(len(df_summary))
            width = 0.35
            ax1.bar(x_pos - width / 2, df_summary["Zysk_zachłanny"], width, label="Algorytm zachłanny (x_start)", color="steelblue")
            ax1.bar(x_pos + width / 2, df_summary["Średni_zysk_SA"], width, label="Symulowane Wyżarzanie (x*)", color="darkorange")
            ax1.set_xticks(x_pos)
            ax1.set_xticklabels(df_summary[param_label])
            ax1.set_ylabel("Średni zysk netto floty [PLN]")
            ax1.set_title("Wykres 4 (PB4): Porównanie skuteczności SA vs algorytm zachłanny")
            ax1.legend()
            ax1.grid(True, axis="y", linestyle=":", alpha=0.6)
        else:
            groups = [df_raw[df_raw[param_label] == lbl]["Zysk_SA [PLN]"].values for lbl in display_labels]
            ax1.boxplot(groups, patch_artist=True, boxprops=dict(facecolor="#ffedd5"))
            ax1.set_xticks(range(1, len(display_labels) + 1))
            ax1.set_xticklabels(display_labels)
            ax1.set_xlabel(f"Parametr badany: {param_label}")
            ax1.set_ylabel("Zysk netto floty [PLN]", color="darkorange")
            ax1.grid(True, linestyle=":", alpha=0.6)

            ax2 = ax1.twinx()
            if pb_choice.startswith("PB2"):
                ax2.plot(
                    range(1, len(display_labels) + 1),
                    df_summary["Akceptacja_Metropolis_pct"],
                    color="crimson",
                    marker="o",
                    linewidth=2,
                    label="Akceptacja pogorszeń [%]",
                )
                ax2.set_ylabel("Odsetek akceptacji Metropolisa [%]", color="crimson")
                ax1.set_title("Wykres 3 (PB2): Rozkład zysku oraz odsetek akceptacji Metropolisa w funkcji T0")
            elif pb_choice.startswith("PB5"):
                ax2.plot(
                    range(1, len(display_labels) + 1),
                    df_summary["Średnie_puste_km_pct"],
                    color="teal",
                    marker="^",
                    linewidth=2,
                    label="Udział pustych km [%]",
                )
                ax2.set_ylabel("Średni udział pustych km [%]", color="teal")
                ax1.set_title("Wykres 5 (PB5): SA globalne vs rejonizacja (zysk i udział pustych km)")
            else:
                ax2.plot(
                    range(1, len(display_labels) + 1),
                    df_summary["Średni_czas_s"],
                    color="navy",
                    marker="s",
                    linewidth=2,
                    label="Średni czas [s]",
                )
                ax2.set_ylabel("Średni czas obliczeń [s]", color="navy")
                ax1.set_title(f"Wykres 2 (PB1/PB3): Rozkład zysku (Boxplot) oraz czas obliczeń w funkcji {param_label}")

        fig_exp.tight_layout()
        st.pyplot(fig_exp)
        plt.close(fig_exp)

        csv_bytes = df_raw.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Pobierz surowe wyniki eksperymentu (CSV)",
            data=csv_bytes,
            file_name=f"eksperyment_{param_label}_n{n_repeats}.csv",
            mime="text/csv",
        )
