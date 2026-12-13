"""Interaktywne stanowisko badawcze (Streamlit) dla problemu trasowania floty z SA."""

from __future__ import annotations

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
# 1. MENU GŁÓWNE (SIDEBAR) - KONFIGURACJA FLOTY, DANYCH I PARAMETRÓW SA
# =====================================================================
with st.sidebar:
    st.header("1. Parametry floty i giełdy")
    num_trucks = st.slider("Liczba ciężarówek (M)", min_value=1, max_value=12, value=4)
    max_driver_time = st.number_input(
        "Maks. czas pracy kierowcy H_max [h]", min_value=10.0, max_value=90.0, value=45.0, step=1.0
    )
    num_orders = st.slider("Liczba zleceń na giełdzie (N)", min_value=5, max_value=100, value=30)
    data_seed = st.number_input("Ziarno losowości danych (seed)", min_value=0, value=42, step=1)

    with st.expander("Konfiguracja tonażu ciężarówek [t]"):
        custom_caps: list[float] = []
        for i in range(num_trucks):
            cap = st.selectbox(
                f"Ciężarówka K_{i + 1} DMC [t]",
                options=[12.0, 18.0, 20.0, 22.0, 24.0],
                index=3 if i % 2 == 0 else 1,
                key=f"cap_{i}",
            )
            custom_caps.append(float(cap))

    st.divider()
    st.header("2. Parametry algorytmu SA")
    t0 = st.number_input("Temperatura początkowa (T0)", min_value=10.0, max_value=5000.0, value=600.0, step=50.0)
    alpha = st.select_slider(
        "Współczynnik schładzania (α)",
        options=[0.90, 0.95, 0.98, 0.99, 0.995, 0.999],
        value=0.999,
    )
    l_steps = st.slider("Liczba prób na temperaturę (L)", min_value=1, max_value=20, value=3)
    t_min = st.number_input(
        "Temperatura końcowa (T_min)", min_value=0.0001, max_value=10.0, value=0.001, format="%.4f"
    )
    sa_seed = st.number_input("Ziarno losowości SA", min_value=0, value=42, step=1)

    run_btn = st.button("Uruchom optymalizację SA", type="primary", use_container_width=True)

# =====================================================================
# 2. GENEROWANIE DANYCH I URUCHOMIENIE OPTYMALIZACJI (Z PAMIĘCIĄ STANU)
# =====================================================================
if "sa_state" not in st.session_state or run_btn:
    cost_matrix, time_matrix, orders, fleet, cities_coords = data.generate_city_network_instance(
        num_cities=100,
        num_trucks=num_trucks,
        num_orders=num_orders,
        custom_capacities=custom_caps,
        max_driver_time=max_driver_time,
        seed=int(data_seed),
    )

    orders_map = {o.id: o for o in orders}
    greedy_routes = problem.generate_initial_solution(
        orders, fleet, orders_map, cost_matrix, time_matrix
    )
    _, greedy_profit = problem.evaluate_solution(
        greedy_routes, fleet, orders_map, cost_matrix, time_matrix
    )

    result = sa_transport.sa_transport(
        cost_matrix=cost_matrix,
        time_matrix=time_matrix,
        orders=orders,
        fleet=fleet,
        t0=float(t0),
        t_min=float(t_min),
        alpha=float(alpha),
        l_steps=int(l_steps),
        seed=int(sa_seed),
    )

    # Automatyczna walidacja ograniczeń twardych
    is_valid, _ = problem.evaluate_solution(
        result.routes, fleet, orders_map, cost_matrix, time_matrix
    )

    st.session_state["sa_state"] = {
        "cost_matrix": cost_matrix,
        "time_matrix": time_matrix,
        "orders": orders,
        "orders_map": orders_map,
        "fleet": fleet,
        "cities_coords": cities_coords,
        "greedy_profit": round(greedy_profit, 2),
        "result": result,
        "is_valid": is_valid,
    }

state = st.session_state["sa_state"]
result: sa_transport.SAResult = state["result"]
fleet: list[data.Truck] = state["fleet"]
orders: list[data.MapOrder] = state["orders"]
orders_map: dict[int, data.MapOrder] = state["orders_map"]
cities_coords: np.ndarray = state["cities_coords"]
cost_matrix: np.ndarray = state["cost_matrix"]

# =====================================================================
# 3. PODSUMOWANIE GLOBALNE (KPI)
# =====================================================================
completed_ids = {oid for route in result.routes for oid in route}
improvement_pct = (
    ((result.total_profit - state["greedy_profit"]) / abs(state["greedy_profit"]) * 100.0)
    if state["greedy_profit"] != 0
    else 0.0
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Całkowity zysk netto floty", f"{result.total_profit:,.2f} PLN", f"{improvement_pct:+.1f}% vs zachłanny")
k2.metric("Wynik startowy (zachłanny)", f"{state['greedy_profit']:,.2f} PLN")
k3.metric("Zrealizowane zlecenia", f"{len(completed_ids)} / {len(orders)}", f"Odrzucono: {len(orders) - len(completed_ids)}")
k4.metric("Walidacja ograniczeń twardych", "SPEŁNIONE" if state["is_valid"] else "BŁĄD OGRANICZEŃ")

st.divider()

# =====================================================================
# 4. SEKCJA WYNIKOWA: MAPA 100 MIAST + PANEL BOCZNY CIĘŻARÓWEK
# =====================================================================
col_map, col_trucks = st.columns([1.45, 1.0])

with col_trucks:
    st.subheader("Przydział tras do floty")
    truck_options = ["Wszystkie ciężarówki"] + [
        f"Ciężarówka {t.id} ({t.name}) | Zysk: {result.truck_profits[idx]:+.2f} PLN"
        for idx, t in enumerate(fleet)
    ]
    selected_label = st.selectbox("Podświetl na mapie i pokaż szczegóły:", truck_options)
    selected_idx = truck_options.index(selected_label) - 1  # -1 oznacza "Wszystkie"

    for idx, (truck, route) in enumerate(zip(fleet, result.routes)):
        is_highlighted = selected_idx in (-1, idx)
        with st.container(border=True):
            seq_txt = " → ".join(["Baza"] + [f"Z{oid}" for oid in route] + ["Baza"])
            st.markdown(
                f"**Ciężarówka {truck.id} ({truck.name})** | "
                f"Zysk: **`{result.truck_profits[idx]:+.2f} PLN`**"
            )
            st.caption(
                f"Czas pracy: {result.truck_times[idx]}h / {truck.max_time}h | "
                f"Max tonaż: {result.truck_max_weights[idx]}t / {truck.max_capacity}t | "
                f"Liczba zleceń: {len(route)} / 10"
            )
            st.code(seq_txt, language=None)

            # Jeśli wybrano konkretną ciężarówkę, rozbijamy jej koszty na 4 etapy
            if selected_idx == idx:
                bd = problem.get_route_cost_breakdown(route, orders_map, cost_matrix)
                st.markdown("**Rozbicie finansowe 4 etapów trasy:**")
                st.write(
                    f"- Przychód ze stawek frachtowych: **+{bd['revenue']:.2f} PLN**\n"
                    f"- 1. Pusty dojazd z bazy: **-{bd['base_out_cost']:.2f} PLN**\n"
                    f"- 2. Przejazdy z ładunkiem: **-{bd['loaded_cost']:.2f} PLN**\n"
                    f"- 3. Puste przebiegi między zleceniami: **-{bd['empty_between_cost']:.2f} PLN**\n"
                    f"- 4. Pusty powrót na bazę: **-{bd['base_return_cost']:.2f} PLN**"
                )

with col_map:
    st.subheader("Mapa sieci 100 miast i tras floty")
    fig_map, ax = plt.subplots(figsize=(8, 6.5))

    # Tło: 100 miast oraz Baza
    ax.scatter(
        cities_coords[1:, 0],
        cities_coords[1:, 1],
        c="lightgray",
        s=22,
        zorder=1,
        label="Miasta sieci (100)",
    )
    ax.scatter(
        cities_coords[0, 0],
        cities_coords[0, 1],
        c="black",
        marker="s",
        s=110,
        zorder=5,
        label="Baza logistyczna (0)",
    )

    colors = plt.cm.tab10.colors
    for idx, route in enumerate(result.routes):
        if not route:
            continue
        if selected_idx != -1 and selected_idx != idx:
            continue  # Ukrywamy niepodświetlone trasy przy wyborze konkretnego auta

        color = colors[idx % len(colors)]
        curr_pos = cities_coords[0]

        for step_i, oid in enumerate(route):
            order = orders_map[oid]
            p_start = np.array(order.pickup_coords)
            p_end = np.array(order.dropoff_coords)

            # Linia przerywana: pusty dojazd (z bazy lub poprzedniego rozładunku)
            ax.plot(
                [curr_pos[0], p_start[0]],
                [curr_pos[1], p_start[1]],
                linestyle="--",
                color=color,
                alpha=0.55,
                linewidth=1.3,
                zorder=2,
            )

            # Linia ciągła: przewóz z ładunkiem
            lbl = f"K_{idx + 1} (ładunek)" if step_i == 0 else None
            ax.plot(
                [p_start[0], p_end[0]],
                [p_start[1], p_end[1]],
                linestyle="-",
                color=color,
                linewidth=2.5,
                zorder=3,
                label=lbl,
            )
            ax.scatter([p_start[0]], [p_start[1]], color=color, s=35, zorder=4)
            ax.annotate(f"Z{oid}", (p_start[0] + 2, p_start[1] + 2), fontsize=8, fontweight="bold")
            curr_pos = p_end

        # Powrót na bazę (linia przerywana)
        ax.plot(
            [curr_pos[0], cities_coords[0, 0]],
            [curr_pos[1], cities_coords[0, 1]],
            linestyle="--",
            color=color,
            alpha=0.55,
            linewidth=1.3,
            zorder=2,
        )

    ax.set_xlabel("Współrzędna X [km]")
    ax.set_ylabel("Współrzędna Y [km]")
    ax.set_title("Ciągła linia = przejazd z ładunkiem | Przerywana = pusty przebieg")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.4)
    st.pyplot(fig_map)

st.divider()

# =====================================================================
# 5. PRZEBIEG ALGORYTMU (WYKRES ZBIEŻNOŚCI) ORAZ TABELA ZLECEŃ
# =====================================================================
col_chart, col_orders = st.columns([1.1, 1.0])

with col_chart:
    st.subheader("Przebieg optymalizacji SA (zbieżność funkcji celu)")
    fig_conv, ax_c = plt.subplots(figsize=(7, 4))
    ax_c.plot(result.current_history, label="Bieżący stan Φ(x_a)", alpha=0.5, linewidth=0.8)
    ax_c.plot(
        result.best_history,
        label="Rekord globalny Φ(x*)",
        linestyle="--",
        color="darkorange",
        linewidth=2.0,
    )
    ax_c.set_xlabel("Krok chłodzenia")
    ax_c.set_ylabel("Całkowity zysk netto floty [PLN]")
    ax_c.legend()
    ax_c.grid(True, linestyle=":", alpha=0.6)
    st.pyplot(fig_conv)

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
        rows.append(
            {
                "ID": f"Z{o.id}",
                "Status": "Przyjęte" if o.id in order_to_truck else "Odrzucone",
                "Przypisanie": assigned_to,
                "Trasa (Miasta)": f"M{o.pickup_city} → M{o.dropoff_city}",
                "Waga [t]": o.weight,
                "Stawka [PLN]": o.revenue,
                "Koszt ład. [PLN]": o.loaded_cost,
                "Marża bazowa [PLN]": round(o.revenue - o.loaded_cost, 2),
            }
        )

    df_orders = pd.DataFrame(rows)
    tab_all, tab_acc, tab_rej = st.tabs(["Wszystkie", "Przyjęte", "Odrzucone"])
    with tab_all:
        st.dataframe(df_orders, use_container_width=True, height=320, hide_index=True)
    with tab_acc:
        st.dataframe(df_orders[df_orders["Status"] == "Przyjęte"], use_container_width=True, height=320, hide_index=True)
    with tab_rej:
        st.dataframe(df_orders[df_orders["Status"] == "Odrzucone"], use_container_width=True, height=320, hide_index=True)