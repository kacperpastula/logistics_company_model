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
    num_trucks = st.slider("Liczba ciężarówek (M)", min_value=1, max_value=12, value=5)
    max_driver_time = st.number_input(
        "Maks. czas pracy kierowcy H_max [h]", min_value=10.0, max_value=90.0, value=45.0, step=1.0
    )
    num_orders = st.slider("Liczba zleceń na giełdzie (N)", min_value=5, max_value=100, value=40)
    blocked_prob = st.slider(
        "Prawdopodobieństwo blokady odcinka (I_ab = 0)", min_value=0.0, max_value=0.30, value=0.0, step=0.05
    )
    data_seed = st.number_input("Ziarno losowości danych (data_seed)", min_value=0, value=42, step=1)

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
    l_steps = st.slider("Liczba prób na temperaturę (L)", min_value=1, max_value=25, value=3)
    t_min = st.number_input(
        "Temperatura końcowa (T_min)", min_value=0.0001, max_value=10.0, value=0.001, format="%.4f"
    )
    sa_seed = st.number_input("Ziarno losowości SA (sa_seed)", min_value=0, value=42, step=1)

    run_btn = st.button("Uruchom optymalizację SA", type="primary", use_container_width=True)

# =====================================================================
# GŁÓWNE ZAKŁADKI STANOWISKA BADAWCZEGO
# =====================================================================
tab_single, tab_experiments = st.tabs(
    ["Symulacja pojedyncza (Mapa i Trasy)", "Eksperymenty masowe (PB1–PB4, 30 powtórzeń)"]
)

# ---------------------------------------------------------------------
# ZAKŁADKA 1: SYMULACJA POJEDYNCZA
# ---------------------------------------------------------------------
with tab_single:
    if "sa_state" not in st.session_state or run_btn:
        cost_matrix, time_matrix, orders, fleet, cities_coords = data.generate_city_network_instance(
            num_cities=100,
            num_trucks=num_trucks,
            num_orders=num_orders,
            custom_capacities=custom_caps,
            max_driver_time=max_driver_time,
            blocked_prob=float(blocked_prob),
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

    # Obliczenie udziału kosztów pustych przebiegów w całkowitych kosztach floty
    total_empty_cost = 0.0
    total_all_cost = 0.0
    for route in result.routes:
        bd = problem.get_route_cost_breakdown(route, orders_map, cost_matrix)
        empty_c = bd["base_out_cost"] + bd["empty_between_cost"] + bd["base_return_cost"]
        total_empty_cost += empty_c
        total_all_cost += empty_c + bd["loaded_cost"]

    empty_share_pct = (total_empty_cost / total_all_cost * 100.0) if total_all_cost > 0 else 0.0
    completed_ids = {oid for route in result.routes for oid in route}
    improvement_pct = (
        ((result.total_profit - state["greedy_profit"]) / abs(state["greedy_profit"]) * 100.0)
        if state["greedy_profit"] != 0
        else 0.0
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Całkowity zysk netto floty", f"{result.total_profit:,.2f} PLN", f"{improvement_pct:+.1f}% vs zachłanny")
    k2.metric("Wynik startowy (zachłanny)", f"{state['greedy_profit']:,.2f} PLN")
    k3.metric("Zrealizowane zlecenia", f"{len(completed_ids)} / {len(orders)}", f"Odrzucono: {len(orders) - len(completed_ids)}")
    k4.metric("Udział pustych przebiegów", f"{empty_share_pct:.1f}%", f"Czas SA: {result.elapsed_time_sec:.3f} s")
    k5.metric("Ograniczenia twarde", "SPEŁNIONE" if state["is_valid"] else "BŁĄD")

    st.divider()

    col_map, col_trucks = st.columns([1.45, 1.0])

    with col_trucks:
        st.subheader("Przydział tras do floty")
        truck_options = ["Wszystkie ciężarówki"] + [
            f"Ciężarówka {t.id} ({t.name}) | Zysk: {result.truck_profits[idx]:+.2f} PLN"
            for idx, t in enumerate(fleet)
        ]
        selected_label = st.selectbox("Podświetl na mapie i pokaż szczegóły:", truck_options)
        selected_idx = truck_options.index(selected_label) - 1

        for idx, (truck, route) in enumerate(zip(fleet, result.routes)):
            with st.container(border=True):
                seq_txt = " → ".join(["Baza"] + [f"Z{oid}" for oid in route] + ["Baza"])
                st.markdown(
                    f"**Ciężarówka {truck.id} ({truck.name})** | "
                    f"Zysk: **`{result.truck_profits[idx]:+.2f} PLN`**"
                )
                st.caption(
                    f"Czas pracy: {result.truck_times[idx]}h / {truck.max_time}h | "
                    f"Max tonaż: {result.truck_max_weights[idx]}t / {truck.max_capacity}t | "
                    f"Zlecenia: {len(route)} / 10"
                )
                st.code(seq_txt, language=None)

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
                continue

            color = colors[idx % len(colors)]
            curr_pos = cities_coords[0]

            for step_i, oid in enumerate(route):
                order = orders_map[oid]
                p_start = np.array(order.pickup_coords)
                p_end = np.array(order.dropoff_coords)

                ax.plot(
                    [curr_pos[0], p_start[0]],
                    [curr_pos[1], p_start[1]],
                    linestyle="--",
                    color=color,
                    alpha=0.55,
                    linewidth=1.3,
                    zorder=2,
                )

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

    col_chart, col_orders = st.columns([1.1, 1.0])

    with col_chart:
        st.subheader("Przebieg optymalizacji SA (3 fazy wyżarzania)")
        fig_conv, ax_c = plt.subplots(figsize=(7, 4.2))
        ax_c.plot(result.current_history, label="Bieżący stan Φ(x_a)", alpha=0.55, linewidth=0.8)
        ax_c.plot(
            result.best_history,
            label="Rekord globalny Φ(x*)",
            linestyle="--",
            color="darkorange",
            linewidth=2.0,
        )

        # Podział wykresu na 3 fazy (zgodnie z sekcją 3 koncepcji)
        n_steps = len(result.best_history)
        if n_steps > 10:
            p1, p2 = n_steps // 3, 2 * n_steps // 3
            ax_c.axvline(p1, color="gray", linestyle=":", alpha=0.7)
            ax_c.axvline(p2, color="gray", linestyle=":", alpha=0.7)
            y_top = max(result.best_history)
            ax_c.text(p1 * 0.5, y_top, "Faza I:\nWysoka T", ha="center", va="top", fontsize=7.5, color="dimgray")
            ax_c.text((p1 + p2) * 0.5, y_top, "Faza II:\nSchładzanie", ha="center", va="top", fontsize=7.5, color="dimgray")
            ax_c.text((p2 + n_steps) * 0.5, y_top, "Faza III:\nKrystalizacja", ha="center", va="top", fontsize=7.5, color="dimgray")

        ax_c.set_xlabel("Krok chłodzenia")
        ax_c.set_ylabel("Całkowity zysk netto floty [PLN]")
        ax_c.legend(loc="lower right")
        ax_c.grid(True, linestyle=":", alpha=0.6)
        st.pyplot(fig_conv)

        total_worse = result.accepted_worse + result.rejected_worse
        acc_worse_pct = (result.accepted_worse / total_worse * 100.0) if total_worse > 0 else 0.0
        st.caption(
            f"Statystyki ruchów SA: poprawiające/równe = {result.accepted_better} | "
            f"pogarszające zaakceptowane (Metropolis) = {result.accepted_worse} ({acc_worse_pct:.1f}%) | "
            f"pogarszające odrzucone = {result.rejected_worse}"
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

# ---------------------------------------------------------------------
# ZAKŁADKA 2: EKSPERYMENTY MASOWE (PB1 - PB4, 30 POWTÓRZEŃ)
# ---------------------------------------------------------------------
with tab_experiments:
    st.subheader("Moduł eksperymentów obliczeniowych (Sekcja 4 koncepcji)")
    st.markdown(
        "Automatyczne uruchamianie serii wielokrotnych powtórzeń algorytmu SA dla różnych ziaren losowości (`sa_seed`) "
        "na ustalonej instancji sieci 100 miast (`data_seed`)."
    )

    exp_col1, exp_col2 = st.columns([1.2, 1.0])
    with exp_col1:
        pb_choice = st.selectbox(
            "Wybierz problem badawczy:",
            [
                "PB1: Wpływ współczynnika schładzania α ∈ {0.90, 0.95, 0.99, 0.999}",
                "PB2: Wpływ temperatury początkowej T0 ∈ {50, 300, 600, 2000}",
                "PB3: Wpływ liczby prób na poziom temperatury L ∈ {1, 3, 10, 25}",
                "PB4: Porównanie SA vs Zachłanny dla skali instancji (Mała / Średnia / Duża)",
            ],
        )
    with exp_col2:
        n_repeats = st.slider("Liczba niezależnych powtórzeń (ziaren SA)", min_value=5, max_value=30, value=30)

    run_exp_btn = st.button("Uruchom serię eksperymentów", type="primary")

    if run_exp_btn:
        raw_records = []
        progress_bar = st.progress(0.0, text="Trwa wykonywanie eksperymentów...")

        if pb_choice.startswith("PB1"):
            param_values = [0.90, 0.95, 0.99, 0.999]
            param_label = "alpha"
        elif pb_choice.startswith("PB2"):
            param_values = [50.0, 300.0, 600.0, 2000.0]
            param_label = "T0"
        elif pb_choice.startswith("PB3"):
            param_values = [1, 3, 10, 25]
            param_label = "L"
        else:
            param_values = [("Mała (M=2, N=15)", 2, 15), ("Średnia (M=5, N=40)", 5, 40), ("Duża (M=12, N=100)", 12, 100)]
            param_label = "Instancja"

        total_runs = len(param_values) * n_repeats
        done_runs = 0

        # Dla PB1, PB2, PB3 używamy jednej ustalonej instancji bazowej z panelu bocznego
        if not pb_choice.startswith("PB4"):
            c_mat, t_mat, ords, flt, _ = data.generate_city_network_instance(
                num_cities=100,
                num_trucks=num_trucks,
                num_orders=num_orders,
                custom_capacities=custom_caps,
                max_driver_time=max_driver_time,
                blocked_prob=float(blocked_prob),
                seed=int(data_seed),
            )
            o_map = {o.id: o for o in ords}
            g_routes = problem.generate_initial_solution(ords, flt, o_map, c_mat, t_mat)
            _, g_profit = problem.evaluate_solution(g_routes, flt, o_map, c_mat, t_mat)

        for val in param_values:
            if pb_choice.startswith("PB4"):
                inst_name, m_val, n_val = val
                c_mat, t_mat, ords, flt, _ = data.generate_city_network_instance(
                    num_cities=100,
                    num_trucks=m_val,
                    num_orders=n_val,
                    max_driver_time=max_driver_time,
                    blocked_prob=float(blocked_prob),
                    seed=int(data_seed),
                )
                o_map = {o.id: o for o in ords}
                g_routes = problem.generate_initial_solution(ords, flt, o_map, c_mat, t_mat)
                _, g_profit = problem.evaluate_solution(g_routes, flt, o_map, c_mat, t_mat)
                display_val = inst_name
            else:
                display_val = val

            for rep in range(1, n_repeats + 1):
                cur_t0 = float(val) if pb_choice.startswith("PB2") else float(t0)
                cur_alpha = float(val) if pb_choice.startswith("PB1") else float(alpha)
                cur_l = int(val) if pb_choice.startswith("PB3") else int(l_steps)

                res = sa_transport.sa_transport(
                    cost_matrix=c_mat,
                    time_matrix=t_mat,
                    orders=ords,
                    fleet=flt,
                    t0=cur_t0,
                    t_min=float(t_min),
                    alpha=cur_alpha,
                    l_steps=cur_l,
                    seed=rep,
                )

                tot_worse = res.accepted_worse + res.rejected_worse
                metropolis_pct = (res.accepted_worse / tot_worse * 100.0) if tot_worse > 0 else 0.0

                raw_records.append(
                    {
                        param_label: display_val,
                        "Powtórzenie": rep,
                        "Zysk_SA [PLN]": res.total_profit,
                        "Zysk_Zachłanny [PLN]": round(g_profit, 2),
                        "Poprawa [%]": round((res.total_profit - g_profit) / abs(g_profit) * 100.0, 2) if g_profit != 0 else 0.0,
                        "Czas [s]": res.elapsed_time_sec,
                        "Akceptacja_Metropolis [%]": round(metropolis_pct, 2),
                    }
                )
                done_runs += 1
                progress_bar.progress(done_runs / total_runs, text=f"Wykonano {done_runs} / {total_runs} przebiegów...")

        progress_bar.empty()
        df_raw = pd.DataFrame(raw_records)

        # Agregacja statystyk (średnia, odchylenie std, min, max)
        df_summary = (
            df_raw.groupby(param_label, sort=False)
            .agg(
                Średni_zysk_SA=("Zysk_SA [PLN]", "mean"),
                Odch_std_zysku=("Zysk_SA [PLN]", "std"),
                Min_zysk=("Zysk_SA [PLN]", "min"),
                Max_zysk=("Zysk_SA [PLN]", "max"),
                Zysk_zachłanny=("Zysk_Zachłanny [PLN]", "mean"),
                Średnia_poprawa_pct=("Poprawa [%]", "mean"),
                Średni_czas_s=("Czas [s]", "mean"),
                Akceptacja_Metropolis_pct=("Akceptacja_Metropolis [%]", "mean"),
            )
            .reset_index()
            .round(2)
        )

        st.markdown("### Tabela zbiorcza wyników (statystyki z serii powtórzeń)")
        st.dataframe(df_summary, use_container_width=True, hide_index=True)

        # Generowanie dedykowanego wykresu zgodnie z sekcją 4.5 koncepcji
        st.markdown("### Wizualizacja wyników eksperymentu")
        fig_exp, ax1 = plt.subplots(figsize=(8.5, 4.5))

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
            groups = [df_raw[df_raw[param_label] == v]["Zysk_SA [PLN]"].values for v in param_values]
            ax1.boxplot(groups, labels=[str(v) for v in param_values], patch_artist=True, boxprops=dict(facecolor="#ffedd5"))
            ax1.set_xlabel(f"Parametr badany: {param_label}")
            ax1.set_ylabel("Zysk netto floty [PLN]", color="darkorange")
            ax1.grid(True, linestyle=":", alpha=0.6)

            ax2 = ax1.twinx()
            if pb_choice.startswith("PB2"):
                ax2.plot(
                    range(1, len(param_values) + 1),
                    df_summary["Akceptacja_Metropolis_pct"],
                    color="crimson",
                    marker="o",
                    linewidth=2,
                    label="Akceptacja pogorszeń [%]",
                )
                ax2.set_ylabel("Odsetek akceptacji Metropolisa [%]", color="crimson")
                ax1.set_title("Wykres 3 (PB2): Rozkład zysku oraz odsetek akceptacji Metropolisa w funkcji T0")
            else:
                ax2.plot(
                    range(1, len(param_values) + 1),
                    df_summary["Średni_czas_s"],
                    color="navy",
                    marker="s",
                    linewidth=2,
                    label="Średni czas [s]",
                )
                ax2.set_ylabel("Średni czas obliczeń [s]", color="navy")
                ax1.set_title(f"Wykres 2 (PB1/PB3): Rozkład zysku (Boxplot) oraz czas obliczeń w funkcji {param_label}")

        st.pyplot(fig_exp)

        csv_bytes = df_raw.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Pobierz surowe wyniki eksperymentu (CSV)",
            data=csv_bytes,
            file_name=f"eksperyment_{param_label}_n{n_repeats}.csv",
            mime="text/csv",
        )