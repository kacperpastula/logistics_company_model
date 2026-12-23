"""Unit tests verifying validity and consistency of Simulated Annealing (SA) solutions."""

from __future__ import annotations

import math
import unittest

import numpy as np

from logistics_company_project.data import (
    CostModelConfig,
    NetworkInstance,
    Order,
    Truck,
    generate_city_network_instance,
    generate_sample_instance,
)
from logistics_company_project.problem import (
    evaluate_solution,
    simulate_single_route,
)
from logistics_company_project.sa_transport import (
    SAResult,
    sa_transport,
    solve_regionalized_sa,
)


class SAValidityMixin:
    """Shared invariant checker for any SAResult."""

    def assert_valid_sa_result(
        self,
        result: SAResult,
        orders: list[Order],
        fleet: list[Truck],
        cost_matrix: np.ndarray,
        time_matrix: np.ndarray,
        network: NetworkInstance | None = None,
        cost_config: CostModelConfig | None = None,
        max_orders_per_truck: int = 10,
    ) -> None:
        orders_map = {o.id: o for o in orders}
        valid_ids = set(orders_map.keys())
        cfg = cost_config or (network.cost_config if network is not None else CostModelConfig())

        # 1. Structural lengths match fleet size
        self.assertEqual(len(result.routes), len(fleet))
        self.assertEqual(len(result.truck_profits), len(fleet))
        self.assertEqual(len(result.truck_times), len(fleet))
        self.assertEqual(len(result.truck_max_weights), len(fleet))

        # 2. No duplicate orders and all order IDs exist
        seen_ids: set[int] = set()
        for t_idx, (truck, route) in enumerate(zip(fleet, result.routes)):
            # Vacation / availability constraint
            if not truck.is_available:
                self.assertEqual(
                    route,
                    [],
                    f"Unavailable truck {truck.name} was assigned orders: {route}",
                )

            # Max orders per truck limit
            self.assertLessEqual(
                len(route),
                max_orders_per_truck,
                f"Truck {truck.name} exceeded max_orders_per_truck ({len(route)} > {max_orders_per_truck})",
            )

            prev_oid = 0
            for step_idx, oid in enumerate(route):
                self.assertIn(oid, valid_ids, f"Unknown order id {oid} in truck {truck.name}")
                self.assertNotIn(oid, seen_ids, f"Order {oid} assigned more than once")
                seen_ids.add(oid)

                order = orders_map[oid]
                # Capacity and loaded road weight-limit constraints
                self.assertLessEqual(
                    order.weight,
                    truck.max_capacity + 1e-9,
                    f"Order {oid} weight {order.weight} exceeds truck {truck.name} capacity {truck.max_capacity}",
                )
                self.assertLessEqual(
                    truck.max_capacity,
                    order.loaded_weight_limit + 1e-9,
                    f"Truck {truck.name} capacity {truck.max_capacity} exceeds order {oid} limit {order.loaded_weight_limit}",
                )

                # Empty-leg constraints between consecutive orders
                if step_idx > 0 and network is not None:
                    self.assertFalse(
                        bool(network.blocked_matrix[prev_oid, oid]),
                        f"Truck {truck.name} traversed blocked edge {prev_oid} -> {oid}",
                    )
                    self.assertLessEqual(
                        truck.max_capacity,
                        float(network.weight_limit_matrix[prev_oid, oid]) + 1e-9,
                        f"Truck {truck.name} violated empty weight limit on edge {prev_oid} -> {oid}",
                    )

                prev_oid = oid

            # Independent simulation of this truck's route
            ev = simulate_single_route(
                route=route,
                truck=truck,
                orders_map=orders_map,
                cost_matrix=cost_matrix,
                time_matrix=time_matrix,
                max_orders_per_truck=max_orders_per_truck,
                network=network,
                cost_config=cfg,
                record_steps=False,
            )
            self.assertTrue(ev.feasible, f"Route {route} for truck {truck.name} is infeasible")
            self.assertLessEqual(
                ev.total_time,
                truck.max_time + 1e-9,
                f"Truck {truck.name} exceeded max_time ({ev.total_time} > {truck.max_time})",
            )
            self.assertAlmostEqual(result.truck_profits[t_idx], round(ev.net_profit, 2), places=2)
            self.assertAlmostEqual(result.truck_times[t_idx], round(ev.total_time, 2), places=2)
            self.assertAlmostEqual(result.truck_max_weights[t_idx], round(ev.max_weight, 2), places=2)

        # 3. Independent full-solution evaluation matches SA summary
        feasible, ref_obj = evaluate_solution(
            routes=result.routes,
            fleet=fleet,
            orders_map=orders_map,
            cost_matrix=cost_matrix,
            time_matrix=time_matrix,
            network=network,
            cost_config=cfg,
            max_orders_per_truck=max_orders_per_truck,
        )
        self.assertTrue(feasible, f"evaluate_solution rejected SA routes: {result.routes}")
        self.assertTrue(math.isfinite(result.total_profit))
        self.assertTrue(math.isfinite(result.total_objective))
        self.assertAlmostEqual(result.total_objective, round(ref_obj, 2), places=2)

        # 4. Internal financial summary consistency
        expected_rej_pen = sum(o.rejection_penalty for oid, o in orders_map.items() if oid not in seen_ids)
        self.assertAlmostEqual(result.total_rejection_penalty, round(expected_rej_pen, 2), places=2)
        self.assertAlmostEqual(
            result.total_objective,
            round(result.total_profit - result.total_lateness_penalty - result.total_rejection_penalty, 2),
            delta=0.05,
        )

        # 5. History arrays are aligned, finite, and best_history is non-decreasing
        self.assertGreaterEqual(len(result.best_history), 1)
        self.assertEqual(len(result.best_history), len(result.current_history))
        self.assertEqual(len(result.best_history), len(result.temp_history))
        for i in range(1, len(result.best_history)):
            self.assertGreaterEqual(
                result.best_history[i] + 1e-9,
                result.best_history[i - 1],
                f"best_history decreased at step {i}: {result.best_history[i - 1]} -> {result.best_history[i]}",
            )
        self.assertAlmostEqual(result.best_history[-1], result.total_objective, delta=0.05)

        # 6. Search statistics are sane
        self.assertGreaterEqual(result.accepted_better, 0)
        self.assertGreaterEqual(result.accepted_worse, 0)
        self.assertGreaterEqual(result.rejected_worse, 0)
        self.assertGreaterEqual(result.neutral_or_stuck, 0)
        self.assertGreaterEqual(result.last_best_step, 0)
        self.assertLess(result.last_best_step, len(result.best_history))


class TestSASolutionValidity(SAValidityMixin, unittest.TestCase):
    """End-to-end validity tests across sample and networked instances."""

    def test_sample_instance_validity_multiple_seeds(self) -> None:
        cost_matrix, time_matrix, orders, fleet = generate_sample_instance(
            num_trucks=3,
            num_orders=15,
            seed=42,
        )
        for seed in (1, 7, 42):
            with self.subTest(seed=seed):
                res = sa_transport(
                    cost_matrix=cost_matrix,
                    time_matrix=time_matrix,
                    orders=orders,
                    fleet=fleet,
                    t0=300.0,
                    t_min=0.5,
                    alpha=0.98,
                    l_steps=3,
                    seed=seed,
                )
                self.assert_valid_sa_result(res, orders, fleet, cost_matrix, time_matrix)

    def test_city_network_default_validity(self) -> None:
        net = generate_city_network_instance(
            num_cities=40,
            num_trucks=4,
            num_orders=25,
            seed=10,
        )
        res = sa_transport(
            cost_matrix=net.cost_matrix,
            time_matrix=net.time_matrix,
            orders=net.orders,
            fleet=net.fleet,
            t0=300.0,
            t_min=0.5,
            alpha=0.98,
            l_steps=3,
            seed=10,
            network=net,
        )
        self.assert_valid_sa_result(res, net.orders, net.fleet, net.cost_matrix, net.time_matrix, network=net)

    def test_all_constraints_combined_validity(self) -> None:
        cfg = CostModelConfig(
            overtime_threshold=20.0,
            overtime_rate=110.0,
            enable_tachograph_breaks=True,
            drive_limit_before_break=4.5,
            break_duration=0.75,
            late_penalty_per_hour=150.0,
            detour_multiplier=1.4,
            return_to_nearest_base=True,
        )
        net = generate_city_network_instance(
            num_cities=50,
            num_trucks=5,
            num_orders=30,
            custom_capacities=[12.0, 16.0, 20.0, 24.0, 18.0],
            custom_availability=[True, False, True, True, True],
            custom_home_bases=[0, 0, 1, 0, 1],
            custom_home_cities=[None, None, 10, 25, None],
            max_driver_time=35.0,
            num_bases=2,
            blocked_prob=0.25,
            tonnage_limit_prob=0.35,
            detour_prob=0.25,
            enable_time_windows=True,
            enable_priorities=True,
            cost_config=cfg,
            seed=99,
        )
        res = sa_transport(
            cost_matrix=net.cost_matrix,
            time_matrix=net.time_matrix,
            orders=net.orders,
            fleet=net.fleet,
            t0=400.0,
            t_min=0.5,
            alpha=0.98,
            l_steps=4,
            seed=99,
            network=net,
            cost_config=cfg,
        )
        self.assert_valid_sa_result(
            res, net.orders, net.fleet, net.cost_matrix, net.time_matrix, network=net, cost_config=cfg
        )

    def test_regionalized_sa_validity_single_and_multi_zone(self) -> None:
        net = generate_city_network_instance(
            num_cities=40,
            num_trucks=5,
            num_orders=28,
            custom_availability=[True, True, False, True, True],
            num_bases=2,
            blocked_prob=0.15,
            tonnage_limit_prob=0.20,
            enable_time_windows=True,
            enable_priorities=True,
            seed=21,
        )
        for num_zones in (1, 2, 3):
            with self.subTest(num_zones=num_zones):
                res = solve_regionalized_sa(
                    network=net,
                    num_zones=num_zones,
                    t0=250.0,
                    t_min=1.0,
                    alpha=0.97,
                    l_steps=3,
                    seed=21,
                )
                self.assert_valid_sa_result(res, net.orders, net.fleet, net.cost_matrix, net.time_matrix, network=net)
                self.assertIsNotNone(res.zone_assignments)
                self.assertIsNotNone(res.truck_zones)
                assert res.zone_assignments is not None
                assert res.truck_zones is not None
                for t_idx, route in enumerate(res.routes):
                    for oid in route:
                        self.assertEqual(res.zone_assignments[oid], res.truck_zones[t_idx])

    def test_reproducibility_with_same_seed(self) -> None:
        cost_matrix, time_matrix, orders, fleet = generate_sample_instance(
            num_trucks=3,
            num_orders=12,
            seed=55,
        )
        res1 = sa_transport(cost_matrix, time_matrix, orders, fleet, t0=200.0, t_min=1.0, alpha=0.97, seed=123)
        res2 = sa_transport(cost_matrix, time_matrix, orders, fleet, t0=200.0, t_min=1.0, alpha=0.97, seed=123)
        self.assertEqual(res1.routes, res2.routes)
        self.assertEqual(res1.total_profit, res2.total_profit)
        self.assertEqual(res1.total_objective, res2.total_objective)
        self.assertEqual(res1.best_history, res2.best_history)


class TestSAHardConstraints(SAValidityMixin, unittest.TestCase):
    """Targeted scenarios verifying each hard constraint cannot be violated by SA."""

    def test_unavailable_trucks_get_no_orders(self) -> None:
        cost_matrix = np.array([[0.0, 10.0], [10.0, 0.0]])
        time_matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
        orders = [Order(id=1, revenue=5000.0, weight=5.0, loaded_cost=100.0, loaded_time=2.0)]
        fleet = [
            Truck(id=1, name="K_1", max_capacity=20.0, max_time=45.0, is_available=False),
            Truck(id=2, name="K_2", max_capacity=20.0, max_time=45.0, is_available=True),
        ]
        res = sa_transport(cost_matrix, time_matrix, orders, fleet, t0=100.0, t_min=1.0, alpha=0.95, seed=1)
        self.assert_valid_sa_result(res, orders, fleet, cost_matrix, time_matrix)
        self.assertEqual(res.routes[0], [])

    def test_overweight_orders_never_assigned(self) -> None:
        cost_matrix = np.zeros((3, 3))
        time_matrix = np.full((3, 3), 1.0)
        np.fill_diagonal(time_matrix, 0.0)
        orders = [
            Order(id=1, revenue=10000.0, weight=25.0, loaded_cost=100.0, loaded_time=2.0),  # too heavy
            Order(id=2, revenue=10000.0, weight=10.0, loaded_cost=100.0, loaded_time=2.0),  # fits
        ]
        fleet = [Truck(id=1, name="K_1", max_capacity=18.0, max_time=45.0)]
        res = sa_transport(cost_matrix, time_matrix, orders, fleet, t0=100.0, t_min=1.0, alpha=0.95, seed=2)
        self.assert_valid_sa_result(res, orders, fleet, cost_matrix, time_matrix)
        self.assertEqual(res.routes, [[2]])

    def test_loaded_weight_limit_respected(self) -> None:
        cost_matrix = np.zeros((2, 2))
        time_matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
        orders = [
            Order(
                id=1,
                revenue=10000.0,
                weight=8.0,
                loaded_cost=100.0,
                loaded_time=2.0,
                loaded_weight_limit=16.0,
            ),
        ]
        fleet = [
            Truck(id=1, name="Heavy", max_capacity=24.0, max_time=45.0),
            Truck(id=2, name="Light", max_capacity=16.0, max_time=45.0),
        ]
        res = sa_transport(cost_matrix, time_matrix, orders, fleet, t0=100.0, t_min=1.0, alpha=0.95, seed=3)
        self.assert_valid_sa_result(res, orders, fleet, cost_matrix, time_matrix)
        self.assertEqual(res.routes[0], [])
        self.assertEqual(res.routes[1], [1])

    def test_blocked_edges_never_traversed(self) -> None:
        net = generate_city_network_instance(num_cities=20, num_trucks=2, num_orders=8, seed=11)
        # Block all directed edges between orders (1..N) while keeping base legs open
        net.blocked_matrix[1:, 1:] = True
        net.cost_matrix[1:, 1:] = np.inf
        net.time_matrix[1:, 1:] = np.inf
        res = sa_transport(
            net.cost_matrix, net.time_matrix, net.orders, net.fleet,
            t0=150.0, t_min=1.0, alpha=0.95, seed=11, network=net,
        )
        self.assert_valid_sa_result(res, net.orders, net.fleet, net.cost_matrix, net.time_matrix, network=net)
        # With every order->order edge blocked, each truck can do at most 1 order
        for route in res.routes:
            self.assertLessEqual(len(route), 1)

    def test_empty_leg_weight_limit_respected(self) -> None:
        net = generate_city_network_instance(
            num_cities=20, num_trucks=2, num_orders=6, custom_capacities=[24.0, 12.0], seed=14
        )
        # Restrict every order->order transition to 12t max
        net.weight_limit_matrix[1:, 1:] = 12.0
        res = sa_transport(
            net.cost_matrix, net.time_matrix, net.orders, net.fleet,
            t0=150.0, t_min=1.0, alpha=0.95, seed=14, network=net,
        )
        self.assert_valid_sa_result(res, net.orders, net.fleet, net.cost_matrix, net.time_matrix, network=net)
        self.assertLessEqual(len(res.routes[0]), 1)

    def test_max_driver_time_with_tachograph_and_waiting_respected(self) -> None:
        cfg = CostModelConfig(
            enable_tachograph_breaks=True,
            drive_limit_before_break=4.5,
            break_duration=0.75,
        )
        cost_matrix = np.zeros((3, 3))
        time_matrix = np.array([
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ])
        # Order 1: drive 1 + 4 + 1 = 6h driving -> 1 break (0.75h) => 6.75h total (fits in 7.0h)
        # Order 2: waiting until 5.0h + 2.0h loaded + 1.0h return = 8.0h (exceeds 7.0h)
        orders = [
            Order(id=1, revenue=5000.0, weight=5.0, loaded_cost=100.0, loaded_time=4.0, loaded_drive_time=4.0),
            Order(
                id=2,
                revenue=9000.0,
                weight=5.0,
                loaded_cost=100.0,
                loaded_time=2.0,
                loaded_drive_time=2.0,
                time_window_start=5.0,
                time_window_end=10.0,
            ),
        ]
        fleet = [Truck(id=1, name="K_1", max_capacity=20.0, max_time=7.0)]
        res = sa_transport(
            cost_matrix, time_matrix, orders, fleet,
            t0=100.0, t_min=1.0, alpha=0.95, seed=5, cost_config=cfg,
        )
        self.assert_valid_sa_result(res, orders, fleet, cost_matrix, time_matrix, cost_config=cfg)
        self.assertEqual(res.routes, [[1]])
        self.assertAlmostEqual(res.truck_times[0], 6.75, places=2)

    def test_infinite_cost_or_time_edges_never_used(self) -> None:
        cost_matrix = np.array([
            [0.0, 10.0, np.inf],
            [10.0, 0.0, 10.0],
            [10.0, 10.0, 0.0],
        ])
        time_matrix = np.array([
            [0.0, 1.0, 1.0],
            [1.0, 0.0, np.inf],
            [1.0, 1.0, 0.0],
        ])
        orders = [
            Order(id=1, revenue=5000.0, weight=5.0, loaded_cost=100.0, loaded_time=1.0),
            Order(id=2, revenue=8000.0, weight=5.0, loaded_cost=100.0, loaded_time=1.0),
        ]
        fleet = [Truck(id=1, name="K_1", max_capacity=20.0, max_time=45.0)]
        res = sa_transport(cost_matrix, time_matrix, orders, fleet, t0=100.0, t_min=1.0, alpha=0.95, seed=6)
        self.assert_valid_sa_result(res, orders, fleet, cost_matrix, time_matrix)
        self.assertNotIn(2, res.routes[0])

    def test_home_city_return_time_included_in_constraint(self) -> None:
        net = generate_city_network_instance(
            num_cities=20,
            num_trucks=1,
            num_orders=3,
            custom_home_cities=[5],
            max_driver_time=10.0,
            seed=19,
        )
        # Force home return from order 1 to exceed max_time, while base return is short
        net.home_return_time[0, 1] = 20.0
        net.base_return_time[0, 1] = 1.0
        res = sa_transport(
            net.cost_matrix, net.time_matrix, net.orders, net.fleet,
            t0=100.0, t_min=1.0, alpha=0.95, seed=19, network=net,
        )
        self.assert_valid_sa_result(res, net.orders, net.fleet, net.cost_matrix, net.time_matrix, network=net)
        self.assertNotIn(1, res.routes[0])

    def test_custom_max_orders_per_truck_respected(self) -> None:
        n = 6
        cost_matrix = np.full((n + 1, n + 1), 10.0)
        np.fill_diagonal(cost_matrix, 0.0)
        time_matrix = np.full((n + 1, n + 1), 0.5)
        np.fill_diagonal(time_matrix, 0.0)
        orders = [
            Order(id=i, revenue=5000.0, weight=2.0, loaded_cost=100.0, loaded_time=0.5)
            for i in range(1, n + 1)
        ]
        fleet = [Truck(id=1, name="K_1", max_capacity=20.0, max_time=45.0)]
        res = sa_transport(
            cost_matrix,
            time_matrix,
            orders,
            fleet,
            t0=100.0,
            t_min=1.0,
            alpha=0.95,
            seed=8,
            max_orders_per_truck=2,
        )
        self.assert_valid_sa_result(
            res, orders, fleet, cost_matrix, time_matrix, max_orders_per_truck=2
        )


class TestSAObjectiveAndEdgeCases(SAValidityMixin, unittest.TestCase):
    """Tests for exact objective alignment (breaks, overtime, penalties) and degenerate inputs."""

    def test_tachograph_break_boundary_alignment(self) -> None:
        cfg = CostModelConfig(
            enable_tachograph_breaks=True,
            drive_limit_before_break=4.5,
            break_duration=0.75,
            overtime_threshold=10.0,
            overtime_rate=100.0,
            late_penalty_per_hour=120.0,
        )
        # Exercise exact multiples of 4.5 h (4.5, 9.0) and slightly above
        for loaded_drive in (3.5, 4.5, 8.0, 9.0, 9.5):
            with self.subTest(loaded_drive=loaded_drive):
                cost_matrix = np.array([[0.0, 50.0], [50.0, 0.0]])
                time_matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
                orders = [
                    Order(
                        id=1,
                        revenue=4000.0,
                        weight=5.0,
                        loaded_cost=500.0,
                        loaded_time=loaded_drive + 1.0,
                        loaded_drive_time=loaded_drive,
                        handling_time=1.0,
                    )
                ]
                fleet = [Truck(id=1, name="K_1", max_capacity=20.0, max_time=45.0)]
                res = sa_transport(
                    cost_matrix, time_matrix, orders, fleet,
                    t0=50.0, t_min=1.0, alpha=0.9, seed=1, cost_config=cfg,
                )
                self.assert_valid_sa_result(res, orders, fleet, cost_matrix, time_matrix, cost_config=cfg)

    def test_empty_orders_returns_empty_valid_solution(self) -> None:
        cost_matrix = np.zeros((1, 1))
        time_matrix = np.zeros((1, 1))
        fleet = [Truck(id=1, name="K_1", max_capacity=20.0, max_time=45.0)]
        res = sa_transport(cost_matrix, time_matrix, [], fleet, t0=100.0, t_min=1.0, alpha=0.9, seed=1)
        self.assert_valid_sa_result(res, [], fleet, cost_matrix, time_matrix)
        self.assertEqual(res.routes, [[]])
        self.assertEqual(res.total_objective, 0.0)

    def test_all_drivers_on_vacation_returns_empty_valid_solution(self) -> None:
        net = generate_city_network_instance(
            num_cities=20,
            num_trucks=3,
            num_orders=10,
            custom_availability=[False, False, False],
            enable_priorities=True,
            seed=33,
        )
        res = solve_regionalized_sa(net, num_zones=2, t0=100.0, t_min=1.0, alpha=0.9, seed=33)
        self.assert_valid_sa_result(res, net.orders, net.fleet, net.cost_matrix, net.time_matrix, network=net)
        self.assertEqual(res.routes, [[], [], []])

    def test_no_feasible_orders_returns_empty_valid_solution(self) -> None:
        cost_matrix = np.zeros((3, 3))
        time_matrix = np.full((3, 3), 100.0)
        np.fill_diagonal(time_matrix, 0.0)
        orders = [
            Order(id=1, revenue=5000.0, weight=5.0, loaded_cost=100.0, loaded_time=1.0, rejection_penalty=250.0),
            Order(id=2, revenue=5000.0, weight=5.0, loaded_cost=100.0, loaded_time=1.0, rejection_penalty=600.0),
        ]
        fleet = [Truck(id=1, name="K_1", max_capacity=20.0, max_time=10.0)]
        res = sa_transport(cost_matrix, time_matrix, orders, fleet, t0=100.0, t_min=1.0, alpha=0.9, seed=1)
        self.assert_valid_sa_result(res, orders, fleet, cost_matrix, time_matrix)
        self.assertEqual(res.routes, [[]])
        self.assertEqual(res.total_rejection_penalty, 850.0)
        self.assertEqual(res.total_objective, -850.0)


if __name__ == "__main__":
    unittest.main()
