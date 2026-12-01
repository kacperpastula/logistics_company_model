"""Simulated Annealing (SA) solver for the selective Transportation / Fleet Routing Problem.

Implements vector-based route encoding, deterministic greedy initialization,
feasibility-checked neighborhood operators (swap, relocate, exchange with order pool),
Metropolis acceptance criterion, and a geometric cooling schedule to maximize
total net fleet profit.
"""