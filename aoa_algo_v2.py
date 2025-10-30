import numpy as np
import copy
import time
from dataclasses import dataclass
from typing import List, Tuple, Callable
from functions import FUNCTIONS
import itertools

@dataclass
class Agent:
    pos: np.ndarray
    best_pos: np.ndarray
    best_fit: float


@dataclass
class Space:
    agents: List[Agent]
    lb_vec: np.ndarray
    ub_vec: np.ndarray
    n_agents: int
    n_dimensions: int

@dataclass
class AOAResult:
    best_fitness: float
    best_position: np.ndarray
    convergence_curve: np.ndarray
    time_elapsed: float

FitnessFunction = Callable[[np.ndarray], float]


class AOA:
    def __init__(
        self,
        func: FitnessFunction,
        n_agents: int = 30,
        n_dimensions: int = 30,
        bounds: Tuple[float, float] = (-100.0, 100.0),
        a_min: float = 0.2,
        a_max: float = 1.0,
        alpha: float = 5.0,
        mu: float = 0.499,
        n_iterations: int = 500,
        seed: int | None = None,
    ):
        if seed is not None:
            np.random.seed(seed)

        self.func = func
        self.n_agents = n_agents
        self.n_dimensions = n_dimensions
        self.lb, self.ub = bounds
        self.a_min, self.a_max = a_min, a_max
        self.alpha, self.mu = alpha, mu
        self.n_iterations = n_iterations

        self.space = self._initialize_space()
        self.best_agent = None

    def _initialize_space(self) -> Space:
        lb_vec = np.full(self.n_dimensions, self.lb)
        ub_vec = np.full(self.n_dimensions, self.ub)
        agents: List[Agent] = []

        for _ in range(self.n_agents):
            pos = np.random.uniform(lb_vec, ub_vec)
            agents.append(Agent(pos=pos, best_pos=pos.copy(), best_fit=np.inf))

        return Space(agents, lb_vec, ub_vec, self.n_agents, self.n_dimensions)

    def _evaluate(self):
        for agent in self.space.agents:
            fit = self.func(agent.pos)
            if fit < agent.best_fit:
                agent.best_fit = fit
                agent.best_pos = agent.pos.copy()
                

    def _update(self, iteration: int):
        moa = self.a_min + iteration * ((self.a_max - self.a_min) / self.n_iterations)
        mop = 1 - (iteration ** (1 / self.alpha)) / (self.n_iterations ** (1 / self.alpha))
        best_pos = self.best_agent.best_pos
        # if iteration % 23 == 0:
        #     print(f"it: {iteration}, moa: {moa}, mop: {mop}, best_fit: {self.best_agent.best_fit}")

        for agent in self.space.agents:
            for j in range(self.space.n_dimensions):
                span = (self.space.ub_vec[j] - self.space.lb_vec[j]) * self.mu + self.space.lb_vec[j]
                r1, r2, r3 = np.random.rand(3)

                if r1 > moa:  # exploration
                    if r2 > 0.5:
                        agent.pos[j] = best_pos[j] / (mop + 1e-12) * span
                    else:
                        agent.pos[j] = best_pos[j] * mop * span
                else:  # exploitation
                    if r3 > 0.5:
                        agent.pos[j] = best_pos[j] - mop * span
                    else:
                        agent.pos[j] = best_pos[j] + mop * span

            agent.pos = np.clip(agent.pos, self.space.lb_vec, self.space.ub_vec)
    

    def run(self) -> AOAResult:
        start_time = time.time()
        self._evaluate()
        self.best_agent = min(self.space.agents, key=lambda a: a.best_fit)
        convergence = np.zeros(self.n_iterations)

        for iteration in range(1, self.n_iterations + 1):
            self._update(iteration)
            self._evaluate()
            current_best = min(self.space.agents, key=lambda a: a.best_fit)
            if current_best.best_fit < self.best_agent.best_fit:
                self.best_agent = current_best
            
            convergence[iteration - 1] = self.best_agent.best_fit

        elapsed = time.time() - start_time
        return AOAResult(self.best_agent.best_fit, self.best_agent.best_pos, convergence, elapsed)

