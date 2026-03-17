import logging
import numpy as np
import pyomo.environ as pyo
import pyomo.opt as po
from .config import BESS_CONFIG
from typing import Optional, Dict

logger = logging.getLogger(__name__)

class BESSOptimizer:
    def __init__(self, solver_executable: str, bess_config:Dict[str,float]):
        self.solver_executable = solver_executable
        self.config = bess_config
        self.eta_ch = bess_config["efficiency_charge"]
        self.eta_dis= 1.0/ bess_config["efficiency_discharge"]
        self.dt=0.25

    def _get_solver(self):
        return pyo.SolverFactory('glpk', executable=self.solver_executable)

    def _solve_optimization(
        self,
        price_vector: np.ndarray,
        n_cycles: float,
        energy_cap: float | None = None,
        power_cap: float | None = None,
        initial_soc: float = 0.0,
        final_soc_target: float | None = None,
        prev_charge: np.ndarray | None = None,
        prev_discharge: np.ndarray | None = None,
        ) -> tuple[np.ndarray, ...]:
        
        T = len(price_vector)
        dt = 0.25

        if T == 0:
            raise ValueError("price_vector must not be empty")
        if energy_cap is None or energy_cap <= 0:
            raise ValueError(f"energy_cap must be a positive number, got {energy_cap}")
        if power_cap is None or power_cap <= 0:
            raise ValueError(f"power_cap must be a positive number, got {power_cap}")
        if n_cycles < 0:
            raise ValueError(f"n_cycles must be non-negative, got {n_cycles}")

        if prev_charge is None:
            prev_charge = np.zeros(T)
        if prev_discharge is None:
            prev_discharge = np.zeros(T)

        if len(prev_charge) != T:
            raise ValueError(f"prev_charge length {len(prev_charge)} != price_vector length {T}")
        if len(prev_discharge) != T:
            raise ValueError(f"prev_discharge length {len(prev_discharge)} != price_vector length {T}")

        logger.debug(f"Solving: T={T}, energy_cap={energy_cap}, power_cap={power_cap}, n_cycles={n_cycles}")
                
        model=pyo.ConcreteModel()
        model.T = pyo.RangeSet(0,T-1)   # Timestep (15min day)
        model.T_soc = pyo.RangeSet(0,T) # SOC steps (0 to 96)

        model.ch_new = pyo.Var(model.T, domain=pyo.NonNegativeReals, bounds=(0,1))
        model.dis_new = pyo.Var(model.T, domain=pyo.NonNegativeReals, bounds=(0,1))

        model.ch_close = pyo.Var(model.T, domain=pyo.NonNegativeReals, bounds=(0,1))
        model.dis_close = pyo.Var(model.T, domain=pyo.NonNegativeReals, bounds=(0,1))

        model.soc = pyo.Var(model.T_soc, domain=pyo.NonNegativeReals, bounds=(0,energy_cap))

        #1)SOC evolution
        def soc_rule(m,t):
            net_charge_mw = (prev_charge[t] + m.ch_new[t] - m.ch_close[t]) * power_cap
            net_discharge_mw = (prev_discharge[t] + m.dis_new[t] - m.dis_close[t]) * power_cap
            return m.soc[t+1] == m.soc[t] + (net_charge_mw * self.eta_ch * dt) - (net_discharge_mw * self.eta_dis * dt)
        
        model.soc_evo = pyo.Constraint(model.T, rule=soc_rule)
        
        #2) Initial and Final SOC
        model.soc_init = pyo.Constraint(expr=model.soc[0] == initial_soc)
        if final_soc_target is not None:
            model.soc_final = pyo.Constraint(expr=model.soc[T] == final_soc_target)

        #3) Power limits
        def charge_power_rule(m, t):
            return (prev_charge[t] + m.ch_new[t] - m.ch_close[t]) <= 1.0
        model.lim_ch_power = pyo.Constraint(model.T, rule = charge_power_rule)

        def discharge_power_rule(m, t):
            return (prev_discharge[t] + m.dis_new[t] - m.dis_close[t]) <= 1.0
        model.lim_dis_power = pyo.Constraint(model.T, rule = discharge_power_rule)

        #4) Closing Logic
        def close_ch_limit_rule(m, t):
            return m.ch_close[t] <= prev_charge[t]
        model.lim_close_ch = pyo.Constraint(model.T, rule=close_ch_limit_rule)

        def close_dis_limit_rule(m,t):
            return m.dis_close[t] <= prev_discharge[t]
        model.lim_close_dis = pyo.Constraint(model.T, rule=close_dis_limit_rule) 

        #5) Throughput Limit (Cycles)
        expr_throughput = sum((prev_discharge[t] + model.dis_new[t] - model.dis_close[t]) for t in model.T) * power_cap * dt
        model.throughput = pyo.Constraint(expr=expr_throughput <= energy_cap * n_cycles)

        def obj_rule(m):
            revenue = sum(m.dis_new[t] * price_vector[t] for t in m.T)
            cost = sum(m.ch_new[t] * price_vector[t] for t in m.T)
            # Closing a previous discharge = Buying back obligation = Cost
            close_dis_cost = sum(m.dis_close[t] * price_vector[t] for t in m.T)            
            # Closing a previous charge = Selling back obligation = Revenue
            close_ch_rev = sum(m.ch_close[t] * price_vector[t] for t in m.T)
            
            return (revenue - cost - close_dis_cost + close_ch_rev) * power_cap * dt
        model.obj = pyo.Objective(rule=obj_rule, sense=pyo.maximize)

        solver=self._get_solver()
        res = solver.solve(model)

        if (res.solver.status != po.SolverStatus.ok) or (res.solver.termination_condition != po.TerminationCondition.optimal):
            logger.warning(f"Solver status: {res.solver.status}, termination: {res.solver.termination_condition}")

        ch_new_vals = np.array([pyo.value(model.ch_new[t]) for t in model.T])
        dis_new_vals = np.array([pyo.value(model.dis_new[t]) for t in model.T])
        ch_close_vals = np.array([pyo.value(model.ch_close[t]) for t in model.T])
        dis_close_vals = np.array([pyo.value(model.dis_close[t]) for t in model.T])
        soc_vals = np.array([pyo.value(model.soc[t]) for t in model.T_soc])
        profit = pyo.value(model.obj)

        return soc_vals, ch_new_vals, dis_new_vals, ch_close_vals, dis_close_vals, profit

    # ==========================================
    # Public Methods (Wrappers)
    # ==========================================
    
    def DA_optimization(self, n_cycles, energy_cap, power_cap, DA_price_vector):
        """Step 1: Day Ahead"""
        soc, ch, dis, _, _, profit = self._solve_optimization(
            DA_price_vector, n_cycles, energy_cap, power_cap,
            initial_soc=0.0, final_soc_target=0.0,
            prev_charge=None, prev_discharge=None
        )
        return soc, ch, dis, profit

    def ID_optimization(self, n_cycles, energy_cap, power_cap, ID_price_vector, da_charge, da_discharge):
        """Step 2: Intraday (Auction or Continuous)"""
        # Note: This function replaces BOTH your ID_Auction and ID_Closing functions
        # It calculates the delta adjustment vs the previous DA plan
        
        soc, ch_new, dis_new, ch_close, dis_close, profit_id = self._solve_optimization(
            ID_price_vector, n_cycles, energy_cap, power_cap,
            initial_soc=0.0, final_soc_target=0.0,
            prev_charge=da_charge, prev_discharge=da_discharge
        )
        
        # Calculate final physical positions
        final_charge = da_charge + ch_new - ch_close
        final_discharge = da_discharge + dis_new - dis_close
        
        return soc, final_charge, final_discharge, profit_id    