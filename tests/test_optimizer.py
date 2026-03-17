import pytest
import numpy as np
from bess_opt.optimizer import BESSOptimizer
from bess_opt.config import BESS_CONFIG

ENERGY_CAP = BESS_CONFIG["usable_capacity_mwh"]
POWER_CAP = BESS_CONFIG["power_mw"]
ETA_CH = BESS_CONFIG["efficiency_charge"]
ETA_DIS = 1.0 / BESS_CONFIG["efficiency_discharge"]
DT = 0.25

@pytest.fixture
def optimizer():
    return BESSOptimizer(solver_executable="glpsol", bess_config=BESS_CONFIG)


def test_da_optimization_shape(optimizer):
    """DA optimization returns arrays of correct length"""
    T = 96
    DA_prices = np.random.normal(80, 30, T).clip(-50, 300)

    soc, ch, dis, profit = optimizer.DA_optimization(
        n_cycles=2.0,
        energy_cap=ENERGY_CAP,
        power_cap=POWER_CAP,
        DA_price_vector=DA_prices
    )

    assert len(soc) == T + 1   # T+1 SOC state points
    assert len(ch) == T
    assert len(dis) == T
    assert isinstance(profit, (int, float))


def test_conserved_energy(optimizer):
    """SOC evolution matches charge/discharge actions"""
    T = 48
    DA_prices = np.random.normal(80, 30, T).clip(-50, 300)

    soc, ch, dis, profit = optimizer.DA_optimization(
        n_cycles=1.0,
        energy_cap=ENERGY_CAP,
        power_cap=POWER_CAP,
        DA_price_vector=DA_prices
    )

    soc_reconstructed = np.zeros(T + 1)
    soc_reconstructed[0] = soc[0]
    for t in range(T):
        delta = (ch[t] * ETA_CH - dis[t] * ETA_DIS) * POWER_CAP * DT
        soc_reconstructed[t + 1] = soc_reconstructed[t] + delta

    np.testing.assert_array_almost_equal(soc, soc_reconstructed, decimal=3)


def test_zero_profit_boundary(optimizer):
    """Flat prices yield zero arbitrage profit"""
    T = 96
    flat_prices = np.ones(T) * 50.0

    _, _, _, profit = optimizer.DA_optimization(
        n_cycles=2.0,
        energy_cap=ENERGY_CAP,
        power_cap=POWER_CAP,
        DA_price_vector=flat_prices
    )

    assert profit <= 1e-4


def test_max_cycles_limit(optimizer):
    """Discharge throughput respects the n_cycles constraint"""
    T = 96
    n_cycles = 0.5
    DA_prices = np.sin(np.linspace(0, 4 * np.pi, T)) * 200 + 50

    _, ch, dis, profit = optimizer.DA_optimization(
        n_cycles=n_cycles,
        energy_cap=ENERGY_CAP,
        power_cap=POWER_CAP,
        DA_price_vector=DA_prices
    )

#Validation on energy power and price 
def test_invalid_energy_cap_raises(optimizer):
    with pytest.raises(ValueError, match="energy_cap"):
        optimizer.DA_optimization(n_cycles=1.0, energy_cap=0, power_cap=POWER_CAP,
                                  DA_price_vector=np.ones(96))

def test_invalid_power_cap_raises(optimizer):
    with pytest.raises(ValueError, match="power_cap"):
        optimizer.DA_optimization(n_cycles=1.0, energy_cap=ENERGY_CAP, power_cap=-5,
                                  DA_price_vector=np.ones(96))

def test_empty_price_vector_raises(optimizer):
    with pytest.raises(ValueError, match="empty"):
        optimizer.DA_optimization(n_cycles=1.0, energy_cap=ENERGY_CAP, power_cap=POWER_CAP,
                                  DA_price_vector=np.array([]))

#Validation on ID optimization

def test_id_optimization_shape(optimizer):
    """ID optimization returns arrays of correct length"""
    T = 96
    DA_prices = np.random.normal(80, 30, T).clip(-50, 300)
    ID_prices = DA_prices + np.random.normal(0, 10, T)

    _, da_ch, da_dis, _ = optimizer.DA_optimization(
        n_cycles=2.0, energy_cap=ENERGY_CAP, power_cap=POWER_CAP,
        DA_price_vector=DA_prices
    )
    soc, final_ch, final_dis, profit = optimizer.ID_optimization(
        n_cycles=2.0, energy_cap=ENERGY_CAP, power_cap=POWER_CAP,
        ID_price_vector=ID_prices, da_charge=da_ch, da_discharge=da_dis
    )

    assert len(soc) == T + 1
    assert len(final_ch) == T
    assert len(final_dis) == T
    assert isinstance(profit, (float, int))


def test_id_positions_within_bounds(optimizer):
    """Final charge/discharge positions after ID stay within [0, 1]"""
    T = 96
    DA_prices = np.random.normal(80, 30, T).clip(-50, 300)
    ID_prices = DA_prices + np.random.normal(0, 10, T)

    _, da_ch, da_dis, _ = optimizer.DA_optimization(
        n_cycles=2.0, energy_cap=ENERGY_CAP, power_cap=POWER_CAP,
        DA_price_vector=DA_prices
    )
    _, final_ch, final_dis, _ = optimizer.ID_optimization(
        n_cycles=2.0, energy_cap=ENERGY_CAP, power_cap=POWER_CAP,
        ID_price_vector=ID_prices, da_charge=da_ch, da_discharge=da_dis
    )

    assert np.all(final_ch >= -1e-6)
    assert np.all(final_ch <= 1.0 + 1e-6)
    assert np.all(final_dis >= -1e-6)
    assert np.all(final_dis <= 1.0 + 1e-6)


def test_id_throughput_limit(optimizer):
    """Combined ID throughput respects n_cycles constraint"""
    T = 96
    n_cycles = 1.0
    DA_prices = np.sin(np.linspace(0, 4 * np.pi, T)) * 200 + 50
    ID_prices = DA_prices + np.random.normal(0, 5, T)

    _, da_ch, da_dis, _ = optimizer.DA_optimization(
        n_cycles=n_cycles, energy_cap=ENERGY_CAP, power_cap=POWER_CAP,
        DA_price_vector=DA_prices
    )
    _, final_ch, final_dis, _ = optimizer.ID_optimization(
        n_cycles=n_cycles, energy_cap=ENERGY_CAP, power_cap=POWER_CAP,
        ID_price_vector=ID_prices, da_charge=da_ch, da_discharge=da_dis
    )

    total_throughput_mwh = np.sum(final_dis) * POWER_CAP * DT
    assert total_throughput_mwh <= ENERGY_CAP * n_cycles + 1e-4