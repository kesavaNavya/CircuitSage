"""Unit tests for the SymPy numerical problem-solving engine."""

import pytest

from src.numerical_solver import is_numerical_query, solve_numerical_problem


def test_ohms_law_current_with_units():
    sol = solve_numerical_problem("A 10 ohm resistor is connected to a 20 V source. Calculate the current.")
    assert sol.status == "solved"
    assert sol.numeric_value_si == pytest.approx(2.0)
    assert sol.unit_si == "A"
    assert sol.textbook_title == "Fiore — DC Electrical Circuit Analysis"
    assert sol.pdf_page == 79


def test_ohms_law_si_prefixes():
    sol = solve_numerical_problem("Find the voltage across a 2.2 kΩ resistor carrying 10 mA.")
    assert sol.status == "solved"
    assert sol.numeric_value_si == pytest.approx(22.0)
    assert sol.unit_si == "V"


def test_power_calculation():
    sol = solve_numerical_problem("A 9 V battery delivers 100 mA. Calculate the power delivered.")
    assert sol.status == "solved"
    assert sol.numeric_value_si == pytest.approx(0.9)
    assert sol.unit_si == "W"
    assert sol.pdf_page == 40


def test_series_and_parallel_and_ambiguous_resistors():
    s_sol = solve_numerical_problem("Find the total resistance of 1 kΩ and 2 kΩ in series.")
    assert s_sol.status == "solved"
    assert s_sol.numeric_value_si == pytest.approx(3000.0)

    p_sol = solve_numerical_problem("Calculate the equivalent resistance of 3 kΩ and 6 kΩ in parallel.")
    assert p_sol.status == "solved"
    assert p_sol.numeric_value_si == pytest.approx(2000.0)

    amb_sol = solve_numerical_problem("What is the total resistance of 100 Ω and 200 Ω?")
    assert amb_sol.status == "needs_clarification"


def test_voltage_divider_and_rc_and_diode_and_bjt():
    vd = solve_numerical_problem("Calculate the output voltage of a voltage divider with 12 V input, R1 = 2 kΩ, R2 = 4 kΩ.")
    assert vd.status == "solved"
    assert vd.numeric_value_si == pytest.approx(8.0)

    rc = solve_numerical_problem("Find the time constant of a 10 kΩ resistor and 100 µF capacitor.")
    assert rc.status == "solved"
    assert rc.numeric_value_si == pytest.approx(1.0)

    diode = solve_numerical_problem("A 12 V source drives a silicon diode and a 2 kΩ resistor. Find the current.")
    assert diode.status == "solved"
    assert diode.numeric_value_si == pytest.approx(0.00565)
    assert diode.textbook_title == "Fiore — Semiconductor Devices"

    bjt = solve_numerical_problem("A BJT has beta = 150 and base current IB = 20 µA. Find collector current IC.")
    assert bjt.status == "solved"
    assert bjt.numeric_value_si == pytest.approx(0.003)
    assert bjt.pdf_page == 94


def test_division_by_zero_and_missing_values():
    dz = solve_numerical_problem("A 0 ohm resistor is connected to 10 V. Calculate the current.")
    assert dz.status == "error"
    assert "Division by zero" in dz.message

    missing = solve_numerical_problem("Calculate the current for a 10 ohm resistor.")
    assert missing.status == "needs_clarification"
    assert is_numerical_query("Calculate the current for a 10 ohm resistor.") is True
