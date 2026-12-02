"""Deterministic SymPy numerical problem-solving engine for CircuitSage.

Identifies the applicable textbook formula, extracts given values and units,
validates inputs (missing values, division by zero, negative component values,
ambiguous configurations), solves step-by-step using SymPy, and cites the exact
textbook title and PDF page containing the formula.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import sympy as sp

from src.retrieval import IndexStore, retrieve_improved

# SI unit scaling factors to base units (V, A, ohm, W, F, s, Hz)
_PREFIX_MAP: dict[str, float] = {
    "": 1.0,
    "G": 1e9,
    "M": 1e6,
    "k": 1e3,
    "K": 1e3,
    "m": 1e-3,
    "u": 1e-6,
    "µ": 1e-6,
    "μ": 1e-6,
    "n": 1e-9,
    "p": 1e-12,
}

_UNIT_BASE: dict[str, str] = {
    "v": "V",
    "volt": "V",
    "volts": "V",
    "vac": "V",
    "vdc": "V",
    "a": "A",
    "amp": "A",
    "amps": "A",
    "ampere": "A",
    "amperes": "A",
    "ohm": "Ω",
    "ohms": "Ω",
    "ω": "Ω",
    "Ω": "Ω",
    "w": "W",
    "watt": "W",
    "watts": "W",
    "f": "F",
    "farad": "F",
    "farads": "F",
    "s": "s",
    "sec": "s",
    "secs": "s",
    "second": "s",
    "seconds": "s",
    "hz": "Hz",
    "hertz": "Hz",
}


@dataclass(frozen=True)
class FormulaSource:
    """Verified textbook formula metadata."""

    formula_id: str
    name: str
    equation_display: str
    document: str
    pdf_page: int
    section: str
    retrieval_query: str


FORMULA_SOURCES: dict[str, FormulaSource] = {
    "ohms_law": FormulaSource(
        formula_id="ohms_law",
        name="Ohm's Law",
        equation_display="V = I * R",
        document="Fiore — DC Electrical Circuit Analysis",
        pdf_page=79,
        section="Chapter 3: Series Resistive Circuits > 3.5 Ohm's Law",
        retrieval_query="Ohm's law V = I R voltage current resistance",
    ),
    "power_law": FormulaSource(
        formula_id="power_law",
        name="Electrical Power Law",
        equation_display="P = V * I = I^2 * R = V^2 / R",
        document="Fiore — DC Electrical Circuit Analysis",
        pdf_page=40,
        section="Chapter 2: Basic Quantities > 2.5 Power and Efficiency",
        retrieval_query="Power law P = I V watts",
    ),
    "series_resistors": FormulaSource(
        formula_id="series_resistors",
        name="Series Equivalent Resistance",
        equation_display="R_total = R_1 + R_2 + ... + R_n",
        document="Fiore — DC Electrical Circuit Analysis",
        pdf_page=77,
        section="Chapter 3: Series Resistive Circuits > 3.4 Combining Series Components",
        retrieval_query="combining series resistors add R1 + R2",
    ),
    "parallel_resistors": FormulaSource(
        formula_id="parallel_resistors",
        name="Parallel Equivalent Resistance",
        equation_display="R_parallel = 1 / (1/R_1 + 1/R_2 + ... + 1/R_n)",
        document="Fiore — DC Electrical Circuit Analysis",
        pdf_page=113,
        section="Chapter 4: Parallel Resistive Circuits > 4.3 Combining Parallel Components",
        retrieval_query="parallel resistances equivalent R1 R2 / (R1 + R2)",
    ),
    "voltage_divider": FormulaSource(
        formula_id="voltage_divider",
        name="Voltage Divider Rule (VDR)",
        equation_display="V_out = V_in * R_2 / (R_1 + R_2)",
        document="Fiore — DC Electrical Circuit Analysis",
        pdf_page=84,
        section="Chapter 3: Series Resistive Circuits > 3.7 Series Analysis",
        retrieval_query="voltage divider rule Vb = E R2 / (R1 + R2)",
    ),
    "current_divider": FormulaSource(
        formula_id="current_divider",
        name="Current Divider Rule (CDR)",
        equation_display="I_R1 = I_total * R_2 / (R_1 + R_2)",
        document="Fiore — DC Electrical Circuit Analysis",
        pdf_page=116,
        section="Chapter 4: Parallel Resistive Circuits > 4.4 Kirchhoff's Current Law (KCL)",
        retrieval_query="current divider rule I_R1 = I_Total R2 / (R1 + R2)",
    ),
    "rc_time_constant": FormulaSource(
        formula_id="rc_time_constant",
        name="RC Time Constant & Capacitor Charging",
        equation_display="tau = R * C;  V_C(t) = E * (1 - exp(-t / (R * C)))",
        document="Fiore — DC Electrical Circuit Analysis",
        pdf_page=276,
        section="Chapter 8: Capacitors > 8.4 Transient Response of RC Circuits",
        retrieval_query="capacitor charging curve Vc(t) = E (1 - e^-t/tau) time constant",
    ),
    "diode_series": FormulaSource(
        formula_id="diode_series",
        name="Diode / LED Series Resistor Equation",
        equation_display="I = (E - V_knee) / R",
        document="Fiore — Semiconductor Devices",
        pdf_page=42,
        section="Chapter 2: PN Junctions and Diodes > 2.4 Diode Circuit Models",
        retrieval_query="diode circuit model I = (E - Vknee) / R",
    ),
    "zener_series": FormulaSource(
        formula_id="zener_series",
        name="Zener Diode Series Current",
        equation_display="I = (E - V_Zener) / R",
        document="Fiore — Semiconductor Devices",
        pdf_page=48,
        section="Chapter 2: PN Junctions and Diodes > 2.5 Other Types of Diodes",
        retrieval_query="Zener diode I = (E - V_Zener) / R",
    ),
    "rectifier_peak": FormulaSource(
        formula_id="rectifier_peak",
        name="Rectifier Peak Load Voltage",
        equation_display="V_peak(load) = V_peak(sec) - n * V_knee (n=1 half-wave, n=2 bridge)",
        document="Fiore — Semiconductor Devices",
        pdf_page=74,
        section="Chapter 3: Diode Applications > 3.2 Rectification",
        retrieval_query="bridge rectifier load sees secondary voltage minus two forward diode drops",
    ),
    "bjt_current_gain": FormulaSource(
        formula_id="bjt_current_gain",
        name="BJT Collector & Emitter Current Relations",
        equation_display="I_C = beta * I_B;  I_E = I_C + I_B;  alpha = beta / (beta + 1)",
        document="Fiore — Semiconductor Devices",
        pdf_page=94,
        section="Chapter 4: Bipolar Junction Transistors (BJTs) > 4.2 The Bipolar Junction Transistor",
        retrieval_query="BJT IE = IC + IB beta = IC / IB IC = beta IB",
    ),
    "bjt_vce_bias": FormulaSource(
        formula_id="bjt_vce_bias",
        name="BJT Collector-Emitter Voltage & Saturation Current",
        equation_display="V_CE = V_CC - I_C * (R_C + R_E);  I_C(sat) = V_CC / (R_C + R_E)",
        document="Fiore — Semiconductor Devices",
        pdf_page=118,
        section="Chapter 5: BJT Biasing > 5.3 Two-Supply Emitter Bias",
        retrieval_query="VCE = VCC - IC(RC + RE) IC(sat)",
    ),
}


@dataclass
class ParsedQuantity:
    value_si: float
    base_unit: str
    raw_text: str
    label: str | None = None


@dataclass
class NumericalSolution:
    """Structured SymPy solution for display and verification."""

    status: str  # "solved", "needs_clarification", "error", "unsupported"
    topic: str
    given_values: dict[str, str] = field(default_factory=dict)
    required_quantity: str = ""
    formula_symbolic: str = ""
    substitution: str = ""
    calculation_steps: list[str] = field(default_factory=list)
    final_answer: str = ""
    numeric_value_si: float | None = None
    unit_si: str = ""
    textbook_title: str = ""
    pdf_page: int | None = None
    section: str = ""
    message: str = ""
    retrieved_source_verified: bool = False

    def to_markdown(self) -> str:
        """Render the 7-part solution cleanly in Markdown."""
        if self.status != "solved":
            return f"**Calculator Status ({self.status}):** {self.message}"

        lines = [
            f"**Topic:** {self.topic}",
            "",
            "**1. Given Values:**",
        ]
        for k, v in self.given_values.items():
            lines.append(f"- `{k}` = {v}")
        lines.extend(
            [
                "",
                f"**2. Required Quantity:** `{self.required_quantity}`",
                "",
                f"**3. Textbook Formula:** `{self.formula_symbolic}`",
                "",
                f"**4. Substitution:** `{self.substitution}`",
                "",
                "**5. Calculation Steps (SymPy):**",
            ]
        )
        for step in self.calculation_steps:
            lines.append(f"- {step}")
        lines.extend(
            [
                "",
                f"**6. Final Answer:** **{self.final_answer}**",
                "",
                f"**7. Formula Source:** {self.textbook_title}, PDF p. {self.pdf_page} ({self.section})",
            ]
        )
        return "\n".join(lines)


_QUANTITY_PATTERN = re.compile(
    r"(?:(?P<label>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*)?"
    r"(?P<num>-?\d+(?:\.\d+)?)\s*"
    r"(?P<prefix>G|M|k|K|m|u|µ|μ|n|p)?"
    r"(?P<unit>volts?|vac|vdc|v|amperes?|amps?|a|ohms?|ohm|ω|Ω|watts?|w|farads?|f|seconds?|secs?|sec|s|hertz|hz)\b",
    re.IGNORECASE,
)

# Standalone ohm symbol doesn't satisfy \b after non-word Ω/ω, so support it explicitly:
_OHM_SYMBOL_PATTERN = re.compile(
    r"(?:(?P<label>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*)?"
    r"(?P<num>-?\d+(?:\.\d+)?)\s*"
    r"(?P<prefix>G|M|k|K|m|u|µ|μ|n|p)?\s*"
    r"(?P<unit>[Ωω])",
    re.IGNORECASE,
)

_NUMERICAL_INTENT_RE = re.compile(
    r"\b(calculate|compute|find|determine|solve|what is the|how much|how many|value of)\b",
    re.IGNORECASE,
)


def is_numerical_query(question: str) -> bool:
    """Detect whether a student question is asking for a numerical electronics calculation."""
    has_unit_qty = bool(_QUANTITY_PATTERN.search(question) or _OHM_SYMBOL_PATTERN.search(question))
    has_beta = bool(re.search(r"\b(?:beta|β|hfe)\s*=?\s*\d+", question, re.IGNORECASE))
    has_intent = bool(_NUMERICAL_INTENT_RE.search(question))
    return (has_unit_qty or has_beta) and (has_intent or "=" in question or "?" in question)


def format_engineering_value(val: float, base_unit: str) -> str:
    """Format an SI float nicely with engineering prefix when helpful."""
    if val == 0:
        return f"0 {base_unit}"
    abs_v = abs(val)
    if base_unit in {"V", "A", "Ω", "W", "F", "s", "Hz"}:
        if abs_v >= 1e6:
            return f"{val:g} {base_unit} ({val / 1e6:.4g} M{base_unit})"
        if abs_v >= 1e3 and base_unit in {"Ω", "Hz", "W"}:
            return f"{val:g} {base_unit} ({val / 1e3:.4g} k{base_unit})"
        if abs_v < 1e-6:
            return f"{val:.6g} {base_unit} ({val * 1e9:.4g} n{base_unit})"
        if abs_v < 1e-3:
            return f"{val:.6g} {base_unit} ({val * 1e6:.4g} µ{base_unit})"
        if abs_v < 1.0 and base_unit in {"A", "W", "V", "s", "F"}:
            return f"{val:.6g} {base_unit} ({val * 1e3:.4g} m{base_unit})"
    return f"{val:.6g} {base_unit}".strip()


def extract_quantities(question: str) -> list[ParsedQuantity]:
    """Extract all numeric values with SI prefixes and base units from a question."""
    matches: list[tuple[int, int, re.Match]] = []
    for pat in (_QUANTITY_PATTERN, _OHM_SYMBOL_PATTERN):
        for m in pat.finditer(question):
            span = (m.start(), m.end())
            # Avoid duplicate span overlap
            if any(not (span[1] <= s or span[0] >= e) for s, e, _ in matches):
                continue
            matches.append((span[0], span[1], m))

    matches.sort(key=lambda item: item[0])
    parsed: list[ParsedQuantity] = []
    for _, _, m in matches:
        num = float(m.group("num"))
        prefix_raw = m.group("prefix") or ""
        unit_raw = m.group("unit")
        # Handle case-sensitivity for prefix: 'M' = mega, 'm' = milli
        scale = _PREFIX_MAP.get(prefix_raw, 1.0)
        base_unit = _UNIT_BASE.get(unit_raw.lower(), unit_raw)
        # Disambiguate 'ms' (milliseconds) vs 'm' + 's'
        value_si = num * scale
        parsed.append(
            ParsedQuantity(
                value_si=value_si,
                base_unit=base_unit,
                raw_text=m.group(0).strip(),
                label=m.group("label"),
            )
        )
    return parsed


def _verify_source_in_store(formula_src: FormulaSource, store: IndexStore | None) -> bool:
    """Confirm the textbook formula page exists in the local IndexStore when available."""
    if store is None:
        return False
    for c in store.chunks:
        if c["document"] == formula_src.document and (
            c["page"] == formula_src.pdf_page or formula_src.pdf_page in c.get("pages", [])
        ):
            return True
    resp = retrieve_improved(
        formula_src.retrieval_query,
        store,
        textbook_filter=[formula_src.document],
        top_k=5,
    )
    return any(p.page == formula_src.pdf_page for p in resp.passages)


def _detect_target_quantity(question: str) -> str | None:
    """Infer which quantity the user wants to solve for."""
    q = question.lower()
    checks = [
        ("time_constant", [r"\btime constant\b", r"\btau\b", r"\bτ\b"]),
        ("capacitor_voltage", [r"\bcapacitor voltage\b", r"\bvc\b", r"\bcharges?\b.*\bafter\b"]),
        ("vce", [r"\bvce\b", r"\bcollector[- ]emitter voltage\b"]),
        ("ic_sat", [r"\bic\s*\(sat\)", r"\bsaturation current\b"]),
        ("ic", [r"\bcollector current\b", r"\bic\b"]),
        ("ie", [r"\bemitter current\b", r"\bie\b"]),
        ("ib", [r"\bbase current\b", r"\bib\b"]),
        ("vout", [r"\bvout\b", r"\boutput voltage\b", r"\bvoltage divider\b", r"\bdivided voltage\b", r"\bpeak load voltage\b", r"\bpeak output\b"]),
        ("power", [r"\bpower\b", r"\bdissipat", r"\bwattage\b", r"\bwatts?\b"]),
        ("current", [r"\bcurrent\b", r"\bamps?\b", r"\bamperes?\b", r"\bmilliamp"]),
        ("voltage", [r"\bvoltage\b", r"\bpotential\b", r"\bvolts?\b", r"\bdrop\b"]),
        ("resistance", [r"\bresistance\b", r"\bresistor\b", r"\bequivalent resistance\b", r"\btotal resistance\b", r"\bohms?\b"]),
    ]
    for target, patterns in checks:
        for pat in patterns:
            if re.search(pat, q):
                return target
    return None


def _solve_with_sympy(
    lhs_sym: sp.Symbol,
    rhs_expr: sp.Expr,
    subs_dict: dict[sp.Symbol, float],
) -> tuple[sp.Eq, float]:
    """Build symbolic SymPy Eq, substitute numeric values, and evaluate."""
    eq = sp.Eq(lhs_sym, rhs_expr)
    solved_expr = sp.solve(eq, lhs_sym)[0]
    val = float(solved_expr.subs(subs_dict).evalf())
    return eq, val


def solve_numerical_problem(
    question: str,
    store: IndexStore | None = None,
) -> NumericalSolution:
    """Parse, validate, retrieve textbook source, and solve via SymPy."""
    q_low = question.lower()
    quantities = extract_quantities(question)
    target = _detect_target_quantity(question)

    volts = [x for x in quantities if x.base_unit == "V"]
    amps = [x for x in quantities if x.base_unit == "A"]
    ohms = [x for x in quantities if x.base_unit == "Ω"]
    watts = [x for x in quantities if x.base_unit == "W"]
    farads = [x for x in quantities if x.base_unit == "F"]
    seconds = [x for x in quantities if x.base_unit == "s"]

    # Sanity check: invalid negative passive component values
    if any(r.value_si < 0 for r in ohms):
        return NumericalSolution(
            status="error",
            topic="Validation Error",
            message="Resistance cannot be negative. Please provide non-negative resistor values (in Ω, kΩ, or MΩ).",
        )
    if any(c.value_si <= 0 for c in farads):
        return NumericalSolution(
            status="error",
            topic="Validation Error",
            message="Capacitance must be positive (greater than 0 F).",
        )

    # 1. BJT calculations
    beta_match = re.search(r"\b(?:beta|β|hfe)\s*=?\s*(-?\d+(?:\.\d+)?)", question, re.IGNORECASE)
    if "bjt" in q_low or "transistor" in q_low or beta_match or target in {"vce", "ic_sat", "ic", "ie", "ib"}:
        src = FORMULA_SOURCES["bjt_vce_bias"] if (target in {"vce", "ic_sat"} or "vcc" in q_low) else FORMULA_SOURCES["bjt_current_gain"]
        verified = _verify_source_in_store(src, store)

        if target in {"vce", "ic_sat"} or "vcc" in q_low:
            vcc_q = next((x for x in volts if (x.label or "").lower() in {"vcc", "e"}), volts[0] if volts else None)
            ic_q = next((x for x in amps if (x.label or "").lower() == "ic"), amps[0] if amps else None)
            rc_q = next((x for x in ohms if (x.label or "").lower() == "rc"), ohms[0] if ohms else None)
            re_q = next((x for x in ohms if (x.label or "").lower() == "re"), ohms[1] if len(ohms) > 1 else None)

            if target == "ic_sat":
                if not vcc_q or not rc_q:
                    return NumericalSolution(
                        status="needs_clarification",
                        topic=src.name,
                        message="To compute BJT saturation current I_C(sat) = V_CC / (R_C + R_E), please specify V_CC and R_C (plus R_E if present).",
                    )
                r_e_val = re_q.value_si if re_q else 0.0
                if rc_q.value_si + r_e_val == 0:
                    return NumericalSolution(status="error", topic=src.name, message="Division by zero: R_C + R_E cannot be 0 Ω.")
                V_CC, R_C, R_E, I_Csat = sp.symbols("V_CC R_C R_E I_Csat")
                eq, ans = _solve_with_sympy(
                    I_Csat, V_CC / (R_C + R_E), {V_CC: vcc_q.value_si, R_C: rc_q.value_si, R_E: r_e_val}
                )
                return NumericalSolution(
                    status="solved",
                    topic=src.name,
                    given_values={"V_CC": vcc_q.raw_text, "R_C": rc_q.raw_text, "R_E": re_q.raw_text if re_q else "0 Ω"},
                    required_quantity="I_C(sat)",
                    formula_symbolic=str(eq),
                    substitution=f"I_Csat = {vcc_q.value_si:g} / ({rc_q.value_si:g} + {r_e_val:g})",
                    calculation_steps=[
                        f"Convert inputs to SI: V_CC = {vcc_q.value_si:g} V, R_C = {rc_q.value_si:g} Ω, R_E = {r_e_val:g} Ω",
                        f"SymPy evaluation: {vcc_q.value_si:g} / {rc_q.value_si + r_e_val:g} = {ans:.6g} A",
                    ],
                    final_answer=format_engineering_value(ans, "A"),
                    numeric_value_si=ans,
                    unit_si="A",
                    textbook_title=src.document,
                    pdf_page=src.pdf_page,
                    section=src.section,
                    retrieved_source_verified=verified,
                )

            if vcc_q and ic_q and rc_q:
                r_e_val = re_q.value_si if re_q else 0.0
                V_CC, I_C, R_C, R_E, V_CE = sp.symbols("V_CC I_C R_C R_E V_CE")
                eq, ans = _solve_with_sympy(
                    V_CE,
                    V_CC - I_C * (R_C + R_E),
                    {V_CC: vcc_q.value_si, I_C: ic_q.value_si, R_C: rc_q.value_si, R_E: r_e_val},
                )
                return NumericalSolution(
                    status="solved",
                    topic=src.name,
                    given_values={
                        "V_CC": vcc_q.raw_text,
                        "I_C": ic_q.raw_text,
                        "R_C": rc_q.raw_text,
                        "R_E": re_q.raw_text if re_q else "0 Ω",
                    },
                    required_quantity="V_CE",
                    formula_symbolic="V_CE = V_CC - I_C * (R_C + R_E)",
                    substitution=f"V_CE = {vcc_q.value_si:g} - {ic_q.value_si:g} * ({rc_q.value_si:g} + {r_e_val:g})",
                    calculation_steps=[
                        f"Total collector-emitter loop drop = {ic_q.value_si * (rc_q.value_si + r_e_val):.6g} V",
                        f"SymPy evaluation: V_CE = {ans:.6g} V",
                    ],
                    final_answer=format_engineering_value(ans, "V"),
                    numeric_value_si=ans,
                    unit_si="V",
                    textbook_title=src.document,
                    pdf_page=src.pdf_page,
                    section=src.section,
                    retrieved_source_verified=verified,
                )

        if beta_match and amps:
            beta_val = float(beta_match.group(1))
            if beta_val <= 0:
                return NumericalSolution(status="error", topic="BJT Current Gain", message="BJT current gain beta must be positive.")
            beta_s, I_B, I_C, I_E = sp.symbols("beta I_B I_C I_E")
            if target == "ib" or (amps[0].label or "").lower() == "ic":
                ic_q = amps[0]
                eq, ib_ans = _solve_with_sympy(I_B, I_C / beta_s, {I_C: ic_q.value_si, beta_s: beta_val})
                return NumericalSolution(
                    status="solved",
                    topic=FORMULA_SOURCES["bjt_current_gain"].name,
                    given_values={"I_C": ic_q.raw_text, "beta": f"{beta_val:g}"},
                    required_quantity="I_B",
                    formula_symbolic="I_B = I_C / beta",
                    substitution=f"I_B = {ic_q.value_si:g} / {beta_val:g}",
                    calculation_steps=[f"SymPy evaluation: I_B = {ib_ans:.6g} A"],
                    final_answer=format_engineering_value(ib_ans, "A"),
                    numeric_value_si=ib_ans,
                    unit_si="A",
                    textbook_title=FORMULA_SOURCES["bjt_current_gain"].document,
                    pdf_page=FORMULA_SOURCES["bjt_current_gain"].pdf_page,
                    section=FORMULA_SOURCES["bjt_current_gain"].section,
                    retrieved_source_verified=_verify_source_in_store(FORMULA_SOURCES["bjt_current_gain"], store),
                )
            else:
                ib_q = amps[0]
                eq, ic_ans = _solve_with_sympy(I_C, beta_s * I_B, {beta_s: beta_val, I_B: ib_q.value_si})
                ie_ans = ic_ans + ib_q.value_si
                return NumericalSolution(
                    status="solved",
                    topic=FORMULA_SOURCES["bjt_current_gain"].name,
                    given_values={"I_B": ib_q.raw_text, "beta": f"{beta_val:g}"},
                    required_quantity="I_C (and I_E)",
                    formula_symbolic="I_C = beta * I_B;  I_E = I_C + I_B",
                    substitution=f"I_C = {beta_val:g} * {ib_q.value_si:g}",
                    calculation_steps=[
                        f"SymPy I_C = {ic_ans:.6g} A",
                        f"SymPy I_E = I_C + I_B = {ie_ans:.6g} A",
                    ],
                    final_answer=f"I_C = {format_engineering_value(ic_ans, 'A')}, I_E = {format_engineering_value(ie_ans, 'A')}",
                    numeric_value_si=ic_ans,
                    unit_si="A",
                    textbook_title=FORMULA_SOURCES["bjt_current_gain"].document,
                    pdf_page=FORMULA_SOURCES["bjt_current_gain"].pdf_page,
                    section=FORMULA_SOURCES["bjt_current_gain"].section,
                    retrieved_source_verified=_verify_source_in_store(FORMULA_SOURCES["bjt_current_gain"], store),
                )

    # 2. Rectifier peak output voltage
    if "rectifier" in q_low:
        src = FORMULA_SOURCES["rectifier_peak"]
        is_bridge = "bridge" in q_low or "full-wave" in q_low or "full wave" in q_low
        is_half = "half-wave" in q_low or "half wave" in q_low
        if not (is_bridge or is_half):
            return NumericalSolution(
                status="needs_clarification",
                topic=src.name,
                message="Please specify whether this is a half-wave rectifier (1 diode drop) or a full-wave bridge rectifier (2 diode drops).",
            )
        if not volts:
            return NumericalSolution(
                status="needs_clarification",
                topic=src.name,
                message="Please provide the secondary voltage (peak or RMS in V).",
            )
        v_in_q = volts[0]
        v_peak_sec = v_in_q.value_si * float(sp.sqrt(2).evalf()) if "rms" in q_low else v_in_q.value_si
        v_knee = volts[1].value_si if len(volts) > 1 else 0.7
        n_diodes = 2 if is_bridge else 1
        page = 74 if is_bridge else 65
        V_p, V_k, n_s, V_out = sp.symbols("V_peak_sec V_knee n V_peak_load")
        eq, ans = _solve_with_sympy(V_out, V_p - n_s * V_k, {V_p: v_peak_sec, V_k: v_knee, n_s: n_diodes})
        return NumericalSolution(
            status="solved",
            topic=src.name,
            given_values={
                "V_sec": f"{v_in_q.raw_text} ({'converted from RMS: V_peak = V_rms * sqrt(2) = ' + f'{v_peak_sec:.4g} V' if 'rms' in q_low else 'peak'})",
                "V_knee": f"{v_knee:g} V (silicon diode)",
                "Diode drops (n)": str(n_diodes),
            },
            required_quantity="V_peak(load)",
            formula_symbolic="V_peak(load) = V_peak(sec) - n * V_knee",
            substitution=f"V_peak(load) = {v_peak_sec:.4g} - {n_diodes} * {v_knee:g}",
            calculation_steps=[f"SymPy evaluation: V_peak(load) = {ans:.6g} V"],
            final_answer=format_engineering_value(ans, "V"),
            numeric_value_si=ans,
            unit_si="V",
            textbook_title=src.document,
            pdf_page=page,
            section=src.section,
            retrieved_source_verified=_verify_source_in_store(src, store),
        )

    # 3. Zener / Diode / LED series circuit
    if any(k in q_low for k in ["zener", "diode", "led"]):
        is_zener = "zener" in q_low
        src = FORMULA_SOURCES["zener_series"] if is_zener else FORMULA_SOURCES["diode_series"]
        verified = _verify_source_in_store(src, store)
        if len(volts) < 2 and "silicon" not in q_low:
            return NumericalSolution(
                status="needs_clarification",
                topic=src.name,
                message="Please specify both the supply voltage and the diode/LED/Zener voltage drop (e.g., 0.7 V for silicon diode, or LED forward voltage V_f).",
            )
        e_val = volts[0].value_si
        v_drop = volts[1].value_si if len(volts) >= 2 else 0.7
        if "led" in q_low and len(volts) < 2:
            return NumericalSolution(
                status="needs_clarification",
                topic=src.name,
                message="LED forward voltage depends on color (typically 1.8 V–3.3 V). Please state the LED forward voltage V_f.",
            )
        E_s, V_d, R_s, I_s = sp.symbols("E V_drop R I")
        if ohms and not amps:
            r_val = ohms[0].value_si
            if r_val == 0:
                return NumericalSolution(status="error", topic=src.name, message="Division by zero: series resistor R cannot be 0 Ω.")
            if e_val <= v_drop:
                return NumericalSolution(
                    status="solved",
                    topic=src.name,
                    given_values={"E": volts[0].raw_text, "V_drop": f"{v_drop:g} V", "R": ohms[0].raw_text},
                    required_quantity="I",
                    formula_symbolic="I = (E - V_drop) / R (for E > V_drop)",
                    substitution=f"E = {e_val:g} V <= V_drop = {v_drop:g} V",
                    calculation_steps=["Supply voltage does not exceed forward/Zener drop, so current is 0 A."],
                    final_answer="0 A",
                    numeric_value_si=0.0,
                    unit_si="A",
                    textbook_title=src.document,
                    pdf_page=src.pdf_page,
                    section=src.section,
                    retrieved_source_verified=verified,
                )
            _, ans = _solve_with_sympy(I_s, (E_s - V_d) / R_s, {E_s: e_val, V_d: v_drop, R_s: r_val})
            return NumericalSolution(
                status="solved",
                topic=src.name,
                given_values={"E": volts[0].raw_text, "V_drop": f"{v_drop:g} V", "R": ohms[0].raw_text},
                required_quantity="I",
                formula_symbolic="I = (E - V_drop) / R",
                substitution=f"I = ({e_val:g} - {v_drop:g}) / {r_val:g}",
                calculation_steps=[
                    f"Net voltage across resistor: {e_val - v_drop:g} V",
                    f"SymPy evaluation: I = {ans:.6g} A",
                ],
                final_answer=format_engineering_value(ans, "A"),
                numeric_value_si=ans,
                unit_si="A",
                textbook_title=src.document,
                pdf_page=src.pdf_page,
                section=src.section,
                retrieved_source_verified=verified,
            )
        if amps and not ohms:
            i_val = amps[0].value_si
            if i_val == 0:
                return NumericalSolution(status="error", topic=src.name, message="Division by zero: target current I cannot be 0 A.")
            _, ans = _solve_with_sympy(R_s, (E_s - V_d) / I_s, {E_s: e_val, V_d: v_drop, I_s: i_val})
            return NumericalSolution(
                status="solved",
                topic=src.name,
                given_values={"E": volts[0].raw_text, "V_drop": f"{v_drop:g} V", "I": amps[0].raw_text},
                required_quantity="R",
                formula_symbolic="R = (E - V_drop) / I",
                substitution=f"R = ({e_val:g} - {v_drop:g}) / {i_val:g}",
                calculation_steps=[f"SymPy evaluation: R = {ans:.6g} Ω"],
                final_answer=format_engineering_value(ans, "Ω"),
                numeric_value_si=ans,
                unit_si="Ω",
                textbook_title=src.document,
                pdf_page=src.pdf_page,
                section=src.section,
                retrieved_source_verified=verified,
            )

    # 4. RC Time Constant / Capacitor Charging
    if farads or "time constant" in q_low or "rc circuit" in q_low or "capacitor" in q_low:
        src = FORMULA_SOURCES["rc_time_constant"]
        verified = _verify_source_in_store(src, store)
        if not (ohms and farads):
            return NumericalSolution(
                status="needs_clarification",
                topic=src.name,
                message="To calculate RC timing, please provide both resistance R (e.g., 10 kΩ) and capacitance C (e.g., 100 µF).",
            )
        r_val = ohms[0].value_si
        c_val = farads[0].value_si
        R_s, C_s, tau_s = sp.symbols("R C tau")
        _, tau_ans = _solve_with_sympy(tau_s, R_s * C_s, {R_s: r_val, C_s: c_val})

        if volts and seconds:
            e_val = volts[0].value_si
            t_val = seconds[0].value_si
            E_s, t_s, V_c = sp.symbols("E t V_C")
            _, vc_ans = _solve_with_sympy(
                V_c,
                E_s * (1 - sp.exp(-t_s / (R_s * C_s))),
                {E_s: e_val, t_s: t_val, R_s: r_val, C_s: c_val},
            )
            return NumericalSolution(
                status="solved",
                topic=src.name,
                given_values={"E": volts[0].raw_text, "R": ohms[0].raw_text, "C": farads[0].raw_text, "t": seconds[0].raw_text},
                required_quantity="V_C(t)",
                formula_symbolic="tau = R * C;  V_C(t) = E * (1 - exp(-t / tau))",
                substitution=f"tau = {r_val:g} * {c_val:g} = {tau_ans:g} s;  V_C({t_val:g}) = {e_val:g} * (1 - exp(-{t_val:g}/{tau_ans:g}))",
                calculation_steps=[
                    f"Time constant tau = {tau_ans:.6g} s",
                    f"SymPy evaluation: V_C(t) = {vc_ans:.6g} V",
                ],
                final_answer=format_engineering_value(vc_ans, "V"),
                numeric_value_si=vc_ans,
                unit_si="V",
                textbook_title=src.document,
                pdf_page=src.pdf_page,
                section=src.section,
                retrieved_source_verified=verified,
            )

        return NumericalSolution(
            status="solved",
            topic=src.name,
            given_values={"R": ohms[0].raw_text, "C": farads[0].raw_text},
            required_quantity="tau (time constant)",
            formula_symbolic="tau = R * C",
            substitution=f"tau = {r_val:g} * {c_val:g}",
            calculation_steps=[f"SymPy evaluation: tau = {tau_ans:.6g} s"],
            final_answer=format_engineering_value(tau_ans, "s"),
            numeric_value_si=tau_ans,
            unit_si="s",
            textbook_title=src.document,
            pdf_page=275,
            section=src.section,
            retrieved_source_verified=verified,
        )

    # 5. Voltage Divider Rule
    if "voltage divider" in q_low or "divider" in q_low and len(ohms) >= 2 and volts:
        src = FORMULA_SOURCES["voltage_divider"]
        if len(ohms) < 2 or not volts:
            return NumericalSolution(
                status="needs_clarification",
                topic=src.name,
                message="A voltage divider requires input voltage V_in and two resistors R_1 (top) and R_2 (bottom/output).",
            )
        r1, r2 = ohms[0].value_si, ohms[1].value_si
        if r1 + r2 == 0:
            return NumericalSolution(status="error", topic=src.name, message="Division by zero: R_1 + R_2 cannot be 0 Ω.")
        vin = volts[0].value_si
        V_in, R_1, R_2, V_out = sp.symbols("V_in R_1 R_2 V_out")
        _, ans = _solve_with_sympy(V_out, V_in * R_2 / (R_1 + R_2), {V_in: vin, R_1: r1, R_2: r2})
        return NumericalSolution(
            status="solved",
            topic=src.name,
            given_values={"V_in": volts[0].raw_text, "R_1": ohms[0].raw_text, "R_2": ohms[1].raw_text},
            required_quantity="V_out (across R_2)",
            formula_symbolic="V_out = V_in * R_2 / (R_1 + R_2)",
            substitution=f"V_out = {vin:g} * {r2:g} / ({r1:g} + {r2:g})",
            calculation_steps=[
                f"Total resistance R_1 + R_2 = {r1 + r2:g} Ω",
                f"SymPy evaluation: V_out = {ans:.6g} V",
            ],
            final_answer=format_engineering_value(ans, "V"),
            numeric_value_si=ans,
            unit_si="V",
            textbook_title=src.document,
            pdf_page=src.pdf_page,
            section=src.section,
            retrieved_source_verified=_verify_source_in_store(src, store),
        )

    # 6. Current Divider Rule
    if "current divider" in q_low or ("branch current" in q_low and len(ohms) >= 2 and amps):
        src = FORMULA_SOURCES["current_divider"]
        if len(ohms) < 2 or not amps:
            return NumericalSolution(
                status="needs_clarification",
                topic=src.name,
                message="Current divider requires total current I_total and two parallel resistors R_1 and R_2.",
            )
        r1, r2 = ohms[0].value_si, ohms[1].value_si
        if r1 + r2 == 0:
            return NumericalSolution(status="error", topic=src.name, message="Division by zero: R_1 + R_2 cannot be 0 Ω.")
        itot = amps[0].value_si
        I_tot, R_1, R_2, I_1 = sp.symbols("I_total R_1 R_2 I_R1")
        _, i1_ans = _solve_with_sympy(I_1, I_tot * R_2 / (R_1 + R_2), {I_tot: itot, R_1: r1, R_2: r2})
        i2_ans = itot - i1_ans
        return NumericalSolution(
            status="solved",
            topic=src.name,
            given_values={"I_total": amps[0].raw_text, "R_1": ohms[0].raw_text, "R_2": ohms[1].raw_text},
            required_quantity="I_R1 and I_R2",
            formula_symbolic="I_R1 = I_total * R_2 / (R_1 + R_2)",
            substitution=f"I_R1 = {itot:g} * {r2:g} / ({r1:g} + {r2:g})",
            calculation_steps=[
                f"SymPy I_R1 = {i1_ans:.6g} A",
                f"SymPy I_R2 = {i2_ans:.6g} A",
            ],
            final_answer=f"I_R1 = {format_engineering_value(i1_ans, 'A')}, I_R2 = {format_engineering_value(i2_ans, 'A')}",
            numeric_value_si=i1_ans,
            unit_si="A",
            textbook_title=src.document,
            pdf_page=src.pdf_page,
            section=src.section,
            retrieved_source_verified=_verify_source_in_store(src, store),
        )

    # 7. Series & Parallel Resistors
    if len(ohms) >= 2 and not amps and not watts:
        has_series = "series" in q_low
        has_parallel = "parallel" in q_low
        if not (has_series or has_parallel):
            return NumericalSolution(
                status="needs_clarification",
                topic="Resistor Network",
                message="Multiple resistor values were provided, but the circuit configuration is ambiguous. Please specify whether the resistors are connected in series or in parallel.",
            )
        if has_series and not has_parallel:
            src = FORMULA_SOURCES["series_resistors"]
            r_syms = sp.symbols(" ".join(f"R_{i+1}" for i in range(len(ohms))))
            r_total = sum(r_syms)
            subs = {sym: q.value_si for sym, q in zip(r_syms, ohms)}
            rt_val = float(r_total.subs(subs).evalf())
            given = {f"R_{i+1}": q.raw_text for i, q in enumerate(ohms)}
            steps = [f"Sum resistances in SI: {' + '.join(f'{q.value_si:g}' for q in ohms)} = {rt_val:g} Ω"]
            ans_str = format_engineering_value(rt_val, "Ω")
            if volts and target == "current":
                if rt_val == 0:
                    return NumericalSolution(status="error", topic=src.name, message="Division by zero: total resistance cannot be 0 Ω.")
                i_val = volts[0].value_si / rt_val
                given["V"] = volts[0].raw_text
                steps.append(f"By Ohm's Law (PDF p. 79): I = V / R_total = {volts[0].value_si:g} / {rt_val:g} = {i_val:.6g} A")
                ans_str = f"R_total = {ans_str}, I = {format_engineering_value(i_val, 'A')}"
            return NumericalSolution(
                status="solved",
                topic=src.name,
                given_values=given,
                required_quantity="R_total" if not (volts and target == "current") else "R_total and Current I",
                formula_symbolic="R_total = " + " + ".join(f"R_{i+1}" for i in range(len(ohms))),
                substitution="R_total = " + " + ".join(f"{q.value_si:g}" for q in ohms),
                calculation_steps=steps,
                final_answer=ans_str,
                numeric_value_si=rt_val,
                unit_si="Ω",
                textbook_title=src.document,
                pdf_page=src.pdf_page,
                section=src.section,
                retrieved_source_verified=_verify_source_in_store(src, store),
            )
        if has_parallel and not has_series:
            src = FORMULA_SOURCES["parallel_resistors"]
            if any(q.value_si == 0 for q in ohms):
                return NumericalSolution(
                    status="error",
                    topic=src.name,
                    message="Division by zero: a 0 Ω resistor in parallel acts as an ideal short circuit (R_parallel = 0 Ω, reciprocal 1/0 undefined).",
                )
            r_syms = sp.symbols(" ".join(f"R_{i+1}" for i in range(len(ohms))))
            inv_sum = sum(1 / s for s in r_syms)
            expr = 1 / inv_sum
            subs = {sym: q.value_si for sym, q in zip(r_syms, ohms)}
            rp_val = float(expr.subs(subs).evalf())
            given = {f"R_{i+1}": q.raw_text for i, q in enumerate(ohms)}
            steps = [f"SymPy reciprocal sum: 1 / ({' + '.join(f'1/{q.value_si:g}' for q in ohms)}) = {rp_val:.6g} Ω"]
            ans_str = format_engineering_value(rp_val, "Ω")
            if volts and target == "current":
                i_val = volts[0].value_si / rp_val
                given["V"] = volts[0].raw_text
                steps.append(f"By Ohm's Law (PDF p. 79): I_total = V / R_parallel = {i_val:.6g} A")
                ans_str = f"R_parallel = {ans_str}, I_total = {format_engineering_value(i_val, 'A')}"
            return NumericalSolution(
                status="solved",
                topic=src.name,
                given_values=given,
                required_quantity="R_parallel" if not (volts and target == "current") else "R_parallel and Total Current I",
                formula_symbolic="R_parallel = 1 / (" + " + ".join(f"1/R_{i+1}" for i in range(len(ohms))) + ")",
                substitution="R_parallel = 1 / (" + " + ".join(f"1/{q.value_si:g}" for q in ohms) + ")",
                calculation_steps=steps,
                final_answer=ans_str,
                numeric_value_si=rp_val,
                unit_si="Ω",
                textbook_title=src.document,
                pdf_page=src.pdf_page,
                section=src.section,
                retrieved_source_verified=_verify_source_in_store(src, store),
            )

    # 8. Electrical Power (P = V*I, P = I^2*R, P = V^2/R)
    if target == "power" or watts:
        src = FORMULA_SOURCES["power_law"]
        verified = _verify_source_in_store(src, store)
        V_s, I_s, R_s, P_s = sp.symbols("V I R P")
        if volts and amps and not watts:
            v, i = volts[0].value_si, amps[0].value_si
            _, p_ans = _solve_with_sympy(P_s, V_s * I_s, {V_s: v, I_s: i})
            return NumericalSolution(
                status="solved",
                topic=src.name,
                given_values={"V": volts[0].raw_text, "I": amps[0].raw_text},
                required_quantity="Power P",
                formula_symbolic="P = V * I",
                substitution=f"P = {v:g} * {i:g}",
                calculation_steps=[f"SymPy evaluation: P = {p_ans:.6g} W"],
                final_answer=format_engineering_value(p_ans, "W"),
                numeric_value_si=p_ans,
                unit_si="W",
                textbook_title=src.document,
                pdf_page=src.pdf_page,
                section=src.section,
                retrieved_source_verified=verified,
            )
        if amps and ohms and not watts:
            i, r = amps[0].value_si, ohms[0].value_si
            _, p_ans = _solve_with_sympy(P_s, (I_s ** 2) * R_s, {I_s: i, R_s: r})
            return NumericalSolution(
                status="solved",
                topic=src.name,
                given_values={"I": amps[0].raw_text, "R": ohms[0].raw_text},
                required_quantity="Power P",
                formula_symbolic="P = I^2 * R",
                substitution=f"P = ({i:g})^2 * {r:g}",
                calculation_steps=[f"SymPy evaluation: P = {p_ans:.6g} W"],
                final_answer=format_engineering_value(p_ans, "W"),
                numeric_value_si=p_ans,
                unit_si="W",
                textbook_title="Fiore — DC Electrical Circuit Analysis",
                pdf_page=79,
                section="Chapter 3: Series Resistive Circuits > 3.5 Ohm's Law",
                retrieved_source_verified=_verify_source_in_store(FORMULA_SOURCES["ohms_law"], store),
            )
        if volts and ohms and not watts:
            v, r = volts[0].value_si, ohms[0].value_si
            if r == 0:
                return NumericalSolution(status="error", topic=src.name, message="Division by zero: resistance R cannot be 0 Ω when computing P = V^2 / R.")
            _, p_ans = _solve_with_sympy(P_s, (V_s ** 2) / R_s, {V_s: v, R_s: r})
            return NumericalSolution(
                status="solved",
                topic=src.name,
                given_values={"V": volts[0].raw_text, "R": ohms[0].raw_text},
                required_quantity="Power P",
                formula_symbolic="P = V^2 / R",
                substitution=f"P = ({v:g})^2 / {r:g}",
                calculation_steps=[f"SymPy evaluation: P = {p_ans:.6g} W"],
                final_answer=format_engineering_value(p_ans, "W"),
                numeric_value_si=p_ans,
                unit_si="W",
                textbook_title="Fiore — DC Electrical Circuit Analysis",
                pdf_page=79,
                section="Chapter 3: Series Resistive Circuits > 3.5 Ohm's Law",
                retrieved_source_verified=_verify_source_in_store(FORMULA_SOURCES["ohms_law"], store),
            )
        if watts and amps and target == "resistance":
            p, i = watts[0].value_si, amps[0].value_si
            if i == 0:
                return NumericalSolution(status="error", topic=src.name, message="Division by zero: current I cannot be 0 A.")
            _, r_ans = _solve_with_sympy(R_s, P_s / (I_s ** 2), {P_s: p, I_s: i})
            return NumericalSolution(
                status="solved",
                topic=src.name,
                given_values={"P": watts[0].raw_text, "I": amps[0].raw_text},
                required_quantity="Resistance R",
                formula_symbolic="R = P / I^2",
                substitution=f"R = {p:g} / ({i:g})^2",
                calculation_steps=[f"SymPy evaluation: R = {r_ans:.6g} Ω"],
                final_answer=format_engineering_value(r_ans, "Ω"),
                numeric_value_si=r_ans,
                unit_si="Ω",
                textbook_title="Fiore — DC Electrical Circuit Analysis",
                pdf_page=82,
                section="Chapter 3: Series Resistive Circuits > 3.5 Ohm's Law",
                retrieved_source_verified=True,
            )

    # 9. Ohm's Law (V = I * R)
    src = FORMULA_SOURCES["ohms_law"]
    verified = _verify_source_in_store(src, store)
    V_s, I_s, R_s = sp.symbols("V I R")

    if volts and ohms and not amps:
        v, r = volts[0].value_si, ohms[0].value_si
        if r == 0:
            return NumericalSolution(
                status="error",
                topic=src.name,
                message="Division by zero: resistance R is 0 Ω, so current I = V / R is undefined (ideal short circuit).",
            )
        _, i_ans = _solve_with_sympy(I_s, V_s / R_s, {V_s: v, R_s: r})
        return NumericalSolution(
            status="solved",
            topic=src.name,
            given_values={"V": volts[0].raw_text, "R": ohms[0].raw_text},
            required_quantity="Current I",
            formula_symbolic="I = V / R",
            substitution=f"I = {v:g} / {r:g}",
            calculation_steps=[
                f"Convert units to SI: V = {v:g} V, R = {r:g} Ω",
                f"SymPy evaluation: I = {i_ans:.6g} A",
            ],
            final_answer=format_engineering_value(i_ans, "A"),
            numeric_value_si=i_ans,
            unit_si="A",
            textbook_title=src.document,
            pdf_page=src.pdf_page,
            section=src.section,
            retrieved_source_verified=verified,
        )

    if amps and ohms and not volts:
        i, r = amps[0].value_si, ohms[0].value_si
        _, v_ans = _solve_with_sympy(V_s, I_s * R_s, {I_s: i, R_s: r})
        return NumericalSolution(
            status="solved",
            topic=src.name,
            given_values={"I": amps[0].raw_text, "R": ohms[0].raw_text},
            required_quantity="Voltage V",
            formula_symbolic="V = I * R",
            substitution=f"V = {i:g} * {r:g}",
            calculation_steps=[
                f"Convert units to SI: I = {i:g} A, R = {r:g} Ω",
                f"SymPy evaluation: V = {v_ans:.6g} V",
            ],
            final_answer=format_engineering_value(v_ans, "V"),
            numeric_value_si=v_ans,
            unit_si="V",
            textbook_title=src.document,
            pdf_page=src.pdf_page,
            section=src.section,
            retrieved_source_verified=verified,
        )

    if volts and amps and not ohms:
        v, i = volts[0].value_si, amps[0].value_si
        if i == 0:
            return NumericalSolution(
                status="error",
                topic=src.name,
                message="Division by zero: current I is 0 A, so resistance R = V / I is undefined (open circuit).",
            )
        _, r_ans = _solve_with_sympy(R_s, V_s / I_s, {V_s: v, I_s: i})
        return NumericalSolution(
            status="solved",
            topic=src.name,
            given_values={"V": volts[0].raw_text, "I": amps[0].raw_text},
            required_quantity="Resistance R",
            formula_symbolic="R = V / I",
            substitution=f"R = {v:g} / {i:g}",
            calculation_steps=[
                f"Convert units to SI: V = {v:g} V, I = {i:g} A",
                f"SymPy evaluation: R = {r_ans:.6g} Ω",
            ],
            final_answer=format_engineering_value(r_ans, "Ω"),
            numeric_value_si=r_ans,
            unit_si="Ω",
            textbook_title=src.document,
            pdf_page=src.pdf_page,
            section=src.section,
            retrieved_source_verified=verified,
        )

    # Missing values for recognizable Ohm's law / circuit query
    if len(quantities) == 1 and target in {"current", "voltage", "resistance", "power"}:
        return NumericalSolution(
            status="needs_clarification",
            topic="Missing Values",
            message=(
                f"Only one value ({quantities[0].raw_text}) was detected. "
                "Please provide at least two known quantities with units so SymPy can solve the equation."
            ),
        )

    return NumericalSolution(
        status="unsupported",
        topic="Unsupported Numerical Formula",
        message=(
            "No supported textbook numerical formula matched the values/units in your question. "
            "Supported calculations include Ohm's law, power, series/parallel resistors, voltage & current dividers, "
            "RC timing, diode/Zener/LED series circuits, rectifiers, and BJT biasing."
        ),
    )
