"""
Heat exchanger calculator - single tube, constant wall temperature.

Inputs : mass flow [kg/s], inlet temperature [C], tube length [m], tube ID [mm]
Outputs: duty Q [kW], outlet temperature [C], pressure drop [kPa], plus the
         exchanger dimensions needed to carry that duty.

The three performance outputs come from coefficients fitted in
hx_surrogate.py (500 Latin-hypercube designs, second-order polynomial for
T_out and a power law for dP). They are written out here so the app starts
in under a second and never retrains.

Run locally:  streamlit run app.py
"""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

# ---------------------------------------------------------------------------
# 1. Fitted model - hardcoded coefficients, no training at startup
# ---------------------------------------------------------------------------

CP_KJ = 4.18          # water specific heat [kJ/(kg K)], constant as in the fit
T_WALL_C = 120.0      # tube wall temperature held constant (condensing steam)

# T_out quadratic. Term order matches the fit in hx_surrogate.py:
# m, T_in, L, D, m^2, m*T_in, m*L, m*D, T_in^2, T_in*L, T_in*D, L^2, L*D, D^2
TOUT_INTERCEPT = 71.22970472
TOUT_COEF = (
    -42.21931418,      # m
    0.3948384705,      # T_in
    20.05884956,       # L
    -2664.84867,       # D
    20.2750019,        # m^2
    0.2491402034,      # m*T_in
    -0.3853364925,     # m*L
    71.72567998,       # m*D
    7.546389713e-05,   # T_in^2
    -0.1241088647,     # T_in*L
    17.01613173,       # T_in*D
    -0.7713111946,     # L^2
    -20.88399212,      # L*D
    19877.70206,       # D^2
)

# dP power law: dP = C * m^1.75 * L / D^4.75   (fitted on the same designs)
DP_C = 3.679308637e-08
DP_M_EXP = 1.75
DP_L_EXP = 1.0
DP_D_EXP = 4.75

# Range the fits are valid over. Outside this the numbers are extrapolation.
RANGES = {
    "m_dot": (0.10, 0.50),
    "T_in": (60.0, 100.0),
    "L": (1.0, 5.0),
    "D_mm": (10.0, 25.0),
}


def t_out_c(m_dot, T_in, L, D):
    """Outlet temperature [C] from the fitted quadratic. D in metres."""
    m, ti, l, d = m_dot, T_in, L, D
    terms = (
        m, ti, l, d,
        m * m, m * ti, m * l, m * d,
        ti * ti, ti * l, ti * d,
        l * l, l * d,
        d * d,
    )
    return TOUT_INTERCEPT + sum(c * t for c, t in zip(TOUT_COEF, terms))


def duty_kw(m_dot, T_in, L, D):
    """Duty [kW] from the energy balance, so Q = m*cp*(T_out - T_in) holds exactly."""
    return m_dot * CP_KJ * (t_out_c(m_dot, T_in, L, D) - T_in)


def dp_kpa(m_dot, L, D):
    """Pressure drop [kPa] from the fitted power law. D in metres."""
    return DP_C * m_dot ** DP_M_EXP * L ** DP_L_EXP / D ** DP_D_EXP


def lmtd(T_in, T_out, T_wall=T_WALL_C):
    """Log-mean temperature difference for a constant wall temperature [K]."""
    d1 = T_wall - T_in
    d2 = T_wall - T_out
    if d1 <= 0 or d2 <= 0:
        return float("nan")
    if abs(d1 - d2) < 1e-9:
        return d1
    return (d1 - d2) / math.log(d1 / d2)


# Kern bundle-diameter constants for a triangular pitch:
#   D_bundle = D_o * (N_tubes / K1) ** (1 / n1)
KERN = {1: (0.319, 2.142), 2: (0.249, 2.207)}


def sizing(m_dot, T_in, L, D_mm, U_o, wall_mm, rho, pitch_ratio, passes,
           baffle_cut_pct, baffle_ratio, clearance_mm, shell_wall_mm):
    """Size the shell-and-tube exchanger that carries the duty.

    All lengths in SI inside this function; wall thicknesses arrive in mm.
    """
    D = D_mm / 1000.0
    Q_kw = duty_kw(m_dot, T_in, L, D)
    T_out = t_out_c(m_dot, T_in, L, D)

    D_i = D
    D_o = D + 2.0 * wall_mm / 1000.0
    pitch = pitch_ratio * D_o

    dTlm = lmtd(T_in, T_out)
    A_req = Q_kw * 1000.0 / (U_o * dTlm) if dTlm > 0 else float("nan")

    A_one_tube = math.pi * D_o * L
    n_tubes = max(1, math.ceil(A_req / A_one_tube)) if A_one_tube > 0 else 0
    A_actual = n_tubes * A_one_tube

    K1, n1 = KERN[passes]
    D_bundle = D_o * (n_tubes / K1) ** (1.0 / n1)
    D_shell = D_bundle + clearance_mm / 1000.0

    baffle_spacing = baffle_ratio * D_shell
    baffle_count = max(1, round(L / baffle_spacing)) if baffle_spacing > 0 else 0
    baffle_cut = baffle_cut_pct / 100.0 * D_shell

    shell_volume = math.pi / 4.0 * D_shell ** 2 * L
    tube_mass = n_tubes * math.pi / 4.0 * (D_o ** 2 - D_i ** 2) * L * rho
    shell_mass = math.pi * D_shell * (shell_wall_mm / 1000.0) * L * rho

    return {
        "Q_kw": Q_kw,
        "T_out": T_out,
        "dTlm": dTlm,
        "D_i_mm": D_i * 1000.0,
        "D_o_mm": D_o * 1000.0,
        "wall_mm": wall_mm,
        "pitch_mm": pitch * 1000.0,
        "A_req": A_req,
        "A_actual": A_actual,
        "n_tubes": n_tubes,
        "D_bundle_mm": D_bundle * 1000.0,
        "D_shell_mm": D_shell * 1000.0,
        "baffle_spacing_mm": baffle_spacing * 1000.0,
        "baffle_count": baffle_count,
        "baffle_cut_mm": baffle_cut * 1000.0,
        "volume_l": shell_volume * 1000.0,
        "tube_mass": tube_mass,
        "shell_mass": shell_mass,
        "total_mass": tube_mass + shell_mass,
    }


def sweep(m_dot_design, T_in, L, D_mm, n=40):
    """Q and dP across the whole mass-flow range, for the chart."""
    lo, hi = RANGES["m_dot"]
    step = (hi - lo) / (n - 1)
    flows = [lo + i * step for i in range(n)]
    D = D_mm / 1000.0
    qs = [duty_kw(m, T_in, L, D) for m in flows]
    dps = [dp_kpa(m, L, D) for m in flows]
    return flows, qs, dps


def out_of_range(m_dot, T_in, L, D_mm):
    """Names of the inputs that sit outside the range the fits were made over."""
    bad = []
    for key, value in (("m_dot", m_dot), ("T_in", T_in), ("L", L), ("D_mm", D_mm)):
        lo, hi = RANGES[key]
        if value < lo or value > hi:
            bad.append(key)
    return bad


# ---------------------------------------------------------------------------
# 2. Page
# ---------------------------------------------------------------------------
def main():

    st.set_page_config(page_title="Heat Exchanger Calculator", page_icon="🌡️", layout="wide")

    st.title("Heat Exchanger Calculator")
    st.caption(
        "Single tube, constant wall temperature (condensing steam at "
        f"{T_WALL_C:.0f} °C). Duty, outlet temperature and pressure drop come from "
        "fitted surrogates of a 500-design physics study."
    )

    # --- sidebar: sizing assumptions -------------------------------------------
    with st.sidebar:
        st.header("Sizing assumptions")
        st.caption("Every number here is editable. State the ones you use in your report.")

        U_o = st.number_input(
            "Overall coefficient U_o [W/m²K]", min_value=100.0, max_value=5000.0,
            value=900.0, step=50.0,
            help="Water inside, condensing steam outside: 800-1200 is typical. "
                 "This single number carries the whole thermal design.",
        )
        wall_mm = st.number_input(
            "Tube wall thickness [mm]", min_value=0.5, max_value=5.0, value=1.5, step=0.1,
            help="0.7-2.5 mm for steel and copper condenser tubes.",
        )
        rho = st.number_input(
            "Tube and shell density [kg/m³]", min_value=2000.0, max_value=12000.0,
            value=7900.0, step=100.0,
            help="7900 stainless steel, 8900 copper-nickel, 7800 carbon steel.",
        )
        pitch_ratio = st.number_input(
            "Tube pitch ratio [-]", min_value=1.1, max_value=2.0, value=1.25, step=0.05,
            help="Pitch divided by tube outside diameter. 1.25 is standard for "
                 "triangular pitch.",
        )
        passes = st.selectbox(
            "Tube passes", options=[1, 2], index=0,
            help="Sets the Kern constants used for the bundle diameter.",
        )
        baffle_cut_pct = st.number_input(
            "Baffle cut [% of shell ID]", min_value=15.0, max_value=45.0, value=25.0, step=1.0,
            help="20-25 % is the usual range for single-phase flow.",
        )
        baffle_ratio = st.number_input(
            "Baffle spacing [× shell ID]", min_value=0.2, max_value=1.0, value=0.4, step=0.05,
            help="TEMA asks for at least 0.2 D_s and no more than D_s.",
        )
        clearance_mm = st.number_input(
            "Bundle-to-shell clearance [mm]", min_value=5.0, max_value=60.0, value=15.0, step=1.0,
            help="Room to slide the bundle in. Grows with shell size.",
        )
        shell_wall_mm = st.number_input(
            "Shell wall thickness [mm]", min_value=3.0, max_value=20.0, value=6.0, step=0.5,
            help="Used only for the metal mass estimate.",
        )

    # --- inputs ----------------------------------------------------------------
    st.subheader("Design inputs")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        m_dot = st.number_input(
            "Mass flow m_dot [kg/s]", min_value=0.01, max_value=2.0,
            value=0.30, step=0.01, format="%.2f",
        )
    with c2:
        T_in = st.number_input(
            "Inlet temperature [°C]", min_value=0.0, max_value=150.0,
            value=80.0, step=1.0, format="%.1f",
        )
    with c3:
        L = st.number_input(
            "Tube length [m]", min_value=0.2, max_value=10.0,
            value=3.0, step=0.1, format="%.2f",
        )
    with c4:
        D_mm = st.number_input(
            "Tube inside diameter [mm]", min_value=5.0, max_value=60.0,
            value=20.0, step=1.0, format="%.1f",
        )

    bad = out_of_range(m_dot, T_in, L, D_mm)
    if bad:
        names = {
            "m_dot": f"mass flow ({RANGES['m_dot'][0]:.2f}-{RANGES['m_dot'][1]:.2f} kg/s)",
            "T_in": f"inlet temperature ({RANGES['T_in'][0]:.0f}-{RANGES['T_in'][1]:.0f} °C)",
            "L": f"tube length ({RANGES['L'][0]:.1f}-{RANGES['L'][1]:.1f} m)",
            "D_mm": f"tube diameter ({RANGES['D_mm'][0]:.0f}-{RANGES['D_mm'][1]:.0f} mm)",
        }
        st.error(
            "OUT OF RANGE - the fitted equations were built over: "
            + ", ".join(names[k] for k in bad)
            + ". The numbers below are an extrapolation; treat them as indicative only."
        )

    D = D_mm / 1000.0
    Q_kw = duty_kw(m_dot, T_in, L, D)
    T_out = t_out_c(m_dot, T_in, L, D)
    dP = dp_kpa(m_dot, L, D)

    r1, r2, r3 = st.columns(3)
    r1.metric("Duty Q", f"{Q_kw:,.2f} kW")
    r2.metric("Outlet temperature", f"{T_out:,.2f} °C")
    r3.metric("Pressure drop", f"{dP:,.3f} kPa")

    # --- sweep chart -----------------------------------------------------------
    st.subheader("Performance against mass flow")
    flows, qs, dps = sweep(m_dot, T_in, L, D_mm)

    fig, ax1 = plt.subplots(figsize=(9, 4.2))
    ax1.plot(flows, qs, color="#1f77b4", linewidth=2, label="Q [kW]")
    ax1.set_xlabel("Mass flow [kg/s]")
    ax1.set_ylabel("Duty Q [kW]", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.grid(alpha=0.3)
    ax1.axvline(m_dot, color="#1f77b4", linestyle=":", linewidth=1, alpha=0.6)
    ax1.plot([m_dot], [Q_kw], marker="D", color="#1f77b4", markersize=9,
             label="design point")

    ax2 = ax1.twinx()
    ax2.plot(flows, dps, color="#d62728", linewidth=2, label="dP [kPa]")
    ax2.set_ylabel("Pressure drop dP [kPa]", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.plot([m_dot], [dP], marker="D", color="#d62728", markersize=9)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # --- sizing block ----------------------------------------------------------
    st.subheader("Sizing of the exchanger")
    s = sizing(m_dot, T_in, L, D_mm, U_o, wall_mm, rho, pitch_ratio, passes,
               baffle_cut_pct, baffle_ratio, clearance_mm, shell_wall_mm)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Required area", f"{s['A_req']:,.2f} m²")
    k2.metric("Number of tubes", f"{s['n_tubes']}")
    k3.metric("Shell inside diameter", f"{s['D_shell_mm']:,.1f} mm")
    k4.metric("Metal mass", f"{s['total_mass']:,.1f} kg")

    rows = [
        ("Tube outside diameter", f"{s['D_o_mm']:,.2f}", "mm"),
        ("Tube inside diameter", f"{s['D_i_mm']:,.2f}", "mm"),
        ("Tube wall thickness", f"{s['wall_mm']:,.2f}", "mm"),
        ("Tube pitch (triangular)", f"{s['pitch_mm']:,.2f}", "mm"),
        ("Log-mean temperature difference", f"{s['dTlm']:,.2f}", "K"),
        ("Required heat transfer area", f"{s['A_req']:,.3f}", "m²"),
        ("Area supplied by the tubes", f"{s['A_actual']:,.3f}", "m²"),
        ("Number of tubes", f"{s['n_tubes']}", "-"),
        ("Bundle diameter", f"{s['D_bundle_mm']:,.1f}", "mm"),
        ("Shell inside diameter", f"{s['D_shell_mm']:,.1f}", "mm"),
        ("Baffle spacing", f"{s['baffle_spacing_mm']:,.1f}", "mm"),
        ("Number of baffles", f"{s['baffle_count']}", "-"),
        ("Baffle cut depth", f"{s['baffle_cut_mm']:,.1f}", "mm"),
        ("Shell volume", f"{s['volume_l']:,.1f}", "L"),
        ("Tube metal mass", f"{s['tube_mass']:,.2f}", "kg"),
        ("Shell metal mass", f"{s['shell_mass']:,.2f}", "kg"),
        ("Total metal mass", f"{s['total_mass']:,.1f}", "kg"),
    ]
    st.dataframe(
        {
            "Quantity": [r[0] for r in rows],
            "Value": [r[1] for r in rows],
            "Unit": [r[2] for r in rows],
        },
        hide_index=True,
        use_container_width=True,
        height=630,
    )

    pass_word = "1 pass" if passes == 1 else f"{passes} passes"
    with st.expander("Method and assumptions"):
        st.markdown(
            f"""
    **Performance.** Outlet temperature comes from a second-order polynomial
    fitted to 500 designs of a physics model (e-NTU with a constant wall
    temperature, Dittus-Boelter inside, Blasius friction). Duty is then
    `Q = m_dot * {CP_KJ} * (T_out - T_in)`, so the energy balance holds exactly.
    Pressure drop is a power law, `dP = {DP_C:.4g} * m^1.75 * L / D^4.75`, because
    a quadratic cannot follow a fourth-power dependence on diameter. Water
    properties are constant at 980 kg/m³, {CP_KJ} kJ/kgK, 0.5 mPa·s.

    **Area.** `A = Q / (U_o * LMTD)`, with LMTD taken against the constant wall
    temperature of {T_WALL_C:.0f} °C.

    **Bundle diameter.** Kern's method for a triangular pitch,
    `D_b = D_o * (N / K1)^(1/n1)`, with K1 = {KERN[passes][0]}, n1 = {KERN[passes][1]:.3f}
    for {pass_word}. Shell inside diameter is the bundle plus the
    {clearance_mm:.0f} mm clearance.

    **Baffles.** Spacing = {baffle_ratio:.2f} × D_s, count = tube length / spacing,
    cut = {baffle_cut_pct:.0f} % of D_s.

    **Metal mass.** Tubes from the wall cross-section, shell as a thin cylinder of
    {shell_wall_mm:.1f} mm. No tubesheet, nozzles or flanges, so the real weight is
    higher.

    **What to state in your report:** U_o, wall thickness, material density, pitch
    ratio, number of passes, baffle cut and baffle spacing. They are all
    assumptions, and the whole sizing hangs off U_o.
    """
        )

    st.caption(
        "Surrogate accuracy against the physics model: typical error under 1 % for "
        "duty and outlet temperature, and the pressure drop law reproduces it to "
        "machine precision over the fitted range."
    )


if __name__ == "__main__":
    main()
