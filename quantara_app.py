"""Streamlit workspace for the Quantara particle laboratory."""

from __future__ import annotations

import csv
from io import StringIO

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from helmholtz_physics import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    MAP_COLUMNS,
    PROTON_MASS_KG,
    SPEED_OF_LIGHT_M_S,
    FieldMap,
    GradientField,
    HelmholtzCoils,
    check_e_over_m,
    helmholtz_field,
    simulate_trajectory,
)

INK = "#202920"
MUTED = "#556255"
GRID = "#e3e7dd"
PLOT = "#f9faf6"
TRACE = "#176957"
ORANGE = "#a44922"
COLOURS = ("#588b80", "#5175a0", "#8e68a0", "#bd7049", "#9a863b")
SPECIES = {
    "Proton": (1.0, 1.0),
    "Electron": (-1.0, ELECTRON_MASS_KG / PROTON_MASS_KG),
    "Alpha particle": (2.0, 6.644_657_3450e-27 / PROTON_MASS_KG),
    "Neutral particle": (0.0, 1.0),
    "Custom": None,
}
FIELDS = ("Uniform", "Axial gradient", "Helmholtz pair", "Sensor map")
EV = ELEMENTARY_CHARGE_C

st.set_page_config(page_title="Quantara · Particle Lab", layout="wide")
st.markdown(
    """<style>
    .block-container {max-width: 1400px; padding-top: 2.6rem; padding-bottom: 2rem;}
    [data-testid="stSidebar"] {border-right: 1px solid #dce2d6;}
    [data-testid="stSidebar"] h2 {font-size: 1.22rem;}
    [data-testid="stMetric"] {border-top: 1px solid #b5c1b4; padding-top: .65rem;}
    [data-testid="stMetricValue"] {font-family: ui-monospace, monospace; font-size: 1.22rem;}
    [data-testid="stMetricLabel"] {color: #465546;}
    .lab-title {font-family: Georgia, serif; font-weight: 400; font-size: clamp(2.2rem, 5vw, 4rem);
                letter-spacing: -.045em; margin: 0; line-height: 1.12; color: #202920;}
    .lab-name {font-family: ui-monospace, monospace; font-size: .76rem;
               letter-spacing: .16em; text-transform: uppercase; color: #506350;
               padding-bottom: .65rem;}
    h2 {letter-spacing: -.025em;}
    </style>""",
    unsafe_allow_html=True,
)


def controls():
    with st.sidebar:
        st.header("Run settings")
        field_name = st.selectbox("Magnetic field", FIELDS)
        species = st.selectbox("Particle", SPECIES)
        relativistic = st.toggle("Relativistic dynamics", value=True)
        if species == "Custom":
            charge_ratio = st.number_input("Charge (e)", -10.0, 10.0, 1.0, step=0.1)
            mass_ratio = st.number_input("Mass (proton masses)", 0.0001, 250.0, 1.0, format="%.5f")
        else:
            charge_ratio, mass_ratio = SPECIES[species]

        field, map_bytes, coils, field_key = None, None, None, None
        if field_name in ("Uniform", "Axial gradient"):
            axial_mt = st.number_input("Bz at origin (mT)", -2000.0, 2000.0, 500.0, step=5.0)
            field = (0, 0, axial_mt / 1000)
            field_key = (field_name, axial_mt)
            if field_name == "Axial gradient":
                gradient = st.number_input("Axial gradient (T/m)", -100.0, 100.0, 25.0, step=1.0)
                field = GradientField(field[2], gradient)
                field_key = (field_name, axial_mt, gradient)
        elif field_name == "Helmholtz pair":
            current = st.number_input("Coil current (A)", -100.0, 100.0, 1.5, step=0.1)
            winding = st.number_input("Turns per coil", 1, 5000, 130)
            radius_mm = st.number_input("Coil radius and separation (mm)", 1.0, 2000.0, 158.0, step=1.0)
            coils = HelmholtzCoils(current, winding, radius_mm / 1000)
            field = coils
            field_key = (field_name, current, winding, radius_mm)
        else:
            upload = st.file_uploader("Hall probe field map (CSV)", type="csv", max_upload_size=5)
            if upload is not None:
                map_bytes = upload.getvalue()
                field_key = (field_name, map_bytes)
        electric = st.number_input("Electric field Ez (kV/m)", -200.0, 200.0, 0.0, step=5.0)
        with st.expander("Injection and beam", expanded=True):
            speed = st.number_input("Speed (million m/s)", 0.001, 299.0, 1.0, step=0.1, format="%.3f")
            pitch = st.number_input("Pitch (° above x–y)", -90.0, 90.0, 25.0, step=1.0)
            count = st.slider("Particles", 1, 24, 1)
            if count > 1:
                spread = st.number_input("RMS injection width (mm)", 0.0, 50.0, 0.35, step=0.05)
                divergence = st.number_input("RMS angular spread (mrad)", 0.0, 100.0, 8.0, step=1.0)
                seed = st.number_input("Random seed", 0, 99999, 27)
            else:
                spread, divergence, seed = 0.0, 0.0, 27
        with st.expander("Start position and duration"):
            origin = tuple(st.number_input(f"Start {axis} (mm)", value=0.0, step=1.0) / 1000
                           for axis in ("x", "y", "z"))
            window = st.radio("Observation window", ("Reference turns", "Time"))
            if window == "Reference turns":
                turns = st.slider("Requested turns", 0.25, 8.0, 2.0, 0.25)
                duration_ns = None
            else:
                turns = None
                duration_ns = st.number_input("Duration (ns)", 0.001, 1000000.0, 250.0, step=10.0)

    settings = dict(charge=charge_ratio * EV, mass=mass_ratio * PROTON_MASS_KG,
                    speed=speed * 1e6, pitch=pitch, count=count, spread=spread / 1000,
                    divergence=divergence / 1000, seed=seed, electric=electric * 1000,
                    relativistic=relativistic, origin=origin, turns=turns, duration_ns=duration_ns)
    return field_name, field, map_bytes, coils, settings, field_key


@st.cache_data(max_entries=8, show_spinner=False)
def read_field_map(content):
    return FieldMap.from_csv(content)


@st.cache_data(max_entries=12, show_spinner=False)
def run_beam(_field, settings, field_key):
    # The cache key is the model's input values (or the complete sensor file).
    field = _field
    charge, mass = settings["charge"], settings["mass"]
    speed, count = settings["speed"], settings["count"]
    origin = np.asarray(settings["origin"])
    angle = np.deg2rad(settings["pitch"])
    direction = np.array([np.cos(angle), 0, np.sin(angle)])
    lateral = np.array([0.0, 1.0, 0.0])
    vertical = np.cross(direction, lateral)
    transverse = np.stack((lateral, vertical))
    positions = np.tile(origin, (count, 1))
    directions = np.tile(direction, (count, 1))
    if count > 1:
        rng = np.random.default_rng(settings["seed"])
        positions[1:] += rng.normal(0, settings["spread"], (count - 1, 2)) @ transverse
        directions[1:] += rng.normal(0, settings["divergence"], (count - 1, 2)) @ transverse
    velocities = speed * directions / np.linalg.norm(directions, axis=1, keepdims=True)
    reference_b = np.linalg.norm(field(origin) if callable(field) else field)
    duration = settings["duration_ns"]
    if duration is None:
        requested_turns = settings["turns"]
        beta = speed / SPEED_OF_LIGHT_M_S
        gamma = 1 / np.sqrt((1 - beta) * (1 + beta)) if settings["relativistic"] else 1
        if not charge or reference_b < 1e-12:
            nominal = requested_turns * 0.25 / speed
        else:
            nominal = requested_turns * 2 * np.pi * gamma * mass / (abs(charge) * reference_b)
        duration = min(nominal, 2 / speed) * 1e9
    return simulate_trajectory(
        charge_c=charge, mass_kg=mass, initial_velocity_m_s=velocities,
        magnetic_field_t=field, duration_s=duration * 1e-9,
        electric_field_v_m=(0, 0, settings["electric"]),
        initial_position_m=positions, relativistic=settings["relativistic"], steps=1001,
    )


def chart_style(figure, height, *, legend=False):
    figure.update_layout(
        height=height, paper_bgcolor=PLOT, plot_bgcolor=PLOT, font=dict(color=INK, family="Arial"),
        margin=dict(l=46, r=24, t=24, b=46), showlegend=legend,
    )
    figure.update_xaxes(gridcolor=GRID, zerolinecolor="#bcc8bc", automargin=True)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor="#bcc8bc", automargin=True)
    return figure


def show_chart(figure, key):
    st.plotly_chart(figure, theme=None, key=key, config={"displaylogo": False, "scrollZoom": False})


def trajectory_figure(track):
    figure = go.Figure()
    positions = track.positions_m * 1e3
    count = positions.shape[1]
    for particle in reversed(range(count)):
        x, y, z = positions[:, particle].T
        name = "Reference particle" if particle == 0 else f"Particle {particle + 1}"
        colour = TRACE if particle == 0 else COLOURS[(particle - 1) % len(COLOURS)]
        figure.add_trace(go.Scatter3d(
            x=x, y=y, z=z, mode="lines", name=name,
            line=dict(color=colour, width=5 if particle == 0 else 2),
            opacity=1 if particle == 0 else 0.55,
            hovertemplate="x %{x:.3f} mm<br>y %{y:.3f} mm<br>z %{z:.3f} mm<extra>%{fullData.name}</extra>",
        ))
    x, y, z = positions[0].T
    figure.add_trace(go.Scatter3d(
        x=x, y=y, z=z, name="Beam position", mode="markers", hoverinfo="skip",
        marker=dict(size=4, color=ORANGE, line=dict(color="#ffffff", width=1)),
    ))
    if len(positions) > 1:
        sample_indices = np.linspace(0, len(positions) - 1, min(90, len(positions)), dtype=int)
        figure.frames = [go.Frame(data=[go.Scatter3d(
            x=positions[i, :, 0], y=positions[i, :, 1], z=positions[i, :, 2],
        )], traces=[count], name=str(i)) for i in sample_indices]
        buttons = [
            dict(label="Play", method="animate", args=[None, {
                "fromcurrent": True, "frame": {"duration": 37, "redraw": True},
                "transition": {"duration": 0},
            }]),
            dict(label="Pause", method="animate", args=[[None], {
                "mode": "immediate", "frame": {"duration": 0, "redraw": False},
                "transition": {"duration": 0},
            }]),
            dict(label="Rewind", method="animate", args=[[str(sample_indices[0])], {
                "mode": "immediate", "frame": {"duration": 0, "redraw": True},
                "transition": {"duration": 0},
            }]),
        ]
        figure.update_layout(updatemenus=[dict(
            type="buttons", direction="right", x=0.02, y=0.03, xanchor="left", yanchor="bottom",
            bgcolor="#ffffff", bordercolor="#becbbd", showactive=False, buttons=buttons,
        )])
    chart_style(figure, 500)
    axes = {f"{axis}axis": dict(title=f"{axis} (mm)", showbackground=True, backgroundcolor=PLOT,
                               gridcolor=GRID, zerolinecolor="#bcc8bc") for axis in "xyz"}
    figure.update_layout(
        margin=dict(l=0, r=0, t=10, b=0), uirevision="trajectory-camera",
        scene=dict(**axes, aspectmode="data", camera=dict(eye=dict(x=1.4, y=1.45, z=1.05))),
    )
    return figure


def detector_figure(track):
    figure = go.Figure()
    for particle in reversed(range(track.positions_m.shape[1])):
        x, y = track.positions_m[:, particle, :2].T * 1e3
        figure.add_trace(go.Scatter(
            x=x, y=y, mode="lines", line=dict(color=TRACE if particle == 0 else "#9ab5a9",
                                               width=2.2 if particle == 0 else 1.1),
            hovertemplate="x %{x:.3f} mm<br>y %{y:.3f} mm<extra></extra>",
        ))
    figure.add_trace(go.Scatter(
        x=[x[0]], y=[y[0]], mode="markers", marker=dict(color=ORANGE, size=7),
        hovertemplate="Reference injection<extra></extra>",
    ))
    figure.update_xaxes(title="x (mm)")
    figure.update_yaxes(title="y (mm)", scaleanchor="x", scaleratio=1)
    figure.update_layout(dragmode="zoom")
    return chart_style(figure, 340)


def diagnostics_figure(track):
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.13)
    time = track.time_s * 1e9
    speed = np.linalg.norm(track.velocities_m_s[:, 0], axis=1) / 1e6
    energy_kev = track.kinetic_energy_j[:, 0] / (EV * 1000)
    series = (
        (speed, "Speed", "million m/s", TRACE),
        (energy_kev, "Kinetic energy", "keV", ORANGE),
    )
    for row, (values, label, unit, colour) in enumerate(series, start=1):
        figure.add_trace(go.Scatter(
            x=time, y=values, name=label, mode="lines+markers" if len(time) == 1 else "lines",
            line=dict(color=colour, width=2),
            hovertemplate=f"%{{x:.5g}} ns<br>{label} %{{y:.5g}} {unit}<extra></extra>",
        ), row=row, col=1)
        figure.update_yaxes(title=f"{label} ({unit})", tickformat=".5~g", nticks=4, row=row, col=1)
        # Leave room around a steady value instead of magnifying integration roundoff.
        initial = float(values[0])
        padding = max(abs(initial) * 0.05, 1e-12)
        if np.ptp(values) <= max(abs(initial), 1e-12) * 1e-10:
            figure.update_yaxes(range=[initial - padding, initial + padding], row=row, col=1)
    figure.update_xaxes(title="Time (ns)", row=2, col=1)
    return chart_style(figure, 350)


def export_track(track):
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(("particle", "time_s", "x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s",
                     "kinetic_energy_j", "bx_t", "by_t", "bz_t"))
    for i, time in enumerate(track.time_s):
        for particle in range(track.positions_m.shape[1]):
            writer.writerow((particle + 1, time, *track.positions_m[i, particle],
                             *track.velocities_m_s[i, particle], track.kinetic_energy_j[i, particle],
                             *track.magnetic_field_t[i, particle]))
    return stream.getvalue()


def trajectory_view(track, field_name, settings):
    if track.stop_reason:
        st.warning(track.stop_reason)
    final_beta = np.linalg.norm(track.velocities_m_s[-1, 0]) / SPEED_OF_LIGHT_M_S
    if not settings["relativistic"] and np.max(np.linalg.norm(track.velocities_m_s, axis=-1)) > 0.1 * SPEED_OF_LIGHT_M_S:
        st.warning("Classical speeds exceeded 0.1c. Enable relativistic dynamics to include momentum corrections.")
    speed, energy, duration, count = st.columns(4)
    speed.metric("Final speed · reference", f"{final_beta:.4g} c")
    energy.metric("Final energy · reference", f"{track.kinetic_energy_j[-1, 0] / (EV * 1000):.4g} keV")
    duration.metric("Recorded duration", f"{track.time_s[-1] * 1e9:.4g} ns")
    count.metric("Particles", str(track.positions_m.shape[1]))
    wide, narrow = st.columns((1.65, 1), gap="large")
    with wide:
        st.subheader("3D trajectory")
        figure = trajectory_figure(track)
        # Streamlit's native Plotly element omits frames. The iframe keeps
        # playback in the browser and embeds Plotly for offline use.
        chart_html = figure.to_html(full_html=False, config={
            "displaylogo": False, "scrollZoom": False, "responsive": True,
        }, auto_play=False)
        st.iframe("<style>body {margin: 0}</style>" + chart_html, height=500)
        st.caption("Drag to rotate the view. Playback follows the calculated tracks.")
        st.download_button("Download trajectories (CSV)", export_track(track), "quantara-trajectories.csv",
                           "text/csv", on_click="ignore")
    with narrow:
        st.subheader("Transverse projection")
        show_chart(detector_figure(track), "detector")
        st.caption("View along the z-axis. Hover for x–y coordinates, drag a box to zoom, or double-click to reset.")
    st.subheader("Bending radius")
    if track.theoretical_radius_m is not None:
        a, b, c = st.columns(3)
        a.metric("Analytic radius", f"{track.theoretical_radius_m * 1000:.5g} mm")
        fit = track.measured_radius_m
        b.metric("Fitted radius", f"{fit * 1000:.5g} mm" if fit is not None else "Insufficient arc")
        error = track.radius_relative_error
        if error is None:
            difference = "—"
        elif error < 1e-8:
            difference = "< 0.000001%"
        else:
            difference = f"{error * 100:.3g}%"
        c.metric("Relative difference", difference)
        st.caption("Analytic radius comes from the uniform-field formula. Fitted radius comes from a circle fitted to the simulated track.")
    elif field_name != "Uniform":
        st.caption("The field varies along the track. A single uniform-field radius does not apply.")
    else:
        st.caption("The radius check requires transverse magnetic bending and constant transverse momentum magnitude.")
    st.subheader("Reference particle speed and energy")
    show_chart(diagnostics_figure(track), "diagnostics")
    if settings["electric"] == 0:
        st.caption("With the electric field off, magnetic steering keeps the particle’s speed and kinetic energy constant.")


def field_view(field, field_name, coils, track, settings):
    if field is None:
        st.info("Load a field map to inspect its recorded volume.")
        return
    left, right = st.columns((1.25, 1), gap="large")
    with left:
        if isinstance(field, FieldMap):
            st.subheader("Measured volume")
            st.caption("The sensor map uses trilinear interpolation between grid readings.")
            st.table({
                "Axis": list("xyz"), "Grid positions": [len(axis) for axis in field.axes],
                "Min (mm)": [axis[0] * 1e3 for axis in field.axes],
                "Max (mm)": [axis[-1] * 1e3 for axis in field.axes],
            })
        elif coils is not None:
            st.subheader("Coil geometry")
            figure = go.Figure()
            for loop in coils.loops_m:
                x, y, z = np.vstack((loop, loop[0])).T * 1e3
                figure.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines", line=dict(color=TRACE, width=5)))
            figure.update_layout(scene=dict(aspectmode="data", xaxis_title="x (mm)",
                                            yaxis_title="y (mm)", zaxis_title="z (mm)"))
            show_chart(chart_style(figure, 370), "coils")
            st.caption(f"Midpoint Bz {coils.center_t * 1e3:.5g} mT · 3D Biot–Savart field of ideal circular windings")
        else:
            st.subheader("Axial profile")
            radius = 0.03
            if track is not None:
                radius = max(radius, float(np.max(np.abs(track.positions_m[:, 0, 2]))))
            z = np.linspace(-radius, radius, 181)
            points = np.column_stack((np.zeros_like(z), np.zeros_like(z), z))
            axial = field(points)[:, 2] if callable(field) else np.full_like(z, field[2])
            plot_field(z * 1e3, [axial * 1e3], ["Bz"], "z (mm)", "axial")
            if field_name == "Axial gradient":
                st.caption("The radial field components balance the axial gradient so ∇·B = 0.")
    with right:
        st.subheader("Field along the reference track")
        if track is not None:
            plot_field(track.time_s * 1e9, track.magnetic_field_t[:, 0].T * 1e3,
                       ["Bx", "By", "Bz"], "Time (ns)", "sampled-field")
        else:
            st.caption("A trajectory is needed to sample the field along a path.")


def plot_field(x, values, labels, x_label, key):
    figure = go.Figure()
    for y, label, color in zip(values, labels, (TRACE, "#5175a0", ORANGE)):
        figure.add_trace(go.Scatter(x=x, y=y, name=label, line=dict(color=color, width=2)))
    figure.update_xaxes(title=x_label)
    figure.update_yaxes(title="Magnetic field (mT)")
    figure.update_layout(legend=dict(orientation="h", y=1.12))
    show_chart(chart_style(figure, 320, legend=len(labels) > 1), key)


def experiment_view():
    st.subheader("Helmholtz coil validation")
    st.write("Compare a measured centre field and electron-beam radius with the coil model and the electron reference value.")
    st.caption("For a near-circular transverse orbit near the midpoint. Voltage is the electron gun’s accelerating potential.")
    with st.form("experiment"):
        first, second, third = st.columns(3)
        current = first.number_input("Measured coil current (A)", value=None, format="%.4f")
        turns = second.number_input("Turns per coil", min_value=1, value=None)
        coil_radius = third.number_input("Measured coil radius (mm)", min_value=0.0, value=None, format="%.3f")
        field = first.number_input("Measured midpoint Bz (mT, optional)", value=None, format="%.5f")
        voltage = second.number_input("Measured accelerating voltage (V)", min_value=0.0, value=None)
        radius = third.number_input("Measured beam radius (mm)", min_value=0.0, value=None, format="%.3f")
        submitted = st.form_submit_button("Compare readings", type="primary")
    if submitted:
        st.session_state.pop("experiment_result", None)
        if any(value is None for value in (current, turns, coil_radius)) or (field is None and voltage is None and radius is None):
            st.error("Enter the coil settings and either the midpoint field reading or both beam measurements.")
            return
        if (voltage is None) != (radius is None):
            st.error("Enter both beam radius and accelerating voltage for the charge-to-mass comparison.")
            return
        try:
            model_b = helmholtz_field(current, turns, coil_radius / 1000)
            measured_b = None if field is None else field / 1000
            beam_check = None if radius is None else check_e_over_m(
                accelerating_voltage_v=voltage, current_a=current, turns=turns,
                coil_radius_m=coil_radius / 1000, beam_radius_m=radius / 1000,
                measured_field_t=measured_b, source="lab",
            )
        except ValueError as error:
            st.error(str(error))
            return
        st.session_state.experiment_result = (model_b, measured_b, field, radius, beam_check)
    if "experiment_result" in st.session_state:
        model_b, measured_b, field, radius, beam_check = st.session_state.experiment_result
        st.markdown("#### Midpoint field")
        a, b, c = st.columns(3)
        a.metric("Coil model Bz", f"{model_b * 1000:.5g} mT")
        if measured_b is not None:
            b.metric("Measured Bz", f"{field:.5g} mT")
            c.metric("Measured − model", f"{field - model_b * 1000:+.4g} mT")
        if beam_check is not None:
            st.markdown("#### Electron charge-to-mass ratio")
            a, b, c = st.columns(3)
            a.metric("Inferred |e|/m", f"{beam_check.inferred_c_kg:.5g} C/kg")
            b.metric("Electron reference", f"{beam_check.reference_c_kg:.5g} C/kg")
            c.metric("Relative difference", f"{beam_check.relative_error * 100:.3g}%")
            basis = "measured midpoint field" if measured_b is not None else "coil model field"
            st.caption(f"Using the {basis}. Expected radius {beam_check.reference_radius_m * 1000:.4g} mm. "
                       f"Measured radius {radius:.4g} mm.")


field_name, field, sensor_data, coils, settings, field_key = controls()
st.markdown('<div class="lab-name">Quantara / Charged particle laboratory</div>', unsafe_allow_html=True)
st.markdown('<h1 class="lab-title">Particle trajectories</h1>', unsafe_allow_html=True)
mode = "Relativistic Boris" if settings["relativistic"] else "Classical Boris"
st.caption(f"{field_name} · {mode} · Independent particle tracks")

track, run_error = None, None
try:
    if sensor_data is not None:
        field = read_field_map(sensor_data)
    if field is not None:
        with st.spinner("Integrating particle motion"):
            track = run_beam(field, settings, field_key)
except ValueError as error:
    run_error = str(error)

trajectory_tab, field_tab, experiment_tab = st.tabs(("Trajectory", "Magnetic field", "Experiment"))
with trajectory_tab:
    if run_error:
        st.error(run_error)
    elif track is None:
        st.info("Upload a Hall probe CSV in Run settings to simulate in the measured field.")
        st.code(",".join(MAP_COLUMNS), language=None)
        st.caption("Use a complete Cartesian grid in metres and tesla, with at least two coordinates on each axis.")
    else:
        trajectory_view(track, field_name, settings)
with field_tab:
    field_view(field, field_name, coils, track, settings)
with experiment_tab:
    experiment_view()
