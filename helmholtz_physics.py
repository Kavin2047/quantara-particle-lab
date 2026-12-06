"""SI-unit magnetic field models and charged-particle integration."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from io import StringIO

import numpy as np


ELEMENTARY_CHARGE_C = 1.602_176_634e-19
ELECTRON_MASS_KG = 9.109_383_7139e-31
PROTON_MASS_KG = 1.672_621_925_95e-27
SPEED_OF_LIGHT_M_S = 299_792_458.0
VACUUM_PERMEABILITY = 1.256_637_061_27e-6
ELECTRON_CHARGE_TO_MASS = ELEMENTARY_CHARGE_C / ELECTRON_MASS_KG
MAP_COLUMNS = ("x_m", "y_m", "z_m", "bx_t", "by_t", "bz_t")


class FieldBoundary(ValueError):
    """The field model cannot be evaluated at this position."""


def vector_field(values):
    field = np.asarray(values, dtype=float)
    if field.shape != (3,) or not np.isfinite(field).all():
        raise ValueError("A field vector must have three finite components.")
    return field


@dataclass(frozen=True)
class GradientField:
    """Axial gradient with radial terms that give div B = 0."""

    base_t: float
    gradient_t_m: float

    def __call__(self, positions):
        field = positions * (-0.5 * self.gradient_t_m)
        field[..., 2] = self.base_t + self.gradient_t_m * positions[..., 2]
        return field


def helmholtz_field(current_a, turns, coil_radius_m):
    """Signed field at the midpoint of a Helmholtz pair, in tesla."""
    if not np.isfinite([current_a, turns, coil_radius_m]).all() or (
        turns <= 0 or coil_radius_m <= 0 or int(turns) != turns
    ):
        raise ValueError("Use a finite current, positive radius and whole number of turns.")
    return (4 / 5) ** 1.5 * VACUUM_PERMEABILITY * turns * current_a / coil_radius_m


class HelmholtzCoils:
    """Biot–Savart quadrature for two ideal circular coils separated by one radius."""

    def __init__(self, current_a, turns, coil_radius_m, segments=192):
        self.center_t = helmholtz_field(current_a, turns, coil_radius_m)
        if segments < 16:
            raise ValueError("Use at least 16 quadrature segments per coil.")
        self.radius_m = coil_radius_m
        # Near the filament, the integral varies too rapidly for a fixed
        # angular grid. Keep this exclusion tied to quadrature resolution.
        self.exclusion_m = coil_radius_m * max(0.005, 10 / segments)
        theta = np.arange(segments) * (2 * np.pi / segments)
        x, y = coil_radius_m * np.cos(theta), coil_radius_m * np.sin(theta)
        self.loops_m = tuple(
            np.column_stack((x, y, np.full_like(x, z)))
            for z in (-coil_radius_m / 2, coil_radius_m / 2)
        )
        tangent = np.column_stack((-y, x, np.zeros_like(x))) * (2 * np.pi / segments)
        self.sources_m = np.concatenate(self.loops_m)
        self.elements_m = np.tile(tangent, (2, 1))
        self.coefficient = VACUUM_PERMEABILITY * turns * current_a / (4 * np.pi)

    def wire_distance(self, positions):
        radial_offset = np.hypot(positions[..., 0], positions[..., 1]) - self.radius_m
        axial_offset = np.abs(positions[..., 2]) - self.radius_m / 2
        return np.hypot(radial_offset, axial_offset)

    def __call__(self, positions):
        if self.coefficient == 0:
            return np.zeros_like(positions)
        if np.any(self.wire_distance(positions) < self.exclusion_m):
            raise FieldBoundary("A particle reached the ideal coil’s wire exclusion zone.")
        displacement = positions[..., None, :] - self.sources_m
        distances = np.linalg.norm(displacement, axis=-1)
        integrand = np.cross(self.elements_m, displacement) / distances[..., None] ** 3
        return self.coefficient * integrand.sum(axis=-2)


@dataclass(frozen=True)
class FieldMap:
    axes: tuple[np.ndarray, np.ndarray, np.ndarray]
    vectors_t: np.ndarray

    @classmethod
    def from_csv(cls, content: bytes):
        """Load a complete Cartesian grid of Hall probe measurements in SI units."""
        try:
            reader = csv.DictReader(StringIO(content.decode("utf-8-sig")))
            headers = reader.fieldnames or []
            if len(set(headers)) != len(headers) or not set(MAP_COLUMNS).issubset(headers):
                raise ValueError(f"Required CSV columns are {', '.join(MAP_COLUMNS)}.")
            records = []
            for row in reader:
                try:
                    records.append([float(row[name]) for name in MAP_COLUMNS])
                except (TypeError, ValueError) as error:
                    raise ValueError(f"Invalid numeric reading on CSV line {reader.line_num}.") from error
        except (UnicodeError, csv.Error) as error:
            raise ValueError("Upload a comma-separated UTF-8 sensor export.") from error
        data = np.asarray(records, dtype=float)
        if not len(data) or not np.isfinite(data).all():
            raise ValueError("The field map needs finite sensor readings.")
        axes = tuple(np.unique(data[:, axis]) for axis in range(3))
        shape = tuple(len(axis) for axis in axes)
        if min(shape) < 2 or np.prod(shape, dtype=float) != len(data):
            raise ValueError("Supply a complete 3D Cartesian grid with at least two coordinates per axis.")
        indices = tuple(np.searchsorted(axis, data[:, i]) for i, axis in enumerate(axes))
        cells = np.ravel_multi_index(indices, shape)
        if len(np.unique(cells)) != len(data):
            raise ValueError("Each grid position must appear once. Average repeated readings before upload.")
        vectors = np.empty((*shape, 3))
        vectors[indices] = data[:, 3:]
        return cls(axes, vectors)

    def __call__(self, positions):
        lower_indices, fractions = [], []
        for i, axis in enumerate(self.axes):
            coordinate = positions[..., i]
            if np.any((coordinate < axis[0]) | (coordinate > axis[-1])):
                raise FieldBoundary("A particle left the measured field map.")
            lower = np.clip(np.searchsorted(axis, coordinate, side="right") - 1, 0, len(axis) - 2)
            fraction = (coordinate - axis[lower]) / (axis[lower + 1] - axis[lower])
            lower_indices.append(lower)
            fractions.append(fraction)
        x, y, z = lower_indices
        fx, fy, fz = (fraction[..., None] for fraction in fractions)
        field = np.zeros_like(positions)
        for dx, wx in enumerate((1 - fx, fx)):
            for dy, wy in enumerate((1 - fy, fy)):
                for dz, wz in enumerate((1 - fz, fz)):
                    field += wx * wy * wz * self.vectors_t[x + dx, y + dy, z + dz]
        return field


def gamma_from_proper_velocity(proper_velocity):
    return np.hypot(1.0, np.linalg.norm(proper_velocity / SPEED_OF_LIGHT_M_S, axis=-1, keepdims=True))


def orbit_radius(positions, velocity, mass, charge, field, electric, relativistic):
    """Return analytic and fitted radii for an applicable uniform-field track."""
    magnitude = np.linalg.norm(field)
    if charge == 0 or magnitude == 0:
        return None, None
    normal = field / magnitude
    if np.any(electric) and (relativistic or np.linalg.norm(np.cross(electric, normal)) > 1e-12 * np.linalg.norm(electric)):
        return None, None
    transverse_velocity = velocity - np.dot(velocity, normal) * normal
    speed = np.linalg.norm(transverse_velocity)
    if speed <= 1e-12 * np.linalg.norm(velocity):
        return None, None
    gamma = 1.0
    if relativistic:
        beta = np.linalg.norm(velocity) / SPEED_OF_LIGHT_M_S
        gamma = 1 / np.sqrt((1 - beta) * (1 + beta))
    theory = gamma * mass * speed / abs(charge * magnitude)
    basis = transverse_velocity / speed
    other = np.cross(normal, basis)
    relative = positions - positions[0]
    points = np.column_stack((relative @ basis, relative @ other))
    points -= points.mean(axis=0)
    scale = np.max(np.linalg.norm(points, axis=1))
    if len(points) < 3 or scale == 0:
        return theory, None
    x, y = (points / scale).T
    matrix = np.column_stack((x, y, np.ones_like(x)))
    coefficients, _, rank, singular_values = np.linalg.lstsq(matrix, -(x*x + y*y), rcond=None)
    if rank < 3 or singular_values[-1] < 1e-5 * singular_values[0]:
        return theory, None
    a, b, c = coefficients
    return theory, scale * np.sqrt(max(0, (a*a + b*b) / 4 - c))


@dataclass(frozen=True)
class Trajectory:
    time_s: np.ndarray
    positions_m: np.ndarray
    velocities_m_s: np.ndarray
    kinetic_energy_j: np.ndarray
    magnetic_field_t: np.ndarray
    theoretical_radius_m: float | None
    measured_radius_m: float | None
    stop_reason: str | None

    @property
    def radius_relative_error(self):
        if self.measured_radius_m is None:
            return None
        return abs(self.measured_radius_m / self.theoretical_radius_m - 1)


def simulate_trajectory(
    *, charge_c, mass_kg, initial_velocity_m_s, magnetic_field_t, duration_s,
    electric_field_v_m=(0, 0, 0), initial_position_m=None, relativistic=True, steps=1201,
):
    """Integrate independent particles with midpoint fields and a Boris momentum push.

    Pass one velocity vector or an array shaped (particles, 3). Single-particle
    results have shape (samples, 3); beam results use (samples, particles, 3).
    A finite field domain ends the run at the last accepted step.
    """
    if not np.isfinite([charge_c, mass_kg, duration_s]).all() or mass_kg <= 0 or duration_s <= 0:
        raise ValueError("Charge must be finite, and mass and duration must be positive.")
    if not isinstance(steps, (int, np.integer)) or steps < 2:
        raise ValueError("Choose at least two output samples.")
    velocities = np.asarray(initial_velocity_m_s, dtype=float)
    single_particle = velocities.ndim == 1
    velocities = np.atleast_2d(velocities)
    if velocities.ndim != 2 or velocities.shape[1] != 3 or not len(velocities):
        raise ValueError("Supply at least one three-component injection velocity.")
    if not np.isfinite(velocities).all():
        raise ValueError("Injection velocities must be finite.")
    position = np.zeros_like(velocities)
    if initial_position_m is not None:
        position[:] = initial_position_m
    if not np.isfinite(position).all():
        raise ValueError("Injection positions must be finite.")
    electric = vector_field(electric_field_v_m)
    uniform_field = None if callable(magnetic_field_t) else vector_field(magnetic_field_t)

    def field_at(points):
        field = magnetic_field_t(points) if uniform_field is None else uniform_field
        field = np.broadcast_to(field, points.shape)
        if not np.isfinite(field).all():
            raise ValueError("The magnetic field contains a non-finite value.")
        return field

    initial_speed = np.linalg.norm(velocities, axis=-1, keepdims=True)
    if np.any(initial_speed >= SPEED_OF_LIGHT_M_S):
        raise ValueError("Injection speed must be below the speed of light.")
    if relativistic:
        beta = initial_speed / SPEED_OF_LIGHT_M_S
        momentum = velocities / np.sqrt((1 - beta) * (1 + beta))
    else:
        momentum = velocities.copy()
    charge_over_mass = charge_c / mass_kg
    acceleration = charge_over_mass * electric
    velocity = velocities
    field = field_at(position)
    times, positions, velocity_samples, fields = [0.0], [position], [velocity], [field]
    momenta = [momentum]
    stop_reason = None
    elapsed = 0.0
    internal_steps = 0
    max_rotation = 0.05
    spatial_step = np.inf
    if isinstance(magnetic_field_t, FieldMap):
        spatial_step = min(np.min(np.diff(axis)) for axis in magnetic_field_t.axes) / 2

    def rotation_rate(magnitude, gamma):
        return abs(charge_over_mass) * np.max(magnitude / gamma)

    for target in np.linspace(0.0, duration_s, steps)[1:]:
        try:
            while target - elapsed > duration_s * 1e-15:
                gamma = gamma_from_proper_velocity(momentum) if relativistic else 1.0
                rate = rotation_rate(np.linalg.norm(field, axis=-1, keepdims=True), gamma)
                speed = max(np.max(np.linalg.norm(velocity, axis=-1)), 1e-30)
                step = min(target - elapsed, spatial_step / speed)
                if rate:
                    step = min(step, max_rotation / rate)
                if isinstance(magnetic_field_t, HelmholtzCoils) and magnetic_field_t.coefficient:
                    distance = np.min(magnetic_field_t.wire_distance(position))
                    step = min(step, 0.25 * min(distance, magnetic_field_t.radius_m) / speed)
                if internal_steps >= 30_000 or elapsed + step <= elapsed:
                    raise FieldBoundary("The solver reached its internal step limit. Shorten the observation window.")
                while True:
                    midpoint_field = field_at(position + 0.5 * step * velocity)
                    half_kick = 0.5 * step * acceleration
                    minus = momentum + half_kick
                    gamma_minus = gamma_from_proper_velocity(minus) if relativistic else 1.0
                    rotation = (0.5 * charge_over_mass * step / gamma_minus) * midpoint_field
                    rotation_squared = np.sum(rotation**2, axis=-1, keepdims=True)
                    if np.max(rotation_squared) <= (0.6 * max_rotation) ** 2:
                        break
                    step *= 0.5
                    if elapsed + step <= elapsed:
                        raise FieldBoundary("The magnetic field is too strong to resolve at this position.")
                rotated = minus + np.cross(minus + np.cross(minus, rotation),
                                           2 * rotation / (1 + rotation_squared))
                next_momentum = rotated + half_kick
                next_velocity = next_momentum / gamma_from_proper_velocity(next_momentum) if relativistic else next_momentum
                if not relativistic and np.max(np.linalg.norm(next_velocity, axis=-1)) >= SPEED_OF_LIGHT_M_S:
                    raise FieldBoundary("Classical motion reached the speed-of-light limit. Run with relativistic dynamics.")
                next_position = position + 0.5 * step * (velocity + next_velocity)
                next_field = field_at(next_position)
                position, momentum, velocity, field = next_position, next_momentum, next_velocity, next_field
                elapsed += step
                internal_steps += 1
        except FieldBoundary as error:
            stop_reason = str(error)
        if elapsed > times[-1]:
            times.append(elapsed)
            positions.append(position)
            momenta.append(momentum)
            velocity_samples.append(velocity)
            fields.append(field)
        if stop_reason:
            break

    position_series = np.asarray(positions)
    velocity_series = np.asarray(velocity_samples)
    momentum_series = np.asarray(momenta)
    field_series = np.asarray(fields)
    gamma = gamma_from_proper_velocity(momentum_series)[..., 0] if relativistic else 1.0
    energy = mass_kg * np.sum(momentum_series**2, axis=-1) / (gamma + 1)
    theory, fitted = None, None
    if uniform_field is not None:
        theory, fitted = orbit_radius(
            position_series[:, 0], velocities[0], mass_kg, charge_c, uniform_field, electric, relativistic,
        )
    if single_particle:
        position_series = position_series[:, 0]
        velocity_series = velocity_series[:, 0]
        field_series = field_series[:, 0]
        energy = energy[:, 0]
    return Trajectory(np.asarray(times), position_series, velocity_series, energy, field_series,
                      theory, fitted, stop_reason)


@dataclass(frozen=True)
class ChargeToMassCheck:
    source: str
    field_t: float
    inferred_c_kg: float
    reference_c_kg: float
    reference_radius_m: float

    @property
    def relative_error(self):
        return abs(self.inferred_c_kg / self.reference_c_kg - 1)


def check_e_over_m(
    *, accelerating_voltage_v, current_a, turns, coil_radius_m, beam_radius_m, source,
    measured_field_t=None,
):
    """Infer electron |q|/m from an approximately circular transverse orbit."""
    if source not in {"lab", "synthetic"}:
        raise ValueError("Identify readings as lab or synthetic.")
    if not np.isfinite([accelerating_voltage_v, beam_radius_m]).all() or min(accelerating_voltage_v, beam_radius_m) <= 0:
        raise ValueError("Beam radius and accelerating voltage must be positive.")
    predicted_field = helmholtz_field(current_a, turns, coil_radius_m)
    field = abs(predicted_field if measured_field_t is None else measured_field_t)
    voltage = accelerating_voltage_v
    denominator = (field * beam_radius_m) ** 2 - (voltage / SPEED_OF_LIGHT_M_S) ** 2
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("Field, radius and voltage do not give a physical charge-to-mass estimate.")
    reference = ELECTRON_CHARGE_TO_MASS
    reference_radius = np.sqrt(2 * voltage / reference + (voltage / SPEED_OF_LIGHT_M_S) ** 2) / field
    return ChargeToMassCheck(source, field, 2 * voltage / denominator, reference, reference_radius)
