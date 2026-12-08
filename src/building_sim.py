from dataclasses import dataclass
import numpy as np


@dataclass
class BuildingParams:
    """Thermal parameters for a ~500 m² office zone."""

    c_in: float = 1.6e7           # Indoor air + furniture thermal capacitance (J/K)
    c_wall: float = 5.5e7         # Building envelope thermal mass capacitance (J/K)
    r_in_wall: float = 0.0006     # Thermal resistance: indoor air <-> wall (K/W)
    r_wall_out: float = 0.0024    # Thermal resistance: wall <-> outdoor air (K/W)
    r_inf: float = 0.0045         # Direct infiltration/glazing thermal resistance (K/W)
    solar_gain_area: float = 16.0 # Effective solar aperture area (m²)
    q_int_work_w: float = 4200.0  # Internal heat gains during work hours (W)
    q_int_off_w: float = 800.0    # Baseline internal heat gains off-hours (W)
    cop_nominal: float = 3.2      # Nominal heat pump COP at 0 °C
    p_el_max_kw: float = 12.0     # Maximum HVAC electrical power (kW)
    noise_std_c: float = 0.05     # Temperature sensor noise std (°C)


class Building2R2C:
    """Second-order 2R2C building thermal model integrated with explicit Euler substeps."""

    def __init__(
        self,
        params: BuildingParams | None = None,
        t_in_init: float = 19.5,
        t_wall_init: float = 19.0,
        seed: int = 42,
    ) -> None:
        self.p = params or BuildingParams()
        self.t_in = float(t_in_init)
        self.t_wall = float(t_wall_init)
        self.rng = np.random.default_rng(seed)

    def reset(self, t_in_init: float = 19.5, t_wall_init: float = 19.0) -> None:
        self.t_in = float(t_in_init)
        self.t_wall = float(t_wall_init)

    def effective_cop(self, t_out_c: float) -> float:
        """Ambient-temperature-dependent heat pump COP."""
        return float(np.clip(self.p.cop_nominal + 0.03 * (t_out_c - 0.0), 2.2, 4.0))

    def step(
        self,
        p_el_kw: float,
        t_out_c: float,
        solar_wm2: float,
        is_work_hour: bool,
        dt_step_s: int = 3600,
        n_substeps: int = 6,
    ) -> dict:
        """Advance thermal state by one step (default: 1 hour = 6 x 10-min substeps)."""
        p_el_clamped = float(np.clip(p_el_kw, 0.0, self.p.p_el_max_kw))
        cop = self.effective_cop(t_out_c)
        q_hvac_w = p_el_clamped * 1000.0 * cop

        q_int_w = self.p.q_int_work_w if is_work_hour else self.p.q_int_off_w
        q_solar_w = self.p.solar_gain_area * max(0.0, float(solar_wm2))

        dt_sub = dt_step_s / n_substeps
        for _ in range(n_substeps):
            q_air_to_wall = (self.t_wall - self.t_in) / self.p.r_in_wall
            q_air_to_out = (t_out_c - self.t_in) / self.p.r_inf
            d_t_in = (dt_sub / self.p.c_in) * (
                q_air_to_wall + q_air_to_out + q_hvac_w + q_int_w + 0.4 * q_solar_w
            )

            q_wall_to_air = (self.t_in - self.t_wall) / self.p.r_in_wall
            q_wall_to_out = (t_out_c - self.t_wall) / self.p.r_wall_out
            d_t_wall = (dt_sub / self.p.c_wall) * (
                q_wall_to_air + q_wall_to_out + 0.6 * q_solar_w
            )

            self.t_in += d_t_in
            self.t_wall += d_t_wall

        t_in_measured = self.t_in + float(self.rng.normal(0.0, self.p.noise_std_c))
        return {
            "t_in_true_c": round(self.t_in, 3),
            "t_in_meas_c": round(t_in_measured, 3),
            "t_wall_c": round(self.t_wall, 3),
            "p_el_kw": round(p_el_clamped, 3),
            "q_hvac_kw": round(q_hvac_w / 1000.0, 3),
            "q_int_kw": round((q_int_w + q_solar_w) / 1000.0, 3),
            "cop": round(cop, 3),
        }