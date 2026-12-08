class ThermostatController:
    """Scheduled PI thermostat controller (work / setback modes), price-unaware."""

    def __init__(
        self,
        t_set_work_c: float = 21.0,
        t_set_off_c: float = 18.2,
        kp_kw_per_c: float = 1.2,
        ki_kw_per_c_h: float = 0.35,
        p_el_max_kw: float = 12.0,
    ) -> None:
        self.t_set_work_c = t_set_work_c
        self.t_set_off_c = t_set_off_c
        self.kp_kw_per_c = kp_kw_per_c
        self.ki_kw_per_c_h = ki_kw_per_c_h
        self.p_el_max_kw = p_el_max_kw
        self._integral_err = 9.0

    def reset(self) -> None:
        self._integral_err = 9.0

    def compute_power_kw(self, t_in_c: float, is_work_hour: bool) -> float:
        """Compute HVAC electrical power command (kW) for the current hourly step."""
        target = self.t_set_work_c if is_work_hour else self.t_set_off_c
        error = target - t_in_c

        self._integral_err = max(0.0, min(25.0, self._integral_err + error))
        power = self.kp_kw_per_c * error + self.ki_kw_per_c_h * self._integral_err
        return round(min(self.p_el_max_kw, max(0.0, power)), 3)