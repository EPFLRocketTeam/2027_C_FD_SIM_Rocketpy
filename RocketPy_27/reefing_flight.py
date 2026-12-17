"""RocketPy Flight extension that includes rocket drag during chute descent."""

from __future__ import annotations

import numpy as np
from rocketpy import Flight


class ReefingFlight(Flight):
    """Use RocketPy's normal phases and add body drag in parachute phases."""

    def __init__(self, *args, include_rocket_drag_during_descent=True, **kwargs):
        self.include_rocket_drag_during_descent = include_rocket_drag_during_descent
        super().__init__(*args, **kwargs)

    def u_dot_parachute(self, t, u, post_processing=False):
        result = super().u_dot_parachute(t, u, post_processing)
        if not self.include_rocket_drag_during_descent:
            return result

        _, _, z, vx, vy, vz = u[:6]
        rho = self.env.density.get_value_opt(z)
        wind_x = self.env.wind_velocity_x.get_value_opt(z)
        wind_y = self.env.wind_velocity_y.get_value_opt(z)
        freestream = np.array([vx - wind_x, vy - wind_y, vz], dtype=float)
        speed = float(np.linalg.norm(freestream))
        if speed <= 0:
            return result

        sound_speed = self.env.speed_of_sound.get_value_opt(z)
        mach = speed / sound_speed if sound_speed > 0 else 0.0
        rocket_cd = self.rocket.power_off_drag.get_value_opt(mach)
        rocket_force = -0.5 * rho * speed * self.rocket.area * rocket_cd * freestream

        added_mass = (
            self.parachute_added_mass_coefficient
            * rho
            * (2 / 3)
            * np.pi
            * self.parachute_radius**2
            * self.parachute_height
        )
        effective_mass = self.rocket.dry_mass + added_mass
        result[3] += rocket_force[0] / effective_mass
        result[4] += rocket_force[1] / effective_mass
        result[5] += rocket_force[2] / effective_mass
        return result
