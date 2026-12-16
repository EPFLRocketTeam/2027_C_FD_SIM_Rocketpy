import dataclasses
import runpy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def run_simulation(
    struct,
    prop,
    params,
    work_dir="mc_output",
    draw_rocket=False,
    wind_profile=None,
    cd_factor=1.0,
    run_id="",
):  # vide = comme avant
    version = params.version.strip()
    folder = HERE / work_dir / version / run_id  # sous-dossier propre au tir
    overrides = {
        "file": str(folder / f"{version}.xlsx"),  # fixe le dossier de sortie
        "struct": struct,
        "prop": prop,
        "params": dataclasses.replace(params, write_to_file=False),
    }
    if wind_profile:
        overrides["wind_profile"] = wind_profile
    if cd_factor != 1.0:
        overrides["cd_factor"] = cd_factor

    plt.switch_backend("Agg")  # aucune fenêtre
    try:
        s = runpy.run_path(
            str(HERE / "simulator.py"), init_globals={"MC_OVERRIDES": overrides}
        )
    finally:
        plt.close("all")

    f = s["flight"]
    t = np.linspace(0.01, f.t_final * 0.999, params.n_points)
    ev = lambda fn: np.array([fn(x) for x in t])
    events = []
    for trigger, p in f.parachute_events:
        o = trigger + p.lag
        events.append(
            {
                "name": p.name.title(),
                "time": float(o),
                "altitude": float(f.altitude(o)),
                "latitude": float(f.latitude(o)),
                "longitude": float(f.longitude(o)),
            }
        )
    altitude = ev(f.altitude)
    return {
        "flight": f,
        "rocket_drawing": None,
        "atmospheric_model": "Custom wind" if wind_profile else "Standard atmosphere",
        "output_folder": str(folder) if params.save_files else None,
        "apogee_agl": float(f.altitude(f.apogee_time)),
        "apogee_asl": float(f.apogee),
        "max_speed": float(f.max_speed),
        "max_acceleration": float(f.max_acceleration),
        "max_mach": float(f.max_mach_number),
        "time_to_apogee": float(f.apogee_time),
        "out_of_rail_velocity": float(f.out_of_rail_velocity),
        "out_of_rail_time": float(f.out_of_rail_time),
        "out_of_rail_stability_margin": float(f.out_of_rail_stability_margin),
        "dry_mass": float(s["m_dry"]),
        "wet_mass": float(s["m_wet"]),
        "nominal_total_impulse": float(s["nominal_total_impulse"]),
        "trajectory": {"time": t, "altitude": altitude, "x": ev(f.x), "y": ev(f.y)},
        "velocity": {"time": t, "speed": ev(f.speed)},
        "acceleration": {"time": t, "accel": ev(f.acceleration)},
        "static_margin": {"time": t, "margin": ev(f.static_margin)},
        "euler_angles": {
            "time": t,
            "phi": ev(f.phi),
            "theta": ev(f.theta),
            "psi": ev(f.psi),
        },
        "thrust_curve": {"time": s["t_total"], "thrust": s["F_eng"]},
        "map": {
            "latitude": ev(f.latitude),
            "longitude": ev(f.longitude),
            "altitude": altitude,
            "launch_latitude": float(params.latitude),
            "launch_longitude": float(params.longitude),
            "impact_latitude": float(f.latitude(f.t_final)),
            "impact_longitude": float(f.longitude(f.t_final)),
            "impact_x": float(f.x_impact),
            "impact_y": float(f.y_impact),
            "impact_distance": float(np.hypot(f.x_impact, f.y_impact)),
            "parachute_events": events,
        },
    }


def run_one(job):
    """Simule UN tir. C'est la fonction que chaque worker exécute."""
    i, kwargs = job  # numéro du tir et ses valeurs
    try:
        # **kwargs transforme le dictionnaire en arguments (struct=..., prop=...)
        # run_id donne à chaque tir son propre dossier
        res = run_simulation(**kwargs, run_id=f"run_{i}")
        del res["flight"]  # gros objet inutile au MC, difficile à renvoyer
        return res
    except Exception as e:
        print(f"Tir {i} échoué : {e}")  # affiche la cause dans le terminal
        return None  # les autres tirs continuent
