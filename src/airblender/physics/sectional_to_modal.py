"""Analytical Ackermann (1998) lognormal moment helpers for MADE/SORGAM modal aerosols."""
from __future__ import annotations

import math
import numpy as np

DRY_AIR_MOLAR_MASS_G_MOL = 28.97

# Initial MADE geometric mean diameters [m] and geometric standard deviations for i, j, c modes.
# Matches WRF-Chem `module_data_sorgam.F` / `module_data_soa_vbs_het.F` (`dginin`, `dginia`, `dginic`, `sginin`, `sginia`, `sginic`).
MADE_MODES_DGS_M = (0.01e-6, 0.07e-6, 1.0e-6)
MADE_MODES_SIGMAS = (1.7, 2.0, 2.5)

# Exact component dry densities [kg m^-3] used by WRF-Chem MADE/SORGAM & SOA_VBS_HET (`module_data_sorgam.F`, `module_data_soa_vbs_het.F`).
WRF_MADE_DENSITIES_KG_M3: dict[str, float] = {
    "so4": 1800.0,   # rhoso4
    "nh4": 1800.0,   # rhonh4
    "no3": 1800.0,   # rhono3
    "org": 1000.0,   # rhoorg (orgpaj/i, SOA)
    "anth": 2200.0,  # rhoanth (ecj/i, antha, p25)
    "ec": 2200.0,    # ecj/i uses anthfac = f6dpim9 / rhoanth in WRF-Chem
    "soil": 2600.0,  # rhosoil (soila)
    "seas": 2200.0,  # rhoseas (seas)
}


def compute_made_number_factor(
    aer_rho_kg_m3: float,
    dg_m: float,
    sigma_g: float,
    *,
    mass_unit: str = "kg",
) -> float:
    """
    Compute the log-normal 0th-moment conversion factor ``N / M`` for WRF-Chem MADE/SORGAM.

    From Ackermann et al. (1998) and WRF-Chem ``module_aerosols_sorgam.F``::

        M3 = N * dg^3 * exp(4.5 * ln(sigma_g)^2)
        V  = (pi / 6) * M3
        M  = rho * V  ==>  M3 = (6 / (pi * rho)) * M

    Units:
        * ``mass_unit="kg"`` (default): returns ``[# kg^-1]`` per ``[kg_aer kg_air^-1]``
          donor mixing ratio (e.g. CAMS ``aermr*`` or MERRA-2 ``SO4``, ``DU*``, ``SS*``),
          directly producing WRF ``nu0``/``ac0``/``corn`` in ``[# kg-dryair^-1]``.
          Here ``mass_scale_kg = 1.0``, so ``aer_fac = 6 / (pi * rho) [m^3 kg_aer^-1]``.
        * ``mass_unit="ug"``: returns ``[# ug_aer^-1]`` (equivalent to ``[# m^-3]`` per
          ``[ug m^-3]`` or ``[# kg-dryair^-1]`` per ``[ug kg-dryair^-1]``).
          Matches WRF-Chem ``f6dpim9 = (6 / pi) * 1.e-9 [m^3 ug^-1]`` because ``1 ug = 1e-9 kg``.
    """
    if mass_unit == "kg":
        mass_scale_kg = 1.0
    elif mass_unit == "ug":
        mass_scale_kg = 1.0e-9
    else:
        raise ValueError(f"Unsupported mass_unit '{mass_unit}'; expected 'kg' or 'ug'.")

    aer_fac = mass_scale_kg * 6.0 / (math.pi * aer_rho_kg_m3)
    return aer_fac / ((dg_m ** 3) * math.exp(4.5 * math.log(sigma_g) ** 2))


def get_wrf_made_modpar(sigmas, m0s, m3s):
    """Compute modal median diameters capped at `dgmin = 1e-9 m` per MADE formulation."""
    dgs = ()
    dgmin = 1.0e-9
    for sg, m3, m0 in zip(sigmas, m3s, m0s):
        es36 = np.exp(0.125 * np.log(sg) ** 2) ** 36
        dg = (m3 / (m0 * es36)) ** (1.0 / 3.0)
        if isinstance(dg, np.ndarray):
            dg = np.where(dg < dgmin, dgmin, dg)
        else:
            dg = dg.where(dg >= dgmin, dgmin)
        dgs += (dg,)
    return dgs
