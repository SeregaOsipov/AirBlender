"""First-principles derivation and verification of MADE/SORGAM aerosol IC/BC mapping factors.

This auxiliary script documents the exact units, equations, and donor-to-WRF-Chem
coefficients used in `airblender.physics.mappings` (`cams`, `merra2`, `emac`).

================================================================================
1. LOG-NORMAL AEROSOL SIZE DISTRIBUTION & MOMENT EQUATIONS (Ackermann et al., 1998)
================================================================================
WRF-Chem MADE/SORGAM (`chem_opt = 100/106`) represents each aerosol mode (Aitken `i`,
Accumulation `j`, Coarse `c`) as a log-normal number distribution `n(ln d)` with:
  - 0th moment (total number concentration): `N_0` (`nu0`, `ac0`, `corn`)
  - Geometric mean diameter (number median diameter): `d_g` [m]
  - Fixed geometric standard deviation: `sigma_g` [dimensionless]

The default initial mode parameters in WRF-Chem (`module_data_sorgam.F`,
`module_data_soa_vbs_het.F`) are:
  - Aitken (`i` / `nu0`):       dginin = 0.01e-6 m (0.01 um), sginin = 1.7
  - Accumulation (`j` / `ac0`): dginia = 0.07e-6 m (0.07 um), sginia = 2.0
  - Coarse (`c` / `corn`):      dginic = 1.00e-6 m (1.00 um), sginic = 2.5

From log-normal moment integration, the 3rd moment `M_3` is related to `N_0` by:
    M_3 = N_0 * d_g^3 * exp(4.5 * ln(sigma_g)^2)
where:
  - Total particle volume per unit (air volume or air mass):
      V = (pi / 6) * M_3
  - Total aerosol dry mass `M` with component dry density `rho` [kg_aer / m^3_aer]:
      M = rho * V = rho * (pi / 6) * M_3
  - Solving for `M_3` from mass `M`:
      M_3 = (6 / (pi * rho)) * M
  - Solving for number `N_0` from mass `M`:
      N_0 = [ (6 / (pi * rho)) / (d_g^3 * exp(4.5 * ln(sigma_g)^2)) ] * M

================================================================================
2. EXACT UNITS IN WRF-CHEM `wrfinput` / `wrfbdy` / `chem` ARRAYS
================================================================================
Per `Registry/registry.chem` and `module_aerosols_soa_vbs_het.F`:
  - Aerosol MASS variables (`so4aj`, `nh4aj`, `no3aj`, `orgpaj`, `ecj`, `soila`, `seas`):
      WRF units = [ug_aer / kg-dryair]
  - Aerosol NUMBER variables (`nu0`, `ac0`, `corn`):
      WRF units = [# / kg-dryair]   (NOT [# / mg] and NOT [10^6 # / kg]!)
  - Inside `soa_vbs_het_driver` (`module_aerosols_soa_vbs_het.F:230, 409, 552`),
    WRF divides every `chem(p_so4aj:num_chem)` variable by `alt` [m^3 / kg-dryair]:
      mass [#] = chem(mass) / alt  ==> [ug_aer / m^3-dryair]
      N_0      = chem(num)  / alt  ==> [# / m^3-dryair]
    and computes `M_3` [m^3_aer / m^3-dryair] using:
      f6dpim9 = (6 / pi) * 1.e-9   [m^3_aer / ug_aer]   (because 1 ug = 1e-9 kg!)
      *fac    = f6dpim9 / rho_*    [m^3_aer / ug_aer]

Exact component dry densities in WRF-Chem (`module_data_sorgam.F`, `module_data_soa_vbs_het.F`):
  rhoso4  = 1800 kg/m^3  | rhonh4 = 1800 kg/m^3 | rhono3  = 1800 kg/m^3
  rhoorg  = 1000 kg/m^3  | rhoanth = 2200 kg/m^3 (used for `ecj`/`eci`, `antha`, `p25`)
  rhosoil = 2600 kg/m^3  | rhoseas = 2200 kg/m^3

================================================================================
3. DONOR -> WRF-CHEM UNIT CONVERSIONS
================================================================================
Case A — CAMS (`aermr01..11`, `nh4`, `no3_a`) and MERRA-2 (`SO4`, `DU001..5`, `SS001..5`, `BC*`, `OC*`):
  Donor mixing ratio `q_m` has units [kg_aer / kg-dryair].
  - Mass rule:
      M_wrf [ug_aer / kg-dryair] = q_m [kg_aer / kg-dryair] * 1.e9 [ug_aer / kg_aer]
  - Number rule:
      Since `1 kg_aer / kg-dryair` already has `kg_aer` in the numerator and `kg-dryair`
      in the denominator, no `10^-6` or `10^-9` mass prefix belongs in `k_kg`:
      N_wrf [# / kg-dryair] = q_m [kg_aer / kg-dryair] * k_kg [# / kg_aer]
      where k_kg = (6 / (pi * rho)) / (d_g^3 * exp(4.5 * ln(sigma_g)^2))
    Cross-check via WRF's per-ug factor `k_ug = k_kg * 1e-9 [# / ug_aer]`:
      N_wrf [# / kg-dryair] = k_ug [# / ug_aer] * (q_m * 1e9) [ug_aer / kg-dryair]
                            = k_kg * q_m.

Case B — EMAC (`SO4mm_*`, `DU_*`, `SS_*`, `BC_*`, `*POA*`, `NO3m_*`, `NH4p_*`):
  Donor mixing ratio `q_v` has units [mol_spec / mol-dryair] (volume/molar mixing ratio).
  - First convert molar mixing ratio to mass mixing ratio (`M_air = 28.97 g/mol`):
      q_m [kg_aer / kg-dryair] = (M_spec / M_air) * q_v [mol_spec / mol-dryair]
  - Mass rule:
      M_wrf [ug_aer / kg-dryair] = (M_spec / M_air) * q_v * 1.e9
  - Number rule:
      N_wrf [# / kg-dryair] = (M_spec / M_air) * k_kg * q_v

Historical bug note (AQABA / legacy Merra2BC):
  The original AQABA derivation wrote `aer_fac = 1e-6 * 6 / pi / rho` (mistaking `1 ug`
  for `1e-6 kg` instead of `1e-9 kg`), inflating `k_ug` by `1e3`, and then applied that
  per-ug factor directly to `[kg/kg]` donor fields without multiplying by `1e9` (`ug/kg`).
  The product `1e3 * 1e-9 = 1e-6` made `nu0`, `ac0`, `corn` 10^6x too small (equivalent to
  `d_g` 100x too large: `7 um` instead of `0.07 um`, `100 um` instead of `1.0 um`).
  In addition, EMAC number rules previously omitted the `(M_spec / M_air)` factor.
"""
from __future__ import annotations

import math
import numpy as np

from airblender.physics import (
    DRY_AIR_MOLAR_MASS_G_MOL,
    MADE_MODES_DGS_M,
    MADE_MODES_SIGMAS,
    WRF_MADE_DENSITIES_KG_M3,
    compute_made_number_factor,
    get_mapping_for_source,
    get_wrf_made_modpar,
    parse_mapping_rule,
)

__author__ = "Sergey Osipov <Serega.Osipov@gmail.com>"

# Mode indices: 0 = Aitken (i / nu0), 1 = Accumulation (j / ac0), 2 = Coarse (c / corn)
_I_NUC, _I_ACC, _I_COR = 0, 1, 2

# EMAC donor molecular mass ratios (M_spec / M_dryair), matching `mappings.py` mass rules.
EMAC_SPECIES_SPECS = (
    # (label, wrf_mass_var, wrf_num_var, mode_idx, density_key, mm_ratio, expected_mass_coeff, expected_num_coeff, scale_exp)
    ("Sulfate Aitken (SO4mm_ns/ks)", "so4ai", "nu0", _I_NUC, "so4", 3.315, 3.315, 9.907, 1.0e20),
    ("Sulfate Accum (SO4mm_as/cs)", "so4aj", "ac0", _I_ACC, "so4", 3.315, 3.315, 11.802, 1.0e17),
    ("Dust Coarse (DU_*)", "soila", "corn", _I_COR, "soil", 1.380, 1.380, 2.318, 1.0e13),
    ("Sea Salt Coarse (SS_*)", "seas", "corn", _I_COR, "seas", 2.017, 2.017, 4.004, 1.0e13),
    ("Black Carbon Accum (BC_*)", "ecj", "ac0", _I_ACC, "ec", 0.414, 0.414, 1.206, 1.0e17),
    ("Primary OA Accum (*POA*)", "orgpaj", "ac0", _I_ACC, "org", 8.630, 8.630, 55.304, 1.0e17),
    ("Nitrate Aitken (NO3m_ns/ks)", "no3ai", "nu0", _I_NUC, "no3", 2.140, 2.140, 6.395, 1.0e20),
    ("Nitrate Accum (NO3m_as/cs)", "no3aj", "ac0", _I_ACC, "no3", 2.140, 2.140, 7.619, 1.0e17),
    ("Ammonium Aitken (NH4p_ns/ks)", "nh4ai", "nu0", _I_NUC, "nh4", 0.620, 0.620, 1.853, 1.0e20),
    ("Ammonium Accum (NH4p_as/cs)", "nh4aj", "ac0", _I_ACC, "nh4", 0.620, 0.620, 2.207, 1.0e17),
)


def print_cams_merra2_table() -> None:
    """Print CAMS & MERRA-2 conversion factors [kg/kg -> #/kg and #/ug] using WRF densities."""
    print("=== CAMS / MERRA-2 (donor in kg_aer/kg_air -> WRF mass [ug/kg], number [#/kg]) ===")
    rows = [
        ("so4aj (Accum, rhoso4=1800)", _I_ACC, "so4", 1.0e17),
        ("nh4aj (Accum, rhonh4=1800)", _I_ACC, "nh4", 1.0e17),
        ("no3aj (Accum, rhono3=1800)", _I_ACC, "no3", 1.0e17),
        ("orgpaj (Accum, rhoorg=1000)", _I_ACC, "org", 1.0e17),
        ("ecj (Accum, rhoanth=2200)", _I_ACC, "ec", 1.0e17),
        ("soila (Coarse, rhosoil=2600)", _I_COR, "soil", 1.0e13),
        ("seas (Coarse, rhoseas=2200)", _I_COR, "seas", 1.0e13),
        ("so4ai (Aitken, rhoso4=1800)", _I_NUC, "so4", 1.0e20),
    ]
    for label, mi, dkey, exp in rows:
        rho = WRF_MADE_DENSITIES_KG_M3[dkey]
        dg = MADE_MODES_DGS_M[mi]
        sg = MADE_MODES_SIGMAS[mi]
        k_kg = compute_made_number_factor(rho, dg, sg, mass_unit="kg")
        k_ug = compute_made_number_factor(rho, dg, sg, mass_unit="ug")
        print(
            f"  {label:30s} | dg={dg*1e6:5.2f} um | sg={sg:.1f} "
            f"| k_kg={k_kg:.4e} ({k_kg/exp:6.3f} * {exp:.0e}) | k_ug={k_ug:.3e} #/ug"
        )


def print_emac_table() -> None:
    """Print EMAC [mol/mol -> #/kg] factors incorporating M_spec / M_dryair and WRF densities."""
    print(f"\n=== EMAC (donor in mol/mol, M_air={DRY_AIR_MOLAR_MASS_G_MOL:.2f} g/mol -> WRF number [#/kg]) ===")
    for label, _mw, _nw, mi, dkey, mm_ratio, _em, _en, exp in EMAC_SPECIES_SPECS:
        rho = WRF_MADE_DENSITIES_KG_M3[dkey]
        dg = MADE_MODES_DGS_M[mi]
        sg = MADE_MODES_SIGMAS[mi]
        k_kg = compute_made_number_factor(rho, dg, sg, mass_unit="kg")
        k_mol = k_kg * mm_ratio
        print(
            f"  {label:30s} | M/Ma={mm_ratio:5.3f} | rho={rho:6.0f} "
            f"| k_mol={k_mol:.4e} ({k_mol/exp:6.3f} * {exp:.0e})"
        )


def verify_live_mappings() -> None:
    """Round-trip check: parse live DSL rules and recover exact WRF MADE `d_g`."""
    f6dpim9 = 1.0e-9 * 6.0 / math.pi  # WRF-Chem `module_data_sorgam.F` [m^3_aer / ug_aer]

    def _aer_density_for_mass_var(wrf_mass_var: str) -> float:
        for prefix, rho in WRF_MADE_DENSITIES_KG_M3.items():
            if wrf_mass_var.startswith(prefix):
                return rho
        raise KeyError(f"Unknown density for {wrf_mass_var}")

    def _mode_for_var(wrf_var: str) -> int:
        if wrf_var == "nu0" or wrf_var.endswith("i"):
            return _I_NUC
        if wrf_var == "ac0" or wrf_var.endswith("j"):
            return _I_ACC
        return _I_COR

    for source in ("cams", "merra2", "emac"):
        rules = get_mapping_for_source(source, scheme="made_sorgam")
        # Pair every mass rule with its matching number rule on the same donor variables
        parsed_by_wrf = []
        for item in rules:
            for term in parse_mapping_rule(item.mapping_rule_str):
                parsed_by_wrf.append((term["wrf_key"], term["merra_key"], float(term["wrf_multiplier"]) * float(term["wrf_exponent"])))

        mass_terms = {(wk, dk): coeff for wk, dk, coeff in parsed_by_wrf if wk not in ("nu0", "ac0", "corn") and not _is_gas(wk)}
        num_terms = {(wk, dk): coeff for wk, dk, coeff in parsed_by_wrf if wk in ("nu0", "ac0", "corn")}

        for (wk_mass, dk), c_mass in mass_terms.items():
            mi = _mode_for_var(wk_mass)
            wk_num = ("nu0", "ac0", "corn")[mi]
            c_num = num_terms[(wk_num, dk)]
            rho = _aer_density_for_mass_var(wk_mass)
            # Apply rule to arbitrary 1.0e-8 donor mixing ratio
            donor_val = 1.0e-8
            wrf_mass_ug_kg = c_mass * donor_val        # [ug_aer / kg-dryair]
            wrf_num_kg = c_num * donor_val             # [# / kg-dryair]
            m3_kg = (f6dpim9 / rho) * wrf_mass_ug_kg   # [m^3_aer / kg-dryair]
            dg_out = get_wrf_made_modpar(
                [MADE_MODES_SIGMAS[mi]],
                [np.array([wrf_num_kg])],
                [np.array([m3_kg])],
            )[0][0]
            dg_expected = MADE_MODES_DGS_M[mi]
            rel_err = abs(dg_out - dg_expected) / dg_expected
            assert rel_err < 1.0e-3, (
                f"[{source}] {wk_num}/{wk_mass} ({dk}): got dg={dg_out*1e6:.5f} um, "
                f"expected {dg_expected*1e6:.5f} um (rel_err={rel_err:.2e})"
            )

    print("\nRound-trip WRF modpar verification across CAMS, MERRA-2, and EMAC: ALL PASSED (rel_err < 1e-3).")


def _is_gas(wrf_key: str) -> bool:
    return wrf_key in {
        "co2", "ch4", "o3", "co", "no", "no2", "so2", "hno3", "h2o2", "nh3", "onit",
        "n2o5", "hno4", "pan", "no3", "ho", "ho2", "aco3", "hcho", "ald", "iso", "macr",
        "eth", "hc3", "ete", "ol2", "olt", "ket", "ora2", "hc5", "mgly", "op1", "api", "hono",
    }


if __name__ == "__main__":
    print_cams_merra2_table()
    print_emac_table()
    verify_live_mappings()
