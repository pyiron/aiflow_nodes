"""
# Corrosion parameters from an echem_pen measurement run

## What this is about

Metals corrode: in salty water, metal atoms at the surface give up electrons
and dissolve.  This is an electrochemical reaction, so it can be measured
electrically.  How fast a metal corrodes shows up as a tiny electric current
flowing at its surface, and how well a surface layer protects it shows up as a
resistance.

The **echem_pen** setup measures this automatically at several spots of one
sample, so you can see whether some areas corrode faster than others:

- An **Ender 3** (a 3D printer used here only as a precise x/y/z positioning
  stage) carries the **pen**, a small probe filled with electrolyte (salt water,
  here 0.6 mol/L NaCl, which is similar to seawater).
- At every measurement point the pen is dipped into fresh solution, wiped
  over a dryer and lowered onto the sample, so that a small, defined area of
  the surface (typically 2.54 cm² for the 18 mm pen) is wetted.
- A **potentiostat** (a Gamry instrument) then runs a sequence of electrical
  measurements through the pen.  It controls or measures the voltage between
  the sample and a reference electrode and measures the current that flows.

This workflow does **not** control the hardware.  It analyses the files the
measurement wrote, point by point, checks whether each measurement can be
trusted, and collects everything in one table, a map and an overlay plot.

## The measurements and their abbreviations

| Abbreviation | Meaning | What it tells you |
|---|---|---|
| **OCP** | Open-circuit potential: the voltage of the sample when no current is forced through it, recorded over time (here 300 s) | Where the surface settles by itself.  A trace that is still moving means the surface is still changing. |
| **E_corr** | Corrosion potential: the value OCP settles to | The reference voltage around which the next measurement is done. |
| **EIS** | Electrochemical impedance spectroscopy: a small AC (alternating) voltage of 10 mV is applied at frequencies from 100 kHz down to 0.1 Hz, and the AC current response is recorded | Separates the different contributions to the resistance: the electrolyte, the reaction at the surface and the surface's ability to store charge. |
| **LPR** | Linear polarization resistance: the voltage is swept slowly from 15 mV below to 15 mV above E_corr while the current is recorded | Close to E_corr, current and voltage are nearly proportional.  The slope gives the polarization resistance R_p. |
| **CPP** | Cyclic potentiodynamic polarization: a large, damaging voltage sweep | Pitting tendency.  The setup can run it, but this workflow does not analyse it. |

## The results, column by column

Units: V = volt, mV = millivolt, A = ampere, µA = microampere, Ω (Ohm) =
resistance, Hz = hertz (cycles per second), µF = microfarad, cm² = square
centimetre, mm = millimetre.  "Per cm²" or "· cm²" means the value is
normalised to the wetted area, so points and samples with different areas can
be compared.

| Column | Meaning |
|---|---|
| `point` | The measurement point (`point1`, `point2`, …) |
| `x_mm`, `y_mm` | Position of the point on the printer bed, in mm |
| `area_cm2` | Wetted area used for the normalisation |
| `e_corr_V` | E_corr: mean OCP over the last 30 s of the OCP step that ran right before the LPR |
| `ocp_std_mV` | Scatter (standard deviation) of OCP over those 30 s; small means stable |
| `ocp_shift_mV` | Change of E_corr between the first and the last OCP step; large means the surface was still changing |
| `rp_ohm_cm2` | **R_p**, polarization resistance from the LPR: the higher, the slower the corrosion |
| `lpr_r2` | **R²** (coefficient of determination) of the straight-line LPR fit; 1 is a perfect line |
| `icorr_uA_cm2` | **i_corr**, corrosion current density = B / R_p.  This is the corrosion rate expressed as a current: the higher, the faster the metal dissolves |
| `ezc_offset_mV` | How far the zero-current potential of the LPR (where the fitted line crosses zero current) lies from E_corr.  Ideally close to 0 |
| `rs_ohm_cm2` | **R_s**, solution resistance: the resistance of the electrolyte between the electrodes, read from EIS at high frequency |
| `z_lf_ohm_cm2` | **Impedance magnitude** at 0.1 Hz, a low frequency.  A rough, model-free measure of the surface's total resistance; higher usually means better protection |
| `phase_max_deg` | The largest phase angle of the EIS spectrum, in degrees.  Values near −90° mean the surface behaves like an almost ideal capacitor (a good protective layer) |
| `cdl_uF_cm2` | **C_dl**, double-layer capacitance: the charge the metal/electrolyte interface stores, in µF/cm².  It reflects the true wetted area and the state of the surface film |
| `cdl_method` | How C_dl was estimated (see below) |
| `passed` | True when the point passed all quality checks |
| `flags` | What failed, or notes on the estimate |

**B (Stern–Geary constant)** links R_p to the corrosion current through
i_corr = B / R_p.  It depends on the material and the reactions; 26 mV is a
common generic value.  For accurate absolute corrosion rates, B should be
measured for the material (from the slopes of a wider polarization curve, the
Tafel slopes).

**C_dl methods.**  In a Nyquist plot (see below) a simple corroding surface
draws a semicircle.  If the top of the semicircle (the peak of −Z″) lies
inside the measured frequencies, C_dl = 1 / (2π · f_peak · R_ct), where
**R_ct** (charge-transfer resistance) is the width of the semicircle
(`semicircle_peak`).  On well-protected surfaces such as stainless steel the
peak lies below 0.1 Hz.  Then C_dl is only estimated from the most capacitive
point (`capacitive_at_phase_max`).

## Quality checks

A number is only as good as the measurement behind it.  Each point is checked,
and `passed` is False if any check fails:

- **OCP stable**: `ocp_std_mV` must be at most 1 mV (`max_ocp_std_mV`).
- **OCP not frozen**: the last 20 OCP readings must not all be identical.
  Identical readings mean the instrument reported a constant value, not that
  the surface was perfectly stable.
- **LPR is a straight line**: `lpr_r2` must be at least 0.98 (`min_lpr_r2`).
- **LPR centred**: `ezc_offset_mV` must be within ±5 mV (`max_ezc_offset_mV`).
  A larger offset means E_corr kept drifting after the OCP step, so the LPR fit
  is not centred where it should be and R_p and i_corr are biased.

A missing −Z″ peak only adds a note: the C_dl value is then a rough estimate.

## The plots

- `corrosion_map`: the chosen column (by default i_corr) at the measured x/y
  positions.  Circles passed the checks, crosses did not.
- `nyquist_overlay`: a **Nyquist plot** of all EIS spectra.  It shows the real
  part of the impedance Z′ (resistive part) against the negative imaginary
  part −Z″ (capacitive part), one point per frequency, with the high
  frequencies on the left.  A larger arc means higher resistance to corrosion.

## Steps of the workflow

1. `measurement_points` finds the `pointN/` folders in `run_folder`.  Each
   holds `run.json` (position and sample data), `ocp_*.csv`, `eis.csv`,
   `lpr.csv` and the raw Gamry `.dta` files.
2. `point_analysis` is the template for one point (a group node):
   - `measurement` reads the files and the wetted area.  The area is taken
     from the `.dta` header, or from the pen size in `sample_settings.json`;
   - `ocp` gives E_corr and its stability;
   - `lpr` fits R_p and computes i_corr;
   - `eis` extracts R_s, |Z| at 0.1 Hz, the phase maximum and C_dl;
   - `quality` applies the checks above.
3. `point_sweep` runs the template for every point.  A point whose analysis
   fails is kept with its error message instead of stopping the run.
4. `corrosion_table` gives one row per point.
5. `corrosion_map` and `nyquist_overlay` make the plots.
6. `save_table` writes the table as CSV when `csv_path` is set.

## Key inputs

- `measurement_points.run_folder`: the run folder to analyse,
  `.../echem_pen/output/simple_cycle/<name>`.
- `point_analysis.stern_geary_b_mV`: B for i_corr (default 26 mV).
- `point_analysis.max_ocp_std_mV`, `min_lpr_r2`, `max_ezc_offset_mV`: the
  limits of the quality checks.
- `corrosion_map.column`: which result to map.
- `save_table.csv_path`: where to save the table (empty: not saved).

## Reading the result

- Compare points and samples only where `passed` is True.
- Lower `icorr_uA_cm2`, higher `rp_ohm_cm2` and higher `z_lf_ohm_cm2` mean
  better corrosion resistance.  Trust the trends between points more than the
  absolute values, which depend on B.
- Many points with `ezc_offset_mV` above the limit point to a too-short OCP
  wait.  A longer OCP step before the LPR is the fix in the measurement, not
  in the analysis.
- The analysis mirrors echem_pen's `analyze_corrosion.py`, which its author
  marks as unverified.  Check a few points against the Gamry Echem Analyst
  software before relying on absolute numbers.  Always look at the raw curves
  as well.
"""

from typing import Literal

from aiflow.core import Workflow, as_function_node, group_node
from aiflow.core.stdlib import Sweep

# ── Local node definitions ──────────────────────


@as_function_node
def FindMeasurementPoints(run_folder: str = ""):
    """List the point folders (those with a ``run.json``) of a run folder.

    Parameters
    ----------
    run_folder : str
        An echem_pen output folder, ``output/simple_cycle/<name>``.
    """
    import re
    from pathlib import Path

    folder = Path(run_folder).expanduser()
    if not folder.is_dir():
        raise FileNotFoundError(f"run folder not found: {folder}")

    def run_number(path):
        match = re.search(r"(\d+)$", path.name)
        return (int(match.group(1)) if match else 10**9, path.name)

    point_folders = [
        p for p in folder.iterdir() if p.is_dir() and (p / "run.json").is_file()
    ]
    if not point_folders:
        raise FileNotFoundError(f"no point folders with run.json in {folder}")
    point_dirs = [str(p) for p in sorted(point_folders, key=run_number)]
    return point_dirs


@as_function_node
def ReadMeasurementPoint(point_dir: str = ""):
    """Read one measurement point: position, electrode area and the curves.

    The area is the ``AREA`` the potentiostat was configured with, read from the
    header of ``lpr.dta`` (or another ``.dta`` of the point); without one it is
    the pen contact area from the run's ``sample_settings.json``.

    Returns ``ocp_traces`` as ``{step: DataFrame}`` for every OCP step,
    ``ocp_before_lpr`` the OCP step that ran last before the LPR, and the LPR and
    EIS DataFrames (``None`` when that technique was not run).
    """
    import json
    import math
    from pathlib import Path

    import pandas as pd

    folder = Path(point_dir)
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    point = folder.name
    position = meta.get("position") or {}
    x_mm = float(position.get("x", "nan"))
    y_mm = float(position.get("y", "nan"))
    sequence = list(
        meta.get("sequences") or sorted(p.stem for p in folder.glob("*.csv"))
    )
    area_cm2 = None
    dta_files = [folder / "lpr.dta"] + sorted(folder.glob("*.dta"))
    for dta in dta_files:
        if area_cm2 is not None or not dta.is_file():
            continue
        with dta.open(encoding="latin-1") as handle:
            for line in handle:
                if line.startswith("CURVE"):
                    break
                if line.startswith("AREA\t"):
                    area_cm2 = float(line.split("\t")[2])
                    break
    if area_cm2 is None:
        settings = folder.parent / "sample_settings.json"
        if not settings.is_file():
            raise ValueError(
                f"no AREA in the .dta headers of {folder} and no {settings.name}"
            )
        radius_cm = (
            float(json.loads(settings.read_text(encoding="utf-8"))["contact_radius_mm"])
            / 10.0
        )
        area_cm2 = math.pi * radius_cm**2

    def read(key):
        # current runs write "<key>.csv", older ones "<key>_p<N>.csv"
        paths = [folder / f"{key}.csv"] + sorted(folder.glob(f"{key}_p[0-9]*.csv"))
        found = [p for p in paths if p.is_file()]
        return pd.read_csv(found[0]) if found else None

    ocp_traces = {
        key: read(key)
        for key in sequence
        if key.startswith("ocp") and read(key) is not None
    }
    before_lpr = sequence[: sequence.index("lpr")] if "lpr" in sequence else sequence
    ocp_steps = [key for key in before_lpr if key in ocp_traces] or list(ocp_traces)
    ocp_before_lpr = ocp_steps[-1] if ocp_steps else ""
    lpr_df = read("lpr")
    eis_df = read("eis")
    return point, x_mm, y_mm, area_cm2, ocp_traces, ocp_before_lpr, lpr_df, eis_df


@as_function_node
def OcpStatistics(
    ocp_traces,
    ocp_before_lpr: str = "",
    ecorr_window_s: float = 30.0,
    flat_tail_points: int = 20,
):
    """E_corr and stability of the open-circuit potential.

    ``e_corr_V`` is the mean of the last ``ecorr_window_s`` seconds of the OCP
    step that ran right before the LPR, ``ocp_std_mV`` its standard deviation,
    and ``ocp_shift_mV`` the change of E_corr from the first to that OCP step.
    ``ocp_flat_tail`` is True when the last ``flat_tail_points`` readings are
    all identical, which points to a frozen reading rather than a stable surface.
    """
    import math

    import numpy as np

    def tail(df):
        t = df["Time (s)"].to_numpy(float)
        e = df["OCP (V)"].to_numpy(float)
        return e[t >= t.max() - ecorr_window_s], e

    if not ocp_traces or ocp_before_lpr not in ocp_traces:
        return math.nan, math.nan, math.nan, False

    window, trace = tail(ocp_traces[ocp_before_lpr])
    e_corr_V = float(window.mean())
    ocp_std_mV = float(window.std(ddof=1)) * 1e3 if window.size > 1 else math.nan
    first_window, _ = tail(next(iter(ocp_traces.values())))
    ocp_shift_mV = (
        (e_corr_V - float(first_window.mean())) * 1e3
        if len(ocp_traces) > 1
        else math.nan
    )
    last = trace[-flat_tail_points:]
    ocp_flat_tail = bool(last.size == flat_tail_points and np.all(last == last[0]))
    return e_corr_V, ocp_std_mV, ocp_shift_mV, ocp_flat_tail


@as_function_node
def LprFit(
    lpr_df,
    e_corr_V: float,
    area_cm2: float,
    lpr_window_mV: float = 10.0,
    stern_geary_b_mV: float = 26.0,
):
    """Polarization resistance from a linear fit of E vs I around E_corr.

    Fits E = R_p I + E_zc to the points within +/- ``lpr_window_mV`` of
    ``e_corr_V`` (the scan midpoint when E_corr is unknown) and gives
    i_corr = B / R_p.  ``ezc_offset_mV`` is E_zc - E_corr: a large value means
    the fit window is not centred on the zero-current potential.
    """
    import math

    import numpy as np

    nan = math.nan
    if lpr_df is None:
        return nan, nan, nan, nan, nan, 0
    e = lpr_df["Potential (V)"].to_numpy(float)
    i = lpr_df["Current (A)"].to_numpy(float)
    finite = np.isfinite(e) & np.isfinite(i)
    e, i = e[finite], i[finite]
    centre = e_corr_V if math.isfinite(e_corr_V) else float((e.max() + e.min()) / 2)

    mask = np.abs(e - centre) <= lpr_window_mV * 1e-3
    lpr_n_points = int(mask.sum())
    if lpr_n_points < 3:
        return nan, nan, nan, nan, nan, lpr_n_points

    slope, intercept = np.polyfit(i[mask], e[mask], 1)
    residual = e[mask] - (slope * i[mask] + intercept)
    spread = e[mask] - e[mask].mean()
    lpr_r2 = (
        float(1.0 - residual @ residual / (spread @ spread)) if spread.any() else nan
    )
    rp_ohm_cm2 = float(slope) * area_cm2
    icorr_uA_cm2 = stern_geary_b_mV * 1e-3 / rp_ohm_cm2 * 1e6 if rp_ohm_cm2 > 0 else nan
    e_zero_current_V = float(intercept)
    ezc_offset_mV = (e_zero_current_V - centre) * 1e3
    return (
        rp_ohm_cm2,
        lpr_r2,
        icorr_uA_cm2,
        e_zero_current_V,
        ezc_offset_mV,
        lpr_n_points,
    )


@as_function_node
def EisSummary(
    eis_df,
    area_cm2: float,
    lf_freq_hz: float = 0.1,
    rs_decades: float = 2.0,
):
    """Model-free EIS parameters.

    R_s is Z' where the phase is closest to 0 within the top ``rs_decades``
    decades of frequency; ``z_lf_ohm_cm2`` is |Z| at ``lf_freq_hz`` (log-log
    interpolation, NaN outside the measured range).  C_dl comes from the -Z''
    peak when there is one inside the range (``cdl_method="semicircle_peak"``,
    with R_ct = 2 (Z'(f_peak) - R_s)), else from C = 1 / (2 pi f (-Z'')) at the
    phase maximum (``"capacitive_at_phase_max"``).
    """
    import math

    import numpy as np

    nan = math.nan
    if eis_df is None:
        return nan, nan, nan, nan, nan, "no EIS"
    f = eis_df["Applied Frequency (Hz)"].to_numpy(float)
    zre = eis_df["ZRe (Ohm)"].to_numpy(float)
    nzim = eis_df["-ZIm (Ohm)"].to_numpy(float)
    keep = np.isfinite(f) & np.isfinite(zre) & np.isfinite(nzim) & (f > 0)
    order = np.argsort(f[keep])[::-1]
    f, zre, nzim = f[keep][order], zre[keep][order], nzim[keep][order]
    zmod = np.hypot(zre, nzim)
    phase = -np.degrees(np.arctan2(nzim, zre))

    high = f >= f.max() / 10**rs_decades
    rs = float(zre[high][np.argmin(np.abs(phase[high]))])
    rs_ohm_cm2 = rs * area_cm2

    k = int(np.argmin(phase))
    phase_max_deg, f_phase_max_Hz = float(phase[k]), float(f[k])

    p = int(np.argmax(nzim))
    if 0 < p < f.size - 1 and nzim[p] > 0:
        rct = 2.0 * (zre[p] - rs)
        cdl = 1.0 / (2 * np.pi * f[p] * rct) if rct > 0 else nan
        cdl_method = "semicircle_peak"
    else:
        cdl = 1.0 / (2 * np.pi * f[k] * nzim[k]) if nzim[k] > 0 else nan
        cdl_method = "capacitive_at_phase_max"
    cdl_uF_cm2 = cdl / area_cm2 * 1e6

    if f.min() * 0.95 <= lf_freq_hz <= f.max():
        z_lf = 10 ** np.interp(
            np.log10(lf_freq_hz), np.log10(f[::-1]), np.log10(zmod[::-1])
        )
        z_lf_ohm_cm2 = float(z_lf) * area_cm2
    else:
        z_lf_ohm_cm2 = nan
    return (
        rs_ohm_cm2,
        z_lf_ohm_cm2,
        phase_max_deg,
        f_phase_max_Hz,
        cdl_uF_cm2,
        cdl_method,
    )


@as_function_node
def QualityCheck(
    ocp_std_mV: float,
    ocp_flat_tail: bool,
    lpr_r2: float,
    ezc_offset_mV: float,
    cdl_method: str,
    max_ocp_std_mV: float = 1.0,
    min_lpr_r2: float = 0.98,
    max_ezc_offset_mV: float = 5.0,
):
    """Acceptance checks for one point.

    ``passed`` is False when the OCP scatter, a frozen OCP tail, the LPR R^2 or
    the offset of the zero-current potential from E_corr fails its limit.
    ``flags`` lists every finding, including the informational C_dl note.
    """
    import math

    failures = []
    if not math.isfinite(ocp_std_mV) or ocp_std_mV > max_ocp_std_mV:
        failures.append(f"OCP std {ocp_std_mV:.2f} mV > {max_ocp_std_mV:g} mV")
    if ocp_flat_tail:
        failures.append("OCP tail frozen (identical readings)")
    if not math.isfinite(lpr_r2):
        failures.append("no LPR fit")
    elif lpr_r2 < min_lpr_r2:
        failures.append(f"LPR R2 {lpr_r2:.3f} < {min_lpr_r2:g}")
    if math.isfinite(ezc_offset_mV) and abs(ezc_offset_mV) > max_ezc_offset_mV:
        failures.append(f"LPR off-centre: E_zc - E_corr = {ezc_offset_mV:.1f} mV")
    passed = not failures
    notes = failures + (
        ["C_dl is a capacitive estimate"]
        if cdl_method == "capacitive_at_phase_max"
        else []
    )
    flags = "; ".join(notes)
    return passed, flags


@as_function_node
def PointRecord(
    point: str,
    x_mm: float,
    y_mm: float,
    area_cm2: float,
    e_corr_V: float,
    ocp_std_mV: float,
    ocp_shift_mV: float,
    rp_ohm_cm2: float,
    lpr_r2: float,
    icorr_uA_cm2: float,
    ezc_offset_mV: float,
    rs_ohm_cm2: float,
    z_lf_ohm_cm2: float,
    phase_max_deg: float,
    cdl_uF_cm2: float,
    cdl_method: str,
    passed: bool,
    flags: str,
):
    """Bundle the results of one point into one table row."""
    record = {
        "point": point,
        "x_mm": x_mm,
        "y_mm": y_mm,
        "area_cm2": area_cm2,
        "e_corr_V": e_corr_V,
        "ocp_std_mV": ocp_std_mV,
        "ocp_shift_mV": ocp_shift_mV,
        "rp_ohm_cm2": rp_ohm_cm2,
        "lpr_r2": lpr_r2,
        "icorr_uA_cm2": icorr_uA_cm2,
        "ezc_offset_mV": ezc_offset_mV,
        "rs_ohm_cm2": rs_ohm_cm2,
        "z_lf_ohm_cm2": z_lf_ohm_cm2,
        "phase_max_deg": phase_max_deg,
        "cdl_uF_cm2": cdl_uF_cm2,
        "cdl_method": cdl_method,
        "passed": passed,
        "flags": flags,
    }
    return record


@group_node("record")
def AnalyzeMeasurementPoint(
    point_dir: str = "",
    ecorr_window_s: float = 30.0,
    flat_tail_points: int = 20,
    lpr_window_mV: float = 10.0,
    stern_geary_b_mV: float = 26.0,
    lf_freq_hz: float = 0.1,
    max_ocp_std_mV: float = 1.0,
    min_lpr_r2: float = 0.98,
    max_ezc_offset_mV: float = 5.0,
):
    """OCP, LPR and EIS analysis plus quality checks for one point folder."""
    wf = Workflow("AnalyzeMeasurementPoint")
    wf.measurement = ReadMeasurementPoint(point_dir=point_dir)
    wf.ocp = OcpStatistics(
        ocp_traces=wf.measurement.outputs.ocp_traces,
        ocp_before_lpr=wf.measurement.outputs.ocp_before_lpr,
        ecorr_window_s=ecorr_window_s,
        flat_tail_points=flat_tail_points,
    )
    wf.lpr = LprFit(
        lpr_df=wf.measurement.outputs.lpr_df,
        e_corr_V=wf.ocp.outputs.e_corr_V,
        area_cm2=wf.measurement.outputs.area_cm2,
        lpr_window_mV=lpr_window_mV,
        stern_geary_b_mV=stern_geary_b_mV,
    )
    wf.eis = EisSummary(
        eis_df=wf.measurement.outputs.eis_df,
        area_cm2=wf.measurement.outputs.area_cm2,
        lf_freq_hz=lf_freq_hz,
    )
    wf.quality = QualityCheck(
        ocp_std_mV=wf.ocp.outputs.ocp_std_mV,
        ocp_flat_tail=wf.ocp.outputs.ocp_flat_tail,
        lpr_r2=wf.lpr.outputs.lpr_r2,
        ezc_offset_mV=wf.lpr.outputs.ezc_offset_mV,
        cdl_method=wf.eis.outputs.cdl_method,
        max_ocp_std_mV=max_ocp_std_mV,
        min_lpr_r2=min_lpr_r2,
        max_ezc_offset_mV=max_ezc_offset_mV,
    )
    wf.summary = PointRecord(
        point=wf.measurement.outputs.point,
        x_mm=wf.measurement.outputs.x_mm,
        y_mm=wf.measurement.outputs.y_mm,
        area_cm2=wf.measurement.outputs.area_cm2,
        e_corr_V=wf.ocp.outputs.e_corr_V,
        ocp_std_mV=wf.ocp.outputs.ocp_std_mV,
        ocp_shift_mV=wf.ocp.outputs.ocp_shift_mV,
        rp_ohm_cm2=wf.lpr.outputs.rp_ohm_cm2,
        lpr_r2=wf.lpr.outputs.lpr_r2,
        icorr_uA_cm2=wf.lpr.outputs.icorr_uA_cm2,
        ezc_offset_mV=wf.lpr.outputs.ezc_offset_mV,
        rs_ohm_cm2=wf.eis.outputs.rs_ohm_cm2,
        z_lf_ohm_cm2=wf.eis.outputs.z_lf_ohm_cm2,
        phase_max_deg=wf.eis.outputs.phase_max_deg,
        cdl_uF_cm2=wf.eis.outputs.cdl_uF_cm2,
        cdl_method=wf.eis.outputs.cdl_method,
        passed=wf.quality.outputs.passed,
        flags=wf.quality.outputs.flags,
    )
    return wf.summary


@as_function_node("table")
def CorrosionTable(records: list):
    """One row per point from the records of the point sweep.

    A point whose analysis raised is kept as a row with ``passed=False`` and the
    error message in ``flags``.
    """
    from pathlib import Path

    import pandas as pd

    rows = []
    for rec in records:
        if rec.get("error"):
            rows.append(
                {
                    "point": Path(rec["point_dir"]).name,
                    "passed": False,
                    "flags": rec["error"],
                }
            )
        else:
            rows.append(rec["record"])
    columns = list(dict.fromkeys(key for row in rows for key in row))
    return pd.DataFrame(rows, columns=columns)


@as_function_node("fig")
def PlotCorrosionMap(
    table,
    column: Literal[
        "icorr_uA_cm2",
        "rp_ohm_cm2",
        "e_corr_V",
        "z_lf_ohm_cm2",
        "cdl_uF_cm2",
        "rs_ohm_cm2",
    ] = "icorr_uA_cm2",
):
    """Map a result column over the measured x/y positions.

    Points that passed the checks are filled circles coloured by the value;
    points that failed are crosses in the same colour scale.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4.5))
    needed = ["x_mm", "y_mm", column, "passed"]
    data = (
        table.dropna(subset=needed)
        if set(needed) <= set(table.columns)
        else table.iloc[0:0]
    )
    if data.empty:
        ax.text(
            0.5,
            0.5,
            f"no {column} values to map",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    vmin, vmax = data[column].min(), data[column].max()
    scatter = None
    for passed, marker in ((True, "o"), (False, "X")):
        part = data[data["passed"] == passed]
        if part.empty:
            continue
        scatter = ax.scatter(
            part["x_mm"],
            part["y_mm"],
            c=part[column],
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            s=180,
            marker=marker,
            label="passed" if passed else "failed checks",
        )
    for _, row in data.iterrows():
        ax.annotate(
            row["point"],
            (row["x_mm"], row["y_mm"]),
            xytext=(8, 8),
            textcoords="offset points",
        )
    if scatter is not None:
        fig.colorbar(scatter, ax=ax, label=column)
        ax.legend(loc="best")
    ax.set_xlabel("x (mm, board)")
    ax.set_ylabel("y (mm, board)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(column)
    ax.margins(0.15)
    fig.tight_layout()
    return fig


@as_function_node("fig")
def PlotNyquistOverlay(point_dirs: list):
    """Nyquist plot (Z' vs -Z'', in Ohm) of the EIS spectra of all points."""
    from pathlib import Path

    import matplotlib.pyplot as plt
    import pandas as pd

    fig, ax = plt.subplots(figsize=(6, 5))
    for point_dir in point_dirs:
        folder = Path(point_dir)
        paths = [folder / "eis.csv"] + sorted(folder.glob("eis_p[0-9]*.csv"))
        found = [p for p in paths if p.is_file()]
        if not found:
            continue
        eis = pd.read_csv(found[0])
        ax.plot(
            eis["ZRe (Ohm)"], eis["-ZIm (Ohm)"], "o-", ms=3, label=Path(point_dir).name
        )
    ax.set_xlabel("Z' (Ohm)")
    ax.set_ylabel("-Z'' (Ohm)")
    ax.set_aspect("equal", adjustable="datalim")
    if ax.lines:
        ax.legend()
    fig.tight_layout()
    return fig


@as_function_node
def SaveTable(table, csv_path: str = ""):
    """Write the table to ``csv_path``; an empty path writes nothing."""
    from pathlib import Path

    saved_path = ""
    if csv_path:
        path = Path(csv_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
        saved_path = str(path)
    return saved_path


wf = Workflow("echem_pen_corrosion")

wf.measurement_points = FindMeasurementPoints(
    run_folder="~/Downloads/echem_pen/output/simple_cycle/SS_bp_test6"
)

wf.point_analysis = AnalyzeMeasurementPoint(
    stern_geary_b_mV=26.0,
    max_ocp_std_mV=1.0,
    min_lpr_r2=0.98,
    max_ezc_offset_mV=5.0,
)

wf.point_sweep = Sweep(
    node=wf.point_analysis, input_label="point_dir", values=wf.measurement_points
)

wf.corrosion_table = CorrosionTable(records=wf.point_sweep)

wf.corrosion_map = PlotCorrosionMap(table=wf.corrosion_table, column="icorr_uA_cm2")

wf.nyquist_overlay = PlotNyquistOverlay(point_dirs=wf.measurement_points)

wf.save_table = SaveTable(table=wf.corrosion_table, csv_path="")
