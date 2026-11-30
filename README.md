# TraceISO

TraceISO is an open-source application for processing solution-mode MC-ICP-MS isotope-ratio measurements. Import your data, select corrections, review results and uncertainty budgets, and export reports from a browser-based interface.

**Supported isotope systems:** Li, B, Mg, Sr, Cd and Pb.

![TraceISO workflow from MC-ICP-MS ion signals through data processing and corrections to isotope ratios, δ values and uncertainty](assets/d6ja00411c-ga.png)

*TraceISO workflow: from MC-ICP-MS ion signals to corrected isotope ratios, δ values and associated measurement uncertainties.*

---

## Key features

- Six isotope systems: Li, B, Mg, Sr, Cd and Pb
- Standard-sample bracketing (SSB), Sr internal normalisation and Pb–Tl external normalisation
- Cycle-level inspection and filtering
- Configurable uncertainty budgets based on the Guide to the Expression of Uncertainty in Measurement (GUM)
- Optional Monte Carlo uncertainty cross-check
- Excel, CSV and JSON export with processing records

---

## Quick Start

### Before you begin

1. Install **Python 3.10 or newer** (the declared minimum; see [Python compatibility](#python-compatibility)).
2. Download the source toolkit from the repository or clone it:

```bash
git clone https://github.com/sppranav/TraceISO.git
cd TraceISO
```

Alternatively, select **Code → Download ZIP** in the repository.
Extract the ZIP completely and open the extracted TraceISO folder. Do not run
TraceISO from inside the ZIP preview.

### Python compatibility

TraceISO requires **Python 3.10 or newer**. The application is designed for
Python 3.10–3.13. Compatibility may depend on the availability of binary
packages for the selected operating system and Python version.

The main browser-based TraceISO application does not require PyQt5. The optional
desktop tools require PyQt5, whose availability may vary by Python version and
platform.

`requirements.txt` specifies dependency ranges for normal installation.
`requirements-lock.txt` pins every package, including transitive dependencies,
of the environment in which the TraceISO test suite passed (Windows 11,
Python 3.12.10, November 2026). Install it with
`python -m pip install -r requirements-lock.txt` to reproduce that tested
environment. Other operating systems or Python versions may need different
builds; use `requirements.txt` there. The optional PyQt desktop tools are not
included in the lock.

### Recommended launch method

No terminal commands are required for the standard setup:

- **Windows:** double-click `00_Setup_Update_Dependencies.bat`. After setup finishes, double-click `01_TraceISO_Launcher.bat`.
- **macOS:** double-click `00_Setup_Update_Dependencies.command`. After setup finishes, double-click `01_TraceISO_Launcher.command`.

If macOS reports that a `.command` file is not executable after ZIP extraction,
open Terminal in the TraceISO folder and run `chmod +x *.command` once.

The setup launcher creates a separate Python environment in the `venv` folder and installs the required packages. The application launcher starts TraceISO and opens it in your browser, normally at `http://localhost:8501`.

On macOS, each launch starts a new TraceISO process on an available local port.
If port 8501 is occupied, the launcher selects another port. Close the previous
session with **Control+C** before launching again if you want only one instance.

### Terminal setup (optional)

From a terminal opened in the TraceISO folder, create and activate a virtual environment.

On Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

On macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

Then install the dependencies and launch TraceISO:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run TraceISO.py
```

For later sessions, activate the existing virtual environment and rerun only:

```bash
python -m streamlit run TraceISO.py
```

Keep the terminal or launcher window open while using TraceISO. Stop a terminal session with **Ctrl+C**.

More detailed platform-specific instructions and troubleshooting are provided in [FIRST_TIME_USER_GUIDE.md](FIRST_TIME_USER_GUIDE.md).

TraceISO runs locally on your computer. The main application opens in your browser; the optional tools open in separate desktop windows.

---

## Scope

**Current release: TraceISO v1.0.0**

TraceISO v1.0.0 supports solution-mode MC-ICP-MS measurements for Li, B, Mg, Sr, Cd and Pb.

---

## Workflow

1. Upload an HDF5 file in the sidebar.
2. Classify samples and configure processing in **Session Configuration**, then run data reduction.
3. Adjust cycle windows and manual exclusions in **Sample Inspector**.
4. Review drift in **Instrumental Drift**. To apply a correction, select **Apply drift correction and reprocess** (optional).
5. Review summary tables and QC plots in **Results & Statistics**.
6. Configure uncertainty, then use **Budget review** in **Uncertainty Budgets**;
   revisit **Results & Statistics** after uncertainty-setting changes.
7. In **Export**, choose the format/options, select **Prepare report**, then download the ready file.

Changing cycle windows or exclusions in Sample Inspector updates the displayed statistics and uncertainty budgets. To repeat the complete processing sequence, use **Execute Data Reduction** or **Apply drift correction and reprocess**. Reprocess after changing correction settings or reference values.

---

## Processing Flows

- **Li, B, Mg, Cd and Pb standard-sample bracketing (SSB):** blank correction, cycle filtering, optional drift correction, and comparison with bracketing standards. Results can be reported as ratios or delta values. Pb also supports mercury-interference correction.
- **Sr:** blank and Rb/Kr interference corrections, internal normalisation, optional calibration against selected Sr standards, and optional drift correction.
- **Pb–Tl:** blank correction, optional mercury-interference correction, Tl-based external normalisation, and optional calibration against selected Pb standards. Separate drift correction is not applied when Pb-standard calibration is used.


---

## Input Data

Upload cycle-resolved measurements in TraceISO's HDF5 format. The application identifies the isotope system from the recorded isotope channels.

Use the **Data Extractor** to convert supported instrument exports with a built-in template or custom column mapping.

Built-in templates cover Thermo Neptune exports (B, Cd, Li, Mg, Pb-Tl, Sr) and
classic Nu Plasma Sr exports (**nu_plasma_Sr**).

The **nu_plasma_Sr** template reads exports without a column-header row: each
file's data starts after its `Sample Name is …` line and ends at `End of Analysis`.
It maps 91Zr, 90Zr, 88Sr, 87Sr, 86Sr, 85Rb, 84Sr, 83Kr and 82Kr, subtracts each
signal's zero reading cycle by cycle, takes the sample name, date, time and method
from the file's text lines, and reads the run number from `Data_<number>` filenames.
On the supplied SRM 987 run and method blank, the extracted cycles reproduce the
Nu NICE run values. Bare intensity numbers are read as volts; confirm the cup
assignment before using it with another acquisition method.

For other layouts, use Custom Mapping: map the signal columns (selecting cells
chooses columns; the exported rows run from the header, or start line, to the
footer), and optionally assign a baseline column to each isotope and switch on
**Subtract baselines**. Whether subtraction was applied is recorded with each sample.

Import the resulting HDF5 normally, assign sample/standard roles and the appropriate
CRM, and use blank correction **none** when no separate solution blank is provided.

---

## Uncertainty Evaluation

Configure uncertainty contributions to match your measurement method. TraceISO combines them into a GUM-based uncertainty budget and reports expanded uncertainty **U** with its coverage factor **k**.

An optional **Monte Carlo cross-check** compares simulated uncertainty with the analytical calculation. It does not independently validate the complete measurement or processing method.

For isotope-amount-ratio reporting using SSB, the budget includes the uncertainty of the certified or assigned reference isotope ratio. This contribution cancels for delta values and is therefore excluded from delta budgets.

---

## Reference Data

Use **CRM Manager** to view and edit certified or assigned reference values, isotope masses and natural ratios. Check that the selected reference material and its values are appropriate for your measurements.

---

## Exports

| Format                  | What you get                                                                                                                                   |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| **Excel (.xlsx)** | Formatted reports with summary results and optional uncertainty details and cycle data.                                                        |
| **CSV**           | One row per sample and ratio. Choose **Complete audit CSV** for detailed processing records or **Compact CSV** for a smaller table. |
| **JSON**          | Structured results and processing records, with optional cycle data and uncertainty budgets.                                                   |

**Li, B, Mg, Cd and Pb SSB workflows share the same Excel structure.** Delta-only workflows using the SSB/delta uncertainty engine also use this report, including Cd with only **Report delta values** selected:

- **Summary** — session and processing information.
- **Results** — isotope ratios, delta values and available uncertainties.
- **Budget_Detail** — uncertainty contributions; enabled by default when suitable budgets are available.
- **Cycle_Data** — all recorded observations and intensity channels, with per-cycle values and status for selected ratios; optional and off by default.

Columns adapt to the selected isotope ratios and corrections. Sr internal-normalisation and Pb–Tl workflows use dedicated reports with the same main sheet names. Other processing modes offer **Diagnostic** and **Analyst report** layouts.

Exports reflect the applied cycle windows and exclusions. **U** is expanded uncertainty and **k** is its coverage factor; **Delta 2SE** describes precision and is a separate quantity.

Excel downloads include saved Monte Carlo results when available, but omit the separate Provenance, Uncertainty Scope and Long Payloads sheets. Use JSON when you need complete processing records, including large records omitted from Excel.

---

## Standalone Tools

| Tool                                 | Purpose                                    |
| ------------------------------------ | ------------------------------------------ |
| **CRM Manager**                | View and edit reference-material values.   |
| **Data Extractor**     | Convert supported instrument data to HDF5. |
| **Global Uncertainty Manager** | Manage shared uncertainty settings.        |
| **Desktop Launcher**           | Open the application and its tools.        |

Run the setup script before opening the numbered tool launchers. For a manual installation, install the optional desktop packages from the TraceISO folder:

```bash
python -m pip install -e ".[tools]"
```

---

## Citation

If you use TraceISO in published work, please cite:

Pranav Seena Prem, Marcus Oelze, Martin Rosner, Björn Meermann; TraceISO: an open-source Python tool for MC-ICP-MS isotope ratio data processing. *J. Anal. At. Spectrom.* 2026; [https://doi.org/10.1039/d6ja00411c](https://doi.org/10.1039/d6ja00411c)

---

## License

TraceISO is distributed under the MIT License. See [LICENSE](LICENSE).
