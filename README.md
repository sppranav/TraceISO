# TraceISO

TraceISO is an open-source application for processing solution-mode MC-ICP-MS isotope-ratio measurements. Import your data, select corrections, review results and uncertainty budgets, and export reports from a browser-based interface. TraceISO runs locally on your computer.

**Supported isotope systems:** Li, B, Mg, Sr, Cd and Pb.

![TraceISO workflow from MC-ICP-MS ion signals through data processing and corrections to isotope ratios, δ values and uncertainty](assets/d6ja00411c-ga.png)

## Key features

- Standard-sample bracketing (SSB), Sr internal normalisation and Pb–Tl external normalisation
- Cycle-level inspection and filtering
- Configurable uncertainty budgets based on the Guide to the Expression of Uncertainty in Measurement (GUM)
- Optional Monte Carlo uncertainty cross-check
- Excel, CSV and JSON exports

## Quick start

Install **Python 3.10 or newer**, then clone the repository or download and fully extract the ZIP from **Code → Download ZIP**:

```bash
git clone https://github.com/sppranav/TraceISO.git
cd TraceISO
```

- **Windows:** Run `00_Setup_Update_Dependencies.bat`, then `01_TraceISO_Launcher.bat`.
- **macOS:** Run `00_Setup_Update_Dependencies.command`, then `01_TraceISO_Launcher.command`.

The setup creates a virtual environment and installs the required packages. The launcher opens TraceISO in your browser. Keep the launcher window open while using the app. If the browser does not open, copy the address the launcher shows (on Windows, in the **Setup Log**); the port, and on Windows the path, can change between launches, so do not bookmark it.

If macOS reports that the `.command` files are not executable after ZIP extraction, run `chmod +x *.command` once in the TraceISO folder. For terminal installation, platform-specific instructions and troubleshooting, see the [first-time user guide](FIRST_TIME_USER_GUIDE.md).

### Python compatibility

TraceISO is designed for Python 3.10–3.13; package availability varies by platform and Python version. The main app does not require PyQt5, but the optional desktop tools do. `requirements-lock.txt` pins the environment in which the test suite passed (Windows 11, Python 3.12.10); install it with `python -m pip install -r requirements-lock.txt` to reproduce that environment, or use `requirements.txt` elsewhere.

## Workflow

1. Upload a cycle-resolved HDF5 file in the sidebar. Use the Data Extractor to convert supported instrument exports if needed.
2. Classify samples and configure processing in **Session Configuration**, then execute data reduction.
3. Inspect cycles and exclusions in **Sample Inspector**, and optionally apply drift correction in **Instrumental Drift**.
4. Review results, QC and uncertainty budgets. Revisit **Results & Statistics** after changing uncertainty settings.
5. In **Export**, select options, prepare the report and download it.

Cycle window and exclusion changes update displayed statistics and uncertainty budgets. Reprocess after changing correction settings or reference values; changed outlier settings also take effect on the next data reduction. See the [first-time user guide](FIRST_TIME_USER_GUIDE.md) for details.

## Processing and input

TraceISO v1.1.0 supports solution-mode measurements using these processing flows:

- **Li, B, Mg, Cd and Pb SSB:** blank correction, cycle filtering, optional drift correction and comparison with bracketing standards. Results can be reported as ratios or delta values. Pb also supports mercury-interference correction.
- **Sr:** blank and Rb/Kr interference corrections, internal normalisation, optional calibration against selected Sr standards and optional drift correction.
- **Pb–Tl:** blank correction, optional mercury-interference correction, Tl-based external normalisation and optional calibration against selected Pb standards. Separate drift correction is not applied when Pb-standard calibration is used.

The Data Extractor provides templates for Thermo Neptune exports (B, Cd, Li, Mg, Pb–Tl and Sr) and classic Nu Plasma Sr exports, as well as custom column mapping. Import the resulting HDF5 file, assign sample and standard roles, and select an appropriate reference material.

## Uncertainty and reference data

Configure uncertainty contributions for your measurement method. TraceISO combines them into a GUM-based budget and reports expanded uncertainty **U** with coverage factor **k**. For SSB isotope-ratio reporting, the budget includes uncertainty in the certified or assigned reference ratio; this contribution cancels for delta values and is excluded from delta budgets.

The optional **Monte Carlo cross-check** compares simulated uncertainty with the analytical calculation. It does not independently validate the complete measurement or processing method.

Use **CRM Manager** to view and edit certified or assigned reference values, isotope masses and natural ratios. Check that the selected reference material and its values are appropriate for your measurements.

## Exports and tools

| Format | Contents |
| --- | --- |
| **Excel** | Formatted results, with optional uncertainty details and cycle data. |
| **CSV** | One row per observation and ratio, with basic run information. |
| **JSON** | Structured results and run information, with optional budgets and cycle measurements. |

The optional desktop tools include CRM Manager, Data Extractor, Global Uncertainty Manager and Desktop Launcher. Run the setup script before using their numbered launchers. For a manual installation, install the desktop dependencies from the TraceISO folder:

```bash
python -m pip install -e ".[tools]"
```

## Citation

If you use TraceISO in published work, please cite:

Pranav Seena Prem, Marcus Oelze, Martin Rosner, Björn Meermann; TraceISO: an open-source Python tool for MC-ICP-MS isotope ratio data processing. *J. Anal. At. Spectrom.* 2026; [https://doi.org/10.1039/d6ja00411c](https://doi.org/10.1039/d6ja00411c)

## License

TraceISO is distributed under the MIT License. See [LICENSE](LICENSE).
