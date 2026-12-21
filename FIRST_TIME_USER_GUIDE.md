# TraceISO - First-Time User Guide

This guide covers getting TraceISO, setting it up and starting it on **Windows**
(section A) and **macOS** (section B), what to send if something goes wrong
(section C), and the order of work in the app (section D).

## 0. Getting TraceISO From GitHub

The source code is at https://github.com/sppranav/TraceISO. Either method gives
you the same files.

**Option 1: Download the ZIP.** Click the green **Code** button, then **Download
ZIP**, and extract it (Windows: right-click, **Extract All**; macOS: double-click).
Work inside the extracted `TraceISO-main` folder. Do not run anything from inside
the ZIP: launchers started from a ZIP preview cannot create the `venv` folder.

**Option 2: Clone with git** (easier to update later):

```bash
git clone https://github.com/sppranav/TraceISO.git
cd TraceISO
```

To update later, run `git pull`, then run `00_Setup_Update_Dependencies` again so
any new dependency is installed.

Put the folder in a normal working location such as Documents, not in a synced
cloud folder (OneDrive, iCloud Drive, Dropbox), which may lock files while
TraceISO writes into the folder.

## 1. Before You Start

1. Install **Python 3.10 or newer** (https://www.python.org/downloads/). See
   [Python compatibility](README.md#python-compatibility) for the tested
   environment and the optional desktop tools.
2. Keep the TraceISO folder together; do not move `config`, `domain`, `file_io`,
   `ui` or `tools` out of it.
3. The first setup can take several minutes and needs internet. Later runs work
   offline.
4. If antivirus or a firewall asks for permission, allow local access.

### Good to know

- **Reset analysis to loaded data** keeps the loaded file, restores its initial
  sample edits and discards processed results.
- By default only 87Sr/86Sr has an Sr uncertainty budget; the 84Sr/86Sr and
  88Sr/86Sr budgets are shown as unavailable, with the reason.
- A calibrated Pb delta shows its SD/SE precision, and its combined uncertainty
  is **Not calculated**.

---

# A. Windows

Use the `.bat` files; the `.command` files are for macOS.

## A1. First Launch

1. Double-click `00_Setup_Update_Dependencies.bat`. It shows the folder, the
   Python it found and whether it will create or update `venv`, then asks
   **Continue with setup?** Press **Y** to continue; **N** cancels and nothing
   is changed. Wait for `Setup completed successfully.` This is needed once; the
   launcher does not install anything itself.
2. Double-click `01_TraceISO_Launcher.bat`. The **TraceISO Setup + Launcher**
   window opens.
3. Click **Launch TraceISO** if it does not start automatically. Your browser
   opens the app.

If the browser does not open, click **Open in Browser**, or copy the address from
the window's **Setup Log** (the line starting `Asked the browser to open` or
`Could not open the browser at`) into your browser. Each launch has its own
address, ending in `/traceiso-` and a code; `http://localhost:8501` on its own
shows a "404" page.

Keep the launcher window open while you work: closing it stops TraceISO and the
Global Uncertainty Manager if it started them.

## A2. Desktop Tools

`02_CRM_Library_Manager_Launcher.bat`, `03_Data_Extractor.bat` and
`05_Global_Uncertainty_Manager_Launcher.bat` open the standalone desktop tools.
They can also be opened from TraceISO's sidebar (**Advanced**).

## A3. Daily Use

Double-click `01_TraceISO_Launcher.bat`, click **Launch TraceISO** if needed, and
work in the browser.

## A4. Troubleshooting (Windows)

- **The app page does not appear:** click **Launch TraceISO**, then **Open in
  Browser**, or copy the full address from the **Setup Log** (see A1).
- **Python was not found:** install Python 3.10 or newer with **Add Python to
  PATH** enabled, then run `00_Setup_Update_Dependencies.bat` again.
- **TraceISO is not set up yet**, or a desktop tool reports that setup is
  incomplete: run `00_Setup_Update_Dependencies.bat`, wait for it to finish, then
  launch again.
- **Setup keeps failing:** its last lines name the failed stage and exit code, for
  example `Setup failed at: Updating pip (exit code 1).`, followed by a `Next
  step:` line. Try that step first. If it still fails, close all TraceISO
  windows, delete the `venv` folder and run `00_Setup_Update_Dependencies.bat`
  again.
- **A local port is in use:** the launcher looks for a free port (8501–8510 first)
  and never starts TraceISO on a port already in use; if none is free, it says so.
- Desktop-tool logs are in `%LOCALAPPDATA%/TraceISO/logs`; a failed start may
  offer **Open Log**.

---

# B. macOS

Use the `.command` files; the `.bat` files are for Windows. No coding is needed.

## B1. First Launch

1. Double-click `00_Setup_Update_Dependencies.command`. A Terminal window shows
   the folder, the Python it found and whether it will create or update `venv`,
   then asks **Continue with setup?** Type **Y** and press Return to continue;
   anything else cancels and nothing is changed. Wait for `Setup completed
   successfully.`
2. Double-click `01_TraceISO_Launcher.command`. Your browser opens the app.
3. Leave the Terminal window open while you work.

If macOS refuses to open a file from an unidentified developer, Control-click it,
choose **Open**, then **Open** again (needed once per file). If macOS says a file
cannot be executed, open Terminal in the TraceISO folder and run once:

```bash
chmod +x *.command
```

## B2. What The Launcher Does

The launcher picks a free local port (8501, 8502 or 8503, otherwise any free
port), starts TraceISO and opens your browser. It starts a new copy each time,
even if TraceISO is already running; stop the previous one with **Control-C**
first if you want only one.

## B3. Daily Use

Double-click `01_TraceISO_Launcher.command` and work in the browser. To stop
TraceISO, press **Control-C** in the Terminal window, or close it.

## B4. Desktop Tools

The desktop tools need PyQt5, which setup installs when a wheel is available for
your Mac. Open them with `02_CRM_Library_Manager_Launcher.command`,
`03_Data_Extractor.command` and `05_Global_Uncertainty_Manager_Launcher.command`,
or from TraceISO's sidebar. If PyQt5 could not be installed, TraceISO itself
still works in the browser. If a tool fails to start, its log is written to
`$TMPDIR/traceiso_<tool>.log`.

From Terminal, instead of double-clicking:

```bash
cd /path/to/TraceISO && source venv/bin/activate
streamlit run TraceISO.py
```

## B5. Troubleshooting (macOS)

- **Python 3.10 or newer was not found:** the Python included with macOS is too
  old. Install a current version from https://www.python.org/downloads/, then run
  `00_Setup_Update_Dependencies.command` again.
- **The browser does not open:** open `http://localhost:<port>` with the port
  printed in the Terminal window.
- **TraceISO is not set up yet:** run `00_Setup_Update_Dependencies.command`, wait
  for it to finish, then launch again.
- **Setup keeps failing:** its last lines name the failed stage and exit code, for
  example `Setup failed at: Updating pip (exit code 1).`, followed by a `Next
  step:` line. Try that step first. If it still fails, close all TraceISO
  windows, delete the `venv` folder and run `00_Setup_Update_Dependencies.command`
  again.

---

# C. If You Need To Send A Problem Report

In the sidebar, open **Advanced**, turn on **Developer mode**, reproduce the
issue, then open **Developer diagnostics** and select **Download diagnostic
report**. The JSON contains settings, versions, captured errors and timings; it
may include file and sample names, so check it before sharing.

Please include:

1. your operating system and Python version
2. a screenshot of the error, or the text from the Terminal or setup window
3. whether you used the ZIP download or `git clone`
4. whether this was the first launch, whether setup completed, and whether the
   browser opened

---

# D. Workflow

A session runs left to right through the six tabs. This section lists what each
step is for and the few rules that are not obvious from the screen.

## D1. Load the data (sidebar)

- Upload a cycle-resolved HDF5 file. Convert MC-ICP-MS export files (.exp or .csv) with
  the **Data Extractor** desktop tool first if needed.
- The upload box's **×** removes the file from the session; the file on disk is
  untouched.
- **Sample navigation** opens any run in Sample Inspector; the sidebar's search and
  type filters affect only that list.

## D2. Session Configuration

- Classify the runs as standard, sample or blank.
- Choose the settings, grouped as Data & cycles, Corrections and Reference
  material. The ratio selection here decides which ratios every other tab and the
  exports offer. Add a ratio under **Create custom ratio**.
- For Sr, **Calibrate against Sr standard** is off by default; when you enable it,
  select the calibration standard runs yourself.
- For Pb–Tl, enter the accepted Tl value for the selected Tl normalization ratio
  under **Configure processing**.
- Select **Execute Data Reduction**.

## D3. Sample Inspector

- Check each run cycle by cycle. Set its cycle window and stage exclusions, then
  select **Apply Exclusions**. **Discard pending changes** drops staged exclusions;
  **Clear applied exclusions** removes applied ones.
- **Arrows move through** sets whether ◀ and ▶ step through all runs, the
  sidebar's filtered runs or runs of the same type.
- Cycle-window and exclusion changes update statistics and uncertainty budgets
  straight away, without reprocessing.

## D4. Instrumental Drift (optional)

- Fit and preview a drift model; nothing changes until you commit.
- **Apply drift correction and reprocess** (or **Commit Drift Correction** when
  drift correction is already on) re-runs the data reduction from this tab.

## D5. Results & Statistics

- Results are shown as δ (‰) with delta reporting on, otherwise as the absolute
  ratio, each with its expanded uncertainty U and coverage factor k.
- Save plots with **Download full plot (PNG)** or **Download full plot (SVG)**.
  The plot toolbar's camera captures the current browser view.

## D6. Uncertainty Budgets

- **Budget review** shows each budget's contributors. Budget settings take effect
  immediately; profile and per-sample applicability edits need their Apply
  controls. **Restore default contributors** removes your changes.
- The optional Monte Carlo cross-check compares a simulation with the analytical
  budget; it does not validate the whole method.
- Return to Results & Statistics after changing uncertainty settings.

## D7. Export

- Choose Excel, CSV or JSON and its options, then select **Prepare report** and
  download. A prepared file stays available only while it matches the session.
- Excel picks the Sr, Pb–Tl or SSB report automatically for those workflows; in
  others, choose the **Workbook layout** (*Diagnostic* or *Analyst report*).
- CSV: **All selected ratios** or **One ratio**. JSON: **Include per-cycle
  measurements** adds each run's cycle values.

## D8. When to execute data reduction again

Execute again after changing correction settings, reference values, outlier
settings, calibration settings or a calibration standard's cycles. Until you do,
the processed results stay as they were, and a stale calibration blocks export.
