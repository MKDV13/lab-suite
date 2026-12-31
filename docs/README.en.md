<div align="center">

<h1>⚡ Modular Analytical Suite (<code>lab-suite</code>)</h1>

<p>
  <strong>Local Streamlit web application for multi-dialect file parsing, quantitative scientific analysis, OriginPro-standard plotting, and experimental data export in Materials Science.</strong>
</p>

<p>
  <a href="../Preparar_LabSuite.ps1"><img src="https://img.shields.io/badge/Python-3.10%2B%20(CI%203.12)-3776AB?logo=python&logoColor=white" alt="Python 3.10+ (CI 3.12)" /></a>
  <a href="../requirements.txt"><img src="https://img.shields.io/badge/Streamlit-%3E%3D1.37-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit >=1.37" /></a>
  <a href="../requirements.txt"><img src="https://img.shields.io/badge/Stack-NumPy%20%C2%B7%20Pandas%20%C2%B7%20SciPy%20%C2%B7%20Matplotlib%20%C2%B7%20xlrd-06B6D4" alt="Stack NumPy, Pandas, SciPy, Matplotlib, xlrd" /></a>
  <a href="https://github.com/MKDV13/lab-suite/actions/workflows/tests.yml"><img src="https://github.com/MKDV13/lab-suite/actions/workflows/tests.yml/badge.svg" alt="Automated Tests (pytest)" /></a>
</p>

<p>
  <a href="../README.md">🇧🇷 Português</a> ·
  🇺🇸 <strong>English</strong> ·
  <a href="README.es.md">🇪🇸 Español</a> ·
  <a href="README.fr.md">🇫🇷 Français</a> ·
  <a href="README.ru.md">🇷🇺 Русский</a>
</p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#module-and-feature-map">Module Map</a> ·
  <a href="#installation-and-quick-start">Installation and Quick Start</a> ·
  <a href="#technical-documentation-and-development">Technical Documentation</a> ·
  <a href="#credits-and-authorship">Credits</a>
</p>

</div>

---

## Overview

**`lab-suite`** centralizes the processing of electrical curves ($I \times V$, $I \times t$), electrochemical/dielectric impedance spectroscopy (EIS), and optical absorption (UV-Vis) directly in the browser (`http://localhost:8501`), eliminating the need for manual scripts for each experimental file.

**Practical workflow:**

1. Launch the application locally and select the theme, interface language, and global plot preferences in the sidebar.
2. Load files exported from instruments such as **Keithley**, **Solartron / SMaRT / ZPlot**, or **Cary 100 WinUV** (as well as CSV/TXT/TSV/DAT/XLS/XLSX spreadsheets) directly inside the corresponding technique tab.
3. Analyze and fit curves in isolated tabs (`@st.fragment`) with *lazy* navigation, preserving uploads, fixed parameters (geometry, physical constants, `OpcoesParser`), and working mode when switching tabs.
4. When working with impedance, optionally share spectra across the 4 EIS modules without re-uploading.
5. Consolidate metrics across techniques in the **Consolidated Report** (**Relatório Consolidado**), run bulk analyses in **Batch Processing** (**Processamento em Lote**), or combine captured figures (`➕ Painel`) in the **Panel Builder** (**Montador de Painéis**).
6. Export CSV tables (International or Brazilian Excel format), figures (`PNG`, `PDF`, `SVG`, `TIFF`, including standalone legend), and in-memory `.zip` archives.

> [!IMPORTANT]
> **Two-layer architecture:** **Layer 1** (`core/*_core.py`, `core/i18n.py`, `core/parsers.py`, `core/estilo.py`, `core/presets_export.py`, `core/lote.py`, `core/upload_store.py`, and `get_batch_spec()` functions) is 100% *headless* (zero `st.*` calls, directly testable with `pytest`). **Layer 2** (`app.py`, `addons/`, `community_addons/`) handles UI only, never uses hardcoded local paths, forbids `st.sidebar` inside add-ons, and stores only primitives, `bytes`, or `DataFrame` objects in `st.session_state`.

---

## Module and Feature Map

### Official Tabs (`addons/`)

Dynamically loaded by [`app.py`](../app.py), sorted by `ORDER`, and manageable from the sidebar under **Instalar / Gerenciar Add-ons** (Install / Manage Add-ons):

| Module | Technique / Purpose | Batch (`get_batch_spec`) | `ORDER` |
| :--- | :--- | :---: | :---: |
| [`addons/addon_iv_dc.py`](../addons/addon_iv_dc.py) | **DC I × V Curves (Universal / Keithley)** — switch between **Mode 1 — Sensors** (ohmic regime, semilog/rectification, hysteresis, differential conductance $dI/dV$, linear residual, and $J \times V$) and **Mode 2 — Photovoltaic Cells / OPVs** ($J_{\text{sc}}$, $V_{\text{oc}}$, $FF$, $\eta$, MPP, $R_s$, $R_{\text{sh}}$, plots $J \times V$, $P \times V$, and $\log\lvert J\rvert \times V$, accepting $I$ or $J$). | Yes | 10 |
| [`addons/addon_it_transiente.py`](../addons/addon_it_transiente.py) | **I × t Transient Sensing (Cycles)** — switch between **Mode 1 — Sensors** (baseline drift, sensitivity $\Delta I/I_0$, $t_{90}$, $t_{\text{rec}90}$, stability, and temporal dynamics) and **Mode 2 — Photoresponse / Light (AM 1.5G)** (ON/OFF cycles, $I_{\text{ON}}/I_{\text{OFF}}$ ratio, photocurrent $\Delta I$, rise/fall times, and multi-sample comparison). | Yes | 20 |
| [`addons/addon_eis_solartron.py`](../addons/addon_eis_solartron.py) | **EIS Plots (Bode & Nyquist)** — Solartron spectrum overlay, series/preset controls, optional EIS spectrum sharing, and integration with the ZView predictor. | Yes | 30 |
| [`addons/addon_zview_preditor.py`](../addons/addon_zview_preditor.py) | **ZView Circuit Predictor** — Kramers–Kronig validation (Lin-KK), AIC/BIC model selection, equivalent circuit suggestion, `.z` export, series/preset controls, and EIS sharing. | Yes | 40 |
| [`addons/addon_uvvis.py`](../addons/addon_uvvis.py) | **UV-Vis Spectroscopy & Tauc** — Cary WinUV/CSV parsing, spectral normalization, vibronic ratio and Spano model ($W$), Tauc Plot ($E_g$, classic and Makuła), $dA/d\lambda$ derivative, Beer–Lambert fitting, and series/preset controls. | Yes | 50 |
| [`addons/addon_eis_quantitativo.py`](../addons/addon_eis_quantitativo.py) | **Quantitative EIS (EEC & KK)** — Lin-KK validation, CNLS fitting (`randles_c`, `randles_cpe`, `two_arcs_cpe`), effective capacitances (Hsu–Mansfeld and Brug), EIS sharing, and `.zip` export. | Yes | 60 |
| [`addons/addon_impedancia_solartron.py`](../addons/addon_impedancia_solartron.py) | **Impedance & Capacitance (Solartron)** — $Z'$, $Z''$, $\lvert Z\rvert$, phase, admittance ($Y$, $\sigma_{\text{AC}}$), complex capacitance ($C'$, $C''$, $\tan\delta$), geometric normalization ($\varepsilon'$, $\varepsilon''$, $C'/A$, $Z \cdot A$), relaxation metrics, and EIS sharing. | Yes | 80 |
| [`addons/addon_lote_amostras.py`](../addons/addon_lote_amostras.py) | **Batch Processing (Processamento em Lote)** — dynamic discovery of techniques via `get_batch_spec()` across active add-ons (official and community), canonical sample grouping, combined plots, and `.zip` export. | — | 980 |
| [`addons/addon_relatorio_consolidado.py`](../addons/addon_relatorio_consolidado.py) | **Consolidated Report (Relatório Consolidado)** — unified table cross-referencing metrics across techniques, JSON session import/export, and execution of extensions from [`report_extensions/`](../report_extensions/). | — | 990 |
| [`addons/addon_montador_paineis.py`](../addons/addon_montador_paineis.py) | **Panel Builder (Montador de Painéis)** — composition of figures captured in the session (`➕ Painel`) and uploaded images into configurable grids with subfigure labels and high-resolution/vector export. | — | 995 |

### Community, Report Extensions, and Utilities

| File / Resource | Type | Purpose / Command |
| :--- | :--- | :--- |
| [`community_addons/addon_egt_transferencia.py`](../community_addons/addon_egt_transferencia.py) | Community add-on (`ORDER = 70`, batch: Yes) | **Transfer Curves (EGTs)** — native parsing of Keithley 4200 `.xls` workbooks (via `xlrd`), Double-Y plots with standalone legend, forward/reverse sweep segmentation, hysteresis, $I_{\text{on}}/I_{\text{off}}$, $SS$, $V_{\text{th}}$, $\mu_{\text{sat}}$, $\mu C_i$, and $g_{m,\max}$. Enabled from the sidebar under **🌐 Biblioteca da Comunidade** (Community Library; not loaded automatically). |
| [`report_extensions/metricas_opv_fotoresposta.py`](../report_extensions/metricas_opv_fotoresposta.py) | Report extension (`ORDER = 20`) | Computes derived and cross-referenced metrics between OPV (`I × V` Mode 2) and Photoresponse (`I × t` Mode 2) inside the Consolidated Report. |
| [`report_extensions/exemplo_extensao_pesquisa.py`](../report_extensions/exemplo_extensao_pesquisa.py) | Extension template (`ORDER = 10`) | Starter file ready to duplicate and adapt for new derived calculations on `df_consolidado`. |
| [`app.py`](../app.py) | CLI / Web entry point | Dynamic loader and Streamlit server (`streamlit run app.py`). |
| [`Preparar_LabSuite.bat`](../Preparar_LabSuite.bat) + [`Preparar_LabSuite.ps1`](../Preparar_LabSuite.ps1) | Windows installer | Checks Git and Python 3.10+, clones/updates via Git (with backup during `.zip` migrations), creates `.venv`, installs `requirements.txt`, and creates shortcuts using icons from [`assets/icons/`](../assets/icons/). |
| [`Instalar_Suite.bat`](../Instalar_Suite.bat) | Lightweight Windows installer | Creates `.venv` and installs [`requirements.txt`](../requirements.txt) without creating Desktop shortcuts. |
| [`Iniciar_Suite.bat`](../Iniciar_Suite.bat) | Windows launcher | Checks `requirements.txt`, launches Streamlit on port `8501` writing `suite.log`/`suite.pid`, and opens it in an app window (Chrome/Edge) or default browser. |
| [`Parar_Suite.bat`](../Parar_Suite.bat) | Windows stopper | Safely terminates only the suite process recorded in `suite.pid` (or validated on port `8501`). |
| [`atualizar.bat`](../atualizar.bat) | Windows updater | Stops any running instance via `suite.pid`, runs `git pull --ff-only`, and runs `pip install -r requirements.txt` if changed. |

---

## Installation and Quick Start

### Windows (CMD)

```bat
git clone https://github.com/MKDV13/lab-suite.git
cd lab-suite
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Once started, the web interface opens at `http://localhost:8501`.

> [!TIP]
> **Automated Windows shortcuts:** double-click [`Preparar_LabSuite.bat`](../Preparar_LabSuite.bat) (keeping [`Preparar_LabSuite.ps1`](../Preparar_LabSuite.ps1) in the same folder) to set up Git/Python 3.10+, `.venv`, and dependencies, and create the **Lab Suite**, **Parar Lab Suite**, and **Atualizar Lab Suite** Desktop shortcuts. If you prefer only creating `.venv` without shortcuts, use [`Instalar_Suite.bat`](../Instalar_Suite.bat).

### Linux / macOS

The `.bat` and `.ps1` scripts are Windows-only. On Linux or macOS:

```bash
git clone https://github.com/MKDV13/lab-suite.git
cd lab-suite
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

### Practical Usage Examples

**1. Launch the web interface from the terminal (Windows CMD):**

```bat
.venv\Scripts\python.exe -m streamlit run app.py
```

**2. *Headless* Python API — $I \times V$ parsing and ohmic fitting ([`core/iv_core.py`](../core/iv_core.py)):**

```python
from pathlib import Path
from core.iv_core import ajustar_regime_ohmico, ler_arquivo_iv_universal

conteudo = Path("amostra_iv.csv").read_bytes()
curva = ler_arquivo_iv_universal(conteudo, nome_arquivo="amostra_iv.csv")
res = ajustar_regime_ohmico(
    curva.df["Voltage"].to_numpy(),
    curva.df["Current"].to_numpy(),
    fator_geom=5.1,
)
print(f"R = {res['r_ohms']:.3e} Ohm | sigma = {res['sigma_sm']:.3e} S/m | R2 = {res['r2']:.4f}")
```

**3. *Headless* Python API — Lin-KK validation and EEC fitting ([`core/eis_core.py`](../core/eis_core.py)):**

```python
from pathlib import Path
from core.eis_core import analisar_espectro_eis, ler_csv_eis

conteudo = Path("espectro_eis.csv").read_bytes()
espectro = ler_csv_eis(conteudo, nome_arquivo="espectro_eis.csv")
analise = analisar_espectro_eis(
    espectro,
    modelo="randles_cpe",
    tolerancia_kk_pct=2.0,
    modo_peso="modulus",
)
print("KK valido:", analise.kk.valido, "| RMS KK (%):", round(analise.kk.rms_total_pct, 3))
if analise.ajuste is not None:
    print("Parametros EEC:", analise.ajuste.parametros, "| chi2_red:", analise.ajuste.chi2_red)
```

---

## Technical Documentation and Development

<details>
<summary><strong>Repository Architecture and Structure</strong></summary>

```text
lab-suite/
├── app.py                          # Dynamic loader, lazy navigation (@st.fragment), global sidebar, and themes
├── .streamlit/config.toml          # Base Streamlit theme and disabled telemetry
├── assets/icons/                   # App and Windows shortcut icons (.ico)
├── core/                           # Shared engine (Layer 1 headless + UI helpers):
│   ├── addon_utils.py              #   Isolated state (namespace_estado), flexible table reading, metadata, and ZIP
│   ├── eis_core.py                 #   Pure EIS core (Lin-KK, CNLS, effective capacitance, and figures)
│   ├── eis_share.py                #   Optional spectrum sharing across the 4 EIS modules
│   ├── estilo.py                   #   Pure/headless OriginPro styling engine, number formatting, and legends
│   ├── i18n.py                     #   Headless interface translation catalog for PT-BR, EN, ES, FR, and RU
│   ├── it_core.py                  #   Pure I × t core (stability, temporal dynamics, and ON/OFF photoresponse)
│   ├── iv_core.py                  #   Pure DC I × V core (Sensors and OPVs)
│   ├── lote.py                     #   Pure Batch Processing engine by canonical sample
│   ├── lote_tecnicas.py            #   Dynamic discovery facade via get_batch_spec()
│   ├── parsers.py                  #   Multi-dialect detector (Keithley, Solartron, Cary WinUV, and tables)
│   ├── plotting.py                 #   CSV/figure download buttons, style re-exports, and Panel gallery
│   ├── presets_export.py           #   Journal presets, accessible palettes, and PacoteExportacaoZip
│   ├── resultados.py               #   Consolidated cross-tab metric registry
│   ├── ui.py                       #   Reusable UI components and series controls with presets
│   ├── ui_theme.py                 #   4 switchable themes and local persistence (.lab_suite_prefs.json)
│   ├── upload_store.py             #   Headless persistence of uploads and fixed parameters across tabs
│   ├── uvvis_core.py               #   Pure UV-Vis core (normalization, dA/dλ derivative, and Beer–Lambert)
│   └── versao.py                   #   Read-only lookup of local version and Git updates
├── locales/                        # Interface JSON translation catalogs (pt_br.json, en.json, es.json, fr.json, and ru.json)
├── addons/                         # 10 active official tabs + _template_addon.py
├── community_addons/               # Optional community library (enabled from the sidebar)
├── report_extensions/              # Pluggable scripts for the Consolidated Report
├── docs/                           # Guides (CRIANDO_ADDONS.md, CRIAR_ADDON_COM_IA.md) and translated READMEs (README.en/es/fr/ru.md)
├── tests/                          # pytest suite (contracts, headless, persistence, i18n, cores, parsers, and scripts)
├── .github/                        # CI workflow tests.yml and PULL_REQUEST_TEMPLATE.md
├── Preparar_LabSuite.bat / .ps1    # Full Windows setup script
├── Instalar_Suite.bat              # Lightweight Windows .venv installer
├── Iniciar_Suite.bat               # Background launcher (port 8501, suite.log, suite.pid)
├── Parar_Suite.bat                 # Safe shutdown for the local server
├── atualizar.bat                   # Updater via git pull --ff-only with conditional pip install
├── requirements.txt                # Runtime dependencies
├── requirements-dev.txt            # Development dependencies (requirements.txt + pytest>=7.0)
└── AGENTS.md                       # Architecture rules and contract for agents and contributors
```

**Cross-cutting architectural highlights:**

- **Session persistence (`core/upload_store.py`):** preserves uploads (caps of **50 MB/slot** and **150 MB global**, primitives only in `session_state`) and fixed parameters across tab switches.
- **EIS sharing (`core/eis_share.py`):** publishes and consumes spectra across `addon_eis_solartron.py`, `addon_zview_preditor.py`, `addon_eis_quantitativo.py`, and `addon_impedancia_solartron.py`.
- **Themes, languages, and preferences (`core/ui_theme.py`, `core/i18n.py`, `core/versao.py`):** the complete interface — shell, 10 official add-ons, shared helpers, and the community add-on — supports 5 languages (`Português (BR)`, `English`, `Español`, `Français`, `Русский`), selectable from the sidebar and persisted locally in `.lab_suite_prefs.json`; it also includes 4 themes (`Lab Dark`, `Preto Clássico`, `Lab Light`, and `🇧🇷 Brasil`), plot preferences, active community add-ons, and read-only Git update checks.
- **Batch integration (`core/lote.py`, `core/lote_tecnicas.py`):** any active official or community add-on participates in **Batch Processing** (**Processamento em Lote**) by exposing `get_batch_spec() -> TecnicaLote` without modifying `core/`.

</details>

<details>
<summary><strong>Technical Foundation and Implemented Methods</strong></summary>

- **Multi-dialect scientific parser (`core/parsers.py`):** safe decoding (`UTF-8`, `UTF-8-BOM`, `UTF-16 LE/BE`, `CP1252`/`Latin-1`), multi-line decimal vs. delimiter comma resolution, scientific notation (`1,23E-05` / `1.23E-05`), filtering of non-finite tokens (`OFLO`, `OVLD`, `NaN`, `Inf`), and normalization of `-0.0` to `+0.0`.
- **DC $I \times V$ Curves — Sensors and OPVs (`core/iv_core.py`):**
  - Linear fit in the ohmic regime $I = G \cdot V + b$, extracting $R = 1/G$, $R^2$, RMSE, and (with geometry) conductivity $\sigma = k_{\text{eff}} \cdot G$ and resistivity $\rho = 1/\sigma$, plus support for `LabWorks Log Data File` exports and saturation/compliance detection.
  - Differential conductance $dI/dV$ (with optional Savitzky–Golay smoothing), rectification ratio $|I(+V_0)/I(-V_0)|$, and forward/reverse hysteresis area and opening via trapezoidal integration.
  - Photovoltaic parameter extraction (OPVs under standard AM 1.5G irradiance of $100\ \text{mW/cm}^2$): $J_{\text{sc}}$, $V_{\text{oc}}$, MPP ($J_{\max}$, $V_{\max}$, $P_{\max}$), $FF$, $\eta$, $R_s$, and $R_{\text{sh}}$.
- **$I \times t$ Transient and Photoresponse (`core/it_core.py`, `addons/addon_it_transiente.py`):**
  - Active plateau detection using optional $V(t)$ to shield calculations from the final drop to $0\ \text{V}$ without deleting raw data.
  - Temporal stability $I(t)/I(t_0)$, cumulative variation, sensitivity $\Delta I/I_0$, $t_{90}$ and $t_{\text{rec}90}$ response/recovery times, linear drift (`A/s` and `%/min`), peak/valley detection (`scipy.signal.find_peaks`), and ON/OFF cycle analysis ($I_{\text{ON}}/I_{\text{OFF}}$, $\Delta I$, retention/decay, and CoV).
- **EIS, Lin-KK, CNLS, and Dielectrics (`core/eis_core.py`, `addons/addon_zview_preditor.py`, `addons/addon_impedancia_solartron.py`):**
  - Linear Kramers–Kronig causality validation (linearized Voigt circuit with Schönleber $\mu$ criterion selection).
  - Non-linear CNLS fitting (`scipy.optimize.least_squares`) with `modulus` ($1/\lvert Z\rvert$), `unitario` (unit), and `escala_max` ($1/\lvert Z\rvert_{\max}$) weights, Jacobian (SVD) standard errors, and reduced $\chi^2$ for `randles_c` ($R_s + R_1 \parallel C_1$), `randles_cpe` ($R_s + R_1 \parallel \text{CPE}_1$), and `two_arcs_cpe` ($R_s + R_1 \parallel \text{CPE}_1 + R_2 \parallel \text{CPE}_2$).
  - Hsu–Mansfeld effective capacitance $C_{\text{HM}} = Q^{1/n} R^{(1-n)/n}$, Brug effective capacitance $C_{\text{Brug}} = Q^{1/n} (R_s^{-1} + R^{-1})^{(n-1)/n}$, and characteristic relaxation frequency:

$$f_c = \frac{1}{2\pi (RQ)^{1/n}}$$

  - AIC/BIC model selection and `.z` export in `addon_zview_preditor.py`, plus admittance $Y = G + jB$, complex capacitance ($C'$, $C''$, $\tan\delta$), permittivity ($\varepsilon'$, $\varepsilon''$), and $\sigma_{\text{AC}}$ in `addon_impedancia_solartron.py`.
- **UV-Vis, Spano Model, and Tauc Plot (`core/uvvis_core.py`, `addons/addon_uvvis.py`):**
  - Spectral normalization (`pico` and `minmax`), $dA/d\lambda$ derivative with optional Savitzky–Golay smoothing and zero-crossings, saturation detection, and Beer–Lambert regression ($A = \varepsilon \ell c + b$ or forced through the origin).
  - Tauc plot $(\alpha h\nu)^{1/n}$ vs. $h\nu$ ($hc = 1239.841984\ \text{eV}\cdot\text{nm}$) with automatic/manual linear fitting and optional Makuła sub-gap baseline intersection.
  - Free-exciton bandwidth $W$ (meV) from the Spano H-aggregate model (Huang–Rhys factor $S = 1.0$):

$$\frac{A_{0\text{-}0}}{A_{0\text{-}1}} = \left(\frac{1 - 0.24\,W/E_p}{1 + 0.073\,W/E_p}\right)^2$$

- **Electrolyte-Gated Transistors / EGTs (`community_addons/addon_egt_transferencia.py`):** native multi-sheet `.xls` parsing from Keithley 4200 via `xlrd`, forward/reverse sweep segmentation, $I_{\text{on}}/I_{\text{off}}$, subthreshold swing $SS$, threshold voltage $V_{\text{th}}$ via linear extrapolation of $\sqrt{|I_{DS}|}$, saturation mobility ($\mu_{\text{sat}}$ and $\mu C_i$), $g_{m,\max}$ (with optional Savitzky–Golay smoothing), and hysteresis ($\Delta V_{\text{th}}$, CW/CCW direction).
- **OriginPro Plotting and Export (`core/estilo.py`, `core/presets_export.py`):** dimension presets (`Padrão Lab Suite`, `Artigo — Coluna Simples (8,5 cm)`, `Artigo — Coluna Dupla (17,8 cm)`, `Slide 16:9`), colorblind-safe palettes (`origin_classico`, `okabe_ito`, `tol_bright`, `tol_muted`, `grayscale_pub`), standalone legend, `PNG`/`PDF`/`SVG`/`TIFF` export, International / Brazilian Excel CSV (`;` and `,`, `utf-8-sig`), and in-memory `.zip` archives (`PacoteExportacaoZip`).

</details>

<details>
<summary><strong>Development, Testing, and Contributing</strong></summary>

Install the development dependencies ([`requirements-dev.txt`](../requirements-dev.txt)) and run the test suite:

```bat
:: Windows (CMD)
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest tests -q

:: Targeted tests
.venv\Scripts\python.exe -m pytest tests/test_addon_contract.py -q
.venv\Scripts\python.exe -m pytest tests/test_headless_core.py -q
```

On Linux / macOS:

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest tests -q
```

The CI workflow [`.github/workflows/tests.yml`](../.github/workflows/tests.yml) runs `pytest tests -v` on Python 3.12 (`MPLBACKEND=Agg`) on every `push` and `pull_request` to the `main` branch.

> **Note — Automated contract checks:** [`tests/test_addon_contract.py`](../tests/test_addon_contract.py) validates via AST the presence of `TITLE`, `ICON`, `ORDER`, and `render(cfg_plot)` and forbids `st.sidebar` inside `addons/` and `community_addons/`. Meanwhile, [`tests/test_headless_core.py`](../tests/test_headless_core.py) ensures that pure `core/` modules import cleanly without `streamlit` and without cross-module private imports.

**How to contribute:**

- **New add-on:** copy [`addons/_template_addon.py`](../addons/_template_addon.py) and consult [`docs/CRIANDO_ADDONS.md`](CRIANDO_ADDONS.md), [`docs/CRIAR_ADDON_COM_IA.md`](CRIAR_ADDON_COM_IA.md), and [`AGENTS.md`](../AGENTS.md).
- **Git workflow:** do not commit directly to `main`. New public add-ons must be submitted on a separate branch via Pull Request inside `community_addons/` (updating [`community_addons/README.md`](../community_addons/README.md) and the checklist in [`.github/PULL_REQUEST_TEMPLATE.md`](../.github/PULL_REQUEST_TEMPLATE.md)).
- **New report extension:** duplicate and adapt [`report_extensions/exemplo_extensao_pesquisa.py`](../report_extensions/exemplo_extensao_pesquisa.py).

</details>

---

## Credits and Authorship

- **Lead author:** [MKDV13](https://github.com/MKDV13) (`matheus.kennedy@unesp.br`) — repository [`MKDV13/lab-suite`](https://github.com/MKDV13/lab-suite).
- **Community contribution:** [@oOmoringa](https://github.com/oOmoringa) — optional module [`community_addons/addon_egt_transferencia.py`](../community_addons/addon_egt_transferencia.py).
