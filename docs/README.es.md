<div align="center">

<h1>⚡ Suite Analítica Modular (<code>lab-suite</code>)</h1>

<p>
  <strong>Aplicación web local en Streamlit para lectura multidialecto, análisis científico cuantitativo, graficación con estándar OriginPro y exportación de datos experimentales en Ciencia de Materiales.</strong>
</p>

<p>
  <a href="../Preparar_LabSuite.ps1"><img src="https://img.shields.io/badge/Python-3.10%2B%20(CI%203.12)-3776AB?logo=python&logoColor=white" alt="Python 3.10+ (CI 3.12)" /></a>
  <a href="../requirements.txt"><img src="https://img.shields.io/badge/Streamlit-%3E%3D1.37-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit >=1.37" /></a>
  <a href="../requirements.txt"><img src="https://img.shields.io/badge/Stack-NumPy%20%C2%B7%20Pandas%20%C2%B7%20SciPy%20%C2%B7%20Matplotlib%20%C2%B7%20xlrd-06B6D4" alt="Stack NumPy, Pandas, SciPy, Matplotlib, xlrd" /></a>
  <a href="https://github.com/MKDV13/lab-suite/actions/workflows/tests.yml"><img src="https://github.com/MKDV13/lab-suite/actions/workflows/tests.yml/badge.svg" alt="Pruebas Automatizadas (pytest)" /></a>
</p>

<p>
  <a href="../README.md">🇧🇷 Português</a> ·
  <a href="README.en.md">🇺🇸 English</a> ·
  🇪🇸 <strong>Español</strong> ·
  <a href="README.fr.md">🇫🇷 Français</a> ·
  <a href="README.ru.md">🇷🇺 Русский</a>
</p>

<p>
  <a href="#visión-general">Visión General</a> ·
  <a href="#mapa-de-módulos-y-funcionalidades">Mapa de Módulos</a> ·
  <a href="#instalación-e-inicio-rápido">Instalación e Inicio Rápido</a> ·
  <a href="#documentación-técnica-y-desarrollo">Documentación Técnica</a> ·
  <a href="#créditos-y-autoría">Créditos</a>
</p>

</div>

---

## Visión General

**`lab-suite`** centraliza el procesamiento de curvas eléctricas ($I \times V$, $I \times t$), espectros de impedancia electroquímica/dieléctrica (EIS) y absorción óptica (UV-Vis) directamente en el navegador (`http://localhost:8501`), sin requerir scripts manuales para cada archivo experimental.

**Flujo práctico de uso:**

1. Inicia la aplicación localmente y elige el tema, el idioma de la interfaz y las preferencias globales de gráficos en la barra lateral.
2. Carga archivos exportados por instrumentos como **Keithley**, **Solartron / SMaRT / ZPlot** o **Cary 100 WinUV** (además de hojas CSV/TXT/TSV/DAT/XLS/XLSX) directamente dentro de la pestaña de la técnica.
3. Analiza y ajusta curvas en pestañas aisladas (`@st.fragment`) con navegación *lazy*, conservando cargas, parámetros fijos (geometría, constantes físicas, `OpcoesParser`) y modo de trabajo al cambiar de pestaña.
4. Al trabajar con impedancia, comparte espectros opcionalmente entre los 4 módulos EIS sin volver a cargarlos.
5. Consolida métricas entre técnicas en el **Informe Consolidado** (**Relatório Consolidado**), ejecuta análisis masivos en el **Procesamiento por Lotes** (**Processamento em Lote**) o combina figuras capturadas (`➕ Painel`) en el **Ensamblador de Paneles** (**Montador de Painéis**).
6. Exporta tablas CSV (formato Internacional o Excel BR), figuras (`PNG`, `PDF`, `SVG`, `TIFF`, incluida leyenda aislada) y paquetes `.zip` generados en memoria.

> [!IMPORTANT]
> **Arquitectura en dos capas:** la **Capa 1** (`core/*_core.py`, `core/i18n.py`, `core/parsers.py`, `core/estilo.py`, `core/presets_export.py`, `core/lote.py`, `core/upload_store.py` y funciones `get_batch_spec()`) es 100% *headless* (cero llamadas `st.*`, verificable directamente con `pytest`). La **Capa 2** (`app.py`, `addons/`, `community_addons/`) se encarga únicamente de la interfaz, nunca usa rutas locales fijas, prohíbe `st.sidebar` dentro de los add-ons y almacena solo primitivos, `bytes` o `DataFrame` en `st.session_state`.

---

## Mapa de Módulos y Funcionalidades

### Pestañas Oficiales (`addons/`)

Cargadas dinámicamente por [`app.py`](../app.py), ordenadas por `ORDER` y administrables desde la barra lateral en **Instalar / Gerenciar Add-ons** (Instalar / Administrar Add-ons):

| Módulo | Técnica / Finalidad | Lote (`get_batch_spec`) | `ORDER` |
| :--- | :--- | :---: | :---: |
| [`addons/addon_iv_dc.py`](../addons/addon_iv_dc.py) | **Curvas I × V DC (Universal / Keithley)** — alternancia entre **Modo 1 — Sensores** (régimen óhmico, semilog/rectificación, histéresis, conductancia diferencial $dI/dV$, residuo lineal y $J \times V$) y **Modo 2 — Celdas Fotovoltaicas / OPVs** ($J_{\text{sc}}$, $V_{\text{oc}}$, $FF$, $\eta$, MPP, $R_s$, $R_{\text{sh}}$, gráficos $J \times V$, $P \times V$ y $\log\lvert J\rvert \times V$, aceptando $I$ o $J$). | Sí | 10 |
| [`addons/addon_it_transiente.py`](../addons/addon_it_transiente.py) | **Sensado Transitorio I × t (Ciclos)** — alternancia entre **Modo 1 — Sensores** (deriva de línea base, sensibilidad $\Delta I/I_0$, $t_{90}$, $t_{\text{rec}90}$, estabilidad y dinámica temporal) y **Modo 2 — Fotorrespuesta / Luz (AM 1,5G)** (ciclos ON/OFF, razón $I_{\text{ON}}/I_{\text{OFF}}$, fotocorriente $\Delta I$, tiempos de subida/bajada y comparación multimuestra). | Sí | 20 |
| [`addons/addon_eis_solartron.py`](../addons/addon_eis_solartron.py) | **Gráficos EIS (Bode & Nyquist)** — superposición de espectros Solartron, control de series/presets, compartición opcional de espectros EIS e integración con el predictor ZView. | Sí | 30 |
| [`addons/addon_zview_preditor.py`](../addons/addon_zview_preditor.py) | **Predictor de Circuito ZView** — validación Kramers–Kronig (Lin-KK), selección AIC/BIC, sugerencia de circuito equivalente, exportación `.z`, control de series/presets y compartición EIS. | Sí | 40 |
| [`addons/addon_uvvis.py`](../addons/addon_uvvis.py) | **Espectroscopía UV-Vis & Tauc** — lectura Cary WinUV/CSV, normalización espectral, razón vibrónica y modelo de Spano ($W$), Gráfico de Tauc ($E_g$, clásico y Makuła), derivada $dA/d\lambda$, Beer–Lambert y control de series/presets. | Sí | 50 |
| [`addons/addon_eis_quantitativo.py`](../addons/addon_eis_quantitativo.py) | **EIS Cuantitativo (EEC & KK)** — validación Lin-KK, ajuste CNLS (`randles_c`, `randles_cpe`, `two_arcs_cpe`), capacitancias efectivas (Hsu–Mansfeld y Brug), compartición EIS y exportación `.zip`. | Sí | 60 |
| [`addons/addon_impedancia_solartron.py`](../addons/addon_impedancia_solartron.py) | **Impedancia y Capacitancia (Solartron)** — $Z'$, $Z''$, $\lvert Z\rvert$, fase, admitancia ($Y$, $\sigma_{\text{AC}}$), capacitancia compleja ($C'$, $C''$, $\tan\delta$), normalización geométrica ($\varepsilon'$, $\varepsilon''$, $C'/A$, $Z \cdot A$), métricas de relajación y compartición EIS. | Sí | 80 |
| [`addons/addon_lote_amostras.py`](../addons/addon_lote_amostras.py) | **Procesamiento por Lotes (Processamento em Lote)** — descubrimiento dinámico de técnicas mediante `get_batch_spec()` en los add-ons activos (oficiales y comunitarios), agrupación por muestra canónica, gráficos conjuntos y exportación `.zip`. | — | 980 |
| [`addons/addon_relatorio_consolidado.py`](../addons/addon_relatorio_consolidado.py) | **Informe Consolidado (Relatório Consolidado)** — tabla única que cruza métricas entre técnicas, importación/exportación de sesión JSON y ejecución de extensiones de [`report_extensions/`](../report_extensions/). | — | 990 |
| [`addons/addon_montador_paineis.py`](../addons/addon_montador_paineis.py) | **Ensamblador de Paneles (Montador de Painéis)** — composición de figuras capturadas en la sesión (`➕ Painel`) e imágenes subidas en cuadrículas configurables con etiquetas de subfigura y exportación en alta resolución/vectorial. | — | 995 |

### Comunidad, Extensiones de Informe y Utilidades

| Archivo / Recurso | Tipo | Finalidad / Comando |
| :--- | :--- | :--- |
| [`community_addons/addon_egt_transferencia.py`](../community_addons/addon_egt_transferencia.py) | Add-on comunitario (`ORDER = 70`, lote: Sí) | **Transferencia (EGTs)** — lectura nativa de archivos `.xls` del Keithley 4200 (mediante `xlrd`), gráficos Double-Y con leyenda aislada, segmentación Ida/Vuelta, histéresis, $I_{\text{on}}/I_{\text{off}}$, $SS$, $V_{\text{th}}$, $\mu_{\text{sat}}$, $\mu C_i$ y $g_{m,\max}$. Activable desde la barra lateral en **🌐 Biblioteca da Comunidade** (Biblioteca de la Comunidad; no se carga automáticamente). |
| [`report_extensions/metricas_opv_fotoresposta.py`](../report_extensions/metricas_opv_fotoresposta.py) | Extensión de informe (`ORDER = 20`) | Calcula métricas derivadas y cruzadas entre OPV (`I × V` Modo 2) y Fotorrespuesta (`I × t` Modo 2) dentro del Informe Consolidado. |
| [`report_extensions/exemplo_extensao_pesquisa.py`](../report_extensions/exemplo_extensao_pesquisa.py) | Plantilla de extensión (`ORDER = 10`) | Archivo base listo para duplicar y adaptar nuevos cálculos derivados sobre `df_consolidado`. |
| [`app.py`](../app.py) | Punto de entrada CLI / Web | Cargador dinámico y servidor Streamlit (`streamlit run app.py`). |
| [`Preparar_LabSuite.bat`](../Preparar_LabSuite.bat) + [`Preparar_LabSuite.ps1`](../Preparar_LabSuite.ps1) | Instalador Windows | Comprueba Git y Python 3.10+, clona/actualiza vía Git (con respaldo en migraciones de `.zip`), crea `.venv`, instala `requirements.txt` y crea accesos directos con iconos de [`assets/icons/`](../assets/icons/). |
| [`Instalar_Suite.bat`](../Instalar_Suite.bat) | Instalador ligero Windows | Crea `.venv` e instala [`requirements.txt`](../requirements.txt) sin crear accesos directos en el Escritorio. |
| [`Iniciar_Suite.bat`](../Iniciar_Suite.bat) | Lanzador Windows | Verifica `requirements.txt`, inicia Streamlit en el puerto `8501` registrando `suite.log`/`suite.pid` y lo abre en ventana de aplicación (Chrome/Edge) o navegador predeterminado. |
| [`Parar_Suite.bat`](../Parar_Suite.bat) | Detención Windows | Cierra de forma segura únicamente el proceso de la suite registrado en `suite.pid` (o validado en el puerto `8501`). |
| [`atualizar.bat`](../atualizar.bat) | Actualizador Windows | Detiene cualquier instancia activa vía `suite.pid`, ejecuta `git pull --ff-only` y corre `pip install -r requirements.txt` si hubo cambios. |

---

## Instalación e Inicio Rápido

### Windows (CMD)

```bat
git clone https://github.com/MKDV13/lab-suite.git
cd lab-suite
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Tras iniciar, la interfaz se abre en `http://localhost:8501`.

> [!TIP]
> **Accesos directos automatizados en Windows:** haz doble clic en [`Preparar_LabSuite.bat`](../Preparar_LabSuite.bat) (manteniendo [`Preparar_LabSuite.ps1`](../Preparar_LabSuite.ps1) en la misma carpeta) para configurar Git/Python 3.10+, `.venv` y dependencias, y crear los accesos directos **Lab Suite**, **Parar Lab Suite** y **Atualizar Lab Suite** en el Escritorio. Si prefieres solo crear `.venv` sin accesos directos, usa [`Instalar_Suite.bat`](../Instalar_Suite.bat).

### Linux / macOS

Los scripts `.bat` y `.ps1` son exclusivos para Windows. En Linux o macOS:

```bash
git clone https://github.com/MKDV13/lab-suite.git
cd lab-suite
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

### Ejemplos Prácticos de Uso

**1. Ejecución de la interfaz web desde la terminal (Windows CMD):**

```bat
.venv\Scripts\python.exe -m streamlit run app.py
```

**2. API Python *headless* — lectura y ajuste óhmico $I \times V$ ([`core/iv_core.py`](../core/iv_core.py)):**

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

**3. API Python *headless* — validación Lin-KK y ajuste EEC ([`core/eis_core.py`](../core/eis_core.py)):**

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

## Documentación Técnica y Desarrollo

<details>
<summary><strong>Arquitectura y Estructura del Repositorio</strong></summary>

```text
lab-suite/
├── app.py                          # Cargador dinámico, navegación lazy (@st.fragment), barra lateral global y temas
├── .streamlit/config.toml          # Tema base de Streamlit y telemetría desactivada
├── assets/icons/                   # Iconos (.ico) de la app y de los accesos directos en Windows
├── core/                           # Motor compartido (Capa 1 headless + utilidades de UI):
│   ├── addon_utils.py              #   Estado aislado (namespace_estado), lectura tabular flexible, metadatos y ZIP
│   ├── eis_core.py                 #   Núcleo puro de EIS (Lin-KK, CNLS, capacitancia efectiva y figuras)
│   ├── eis_share.py                #   Compartición opcional de espectros entre los 4 módulos EIS
│   ├── estilo.py                   #   Motor puro/headless de estilo OriginPro, formato numérico y leyendas
│   ├── i18n.py                     #   Catálogo headless de traducción de la interfaz para PT-BR, EN, ES, FR y RU
│   ├── it_core.py                  #   Núcleo puro de I × t (estabilidad, dinámica temporal y fotorrespuesta ON/OFF)
│   ├── iv_core.py                  #   Núcleo puro de I × V DC (Sensores y OPVs)
│   ├── lote.py                     #   Motor puro del Procesamiento por Lotes por muestra canónica
│   ├── lote_tecnicas.py            #   Fachada de descubrimiento dinámico vía get_batch_spec()
│   ├── parsers.py                  #   Detector multidialecto (Keithley, Solartron, Cary WinUV y tablas)
│   ├── plotting.py                 #   Botones de descarga CSV/figura, reexportación de estilo y galería de Paneles
│   ├── presets_export.py           #   Presets de revistas, paletas accesibles y PacoteExportacaoZip
│   ├── resultados.py               #   Registro consolidado de métricas entre pestañas
│   ├── ui.py                       #   Componentes reutilizables de UI y control de series con presets
│   ├── ui_theme.py                 #   4 temas intercambiables y persistencia local (.lab_suite_prefs.json)
│   ├── upload_store.py             #   Persistencia headless de cargas y parámetros fijos entre pestañas
│   ├── uvvis_core.py               #   Núcleo puro de UV-Vis (normalización, derivada dA/dλ y Beer–Lambert)
│   └── versao.py                   #   Consulta de solo lectura de versión local y actualizaciones Git
├── locales/                        # Catálogos JSON de traducción de la interfaz (pt_br.json, en.json, es.json, fr.json y ru.json)
├── addons/                         # 10 pestañas oficiales activas + _template_addon.py
├── community_addons/               # Biblioteca opcional de la comunidad (activable desde la barra lateral)
├── report_extensions/              # Scripts acoplables al Informe Consolidado
├── docs/                           # Guías (CRIANDO_ADDONS.md, CRIAR_ADDON_COM_IA.md) y READMEs traducidos (README.en/es/fr/ru.md)
├── tests/                          # Suite pytest (contratos, headless, persistencia, i18n, núcleos, parsers y scripts)
├── .github/                        # Workflow tests.yml y PULL_REQUEST_TEMPLATE.md
├── Preparar_LabSuite.bat / .ps1    # Preparador completo para Windows
├── Instalar_Suite.bat              # Instalador ligero del .venv en Windows
├── Iniciar_Suite.bat               # Lanzador en segundo plano (puerto 8501, suite.log, suite.pid)
├── Parar_Suite.bat                 # Cierre seguro del servidor local
├── atualizar.bat                   # Actualización vía git pull --ff-only con pip condicional
├── requirements.txt                # Dependencias de ejecución
├── requirements-dev.txt            # Dependencias de desarrollo (requirements.txt + pytest>=7.0)
└── AGENTS.md                       # Reglas de arquitectura y contrato para agentes y contribuidores
```

**Aspectos transversales destacados de la arquitectura:**

- **Persistencia en sesión (`core/upload_store.py`):** conserva cargas (límite de **50 MB/ranura** y **150 MB globales**, únicamente primitivos en `session_state`) y parámetros fijos al cambiar de pestaña.
- **Compartición EIS (`core/eis_share.py`):** permite publicar y consumir espectros entre `addon_eis_solartron.py`, `addon_zview_preditor.py`, `addon_eis_quantitativo.py` y `addon_impedancia_solartron.py`.
- **Temas, idiomas y preferencias (`core/ui_theme.py`, `core/i18n.py`, `core/versao.py`):** la interfaz completa —shell, 10 add-ons oficiales, helpers compartidos y add-on comunitario— admite 5 idiomas (`Português (BR)`, `English`, `Español`, `Français`, `Русский`), seleccionables desde la barra lateral y guardados localmente en `.lab_suite_prefs.json`; también incluye 4 temas (`Lab Dark`, `Preto Clássico`, `Lab Light` y `🇧🇷 Brasil`), preferencias gráficas, add-ons comunitarios activos y verificación de solo lectura de actualizaciones Git.
- **Integración en lotes (`core/lote.py`, `core/lote_tecnicas.py`):** cualquier add-on oficial o comunitario activo participa del **Procesamiento por Lotes** (**Processamento em Lote**) exponiendo `get_batch_spec() -> TecnicaLote` sin alterar `core/`.

</details>

<details>
<summary><strong>Fundamentación Técnica y Métodos Implementados</strong></summary>

- **Parser científico multidialecto (`core/parsers.py`):** decodificación segura (`UTF-8`, `UTF-8-BOM`, `UTF-16 LE/BE`, `CP1252`/`Latin-1`), resolución de coma decimal frente a delimitador en múltiples líneas, notación científica (`1,23E-05` / `1.23E-05`), filtrado de tokens no finitos (`OFLO`, `OVLD`, `NaN`, `Inf`) y normalización de `-0.0` a `+0.0`.
- **Curvas $I \times V$ DC — Sensores y OPVs (`core/iv_core.py`):**
  - Ajuste lineal en el régimen óhmico $I = G \cdot V + b$, extrayendo $R = 1/G$, $R^2$, RMSE y (con geometría) conductividad $\sigma = k_{\text{eff}} \cdot G$ y resistividad $\rho = 1/\sigma$, además de soporte para archivos `LabWorks Log Data File` y detección de saturación/compliance.
  - Conductancia diferencial $dI/dV$ (con suavizado Savitzky–Golay opcional), razón de rectificación $|I(+V_0)/I(-V_0)|$ y área/apertura de histéresis Ida/Vuelta mediante integración trapezoidal.
  - Extracción de parámetros fotovoltaicos (OPVs bajo irradiancia estándar AM 1,5G de $100\ \text{mW/cm}^2$): $J_{\text{sc}}$, $V_{\text{oc}}$, MPP ($J_{\max}$, $V_{\max}$, $P_{\max}$), $FF$, $\eta$, $R_s$ y $R_{\text{sh}}$.
- **Transiente $I \times t$ y Fotorrespuesta (`core/it_core.py`, `addons/addon_it_transiente.py`):**
  - Detección de meseta activa usando $V(t)$ opcional para proteger los cálculos frente a la caída final a $0\ \text{V}$ sin eliminar datos brutos.
  - Estabilidad temporal $I(t)/I(t_0)$, variación acumulada, sensibilidad $\Delta I/I_0$, tiempos $t_{90}$ y $t_{\text{rec}90}$, deriva lineal (`A/s` y `%/min`), detección de picos/valles (`scipy.signal.find_peaks`) y análisis de ciclos ON/OFF ($I_{\text{ON}}/I_{\text{OFF}}$, $\Delta I$, retención/decaimiento y CoV).
- **EIS, Lin-KK, CNLS y Dieléctrica (`core/eis_core.py`, `addons/addon_zview_preditor.py`, `addons/addon_impedancia_solartron.py`):**
  - Validación causal lineal de Kramers–Kronig (circuito Voigt linealizado con selección por el criterio $\mu$ de Schönleber).
  - Ajuste no lineal CNLS (`scipy.optimize.least_squares`) con ponderaciones `modulus` ($1/\lvert Z\rvert$), `unitario` y `escala_max` ($1/\lvert Z\rvert_{\max}$), error estándar mediante matriz Jacobiana (SVD) y $\chi^2$ reducido para `randles_c` ($R_s + R_1 \parallel C_1$), `randles_cpe` ($R_s + R_1 \parallel \text{CPE}_1$) y `two_arcs_cpe` ($R_s + R_1 \parallel \text{CPE}_1 + R_2 \parallel \text{CPE}_2$).
  - Capacitancia efectiva de Hsu–Mansfeld $C_{\text{HM}} = Q^{1/n} R^{(1-n)/n}$, de Brug $C_{\text{Brug}} = Q^{1/n} (R_s^{-1} + R^{-1})^{(n-1)/n}$ y frecuencia característica de relajación:

$$f_c = \frac{1}{2\pi (RQ)^{1/n}}$$

  - Selección AIC/BIC y exportación `.z` en `addon_zview_preditor.py`, además de admitancia $Y = G + jB$, capacitancia compleja ($C'$, $C''$, $\tan\delta$), permitividad ($\varepsilon'$, $\varepsilon''$) y $\sigma_{\text{AC}}$ en `addon_impedancia_solartron.py`.
- **UV-Vis, Modelo de Spano y Tauc (`core/uvvis_core.py`, `addons/addon_uvvis.py`):**
  - Normalización espectral (`pico` y `minmax`), derivada $dA/d\lambda$ con Savitzky–Golay opcional y cruces por cero, detección de saturación y regresión de Beer–Lambert ($A = \varepsilon \ell c + b$ o forzada por el origen).
  - Gráfico de Tauc $(\alpha h\nu)^{1/n}$ vs. $h\nu$ ($hc = 1239{,}841984\ \text{eV}\cdot\text{nm}$) con ajuste lineal automático/manual y opción de intersección con línea base sub-gap de Makuła.
  - Ancho de banda de excitones libres $W$ (meV) según el modelo de agregados H de Spano (factor de Huang–Rhys $S = 1{,}0$):

$$\frac{A_{0\text{-}0}}{A_{0\text{-}1}} = \left(\frac{1 - 0{,}24\,W/E_p}{1 + 0{,}073\,W/E_p}\right)^2$$

- **Transistores EGTs (`community_addons/addon_egt_transferencia.py`):** lectura nativa `.xls` multihoja del Keithley 4200 vía `xlrd`, segmentación Ida/Vuelta, $I_{\text{on}}/I_{\text{off}}$, pendiente subumbral $SS$, $V_{\text{th}}$ por extrapolación lineal de $\sqrt{|I_{DS}|}$, movilidad de saturación ($\mu_{\text{sat}}$ y $\mu C_i$), $g_{m,\max}$ (con Savitzky–Golay opcional) e histéresis ($\Delta V_{\text{th}}$, sentido CW/CCW).
- **Graficación OriginPro y Exportación (`core/estilo.py`, `core/presets_export.py`):** presets de dimensiones (`Padrão Lab Suite`, `Artigo — Coluna Simples (8,5 cm)`, `Artigo — Coluna Dupla (17,8 cm)`, `Slide 16:9`), paletas accesibles (`origin_classico`, `okabe_ito`, `tol_bright`, `tol_muted`, `grayscale_pub`), leyenda aislada, exportación `PNG`/`PDF`/`SVG`/`TIFF`, CSV Internacional / Excel BR (`;` y `,`, `utf-8-sig`) y `.zip` en memoria (`PacoteExportacaoZip`).

</details>

<details>
<summary><strong>Desarrollo, Pruebas y Contribución</strong></summary>

Instala las dependencias de desarrollo ([`requirements-dev.txt`](../requirements-dev.txt)) y ejecuta la suite de pruebas:

```bat
:: Windows (CMD)
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest tests -q

:: Pruebas específicas
.venv\Scripts\python.exe -m pytest tests/test_addon_contract.py -q
.venv\Scripts\python.exe -m pytest tests/test_headless_core.py -q
```

En Linux / macOS:

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest tests -q
```

El flujo de CI [`.github/workflows/tests.yml`](../.github/workflows/tests.yml) ejecuta `pytest tests -v` en Python 3.12 (`MPLBACKEND=Agg`) en cada `push` y `pull_request` hacia la rama `main`.

> **Nota — Verificaciones automáticas de contrato:** [`tests/test_addon_contract.py`](../tests/test_addon_contract.py) valida mediante AST la presencia de `TITLE`, `ICON`, `ORDER` y `render(cfg_plot)` y bloquea `st.sidebar` en `addons/` y `community_addons/`. Por su parte, [`tests/test_headless_core.py`](../tests/test_headless_core.py) garantiza que los módulos puros de `core/` se importen sin `streamlit` y sin importaciones privadas cruzadas.

**Cómo contribuir:**

- **Nuevo add-on:** copia [`addons/_template_addon.py`](../addons/_template_addon.py) y consulta [`docs/CRIANDO_ADDONS.md`](CRIANDO_ADDONS.md), [`docs/CRIAR_ADDON_COM_IA.md`](CRIAR_ADDON_COM_IA.md) y [`AGENTS.md`](../AGENTS.md).
- **Flujo Git:** no hagas commits directos en `main`. Los nuevos add-ons públicos deben entrar mediante una rama separada y Pull Request dentro de `community_addons/` (actualizando [`community_addons/README.md`](../community_addons/README.md) y la lista de verificación en [`.github/PULL_REQUEST_TEMPLATE.md`](../.github/PULL_REQUEST_TEMPLATE.md)).
- **Nueva extensión de informe:** duplica y adapta [`report_extensions/exemplo_extensao_pesquisa.py`](../report_extensions/exemplo_extensao_pesquisa.py).

</details>

---

## Créditos y Autoría

- **Autor principal:** [MKDV13](https://github.com/MKDV13) (`matheus.kennedy@unesp.br`) — repositorio [`MKDV13/lab-suite`](https://github.com/MKDV13/lab-suite).
- **Contribución comunitaria:** [@oOmoringa](https://github.com/oOmoringa) — módulo opcional [`community_addons/addon_egt_transferencia.py`](../community_addons/addon_egt_transferencia.py).
