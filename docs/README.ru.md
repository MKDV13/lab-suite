<div align="center">

<h1>⚡ Модульный аналитический комплекс (<code>lab-suite</code>)</h1>

<p>
  <strong>Локальное веб-приложение на Streamlit для мультидиалектного чтения файлов, количественного научного анализа, построения графиков в стандарте OriginPro и экспорта экспериментальных данных в материаловедении.</strong>
</p>

<p>
  <a href="../Preparar_LabSuite.ps1"><img src="https://img.shields.io/badge/Python-3.10%2B%20(CI%203.12)-3776AB?logo=python&logoColor=white" alt="Python 3.10+ (CI 3.12)" /></a>
  <a href="../requirements.txt"><img src="https://img.shields.io/badge/Streamlit-%3E%3D1.37-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit >=1.37" /></a>
  <a href="../requirements.txt"><img src="https://img.shields.io/badge/Stack-NumPy%20%C2%B7%20Pandas%20%C2%B7%20SciPy%20%C2%B7%20Matplotlib%20%C2%B7%20xlrd-06B6D4" alt="Stack NumPy, Pandas, SciPy, Matplotlib, xlrd" /></a>
  <a href="https://github.com/MKDV13/lab-suite/actions/workflows/tests.yml"><img src="https://github.com/MKDV13/lab-suite/actions/workflows/tests.yml/badge.svg" alt="Автоматические тесты (pytest)" /></a>
</p>

<p>
  <a href="../README.md">🇧🇷 Português</a> ·
  <a href="README.en.md">🇺🇸 English</a> ·
  <a href="README.es.md">🇪🇸 Español</a> ·
  <a href="README.fr.md">🇫🇷 Français</a> ·
  🇷🇺 <strong>Русский</strong>
</p>

<p>
  <a href="#обзор">Обзор</a> ·
  <a href="#карта-модулей-и-возможностей">Карта модулей</a> ·
  <a href="#установка-и-быстрый-старт">Установка и быстрый старт</a> ·
  <a href="#техническая-документация-и-разработка">Техническая документация</a> ·
  <a href="#авторы-и-благодарности">Авторы</a>
</p>

</div>

---

## Обзор

**`lab-suite`** объединяет обработку вольт-амперных характеристик ($I \times V$), временны́х зависимостей ($I \times t$), спектров электрохимической/диэлектрической импедансной спектроскопии (EIS) и оптического поглощения (UV-Vis) прямо в браузере (`http://localhost:8501`), избавляя от необходимости писать ручные скрипты для каждого экспериментального файла.

**Практический рабочий процесс:**

1. Запустите приложение локально и выберите тему, язык интерфейса и глобальные параметры графиков на боковой панели.
2. Загрузите файлы, экспортированные приборами **Keithley**, **Solartron / SMaRT / ZPlot** или **Cary 100 WinUV** (а также таблицы CSV/TXT/TSV/DAT/XLS/XLSX), непосредственно во вкладке нужной методики.
3. Анализируйте и аппроксимируйте кривые в изолированных вкладках (`@st.fragment`) с *lazy*-навигацией; загруженные файлы, фиксированные параметры (геометрия, физические константы, `OpcoesParser`) и рабочий режим сохраняются при переключении вкладок.
4. При работе с импедансом при необходимости обменивайтесь спектрами между 4 модулями EIS без повторной загрузки.
5. Сводите метрики разных методик в **Сводном отчёте** (**Relatório Consolidado**), запускайте массовый анализ в **Пакетной обработке** (**Processamento em Lote**) или объединяйте захваченные графики (`➕ Painel`) в **Компоновщике панелей** (**Montador de Painéis**).
6. Экспортируйте таблицы CSV (международный формат или Excel BR), графики (`PNG`, `PDF`, `SVG`, `TIFF`, включая отдельную легенду) и архивы `.zip`, формируемые в памяти.

> [!IMPORTANT]
> **Двухслойная архитектура:** **Слой 1** (`core/*_core.py`, `core/i18n.py`, `core/parsers.py`, `core/estilo.py`, `core/presets_export.py`, `core/lote.py`, `core/upload_store.py` и функции `get_batch_spec()`) полностью *headless* (ни одного вызова `st.*`, напрямую тестируется через `pytest`). **Слой 2** (`app.py`, `addons/`, `community_addons/`) отвечает только за интерфейс, никогда не использует жёстко заданные локальные пути, запрещает `st.sidebar` внутри расширений и хранит в `st.session_state` только примитивы, `bytes` или `DataFrame`.

---

## Карта модулей и возможностей

### Официальные вкладки (`addons/`)

Динамически загружаются через [`app.py`](../app.py), сортируются по `ORDER` и управляются с боковой панели в разделе **Instalar / Gerenciar Add-ons** (Установить / Управлять модулями):

| Модуль | Методика / Назначение | Пакет (`get_batch_spec`) | `ORDER` |
| :--- | :--- | :---: | :---: |
| [`addons/addon_iv_dc.py`](../addons/addon_iv_dc.py) | **Вольт-амперные характеристики I × V DC (Universal / Keithley)** — переключение между **Режимом 1 — Датчики** (омический режим, полулогарифмический масштаб/выпрямление, гистерезис, дифференциальная проводимость $dI/dV$, линейный остаток и $J \times V$) и **Режимом 2 — Фотоэлектрические элементы / OPV** ($J_{\text{sc}}$, $V_{\text{oc}}$, $FF$, $\eta$, MPP, $R_s$, $R_{\text{sh}}$, графики $J \times V$, $P \times V$ и $\log\lvert J\rvert \times V$, поддержка $I$ или $J$). | Да | 10 |
| [`addons/addon_it_transiente.py`](../addons/addon_it_transiente.py) | **Временны́е измерения I × t (циклы)** — переключение между **Режимом 1 — Датчики** (дрейф базовой линии, чувствительность $\Delta I/I_0$, $t_{90}$, $t_{\text{rec}90}$, стабильность и временна́я динамика) и **Режимом 2 — Фотоотклик / Свет (AM 1,5G)** (циклы ON/OFF, отношение $I_{\text{ON}}/I_{\text{OFF}}$, фототок $\Delta I$, времена нарастания/спада и сравнение нескольких образцов). | Да | 20 |
| [`addons/addon_eis_solartron.py`](../addons/addon_eis_solartron.py) | **Графики EIS (Боде и Найквист)** — наложение спектров Solartron, управление сериями/пресетами, опциональный обмен спектрами EIS и интеграция с предиктором ZView. | Да | 30 |
| [`addons/addon_zview_preditor.py`](../addons/addon_zview_preditor.py) | **Предиктор эквивалентной схемы ZView** — проверка Крамерса–Кронига (Lin-KK), отбор моделей по AIC/BIC, подбор эквивалентной схемы, экспорт `.z`, управление сериями/пресетами и обмен EIS. | Да | 40 |
| [`addons/addon_uvvis.py`](../addons/addon_uvvis.py) | **Спектроскопия UV-Vis и Тауц** — чтение Cary WinUV/CSV, спектральная нормировка, вибронное отношение и модель Спано ($W$), график Тауца ($E_g$, классический и Макулы), производная $dA/d\lambda$, закон Бера–Ламберта и управление сериями/пресетами. | Да | 50 |
| [`addons/addon_eis_quantitativo.py`](../addons/addon_eis_quantitativo.py) | **Количественная EIS (EEC и KK)** — валидация Lin-KK, CNLS-аппроксимация (`randles_c`, `randles_cpe`, `two_arcs_cpe`), эффективные ёмкости (Хсу–Мансфельда и Бруга), обмен EIS и экспорт `.zip`. | Да | 60 |
| [`addons/addon_impedancia_solartron.py`](../addons/addon_impedancia_solartron.py) | **Импеданс и ёмкость (Solartron)** — $Z'$, $Z''$, $\lvert Z\rvert$, фаза, адмиттанс ($Y$, $\sigma_{\text{AC}}$), комплексная ёмкость ($C'$, $C''$, $\tan\delta$), геометрическая нормировка ($\varepsilon'$, $\varepsilon''$, $C'/A$, $Z \cdot A$), метрики релаксации и обмен EIS. | Да | 80 |
| [`addons/addon_lote_amostras.py`](../addons/addon_lote_amostras.py) | **Пакетная обработка (Processamento em Lote)** — динамическое обнаружение методик через `get_batch_spec()` среди активных модулей (официальных и пользовательских), группировка по каноническому образцу, совместные графики и экспорт `.zip`. | — | 980 |
| [`addons/addon_relatorio_consolidado.py`](../addons/addon_relatorio_consolidado.py) | **Сводный отчёт (Relatório Consolidado)** — единая таблица, сопоставляющая метрики разных методик, импорт/экспорт сессий JSON и запуск расширений из [`report_extensions/`](../report_extensions/). | — | 990 |
| [`addons/addon_montador_paineis.py`](../addons/addon_montador_paineis.py) | **Компоновщик панелей (Montador de Painéis)** — компоновка графиков, захваченных в сессии (`➕ Painel`), и загруженных изображений в настраиваемые сетки с метками подрисунков и экспортом в высоком разрешении/векторных форматах. | — | 995 |

### Сообщество, расширения отчётов и утилиты

| Файл / Ресурс | Тип | Назначение / Команда |
| :--- | :--- | :--- |
| [`community_addons/addon_egt_transferencia.py`](../community_addons/addon_egt_transferencia.py) | Модуль сообщества (`ORDER = 70`, пакет: Да) | **Передаточные характеристики (EGT)** — нативное чтение файлов `.xls` Keithley 4200 (через `xlrd`), графики Double-Y с отдельной легендой, разделение прямого/обратного хода, гистерезис, $I_{\text{on}}/I_{\text{off}}$, $SS$, $V_{\text{th}}$, $\mu_{\text{sat}}$, $\mu C_i$ и $g_{m,\max}$. Включается на боковой панели в разделе **🌐 Biblioteca da Comunidade** (Библиотека сообщества; не загружается автоматически). |
| [`report_extensions/metricas_opv_fotoresposta.py`](../report_extensions/metricas_opv_fotoresposta.py) | Расширение отчёта (`ORDER = 20`) | Вычисляет производные и перекрёстные метрики между OPV (`I × V` Режим 2) и Фотооткликом (`I × t` Режим 2) внутри Сводного отчёта. |
| [`report_extensions/exemplo_extensao_pesquisa.py`](../report_extensions/exemplo_extensao_pesquisa.py) | Шаблон расширения (`ORDER = 10`) | Базовый файл для копирования и адаптации новых расчётов по `df_consolidado`. |
| [`app.py`](../app.py) | Точка входа CLI / Web | Динамический загрузчик и сервер Streamlit (`streamlit run app.py`). |
| [`Preparar_LabSuite.bat`](../Preparar_LabSuite.bat) + [`Preparar_LabSuite.ps1`](../Preparar_LabSuite.ps1) | Установщик Windows | Проверяет Git и Python 3.10+, клонирует/обновляет через Git (с резервной копией при миграции с `.zip`), создаёт `.venv`, устанавливает `requirements.txt` и создаёт ярлыки со значками из [`assets/icons/`](../assets/icons/). |
| [`Instalar_Suite.bat`](../Instalar_Suite.bat) | Лёгкий установщик Windows | Создаёт `.venv` и устанавливает [`requirements.txt`](../requirements.txt) без создания ярлыков на рабочем столе. |
| [`Iniciar_Suite.bat`](../Iniciar_Suite.bat) | Запуск Windows | Проверяет `requirements.txt`, запускает Streamlit на порту `8501` с записью `suite.log`/`suite.pid` и открывает в окне приложения (Chrome/Edge) или браузере по умолчанию. |
| [`Parar_Suite.bat`](../Parar_Suite.bat) | Остановка Windows | Безопасно завершает только процесс комплекса из `suite.pid` (или проверенный на порту `8501`). |
| [`atualizar.bat`](../atualizar.bat) | Обновление Windows | Останавливает запущенный экземпляр по `suite.pid`, выполняет `git pull --ff-only` и при изменениях запускает `pip install -r requirements.txt`. |

---

## Установка и быстрый старт

### Windows (CMD)

```bat
git clone https://github.com/MKDV13/lab-suite.git
cd lab-suite
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

После запуска интерфейс откроется по адресу `http://localhost:8501`.

> [!TIP]
> **Автоматизированные ярлыки в Windows:** дважды щёлкните [`Preparar_LabSuite.bat`](../Preparar_LabSuite.bat) (файл [`Preparar_LabSuite.ps1`](../Preparar_LabSuite.ps1) должен находиться в той же папке), чтобы настроить Git/Python 3.10+, `.venv` и зависимости, а также создать на рабочем столе ярлыки **Lab Suite**, **Parar Lab Suite** и **Atualizar Lab Suite**. Если требуется только создать `.venv` без ярлыков, используйте [`Instalar_Suite.bat`](../Instalar_Suite.bat).

### Linux / macOS

Скрипты `.bat` и `.ps1` предназначены только для Windows. В Linux или macOS:

```bash
git clone https://github.com/MKDV13/lab-suite.git
cd lab-suite
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

### Практические примеры использования

**1. Запуск веб-интерфейса из терминала (Windows CMD):**

```bat
.venv\Scripts\python.exe -m streamlit run app.py
```

**2. *Headless* Python API — чтение и омическая аппроксимация $I \times V$ ([`core/iv_core.py`](../core/iv_core.py)):**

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

**3. *Headless* Python API — валидация Lin-KK и аппроксимация EEC ([`core/eis_core.py`](../core/eis_core.py)):**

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

## Техническая документация и разработка

<details>
<summary><strong>Архитектура и структура репозитория</strong></summary>

```text
lab-suite/
├── app.py                          # Динамический загрузчик, lazy-навигация (@st.fragment), боковая панель и темы
├── .streamlit/config.toml          # Базовая тема Streamlit и отключённая телеметрия
├── assets/icons/                   # Значки (.ico) приложения и ярлыков Windows
├── core/                           # Общее ядро (Слой 1 headless + вспомогательные компоненты UI):
│   ├── addon_utils.py              #   Изолированное состояние (namespace_estado), гибкое чтение таблиц, метаданные и ZIP
│   ├── eis_core.py                 #   Чистое ядро EIS (Lin-KK, CNLS, эффективная ёмкость и графики)
│   ├── eis_share.py                #   Опциональный обмен спектрами между 4 модулями EIS
│   ├── estilo.py                   #   Чистое/headless ядро стиля OriginPro, форматирования чисел и легенд
│   ├── i18n.py                     #   Headless-каталог переводов интерфейса для PT-BR, EN, ES, FR и RU
│   ├── it_core.py                  #   Чистое ядро I × t (стабильность, динамика и фотоотклик ON/OFF)
│   ├── iv_core.py                  #   Чистое ядро I × V DC (Датчики и OPV)
│   ├── lote.py                     #   Чистое ядро пакетной обработки по каноническому образцу
│   ├── lote_tecnicas.py            #   Фасад динамического обнаружения через get_batch_spec()
│   ├── parsers.py                  #   Мультидиалектный парсер (Keithley, Solartron, Cary WinUV и таблицы)
│   ├── plotting.py                 #   Кнопки загрузки CSV/графиков, реэкспорт стилей и галерея панелей
│   ├── presets_export.py           #   Журнальные пресеты, доступные палитры и PacoteExportacaoZip
│   ├── resultados.py               #   Сводный реестр метрик между вкладками
│   ├── ui.py                       #   Переиспользуемые компоненты UI и управление сериями с пресетами
│   ├── ui_theme.py                 #   4 переключаемые темы и локальное сохранение (.lab_suite_prefs.json)
│   ├── upload_store.py             #   Headless-сохранение загрузок и фиксированных параметров между вкладками
│   ├── uvvis_core.py               #   Чистое ядро UV-Vis (нормировка, производная dA/dλ и закон Бера–Ламберта)
│   └── versao.py                   #   Проверка локальной версии и обновлений Git в режиме только для чтения
├── locales/                        # JSON-каталоги переводов интерфейса (pt_br.json, en.json, es.json, fr.json и ru.json)
├── addons/                         # 10 активных официальных вкладок + _template_addon.py
├── community_addons/               # Опциональная библиотека сообщества (включается на боковой панели)
├── report_extensions/              # Подключаемые скрипты для Сводного отчёта
├── docs/                           # Руководства (CRIANDO_ADDONS.md, CRIAR_ADDON_COM_IA.md) и переведённые README (README.en/es/fr/ru.md)
├── tests/                          # Набор тестов pytest (контракты, headless, сохранение, i18n, ядра, парсеры и скрипты)
├── .github/                        # Рабочий процесс tests.yml и PULL_REQUEST_TEMPLATE.md
├── Preparar_LabSuite.bat / .ps1    # Полный установщик для Windows
├── Instalar_Suite.bat              # Лёгкий установщик .venv для Windows
├── Iniciar_Suite.bat               # Фоновый запуск (порт 8501, suite.log, suite.pid)
├── Parar_Suite.bat                 # Безопасная остановка локального сервера
├── atualizar.bat                   # Обновление через git pull --ff-only с условным pip install
├── requirements.txt                # Зависимости выполнения
├── requirements-dev.txt            # Зависимости разработки (requirements.txt + pytest>=7.0)
└── AGENTS.md                       # Правила архитектуры и контракт для агентов и контрибьюторов
```

**Ключевые сквозные решения архитектуры:**

- **Сохранение состояния сессии (`core/upload_store.py`):** сохраняет загруженные файлы (лимиты **50 МБ/слот** и **150 МБ суммарно**, только примитивы в `session_state`) и фиксированные параметры при переключении вкладок.
- **Обмен спектрами EIS (`core/eis_share.py`):** позволяет публиковать и использовать спектры между `addon_eis_solartron.py`, `addon_zview_preditor.py`, `addon_eis_quantitativo.py` и `addon_impedancia_solartron.py`.
- **Темы, языки и настройки (`core/ui_theme.py`, `core/i18n.py`, `core/versao.py`):** полный интерфейс — оболочка, 10 официальных модулей, общие UI-компоненты и модуль сообщества — поддерживает 5 языков (`Português (BR)`, `English`, `Español`, `Français`, `Русский`), выбираемых на боковой панели и сохраняемых локально в `.lab_suite_prefs.json`; также доступны 4 темы (`Lab Dark`, `Preto Clássico`, `Lab Light` и `🇧🇷 Brasil`), настройки графиков, список активных модулей сообщества и проверка обновлений Git только для чтения.
- **Пакетная интеграция (`core/lote.py`, `core/lote_tecnicas.py`):** любой активный официальный или пользовательский модуль участвует в **Пакетной обработке** (**Processamento em Lote**), реализуя `get_batch_spec() -> TecnicaLote` без изменения `core/`.

</details>

<details>
<summary><strong>Технические основы и реализованные методы</strong></summary>

- **Мультидиалектный научный парсер (`core/parsers.py`):** безопасное декодирование (`UTF-8`, `UTF-8-BOM`, `UTF-16 LE/BE`, `CP1252`/`Latin-1`), различение десятичной запятой и разделителя по нескольким строкам, научная нотация (`1,23E-05` / `1.23E-05`), фильтрация неконечных значений (`OFLO`, `OVLD`, `NaN`, `Inf`) и нормализация `-0.0` к `+0.0`.
- **Вольт-амперные характеристики $I \times V$ DC — Датчики и OPV (`core/iv_core.py`):**
  - Линейная аппроксимация омического участка $I = G \cdot V + b$ с расчётом $R = 1/G$, $R^2$, RMSE и (при заданной геометрии) проводимости $\sigma = k_{\text{eff}} \cdot G$ и удельного сопротивления $\rho = 1/\sigma$, а также поддержка файлов `LabWorks Log Data File` и детектирование насыщения/ограничения тока (compliance).
  - Дифференциальная проводимость $dI/dV$ (с опциональным сглаживанием Савицкого–Голея), коэффициент выпрямления $|I(+V_0)/I(-V_0)|$ и площадь/раскрытие петли гистерезиса прямого/обратного хода методом трапеций.
  - Извлечение фотоэлектрических параметров (OPV при стандартной освещённости AM 1,5G, $100\ \text{mW/cm}^2$): $J_{\text{sc}}$, $V_{\text{oc}}$, MPP ($J_{\max}$, $V_{\max}$, $P_{\max}$), $FF$, $\eta$, $R_s$ и $R_{\text{sh}}$.
- **Временны́е зависимости $I \times t$ и фотоотклик (`core/it_core.py`, `addons/addon_it_transiente.py`):**
  - Определение активного плато по опциональному сигналу $V(t)$, защищающее расчёты от финального спада к $0\ \text{V}$ без удаления исходных данных.
  - Временна́я стабильность $I(t)/I(t_0)$, накопленное изменение, чувствительность $\Delta I/I_0$, времена $t_{90}$ и $t_{\text{rec}90}$, линейный дрейф (`A/s` и `%/min`), поиск пиков и впадин (`scipy.signal.find_peaks`) и анализ циклов ON/OFF ($I_{\text{ON}}/I_{\text{OFF}}$, $\Delta I$, сохранение/спад и CoV).
- **EIS, Lin-KK, CNLS и диэлектрическая спектроскопия (`core/eis_core.py`, `addons/addon_zview_preditor.py`, `addons/addon_impedancia_solartron.py`):**
  - Линейная проверка причинности Крамерса–Кронига (линеаризованная цепочка Фойгта с выбором по критерию $\mu$ Шёнлебера).
  - Нелинейная аппроксимация CNLS (`scipy.optimize.least_squares`) с весами `modulus` ($1/\lvert Z\rvert$), `unitario` и `escala_max` ($1/\lvert Z\rvert_{\max}$), стандартными ошибками из матрицы Якоби (SVD) и приведённым $\chi^2$ для моделей `randles_c` ($R_s + R_1 \parallel C_1$), `randles_cpe` ($R_s + R_1 \parallel \text{CPE}_1$) и `two_arcs_cpe` ($R_s + R_1 \parallel \text{CPE}_1 + R_2 \parallel \text{CPE}_2$).
  - Эффективная ёмкость Хсу–Мансфельда $C_{\text{HM}} = Q^{1/n} R^{(1-n)/n}$, Бруга $C_{\text{Brug}} = Q^{1/n} (R_s^{-1} + R^{-1})^{(n-1)/n}$ и характеристическая частота релаксации:

$$f_c = \frac{1}{2\pi (RQ)^{1/n}}$$

  - Выбор модели по AIC/BIC и экспорт `.z` в `addon_zview_preditor.py`, а также адмиттанс $Y = G + jB$, комплексная ёмкость ($C'$, $C''$, $\tan\delta$), диэлектрическая проницаемость ($\varepsilon'$, $\varepsilon''$) и $\sigma_{\text{AC}}$ в `addon_impedancia_solartron.py`.
- **UV-Vis, модель Спано и график Тауца (`core/uvvis_core.py`, `addons/addon_uvvis.py`):**
  - Спектральная нормировка (`pico` и `minmax`), производная $dA/d\lambda$ с опциональным сглаживанием Савицкого–Голея и нулями, обнаружение насыщения и регрессия по закону Бера–Ламберта ($A = \varepsilon \ell c + b$ или через начало координат).
  - График Тауца $(\alpha h\nu)^{1/n}$ от $h\nu$ ($hc = 1239{,}841984\ \text{eV}\cdot\text{nm}$) с автоматической/ручной линейной аппроксимацией и опциональным пересечением с базовой линией ниже запрещённой зоны по методу Макулы.
  - Ширина зоны свободных экситонов $W$ (meV) по модели H-агрегатов Спано (фактор Хуанга–Риса $S = 1{,}0$):

$$\frac{A_{0\text{-}0}}{A_{0\text{-}1}} = \left(\frac{1 - 0{,}24\,W/E_p}{1 + 0{,}073\,W/E_p}\right)^2$$

- **Транзисторы EGT (`community_addons/addon_egt_transferencia.py`):** нативное чтение многолистовых файлов `.xls` Keithley 4200 через `xlrd`, разделение прямого и обратного хода, $I_{\text{on}}/I_{\text{off}}$, подпороговый наклон $SS$, пороговое напряжение $V_{\text{th}}$ линейной экстраполяцией $\sqrt{|I_{DS}|}$, подвижность в режиме насыщения ($\mu_{\text{sat}}$ и $\mu C_i$), $g_{m,\max}$ (с опциональным сглаживанием Савицкого–Голея) и гистерезис ($\Delta V_{\text{th}}$, направление CW/CCW).
- **Построение графиков OriginPro и экспорт (`core/estilo.py`, `core/presets_export.py`):** пресеты размеров (`Padrão Lab Suite`, `Artigo — Coluna Simples (8,5 cm)`, `Artigo — Coluna Dupla (17,8 cm)`, `Slide 16:9`), палитры, безопасные при дальтонизме (`origin_classico`, `okabe_ito`, `tol_bright`, `tol_muted`, `grayscale_pub`), отдельная легенда, экспорт `PNG`/`PDF`/`SVG`/`TIFF`, CSV (международный / Excel BR: `;` и `,`, `utf-8-sig`) и `.zip` в памяти (`PacoteExportacaoZip`).

</details>

<details>
<summary><strong>Разработка, тестирование и участие в проекте</strong></summary>

Установите зависимости для разработки ([`requirements-dev.txt`](../requirements-dev.txt)) и запустите набор тестов:

```bat
:: Windows (CMD)
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest tests -q

:: Целевые тесты
.venv\Scripts\python.exe -m pytest tests/test_addon_contract.py -q
.venv\Scripts\python.exe -m pytest tests/test_headless_core.py -q
```

В Linux / macOS:

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest tests -q
```

Рабочий процесс CI [`.github/workflows/tests.yml`](../.github/workflows/tests.yml) запускает `pytest tests -v` на Python 3.12 (`MPLBACKEND=Agg`) при каждом `push` и `pull_request` в ветку `main`.

> **Примечание — Автоматическая проверка контрактов:** [`tests/test_addon_contract.py`](../tests/test_addon_contract.py) проверяет через AST наличие `TITLE`, `ICON`, `ORDER` и `render(cfg_plot)` и блокирует `st.sidebar` в `addons/` и `community_addons/`. В свою очередь, [`tests/test_headless_core.py`](../tests/test_headless_core.py) гарантирует, что чистые модули `core/` импортируются без `streamlit` и без перекрёстных приватных импортов.

**Как внести вклад:**

- **Новый модуль (add-on):** скопируйте [`addons/_template_addon.py`](../addons/_template_addon.py) и ознакомьтесь с [`docs/CRIANDO_ADDONS.md`](CRIANDO_ADDONS.md), [`docs/CRIAR_ADDON_COM_IA.md`](CRIAR_ADDON_COM_IA.md) и [`AGENTS.md`](../AGENTS.md).
- **Процесс Git:** не делайте прямых коммитов в `main`. Новые публичные модули добавляются через отдельную ветку и Pull Request в `community_addons/` (с обновлением [`community_addons/README.md`](../community_addons/README.md) и чек-листа в [`.github/PULL_REQUEST_TEMPLATE.md`](../.github/PULL_REQUEST_TEMPLATE.md)).
- **Новое расширение отчёта:** скопируйте и адаптируйте [`report_extensions/exemplo_extensao_pesquisa.py`](../report_extensions/exemplo_extensao_pesquisa.py).

</details>

---

## Авторы и благодарности

- **Основной автор:** [MKDV13](https://github.com/MKDV13) (`matheus.kennedy@unesp.br`) — репозиторий [`MKDV13/lab-suite`](https://github.com/MKDV13/lab-suite).
- **Вклад сообщества:** [@oOmoringa](https://github.com/oOmoringa) — опциональный модуль [`community_addons/addon_egt_transferencia.py`](../community_addons/addon_egt_transferencia.py).
