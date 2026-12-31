<div align="center">

<h1>⚡ Suíte Analítica Modular (<code>lab-suite</code>)</h1>

<p>
  <strong>Aplicação web local em Streamlit para leitura multi-dialeto, análise científica quantitativa, plotagem no padrão OriginPro e exportação de dados experimentais em Ciência de Materiais.</strong>
</p>

<p>
  <a href="Preparar_LabSuite.ps1"><img src="https://img.shields.io/badge/Python-3.10%2B%20(CI%203.12)-3776AB?logo=python&logoColor=white" alt="Python 3.10+ (CI 3.12)" /></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/Streamlit-%3E%3D1.37-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit >=1.37" /></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/Stack-NumPy%20%C2%B7%20Pandas%20%C2%B7%20SciPy%20%C2%B7%20Matplotlib%20%C2%B7%20xlrd-06B6D4" alt="Stack NumPy, Pandas, SciPy, Matplotlib, xlrd" /></a>
  <a href="https://github.com/MKDV13/lab-suite/actions/workflows/tests.yml"><img src="https://github.com/MKDV13/lab-suite/actions/workflows/tests.yml/badge.svg" alt="Testes Automatizados (pytest)" /></a>
</p>

<p>
  🇧🇷 <strong>Português</strong> ·
  <a href="docs/README.en.md">🇺🇸 English</a> ·
  <a href="docs/README.es.md">🇪🇸 Español</a> ·
  <a href="docs/README.fr.md">🇫🇷 Français</a> ·
  <a href="docs/README.ru.md">🇷🇺 Русский</a>
</p>

<p>
  <a href="#visão-geral">Visão Geral</a> ·
  <a href="#mapa-de-módulos-e-recursos">Mapa de Módulos</a> ·
  <a href="#instalação-e-início-rápido">Instalação e Início Rápido</a> ·
  <a href="#documentação-técnica-e-desenvolvimento">Documentação Técnica</a> ·
  <a href="#créditos-e-autoria">Créditos</a>
</p>

</div>

---

## Visão Geral

O **`lab-suite`** centraliza o tratamento de curvas elétricas ($I \times V$, $I \times t$), espectros de impedância eletroquímica/dielétrica (EIS) e absorção óptica (UV-Vis) diretamente no navegador (`http://localhost:8501`), sem exigir scripts manuais para cada arquivo experimental.

**Fluxo prático de uso:**

1. Inicie a aplicação localmente e escolha o tema, o idioma da interface e as preferências globais de gráfico na barra lateral.
2. Carregue arquivos exportados por instrumentos como **Keithley**, **Solartron / SMaRT / ZPlot** ou **Cary 100 WinUV** (além de planilhas CSV/TXT/TSV/DAT/XLS/XLSX) diretamente dentro da aba da técnica.
3. Analise e ajuste curvas em abas isoladas (`@st.fragment`) com navegação *lazy*, mantendo uploads, parâmetros fixos (geometria, constantes físicas, `OpcoesParser`) e o modo de trabalho preservados ao trocar de aba.
4. Quando trabalhar com impedância, compartilhe espectros opcionalmente entre os 4 módulos EIS sem reupload.
5. Consolide métricas entre técnicas no **Relatório Consolidado**, execute análises em massa no **Processamento em Lote** ou combine figuras capturadas (`➕ Painel`) no **Montador de Painéis**.
6. Exporte tabelas CSV (padrão Internacional ou Excel BR), figuras (`PNG`, `PDF`, `SVG`, `TIFF`, incluindo legenda isolada) e pacotes `.zip` gerados em memória.

> [!IMPORTANT]
> **Arquitetura em duas camadas:** a **Camada 1** (`core/*_core.py`, `core/i18n.py`, `core/parsers.py`, `core/estilo.py`, `core/presets_export.py`, `core/lote.py`, `core/upload_store.py` e funções `get_batch_spec()`) é 100% *headless* (zero chamadas `st.*`, testável diretamente com `pytest`). A **Camada 2** (`app.py`, `addons/`, `community_addons/`) cuida apenas de interface, nunca usa caminhos locais fixos, proíbe `st.sidebar` dentro de add-ons e armazena apenas primitivos, `bytes` ou `DataFrame` em `st.session_state`.

---

## Mapa de Módulos e Recursos

### Abas Oficiais (`addons/`)

Carregadas dinamicamente por [`app.py`](app.py), ordenadas por `ORDER` e gerenciáveis na barra lateral em **Instalar / Gerenciar Add-ons**:

| Módulo | Técnica / Finalidade | Lote (`get_batch_spec`) | `ORDER` |
| :--- | :--- | :---: | :---: |
| [`addons/addon_iv_dc.py`](addons/addon_iv_dc.py) | **Curvas I × V DC (Universal / Keithley)** — alternância entre **Modo 1 — Sensores** (regime ôhmico, semilog/retificação, histerese, condutância diferencial $dI/dV$, resíduo linear e $J \times V$) e **Modo 2 — Células Fotovoltaicas / OPVs** ($J_{\text{sc}}$, $V_{\text{oc}}$, $FF$, $\eta$, MPP, $R_s$, $R_{\text{sh}}$, gráficos $J \times V$, $P \times V$ e $\log\lvert J\rvert \times V$, aceitando $I$ ou $J$). | Sim | 10 |
| [`addons/addon_it_transiente.py`](addons/addon_it_transiente.py) | **Sensoriamento I × t (Ciclos)** — alternância entre **Modo 1 — Sensores** (deriva de linha de base, sensibilidade $\Delta I/I_0$, $t_{90}$, $t_{\text{rec}90}$, estabilidade e dinâmica temporal) e **Modo 2 — Fotoresposta / Luz (AM 1,5G)** (ciclos ON/OFF, razão $I_{\text{ON}}/I_{\text{OFF}}$, fotocorrente $\Delta I$, tempos de subida/descida e comparação multi-amostra). | Sim | 20 |
| [`addons/addon_eis_solartron.py`](addons/addon_eis_solartron.py) | **Gráficos EIS (Bode & Nyquist)** — sobreposição de espectros Solartron, controle de séries/presets, compartilhamento opcional de espectros EIS e integração com o preditor ZView. | Sim | 30 |
| [`addons/addon_zview_preditor.py`](addons/addon_zview_preditor.py) | **Preditor Circuito ZView** — validação Kramers–Kronig (Lin-KK), seleção AIC/BIC, sugestão de circuito equivalente, exportação `.z`, controle de séries/presets e compartilhamento EIS. | Sim | 40 |
| [`addons/addon_uvvis.py`](addons/addon_uvvis.py) | **Espectroscopia UV-Vis & Tauc** — leitura Cary WinUV/CSV, normalização espectral, razão vibrônica e modelo de Spano ($W$), Tauc Plot ($E_g$, clássico e Makuła), derivada $dA/d\lambda$, Beer–Lambert e controle de séries/presets. | Sim | 50 |
| [`addons/addon_eis_quantitativo.py`](addons/addon_eis_quantitativo.py) | **EIS Quantitativo (EEC & KK)** — validação Lin-KK, ajuste CNLS (`randles_c`, `randles_cpe`, `two_arcs_cpe`), capacitâncias efetivas (Hsu–Mansfeld e Brug), compartilhamento EIS e exportação `.zip`. | Sim | 60 |
| [`addons/addon_impedancia_solartron.py`](addons/addon_impedancia_solartron.py) | **Impedância & Capacitância (Solartron)** — $Z'$, $Z''$, $\lvert Z\rvert$, fase, admitância ($Y$, $\sigma_{\text{AC}}$), capacitância complexa ($C'$, $C''$, $\tan\delta$), normalização geométrica ($\varepsilon'$, $\varepsilon''$, $C'/A$, $Z \cdot A$), métricas de relaxação e compartilhamento EIS. | Sim | 80 |
| [`addons/addon_lote_amostras.py`](addons/addon_lote_amostras.py) | **Processamento em Lote** — descoberta dinâmica de técnicas via `get_batch_spec()` nos add-ons ativos (oficiais e comunitários), agrupamento por amostra canônica, gráficos conjuntos e exportação `.zip`. | — | 980 |
| [`addons/addon_relatorio_consolidado.py`](addons/addon_relatorio_consolidado.py) | **Relatório Consolidado** — tabela única cruzando métricas entre técnicas, importação/exportação de sessão JSON e execução de extensões de [`report_extensions/`](report_extensions/). | — | 990 |
| [`addons/addon_montador_paineis.py`](addons/addon_montador_paineis.py) | **Montador de Painéis** — composição de figuras capturadas na sessão (`➕ Painel`) e imagens enviadas em grades configuráveis com rótulos de subfigura e exportação em alta resolução/vetorial. | — | 995 |

### Comunidade, Extensões de Relatório e Utilitários

| Arquivo / Recurso | Tipo | Finalidade / Comando |
| :--- | :--- | :--- |
| [`community_addons/addon_egt_transferencia.py`](community_addons/addon_egt_transferencia.py) | Add-on comunitário (`ORDER = 70`, lote: Sim) | **Transferência (EGTs)** — leitura nativa de planilhas `.xls` do Keithley 4200 (via `xlrd`), gráficos Double-Y com legenda isolada, segmentação Ida/Volta, histerese, $I_{\text{on}}/I_{\text{off}}$, $SS$, $V_{\text{th}}$, $\mu_{\text{sat}}$, $\mu C_i$ e $g_{m,\max}$. Ativável na barra lateral em **🌐 Biblioteca da Comunidade** (não carregado automaticamente). |
| [`report_extensions/metricas_opv_fotoresposta.py`](report_extensions/metricas_opv_fotoresposta.py) | Extensão de relatório (`ORDER = 20`) | Calcula métricas derivadas e cruzadas entre OPV (`I × V` Modo 2) e Fotoresposta (`I × t` Modo 2) dentro do Relatório Consolidado. |
| [`report_extensions/exemplo_extensao_pesquisa.py`](report_extensions/exemplo_extensao_pesquisa.py) | Modelo de extensão (`ORDER = 10`) | Arquivo base pronto para duplicar e adaptar novos cálculos derivados sobre `df_consolidado`. |
| [`app.py`](app.py) | Ponto de entrada CLI / Web | Carregador dinâmico e servidor Streamlit (`streamlit run app.py`). |
| [`Preparar_LabSuite.bat`](Preparar_LabSuite.bat) + [`Preparar_LabSuite.ps1`](Preparar_LabSuite.ps1) | Instalador Windows | Verifica Git e Python 3.10+, clona/atualiza via Git (com backup em migrações de `.zip`), cria `.venv`, instala `requirements.txt` e cria atalhos com ícones de [`assets/icons/`](assets/icons/). |
| [`Instalar_Suite.bat`](Instalar_Suite.bat) | Instalador leve Windows | Cria `.venv` e instala [`requirements.txt`](requirements.txt) sem criar atalhos na Área de Trabalho. |
| [`Iniciar_Suite.bat`](Iniciar_Suite.bat) | Launcher Windows | Confere `requirements.txt`, sobe o Streamlit na porta `8501` gravando `suite.log`/`suite.pid` e abre em janela de aplicativo (Chrome/Edge) ou navegador padrão. |
| [`Parar_Suite.bat`](Parar_Suite.bat) | Encerramento Windows | Encerra com segurança apenas o processo da suíte registrado em `suite.pid` (ou validado na porta `8501`). |
| [`atualizar.bat`](atualizar.bat) | Atualizador Windows | Encerra eventual instância ativa via `suite.pid`, executa `git pull --ff-only` e roda `pip install -r requirements.txt` se houver alteração. |

---

## Instalação e Início Rápido

### Windows (CMD)

```bat
git clone https://github.com/MKDV13/lab-suite.git
cd lab-suite
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Após iniciar, a interface abre em `http://localhost:8501`.

> [!TIP]
> **Atalhos automatizados no Windows:** dê duplo clique em [`Preparar_LabSuite.bat`](Preparar_LabSuite.bat) (mantendo [`Preparar_LabSuite.ps1`](Preparar_LabSuite.ps1) na mesma pasta) para configurar Git/Python 3.10+, `.venv`, dependências e criar os atalhos **Lab Suite**, **Parar Lab Suite** e **Atualizar Lab Suite** na Área de Trabalho. Se preferir apenas criar o `.venv` sem atalhos, use [`Instalar_Suite.bat`](Instalar_Suite.bat).

### Linux / macOS

Os scripts `.bat` e `.ps1` são exclusivos para Windows. No Linux ou macOS:

```bash
git clone https://github.com/MKDV13/lab-suite.git
cd lab-suite
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

### Exemplos Práticos de Uso

**1. Execução da interface web via terminal (Windows CMD):**

```bat
.venv\Scripts\python.exe -m streamlit run app.py
```

**2. API Python *headless* — leitura e ajuste ôhmico $I \times V$ ([`core/iv_core.py`](core/iv_core.py)):**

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

**3. API Python *headless* — validação Lin-KK e ajuste EEC ([`core/eis_core.py`](core/eis_core.py)):**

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

## Documentação Técnica e Desenvolvimento

<details>
<summary><strong>Arquitetura e Estrutura do Repositório</strong></summary>

```text
lab-suite/
├── app.py                          # Carregador dinâmico, navegação lazy (@st.fragment), barra lateral global e temas
├── .streamlit/config.toml          # Tema base do Streamlit e telemetria desativada
├── assets/icons/                   # Ícones (.ico) do app e dos atalhos Windows
├── core/                           # Motor compartilhado (Camada 1 headless + helpers de UI):
│   ├── addon_utils.py              #   Estado isolado (namespace_estado), leitura tabular flexível, metadados e ZIP
│   ├── eis_core.py                 #   Núcleo puro de EIS (Lin-KK, CNLS, capacitância efetiva e figuras)
│   ├── eis_share.py                #   Compartilhamento opcional de espectros entre os 4 módulos EIS
│   ├── estilo.py                   #   Motor puro/headless de estilo OriginPro, formatação numérica e legendas
│   ├── i18n.py                     #   Catálogo headless de internacionalização para PT-BR, EN, ES, FR e RU
│   ├── it_core.py                  #   Núcleo puro de I × t (estabilidade, dinâmica temporal e fotoresposta ON/OFF)
│   ├── iv_core.py                  #   Núcleo puro de I × V DC (Sensores e OPVs)
│   ├── lote.py                     #   Motor puro do Processamento em Lote por amostra canônica
│   ├── lote_tecnicas.py            #   Fachada de descoberta dinâmica via get_batch_spec()
│   ├── parsers.py                  #   Detector multi-dialeto (Keithley, Solartron, Cary WinUV e tabelas)
│   ├── plotting.py                 #   Botões de download CSV/figura, reexportação de estilo e galeria de Painéis
│   ├── presets_export.py           #   Presets de periódicos, paletas acessíveis e PacoteExportacaoZip
│   ├── resultados.py               #   Registro consolidado de métricas entre abas
│   ├── ui.py                       #   Componentes reutilizáveis de UI e controle de séries com presets
│   ├── ui_theme.py                 #   4 temas trocáveis e persistência local (.lab_suite_prefs.json)
│   ├── upload_store.py             #   Persistência headless de uploads e parâmetros fixos entre abas
│   ├── uvvis_core.py               #   Núcleo puro de UV-Vis (normalização, derivada dA/dλ e Beer–Lambert)
│   └── versao.py                   #   Consulta somente-leitura de versão local e atualizações Git
├── locales/                        # Catálogos JSON da interface (pt_br.json, en.json, es.json, fr.json e ru.json)
├── addons/                         # 10 abas oficiais ativas + _template_addon.py
├── community_addons/               # Biblioteca opcional da comunidade (ativável pela barra lateral)
├── report_extensions/              # Scripts acopláveis ao Relatório Consolidado
├── docs/                           # Guias (CRIANDO_ADDONS.md, CRIAR_ADDON_COM_IA.md) e READMEs traduzidos (README.en/es/fr/ru.md)
├── tests/                          # Suíte pytest (contratos, headless, persistência, i18n, núcleos, parsers e scripts)
├── .github/                        # Workflow tests.yml e PULL_REQUEST_TEMPLATE.md
├── Preparar_LabSuite.bat / .ps1    # Preparador completo para Windows
├── Instalar_Suite.bat              # Instalador leve do .venv no Windows
├── Iniciar_Suite.bat               # Launcher em segundo plano (porta 8501, suite.log, suite.pid)
├── Parar_Suite.bat                 # Encerramento seguro do servidor local
├── atualizar.bat                   # Atualização via git pull --ff-only com pip condicional
├── requirements.txt                # Dependências de execução
├── requirements-dev.txt            # Dependências de desenvolvimento (requirements.txt + pytest>=7.0)
└── AGENTS.md                       # Regras de arquitetura e contrato para agentes e contribuidores
```

**Destaques transversais da arquitetura:**

- **Persistência em sessão (`core/upload_store.py`):** mantém uploads (teto de **50 MB/slot** e **150 MB globais**, apenas primitivos em `session_state`) e parâmetros fixos entre trocas de aba.
- **Compartilhamento EIS (`core/eis_share.py`):** permite publicar e consumir espectros entre `addon_eis_solartron.py`, `addon_zview_preditor.py`, `addon_eis_quantitativo.py` e `addon_impedancia_solartron.py`.
- **Temas, idiomas e preferências (`core/ui_theme.py`, `core/i18n.py`, `core/versao.py`):** a interface completa — shell, 10 add-ons oficiais, helpers compartilhados e add-on comunitário — suporta 5 idiomas (`Português (BR)`, `English`, `Español`, `Français`, `Русский`), selecionáveis pela barra lateral e persistidos localmente em `.lab_suite_prefs.json`; também inclui 4 temas (`Lab Dark`, `Preto Clássico`, `Lab Light` e `🇧🇷 Brasil`), preferências gráficas, add-ons comunitários ativos e verificação somente-leitura de atualizações Git.
- **Integração em lote (`core/lote.py`, `core/lote_tecnicas.py`):** qualquer add-on oficial ou comunitário ativo participa do **Processamento em Lote** expondo `get_batch_spec() -> TecnicaLote` sem alterar `core/`.

</details>

<details>
<summary><strong>Fundamentação Técnica e Métodos Implementados</strong></summary>

- **Parser científico multi-dialeto (`core/parsers.py`):** decodificação segura (`UTF-8`, `UTF-8-BOM`, `UTF-16 LE/BE`, `CP1252`/`Latin-1`), resolução de vírgula decimal vs. delimitadora em múltiplas linhas, notação científica (`1,23E-05` / `1.23E-05`), filtragem de tokens não finitos (`OFLO`, `OVLD`, `NaN`, `Inf`) e normalização de `-0.0` para `+0.0`.
- **Curvas $I \times V$ DC — Sensores e OPVs (`core/iv_core.py`):**
  - Ajuste linear no regime ôhmico $I = G \cdot V + b$, extraindo $R = 1/G$, $R^2$, RMSE e (com geometria) condutividade $\sigma = k_{\text{eff}} \cdot G$ e resistividade $\rho = 1/\sigma$, além de suporte a arquivos `LabWorks Log Data File` e detecção de saturação/compliance.
  - Condutância diferencial $dI/dV$ (com suavização Savitzky–Golay opcional), razão de retificação $|I(+V_0)/I(-V_0)|$ e área/abertura de histerese Ida/Volta via integração trapezoidal.
  - Extração de parâmetros fotovoltaicos (OPVs sob irradiância padrão AM 1,5G de $100\ \text{mW/cm}^2$): $J_{\text{sc}}$, $V_{\text{oc}}$, MPP ($J_{\max}$, $V_{\max}$, $P_{\max}$), $FF$, $\eta$, $R_s$ e $R_{\text{sh}}$.
- **Transiente $I \times t$ e Fotoresposta (`core/it_core.py`, `addons/addon_it_transiente.py`):**
  - Detecção de patamar ativo usando $V(t)$ opcional para proteger os cálculos contra queda final em $0\ \text{V}$ sem remover dados brutos.
  - Estabilidade temporal $I(t)/I(t_0)$, variação acumulada, sensibilidade $\Delta I/I_0$, tempos $t_{90}$ e $t_{\text{rec}90}$, deriva linear (`A/s` e `%/min`), detecção de picos/vales (`scipy.signal.find_peaks`) e análise de ciclos ON/OFF ($I_{\text{ON}}/I_{\text{OFF}}$, $\Delta I$, retenção/decaimento e CoV).
- **EIS, Lin-KK, CNLS e Dielétrica (`core/eis_core.py`, `addons/addon_zview_preditor.py`, `addons/addon_impedancia_solartron.py`):**
  - Validação causal linear Kramers–Kronig (circuito Voigt linearizado com seleção pelo critério $\mu$ de Schönleber).
  - Ajuste não linear CNLS (`scipy.optimize.least_squares`) com ponderações `modulus` ($1/|Z|$), `unitario` e `escala_max` ($1/|Z|_{\max}$), erro padrão via matriz Jacobiana (SVD) e $\chi^2$ reduzido para `randles_c` ($R_s + R_1 \parallel C_1$), `randles_cpe` ($R_s + R_1 \parallel \text{CPE}_1$) e `two_arcs_cpe` ($R_s + R_1 \parallel \text{CPE}_1 + R_2 \parallel \text{CPE}_2$).
  - Capacitância efetiva de Hsu–Mansfeld $C_{\text{HM}} = Q^{1/n} R^{(1-n)/n}$, de Brug $C_{\text{Brug}} = Q^{1/n} (R_s^{-1} + R^{-1})^{(n-1)/n}$ e frequência característica de relaxação:

$$f_c = \frac{1}{2\pi (RQ)^{1/n}}$$

  - Seleção AIC/BIC e exportação `.z` em `addon_zview_preditor.py`, além de admitância $Y = G + jB$, capacitância complexa ($C'$, $C''$, $\tan\delta$), permissividade ($\varepsilon'$, $\varepsilon''$) e $\sigma_{\text{AC}}$ em `addon_impedancia_solartron.py`.
- **UV-Vis, Modelo de Spano e Tauc (`core/uvvis_core.py`, `addons/addon_uvvis.py`):**
  - Normalização espectral (`pico` e `minmax`), derivada $dA/d\lambda$ com Savitzky–Golay opcional e cruzamentos de zero, detecção de saturação e regressão Beer–Lambert ($A = \varepsilon \ell c + b$ ou forçada pela origem).
  - Tauc Plot $(\alpha h\nu)^{1/n}$ vs. $h\nu$ ($hc = 1239{,}841984\ \text{eV}\cdot\text{nm}$) com ajuste linear automático/manual e opção de interseção com linha de base sub-gap de Makuła.
  - Largura de banda de éxcitons livres $W$ (meV) pelo modelo de agregados-H de Spano (fator de Huang–Rhys $S = 1{,}0$):

$$\frac{A_{0\text{-}0}}{A_{0\text{-}1}} = \left(\frac{1 - 0{,}24\,W/E_p}{1 + 0{,}073\,W/E_p}\right)^2$$

- **Transistores EGTs (`community_addons/addon_egt_transferencia.py`):** leitura nativa `.xls` multi-aba do Keithley 4200 via `xlrd`, segmentação Ida/Volta, $I_{\text{on}}/I_{\text{off}}$, $SS$, $V_{\text{th}}$ por extrapolação linear de $\sqrt{|I_{DS}|}$, mobilidade de saturação ($\mu_{\text{sat}}$ e $\mu C_i$), $g_{m,\max}$ (com Savitzky–Golay opcional) e histerese ($\Delta V_{\text{th}}$, sentido CW/CCW).
- **Plotagem OriginPro e Exportação (`core/estilo.py`, `core/presets_export.py`):** presets de dimensão (`Padrão Lab Suite`, `Artigo — Coluna Simples (8,5 cm)`, `Artigo — Coluna Dupla (17,8 cm)`, `Slide 16:9`), paletas acessíveis (`origin_classico`, `okabe_ito`, `tol_bright`, `tol_muted`, `grayscale_pub`), legenda isolada, exportação `PNG`/`PDF`/`SVG`/`TIFF`, CSV Internacional / Excel BR (`;` e `,`, `utf-8-sig`) e `.zip` em memória (`PacoteExportacaoZip`).

</details>

<details>
<summary><strong>Desenvolvimento, Testes e Contribuição</strong></summary>

Instale as dependências de desenvolvimento ([`requirements-dev.txt`](requirements-dev.txt)) e execute a suíte de testes:

```bat
:: Windows (CMD)
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest tests -q

:: Testes direcionados
.venv\Scripts\python.exe -m pytest tests/test_addon_contract.py -q
.venv\Scripts\python.exe -m pytest tests/test_headless_core.py -q
```

No Linux / macOS:

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest tests -q
```

O workflow de CI [`.github/workflows/tests.yml`](.github/workflows/tests.yml) executa `pytest tests -v` em Python 3.12 (`MPLBACKEND=Agg`) a cada `push` e `pull_request` para a branch `main`.

> **Nota — Checagens automáticas de contrato:** [`tests/test_addon_contract.py`](tests/test_addon_contract.py) valida por AST a presença de `TITLE`, `ICON`, `ORDER` e `render(cfg_plot)` e bloqueia `st.sidebar` em `addons/` e `community_addons/`. Já [`tests/test_headless_core.py`](tests/test_headless_core.py) garante que os módulos puros de `core/` importem sem `streamlit` e sem imports privados cruzados.

**Como contribuir:**

- **Novo add-on:** copie [`addons/_template_addon.py`](addons/_template_addon.py) e consulte [`docs/CRIANDO_ADDONS.md`](docs/CRIANDO_ADDONS.md), [`docs/CRIAR_ADDON_COM_IA.md`](docs/CRIAR_ADDON_COM_IA.md) e [`AGENTS.md`](AGENTS.md).
- **Fluxo Git:** não faça commits diretos na `main`. Novos add-ons públicos devem entrar via branch separada e Pull Request dentro de `community_addons/` (atualizando [`community_addons/README.md`](community_addons/README.md) e o checklist em [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md)).
- **Nova extensão de relatório:** duplique e adapte [`report_extensions/exemplo_extensao_pesquisa.py`](report_extensions/exemplo_extensao_pesquisa.py).

</details>

---

## Créditos e Autoria

- **Autor principal:** [MKDV13](https://github.com/MKDV13) (`matheus.kennedy@unesp.br`) — repositório [`MKDV13/lab-suite`](https://github.com/MKDV13/lab-suite).
- **Contribuição comunitária:** [@oOmoringa](https://github.com/oOmoringa) — módulo opcional [`community_addons/addon_egt_transferencia.py`](community_addons/addon_egt_transferencia.py).
