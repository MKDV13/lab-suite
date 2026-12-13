# Suíte Analítica Modular (`lab-suite`)

Aplicação web local em **Streamlit** para leitura, análise científica, plotagem no padrão **OriginPro** e exportação de dados experimentais em Ciência de Materiais. Projetada para pesquisadores analisarem curvas elétricas, fotoresposta, espectros de impedância e absorção óptica diretamente no navegador, com arquitetura modular separada entre motor compartilhado (`core/`) e abas independentes (`addons/`).

---

## Módulos e técnicas disponíveis

Cada arquivo válido em [`addons/`](addons/) é carregado automaticamente como uma aba isolada em `@st.fragment` com navegação sob demanda (*lazy*), ordenada pela constante `ORDER` e gerenciável na barra lateral em **Instalar / Gerenciar Add-ons**:

| Módulo | Técnica / Finalidade | Lote (`get_batch_spec`) | Ordem (`ORDER`) |
| :--- | :--- | :---: | :---: |
| [`addons/addon_iv_dc.py`](addons/addon_iv_dc.py) | **Curvas I × V DC (Universal / Keithley)** — alternância entre 2 modos: **Modo 1 — Sensores (COVs, Gases & Umidade)** (regime ôhmico, semilog/retificação, histerese, condutância diferencial $dI/dV$, resíduo linear e $J \times V$) e **Modo 2 — Células Fotovoltaicas (OPVs · J–V Escuro / AM 1,5G)** ($J_{\text{sc}}$, $V_{\text{oc}}$, $FF$, $\eta$/PCE, MPP, $R_s$, $R_{\text{sh}}$, gráficos $J \times V$, $P \times V$ e $\log|J| \times V$, com suporte a entrada em $I$ ou $J$). Inclui controle de séries/presets. | Sim | 10 |
| [`addons/addon_it_transiente.py`](addons/addon_it_transiente.py) | **Sensoriamento I × t (Ciclos)** — alternância entre 2 modos: **Modo 1 — Sensores (COVs, Gases & Umidade)** (deriva de linha de base, sensibilidade $\Delta I/I_0$, $t_{90}$, $t_{\text{rec}90}$, CoV entre ciclos, estabilidade e dinâmica temporal) e **Modo 2 — Fotoresposta / Luz (AM 1,5G)** (ciclos ON/OFF manuais ou periódicos, razão $I_{\text{ON}}/I_{\text{OFF}}$, fotocorrente $\Delta I$, tempos de subida/descida e comparação multi-amostra). Inclui controle de séries/presets. | Sim | 20 |
| [`addons/addon_eis_solartron.py`](addons/addon_eis_solartron.py) | **Gráficos EIS (Bode & Nyquist)** — sobreposição de espectros Solartron, controle de séries/presets, compartilhamento opcional de espectros EIS e integração com o preditor ZView | Sim | 30 |
| [`addons/addon_zview_preditor.py`](addons/addon_zview_preditor.py) | **Preditor Circuito ZView** — validação Kramers–Kronig (Lin-KK), seleção AIC/BIC, circuito equivalente com $L_1$, exportação `.z`, controle de séries/presets e compartilhamento EIS | Sim | 40 |
| [`addons/addon_uvvis.py`](addons/addon_uvvis.py) | **Espectroscopia UV-Vis & Tauc** — Cary WinUV/CSV, normalização espectral, bandas vibrônicas e modelo de Spano ($W$), Tauc ($E_g$, clássico e Makuła), derivada $dA/d\lambda$, Beer–Lambert e controle de séries/presets | Sim | 50 |
| [`addons/addon_eis_quantitativo.py`](addons/addon_eis_quantitativo.py) | **EIS Quantitativo (EEC & KK)** — validação Lin-KK, ajuste CNLS ($R_s + R\|C$, $R\|\text{CPE}$, $2 \times R\|\text{CPE}$), controle de séries/presets, compartilhamento EIS e pacote `.zip` | Sim | 60 |
| [`addons/addon_impedancia_solartron.py`](addons/addon_impedancia_solartron.py) | **Impedância & Capacitância (Solartron)** — $Z'$, $Z''$, $|Z|$, fase, admitância ($Y$, $\sigma_{\text{AC}}$), capacitância complexa ($C'$, $C''$, $\tan\delta$), normalização geométrica, controle de séries/presets e compartilhamento EIS | Sim | 80 |
| [`addons/addon_lote_amostras.py`](addons/addon_lote_amostras.py) | **Processamento em Lote** — descoberta dinâmica de técnicas via `get_batch_spec()` nos add-ons ativos (oficiais e comunitários), análise em massa por amostra canônica, gráficos conjuntos e exportação `.zip` com `MANIFEST.json` | — | 980 |
| [`addons/addon_relatorio_consolidado.py`](addons/addon_relatorio_consolidado.py) | **Relatório Consolidado** — tabela única cruzando métricas entre técnicas, sessão JSON e execução de [`report_extensions/`](report_extensions/) | — | 990 |
| [`addons/addon_montador_paineis.py`](addons/addon_montador_paineis.py) | **Montador de Painéis** — combina figuras capturadas na sessão (botão `➕ Painel`) e imagens enviadas (`.png`/`.jpg`, incluindo legendas isoladas) em grades (`1×2`, `2×1`, `2×2`, `1×3`, `3×1`, `2×3` ou personalizada) com rótulos `(a)`, `a)`, `A` e exportação em alta resolução/vetorial | — | 995 |

### Add-ons opcionais da comunidade (`community_addons/`)

Módulos em [`community_addons/`](community_addons/) **não são carregados automaticamente** ao iniciar a suíte. Atualmente o catálogo inclui:

- [`community_addons/addon_egt_transferencia.py`](community_addons/addon_egt_transferencia.py) — **Transferência (EGTs)** (`ORDER = 70`): leitura nativa de planilhas `.xls` do Keithley 4200 (via `xlrd`), gráficos Double-Y com legenda isolada, segmentação Ida/Volta, histerese, comparação por $V_{DS}$, extração de $I_{\text{on}}/I_{\text{off}}$, $SS$, $V_{\text{th}}$, mobilidade de saturação ($\mu_{\text{sat}}$ e $\mu C_i$) e $g_{m,\max}$, além de integração em lote via `get_batch_spec()`.

Para ativar um módulo da comunidade sem copiar arquivos para `addons/` (preservando atualizações via Git), habilite-o na barra lateral em **🌐 Biblioteca da Comunidade**. Também é possível enviar o `.py` em **Instalar / Gerenciar Add-ons** ou copiá-lo manualmente para `addons/`. Veja o catálogo em [`community_addons/README.md`](community_addons/README.md).

---

## Recursos transversais e arquitetura

- **Publicação no padrão OriginPro (`core/estilo.py`, `core/plotting.py`, `core/presets_export.py`):** presets de dimensão para periódicos e projeção (`Padrão Lab Suite`, `Artigo — Coluna Simples (8,5 cm)`, `Artigo — Coluna Dupla (17,8 cm)`, `Slide 16:9`), paletas acessíveis a daltonismo (`origin_classico`, `okabe_ito`, `tol_bright`, `tol_muted`, `grayscale_pub`), legenda interna, externa (`fora_direita`, `fora_acima`, `fora_abaixo`) ou oculta com exportação de **legenda isolada**, exportação em `PNG`/`PDF`/`SVG`/`TIFF`, CSV internacional ou Excel BR (`;`/`,`) e envio direto de figuras para o **Montador de Painéis** (`➕ Painel`).
- **Controle reutilizável de séries e presets (`core/ui.py`):** ordenação, edição de rótulos, escolha de cores e salvamento/aplicação de presets de séries integrados nos 4 add-ons de impedância, UV-Vis, I × V e I × t, com limpeza automática de estado órfão ao remover ou substituir arquivos e cache de parsing na Camada 2.
- **Persistência de sessão entre abas (`core/upload_store.py`, `core/ui.py`):** arquivos carregados (teto de 50 MB/slot e 150 MB globais, com botão **Limpar arquivos**), parâmetros fixos (geometria, constantes físicas, opções do parser e presets/métodos) e o modo de trabalho dos add-ons bimodais são preservados ao alternar entre abas armazenando apenas tipos primitivos no `session_state`.
- **Compartilhamento opcional de espectros EIS (`core/eis_share.py`):** os 4 módulos de impedância (`addon_eis_solartron.py`, `addon_zview_preditor.py`, `addon_eis_quantitativo.py` e `addon_impedancia_solartron.py`) podem publicar e consumir espectros carregados entre si sob demanda, sem reupload.
- **Interface, temas e persistência local (`app.py`, `core/ui_theme.py`, `core/versao.py`):** navegação *lazy* (renderiza apenas a aba selecionada em `@st.fragment`), 4 temas trocáveis (`Lab Dark`, `Preto Clássico`, `Lab Light` e `🇧🇷 Brasil`), persistência automática de tema, preferências gráficas e add-ons comunitários ativos em `.lab_suite_prefs.json`, e indicador de versão Git com verificação somente-leitura de atualizações na barra lateral.
- **Separação rigorosa em duas camadas (`AGENTS.md`):**
  - **Camada 1 (`core/*_core.py`, `core/estilo.py`, `core/upload_store.py`, `core/lote.py`, `get_batch_spec()` e funções puras dos add-ons):** cálculos físicos/matemáticos, parsers e geração de figuras 100% *headless* (executáveis sem Streamlit, validados por `tests/test_headless_core.py`), com robustez para casos de borda experimentais (EIS/dielétrica até `GΩ`–`TΩ`, polar `-Phase`/radianos e escalas `mHz`–`MHz`; I-V/I-t com `OFLO`/compliance e sugestão inteligente de grupo; UV-Vis com varredura $\lambda$ decrescente e pequenas leituras negativas).
  - **Camada 2 (`addons/addon_*.py`, `app.py`):** estado isolado via `namespace_estado(...)` (armazenando apenas primitivos, `bytes` ou `DataFrame`), **zero `st.sidebar`** dentro de add-ons, **zero `st.rerun()`** global (transições via callbacks/`on_change` e `@st.fragment`) e fechamento seguro de figuras Matplotlib (`try...finally: plt.close(...)`).

---

## Instalação e uso no Windows (recomendado)

Fluxo pensado para quem quer apenas baixar e usar a suíte sem configurar terminal manualmente:

1. Baixe o repositório como `.zip` no GitHub (**Code → Download ZIP**) ou clone com Git.
2. Extraia a pasta para um local permanente fora do OneDrive (por exemplo, `C:\lab-suite`).
3. Dentro da pasta extraída, dê duplo clique em **`Preparar_LabSuite.bat`** (mantenha `Preparar_LabSuite.ps1` na mesma pasta).

### O que o `Preparar_LabSuite.bat` faz automaticamente

- Verifica se há **Git** e **Python 3.10+** reais instalados (ignorando atalhos falsos da Microsoft Store); se faltar algum, tenta instalar via `winget` em escopo de usuário (ou exibe o link oficial de download caso `winget` não esteja disponível).
- Se você baixou como `.zip` (sem histórico `.git`), clona o repositório oficial no mesmo local para habilitar atualizações futuras, encerra instâncias abertas da suíte, reaproveita um `.venv` existente, copia add-ons locais extras para a nova pasta `addons/` e **mantém um backup da pasta anterior** (`*_backup_*` ao lado da pasta principal, sem apagar seus dados).
- Se a pasta já for um clone Git, executa `git pull --ff-only`.
- Cria/valida o ambiente virtual `.venv`, instala as dependências de [`requirements.txt`](requirements.txt) (`streamlit`, `numpy`, `pandas`, `matplotlib`, `scipy`, `xlrd`) e valida a importação das bibliotecas.
- Cria três atalhos na Área de Trabalho com ícones próprios de [`assets/icons/`](assets/icons/) (sem falhar caso a Área de Trabalho tenha restrições): **Lab Suite**, **Parar Lab Suite** e **Atualizar Lab Suite**.

### Uso no dia a dia (Windows)

- **Abrir a suíte:** dê duplo clique no atalho **Lab Suite** ou em [`Iniciar_Suite.bat`](Iniciar_Suite.bat). O launcher verifica `requirements.txt`, inicia o Streamlit em segundo plano gravando logs em `suite.log` (com `suite.pid`) e abre a interface em modo aplicativo no Chrome/Edge (ou no navegador padrão).
- **Encerrar o servidor:** dê duplo clique em **Parar Lab Suite** ou em [`Parar_Suite.bat`](Parar_Suite.bat) para encerrar com segurança apenas o processo da suíte na porta `8501`.
- **Atualizar para a versão mais recente:** dê duplo clique em **Atualizar Lab Suite** ou em [`atualizar.bat`](atualizar.bat). O script encerra eventual instância ativa via `suite.pid`, executa `git pull --ff-only` e roda `pip install -r requirements.txt` automaticamente caso `requirements.txt` tenha sido alterado.

> **Alternativa leve:** se você já clonou com `git clone` e já tem Python no `PATH`, pode usar [`Instalar_Suite.bat`](Instalar_Suite.bat) para apenas criar o `.venv` e instalar `requirements.txt` sem criar atalhos.

---

## Instalação rápida no Linux / macOS

Os scripts `.bat` e `.ps1` são exclusivos para Windows. No Linux ou macOS, execute no terminal:

```bash
git clone https://github.com/MKDV13/lab-suite.git
cd lab-suite
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Para atualizar posteriormente, execute `git pull --ff-only` dentro da pasta do projeto (e `pip install -r requirements.txt` caso [`requirements.txt`](requirements.txt) tenha mudado).

---

## Estrutura do projeto e desenvolvimento

```text
lab-suite/
├── app.py                   # Carregador dinâmico, navegação lazy (@st.fragment), barra lateral global e temas
├── .streamlit/config.toml   # Tema base do Streamlit e desativação de telemetria
├── assets/icons/            # Ícones oficiais (.ico) do app e dos atalhos Windows
├── core/                    # Motor compartilhado em duas camadas:
│   ├── addon_utils.py       #   Estado isolado, leitura tabular flexível, metadados, presets na UI e ZIP
│   ├── estilo.py            #   Motor puro/headless de estilo OriginPro, formatação numérica e legendas
│   ├── parsers.py           #   Detector multi-dialeto de arquivos científicos e Keithley
│   ├── plotting.py          #   Exportação de figuras/CSVs, reexportação de estilo e galeria de Painéis
│   ├── presets_export.py    #   Presets de periódicos, paletas acessíveis e empacotamento .zip em memória
│   ├── ui.py                #   Componentes de UI, painel de entrada e render_controle_series (com presets)
│   ├── ui_theme.py          #   Temas trocáveis e persistência local (.lab_suite_prefs.json)
│   ├── upload_store.py      #   Persistência headless de uploads e parâmetros fixos entre abas
│   ├── versao.py            #   Consulta somente-leitura de versão local e atualizações Git
│   ├── iv_core.py           #   Núcleo puro de I × V DC (Sensores e OPVs)
│   ├── it_core.py           #   Núcleo puro de I × t (Estabilidade, Dinâmica e Fotoresposta ON/OFF)
│   ├── eis_core.py          #   Núcleo puro de EIS (Lin-KK, circuitos equivalentes CNLS)
│   ├── eis_share.py         #   Compartilhamento opcional de espectros entre os 4 add-ons de impedância
│   ├── uvvis_core.py        #   Núcleo puro de UV-Vis (normalização, derivada dA/dλ e Beer–Lambert)
│   ├── resultados.py        #   Registro consolidado de métricas entre abas
│   └── lote.py / lote_tecnicas.py  # Motor de lote e fachada de descoberta dinâmica via get_batch_spec()
├── addons/                  # 10 abas ativas carregadas na inicialização + addons/_template_addon.py
├── community_addons/        # Biblioteca opcional validada em CI, ativável pela barra lateral
├── report_extensions/       # Scripts de cálculo derivado acopláveis ao Relatório Consolidado
├── tests/                   # Suíte pytest (contratos, núcleos puros/headless, persistência, casos de borda, lote, temas e scripts)
├── docs/                    # Guias de criação de add-ons (manual e com ajuda de IA)
├── Preparar_LabSuite.bat    # Preparador completo para Windows (chama Preparar_LabSuite.ps1)
├── Preparar_LabSuite.ps1    # Lógica PowerShell 5.1 de instalação/migração para Git + atalhos com ícones
├── Instalar_Suite.bat       # Instalador simples do .venv no Windows (requer Python prévio)
├── Iniciar_Suite.bat        # Launcher em segundo plano com checagem de dependências e suite.log
├── Parar_Suite.bat          # Encerramento seguro do servidor iniciado pelo launcher
├── atualizar.bat            # Atualização via git pull --ff-only com pip condicional
├── requirements.txt         # Dependências de execução
├── requirements-dev.txt     # Dependências de testes (inclui requirements.txt + pytest)
└── AGENTS.md                # Regras de arquitetura e contrato para agentes e contribuidores
```

### Executando os testes (`pytest`)

Instale as dependências de desenvolvimento e rode a suíte completa:

```bash
# Windows:
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest tests -v

# Linux / macOS:
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest tests -v
```

### Criando add-ons, extensões e contribuindo

- **Novo add-on:** comece copiando [`addons/_template_addon.py`](addons/_template_addon.py) e consulte [`docs/CRIANDO_ADDONS.md`](docs/CRIANDO_ADDONS.md) ou [`docs/CRIAR_ADDON_COM_IA.md`](docs/CRIAR_ADDON_COM_IA.md). Todo agente de código deve seguir estritamente [`AGENTS.md`](AGENTS.md) (arquitetura em duas camadas, zero `st.sidebar`, zero `st.rerun()` global, uso de `core/addon_utils.py`, `get_batch_spec()` puro quando participar do lote, fechamento de figuras Matplotlib e testes unitários).
- **Extensão no Relatório Consolidado:** duplique e adapte [`report_extensions/exemplo_extensao_pesquisa.py`](report_extensions/exemplo_extensao_pesquisa.py) (veja também [`report_extensions/metricas_opv_fotoresposta.py`](report_extensions/metricas_opv_fotoresposta.py)).
- **Pull Requests:** não faça commits diretos na `main`. Contribuições de novos add-ons devem ir em uma branch separada dentro de `community_addons/` (atualizando [`community_addons/README.md`](community_addons/README.md) e o checklist de [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md)). Todo push e Pull Request é validado pelo workflow [`.github/workflows/tests.yml`](.github/workflows/tests.yml).
