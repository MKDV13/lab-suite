# Suíte Analítica Modular (`lab-suite`)

Aplicação web local em **Streamlit** para leitura, análise científica, plotagem no padrão **OriginPro** e exportação de dados experimentais em Ciência de Materiais. Projetada para pesquisadores analisarem curvas elétricas, espectros de impedância e absorção óptica diretamente no navegador, com arquitetura modular separada entre motor compartilhado (`core/`) e abas independentes (`addons/`).

---

## Módulos e técnicas disponíveis

Cada arquivo válido em [`addons/`](addons/) é carregado automaticamente como uma aba isolada (ordenada pela constante `ORDER`, podendo ser exibida/ocultada na barra lateral em **Instalar / Gerenciar Add-ons**):

| Módulo | Técnica / Finalidade | Ordem (`ORDER`) |
| :--- | :--- | :---: |
| [`addons/addon_iv_dc.py`](addons/addon_iv_dc.py) | **Curvas I × V DC (Universal / Keithley)** — regime ôhmico, semilog/retificação, histerese e densidade de corrente ($J \times V$) | 10 |
| [`addons/addon_it_transiente.py`](addons/addon_it_transiente.py) | **Sensoriamento I × t (Ciclos)** — deriva de linha de base, sensibilidade ($\Delta I/I_0$), $t_{90}$, $t_{\text{rec}90}$ e CoV entre ciclos | 20 |
| [`addons/addon_eis_solartron.py`](addons/addon_eis_solartron.py) | **Gráficos EIS (Bode & Nyquist)** — sobreposição de espectros Solartron e integração com o preditor ZView | 30 |
| [`addons/addon_zview_preditor.py`](addons/addon_zview_preditor.py) | **Preditor Circuito ZView** — teste Kramers-Kronig (Lin-KK), seleção AIC/BIC, circuito equivalente com $L_1$ e exportação `.z` | 40 |
| [`addons/addon_uvvis.py`](addons/addon_uvvis.py) | **Espectroscopia UV-Vis & Tauc** — Cary WinUV/CSV, bandas vibrônicas e modelo de Spano ($W$), Tauc ($E_g$, clássico e Makuła), derivada $dA/d\lambda$ e Beer–Lambert | 50 |
| [`addons/addon_eis_quantitativo.py`](addons/addon_eis_quantitativo.py) | **EIS Quantitativo (EEC & KK)** — validação Lin-KK, ajuste CNLS ($R_s + R\|C$, $R\|\text{CPE}$, $2 \times R\|\text{CPE}$) e pacote `.zip` | 60 |
| [`addons/addon_impedancia_solartron.py`](addons/addon_impedancia_solartron.py) | **Impedância & Capacitância (Solartron)** — $Z'$, $Z''$, $|Z|$, fase, admitância ($Y$, $\sigma_{\text{AC}}$), capacitância complexa ($C'$, $C''$, $\tan\delta$) e normalização geométrica para filmes e dispositivos | 80 |
| [`addons/addon_lote_amostras.py`](addons/addon_lote_amostras.py) | **Processamento em Lote** — análise em massa por amostra canônica em todas as técnicas, gráficos conjuntos e exportação `.zip` com `MANIFEST.json` | 980 |
| [`addons/addon_relatorio_consolidado.py`](addons/addon_relatorio_consolidado.py) | **Relatório Consolidado** — tabela única cruzando métricas entre técnicas, sessão JSON e execução de [`report_extensions/`](report_extensions/) | 990 |

### Add-ons opcionais da comunidade (`community_addons/`)

Módulos em [`community_addons/`](community_addons/) **não são carregados automaticamente** ao iniciar a suíte. Atualmente o catálogo inclui:

- [`community_addons/addon_egt_transferencia.py`](community_addons/addon_egt_transferencia.py) — **Transferência (EGTs)** (`ORDER = 70`): leitura de planilhas `.xls` do Keithley 4200 (usando `xlrd`), gráficos Double-Y, segmentação Ida/Volta, histerese e extração de $I_{\text{on}}/I_{\text{off}}$, $SS$, $V_{\text{th}}$ e $g_{m,\max}$.

Para usar um módulo da comunidade, envie o `.py` pela opção **Instalar / Gerenciar Add-ons** na barra lateral ou copie-o para `addons/`. Veja o catálogo completo em [`community_addons/README.md`](community_addons/README.md).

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
- Cria três atalhos na Área de Trabalho (sem falhar caso a Área de Trabalho tenha restrições): **Lab Suite**, **Parar Lab Suite** e **Atualizar Lab Suite**.

### Uso no dia a dia (Windows)

- **Abrir a suíte:** dê duplo clique no atalho **Lab Suite** ou em [`Iniciar_Suite.bat`](Iniciar_Suite.bat). O launcher verifica `requirements.txt`, inicia o Streamlit em segundo plano gravando logs em `suite.log` (com `suite.pid`) e abre a interface em modo aplicativo no Chrome/Edge (ou no navegador padrão).
- **Encerrar o servidor:** dê duplo clique em **Parar Lab Suite** ou em [`Parar_Suite.bat`](Parar_Suite.bat) para encerrar com segurança apenas o processo da suíte na porta `8501`.
- **Atualizar para a versão mais recente:** dê duplo clique em **Atualizar Lab Suite** ou em [`atualizar.bat`](atualizar.bat) (executa `git pull --ff-only`).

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
├── app.py                   # Carregador dinâmico de add-ons (@st.fragment) e barra lateral global
├── core/                    # Motor compartilhado: parsers, plotting, presets/ZIP, registro central, lote e cálculos puros
├── addons/                  # Abas ativas carregadas na inicialização + addons/_template_addon.py
├── community_addons/        # Biblioteca opcional validada em CI, instalada sob demanda
├── report_extensions/       # Scripts de cálculo derivado acopláveis ao Relatório Consolidado
├── tests/                   # Suíte pytest (contratos, parsers, núcleos científicos, presets e scripts Windows)
├── docs/                    # Guias de criação de add-ons (manual e com ajuda de IA)
├── Preparar_LabSuite.bat    # Preparador completo para Windows (chama Preparar_LabSuite.ps1)
├── Preparar_LabSuite.ps1    # Lógica PowerShell 5.1 de instalação/migração para Git + atalhos
├── Instalar_Suite.bat       # Instalador simples do .venv no Windows (requer Python prévio)
├── Iniciar_Suite.bat        # Launcher em segundo plano com checagem de dependências e suite.log
├── Parar_Suite.bat          # Encerramento seguro do servidor iniciado pelo launcher
├── atualizar.bat            # Atualização rápida via git pull --ff-only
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

- **Novo add-on:** comece copiando [`addons/_template_addon.py`](addons/_template_addon.py) e consulte [`docs/CRIANDO_ADDONS.md`](docs/CRIANDO_ADDONS.md) ou [`docs/CRIAR_ADDON_COM_IA.md`](docs/CRIAR_ADDON_COM_IA.md). Todo agente de código deve seguir estritamente [`AGENTS.md`](AGENTS.md) (arquitetura em duas camadas, zero `st.sidebar`, uso de `core/addon_utils.py`, fechamento de figuras Matplotlib e testes unitários).
- **Extensão no Relatório Consolidado:** duplique e adapte [`report_extensions/exemplo_extensao_pesquisa.py`](report_extensions/exemplo_extensao_pesquisa.py).
- **Pull Requests:** não faça commits diretos na `main`. Contribuições de novos add-ons devem ir em uma branch separada dentro de `community_addons/` (atualizando [`community_addons/README.md`](community_addons/README.md) e o checklist de [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md)). Todo push e Pull Request é validado pelo workflow [`.github/workflows/tests.yml`](.github/workflows/tests.yml).
