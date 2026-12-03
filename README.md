# Suíte Analítica Modular (`lab-suite`)

Aplicação modular em Streamlit para análise, visualização e exportação de dados experimentais em Ciência de Materiais, com arquitetura desacoplada entre núcleo (`core/`) e extensões (`addons/`).

## Pré-requisitos obrigatórios

**Antes de rodar qualquer coisa** — incluindo `Instalar_Suite.bat`, `Iniciar_Suite.bat`, `atualizar.bat` ou comandos manuais — **você precisa ter o Python instalado na máquina**.

1. Baixe e instale o Python (versão 3.10 ou superior recomendada) no site oficial ([python.org](https://www.python.org/downloads/)).
2. No Windows, durante a instalação, **marque a opção `"Add python.exe to PATH"`** antes de concluir.
3. Para usar atualizações via script `.bat` sem baixar `.zip` manualmente, também é necessário ter o **Git** instalado ([git-scm.com](https://git-scm.com/downloads)).

## Estrutura do Projeto

- `app.py`: aplicação principal em Streamlit, carregamento dinâmico de *add-ons* com cache por `mtime`, ordenação por `ORDER`, isolamento de abas via `@st.fragment`, barra lateral global de padronização gráfica e instalador de módulos `.py`.
- `core/`: motor compartilhado da aplicação:
  - `core/parsers.py`: leitor tabular multi-dialeto (`,`, `;`, `\t`, espaços), decimais `.`/`,` e múltiplos encodings.
  - `core/plotting.py`, `core/ui.py` e `core/addon_utils.py`: padrão visual OriginPro, helpers compartilhados de UI, namespace de estado e leitura/validação flexível para novos add-ons.
  - `core/eis_core.py`: leitura/normalização de EIS (`.csv`), inferência de metadados, validação Kramers-Kronig (Voigt linearizado), ajuste de circuito equivalente (`scipy.optimize.least_squares`) e gráficos Nyquist por amostra / Bode comparativo / Resíduos.
  - `core/presets_export.py`: presets de estilo (incluindo paletas adequadas a daltonismo como Okabe-Ito e Paul Tol) e empacotamento consolidado em `.zip` em memória (`io.BytesIO`).
  - `core/lote.py`, `core/lote_tecnicas.py` e `core/resultados.py`: processamento em lote por amostra canônica e registro central de métricas.
- `addons/`: módulos de análise e visualização carregados dinamicamente como abas (ordenados exclusivamente pela constante `ORDER`, sem numeração fixa nos nomes de arquivo), incluindo:
  - `addons/addon_iv_dc.py`: **Curvas I×V DC (Universal / Keithley)** — análise ôhmica, semilog/retificação, histerese cíclica e densidade de corrente ($J \times V$).
  - `addons/addon_eis_quantitativo.py`: **EIS Quantitativo (EEC & KK)** — análise espectral, validação Kramers-Kronig, ajuste nas topologias `R_s + (R_1 || C_1)`, `R_s + (R_1 || CPE_1)` e `R_s + (R_1 || CPE_1) + (R_2 || CPE_2)`, presets visuais e exportação completa em `.zip`.
  - `addons/addon_lote_amostras.py`: **Processamento em Lote** — integra todas as técnicas (incluindo `EIS Quantitativo (EEC & KK)`) com geração de gráficos por amostra/grupo e download consolidado em `.zip` com `MANIFEST.json`.
  - `addons/addon_relatorio_consolidado.py`: consolidação das métricas entre técnicas e extensões de pesquisa (`report_extensions/`).
- `addons/_template_addon.py`: contrato base copiável com metadados (`TITLE`, `ICON`, `ORDER`), funções puras separadas da UI e exportação `.zip`.
- `community_addons/`: biblioteca opcional de add-ons da comunidade (`community_addons/README.md`), não carregada automaticamente pelo `app.py` (instalação sob demanda pelo usuário), mas validada pelo contrato e pelo CI.
- `.github/`: workflow de CI automatizado (`.github/workflows/tests.yml`) para `push`/`pull_request` em `main` e template de Pull Request (`.github/PULL_REQUEST_TEMPLATE.md`).
- `AGENTS.md`: regras técnicas concisas de arquitetura e contrato para agentes de IA criarem add-ons no padrão do `lab-suite`.
- `docs/CRIANDO_ADDONS.md`: guia rápido técnico para pesquisadores e desenvolvedores criarem novos add-ons a partir do template.
- `docs/CRIAR_ADDON_COM_IA.md`: guia prático para pesquisadores criarem novos add-ons com ajuda de IA (IDE ou Chat na Web).
- `requirements.txt`: dependências Python de execução (`streamlit`, `numpy`, `pandas`, `matplotlib`, `scipy`).
- `requirements-dev.txt`: dependências adicionais para execução dos testes automatizados (`pytest`).
- `Instalar_Suite.bat`: script de instalação para Windows (verifica/prepara o ambiente `.venv` e instala os pacotes de `requirements.txt` — requer Python já instalado).
- `Iniciar_Suite.bat` e `Parar_Suite.bat`: scripts auxiliares para iniciar e encerrar a suíte no Windows.
- `atualizar.bat`: script de atualização rápida via Git para quem clonou o repositório.

## Exportação Consolidada em `.zip` e Presets de Visualização

Tanto o módulo **6. EIS Quantitativo (`addons/addon_eis_quantitativo.py`)** quanto o **98. Processamento em Lote (`addons/addon_lote_amostras.py`)** oferecem presets de estilo (`core/presets_export.py`) e geração de pacote `.zip` em memória (compatível com `st.download_button`, sem caminhos locais hardcoded), contendo:

- Tabelas consolidadas de parâmetros ajustados, incertezas (Jacobiana) e métricas espectrais/lote (`.csv`, respeitando o padrão Internacional ou Excel Brasil da barra lateral).
- Dados experimentais normalizados e curvas ajustadas contínuas (`.csv`).
- Figuras em alta resolução (Nyquist separado por amostra, Bode comparativo, resíduos KK/ajuste e gráficos conjuntos do lote) no formato e DPI do preset/barra lateral.
- `MANIFEST.json` (e `LEIAME.txt` caso haja avisos isolados de processamento).

## Como Instalar e Rodar

1. Certifique-se de que o **Python** já está instalado (veja a seção **Pré-requisitos obrigatórios**).
2. Clone ou baixe o repositório:
   ```bash
   git clone https://github.com/MKDV13/lab-suite.git
   cd lab-suite
   ```
3. Prepare o ambiente e instale as dependências:
   - **Windows (forma mais simples):** com o Python já instalado, dê dois cliques em `Instalar_Suite.bat` para criar a `.venv` e instalar `requirements.txt`.
   - **Manual (Windows / Linux / macOS):** crie e ative um ambiente virtual e instala as dependências:
     ```bash
     python -m venv .venv
     # Windows:
     .venv\Scripts\activate
     # Linux/macOS:
     source .venv/bin/activate

     pip install -r requirements.txt
     ```
4. Inicie a aplicação:
   - **Windows:** execute `Iniciar_Suite.bat` (ou rode `streamlit run app.py`).
   - **Outros sistemas:** rode `streamlit run app.py`.

## Como Atualizar a Suíte

### Se você clonou o repositório com `git clone`
1. Abra a pasta `lab-suite`.
2. Dê dois cliques em `atualizar.bat` (ou rode `git pull` no terminal).
3. Se houver alterações em dependências, atualize o ambiente (`pip install -r requirements.txt` dentro da `.venv`). Caso existam alterações locais conflitantes, o script avisará para você resolver antes de atualizar.

### Se você baixou o projeto como `.zip`
O `atualizar.bat` **não funciona** em cópias baixadas como `.zip`, pois a pasta não contém o histórico/vínculo do Git (`.git`). Para atualizar:
1. Baixe o `.zip` mais recente do repositório no GitHub.
2. Extraia e substitua os arquivos da versão antiga (preservando dados ou configurações locais que você queira manter).
3. Se quiser usar `atualizar.bat` nas próximas atualizações, passe a usar `git clone` em vez de baixar `.zip`.

## Como Criar ou Instalar um Add-on

- **Instalar um add-on da comunidade:** consulte o catálogo em [community_addons/README.md](community_addons/README.md) e copie o `.py` desejado para `addons/` (ou envie-o pela opção **🧩 Instalar / Gerenciar Add-ons** na barra lateral da aplicação). Os módulos de `community_addons/` não são carregados automaticamente na inicialização padrão.
- **Uso privado / experimental (local):** mantenha o seu `.py` apenas localmente dentro de `addons/` (sem numeração no nome, ex.: `addon_ofet_transistores.py`, ordenando a aba via `ORDER`).
- **Criando com IA (recomendado para pesquisadores):** siga o passo a passo em [docs/CRIAR_ADDON_COM_IA.md](docs/CRIAR_ADDON_COM_IA.md) (o que anexar na IDE ou no chat web, prompt-molde e validação). Se estiver usando um agente de código na IDE, instrua-o a seguir [AGENTS.md](AGENTS.md).
- **Criando manualmente a partir do template:**
  1. Leia o guia rápido em [docs/CRIANDO_ADDONS.md](docs/CRIANDO_ADDONS.md) e use `addons/_template_addon.py` como ponto de partida (arquivos iniciados por `_` são ignorados automaticamente pelo carregador).
  2. Use um nome descritivo em `snake_case` **sem numeração fixa no nome do arquivo** (`addon_<tecnica>.py`), defina `TITLE`, `ICON`, `ORDER` e implemente `render(cfg_plot)`.
  3. Para testar localmente, coloque o arquivo `.py` em `addons/` ou envie-o diretamente pela opção **Instalar / Gerenciar Add-ons** na barra lateral da aplicação.

## Contribuindo com a Comunidade (Pull Request)

- **Não faça commits diretos na branch `main`:** trabalhe em uma branch separada e abra um **Pull Request** direcionado à `main` (protegida por CI em `.github/workflows/tests.yml`).
- **Add-ons da comunidade devem ser enviados em `community_addons/`** (e nunca direto em `addons/`, mantendo o núcleo padrão enxuto).
- Ao abrir o Pull Request (usando [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md)):
  1. Salve o add-on em `community_addons/` (sem `_` no início do nome).
  2. Atualize a tabela-catálogo em [community_addons/README.md](community_addons/README.md).
  3. Garanta que `.venv\Scripts\python.exe -m pytest tests -v` passe localmente (incluindo `tests/test_addon_contract.py`).

## Testes Automatizados (`pytest`)

Para executar a suíte de testes unitários e de integração (parsers, núcleo EIS/KK/EEC, presets e exportação `.zip`):

```bash
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest tests -v
```