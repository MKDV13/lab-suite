# Suíte Analítica Modular (`lab-suite`)

Aplicação modular em Streamlit para análise, visualização e exportação de dados experimentais em Ciência de Materiais, com arquitetura desacoplada entre núcleo (`core/`) e extensões (`addons/`).

## Pré-requisitos obrigatórios

**Antes de rodar qualquer coisa** — incluindo `Instalar_Suite.bat`, `Iniciar_Suite.bat`, `atualizar.bat` ou comandos manuais — **você precisa ter o Python instalado na máquina**.

1. Baixe e instale o Python (versão 3.10 ou superior recomendada) no site oficial ([python.org](https://www.python.org/downloads/)).
2. No Windows, durante a instalação, **marque a opção `"Add python.exe to PATH"`** antes de concluir.
3. Para usar atualizações via script `.bat` sem baixar `.zip` manualmente, também é necessário ter o **Git** instalado ([git-scm.com](https://git-scm.com/downloads)).

## Estrutura do Projeto

- `app.py`: aplicação principal em Streamlit, carregamento dinâmico de *add-ons* com cache por `mtime`, ordenação por `ORDER`, isolamento de abas via `@st.fragment`, barra lateral global de padronização gráfica e instalador de módulos `.py`.
- `core/`: motor compartilhado da aplicação (leitura/parsing, plotagem e utilitários comuns).
- `addons/`: módulos de análise e visualização carregados dinamicamente como abas.
- `addons/_template_addon.py`: contrato base com metadados (`TITLE`, `ICON`, `ORDER`) e a função obrigatória `render(cfg_plot)`.
- `requirements.txt`: dependências Python do ambiente.
- `Instalar_Suite.bat`: script de instalação para Windows (verifica/prepara o ambiente `.venv` e instala os pacotes de `requirements.txt` — requer Python já instalado).
- `Iniciar_Suite.bat` e `Parar_Suite.bat`: scripts auxiliares para iniciar e encerrar a suíte no Windows.
- `atualizar.bat`: script de atualização rápida via Git para quem clonou o repositório.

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

1. Use `addons/_template_addon.py` como base para o novo módulo.
2. Defina `TITLE`, `ICON`, `ORDER` e implemente `render(cfg_plot)`.
3. Coloque o arquivo `.py` em `addons/` ou envie-o diretamente pela opção **Instalar / Gerenciar Add-ons** na barra lateral da aplicação.