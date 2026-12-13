# Como Criar um Novo Add-on no `lab-suite` Usando IA

Você não precisa dominar Streamlit nem a arquitetura interna da plataforma para criar um novo módulo de análise. Concentre-se em **o que o experimento mede, quais contas fazer e como os gráficos devem ficar** — e use a IA para gerar o código Python já pronto no padrão oficial do `lab-suite`.

---

## 1. O Que Anexar na IA (IDE vs. Chat na Web)

O contexto ideal varia conforme o tipo de ferramenta de IA que você está usando:

| Item | Agente na IDE *(Antigravity, Cursor, Codex, Claude Code)* | Chat na Web *(Gemini, ChatGPT, Claude no navegador)* | Por quê? |
| :--- | :--- | :--- | :--- |
| **Arquivos do repositório** | **Não precisa anexar.** Apenas diga no prompt para ler `AGENTS.md`, `addons/_template_addon.py` e `community_addons/README.md`. | **Anexe apenas 3 arquivos:**<br>1. `AGENTS.md`<br>2. `addons/_template_addon.py`<br>3. `core/addon_utils.py` | Ensina o contrato do `lab-suite`, o catálogo da comunidade e evita que a IA invente leitura de arquivo ou código incompatível. |
| **Dados reais da pesquisa** | **1 a 2 arquivos** de exemplo da pasta do experimento (`.csv`, `.txt`, `.tsv`, `.dat` ou `.xlsx`). | **1 a 2 arquivos** anexados (ou copie só o cabeçalho + primeiras **30–50 linhas** se o arquivo for muito grande). | Mostra separador, vírgula/ponto decimal, cabeçalhos extras do equipamento e nomes reais das colunas. Prefira 2 condições/amostras diferentes. |
| **Referência visual *(altamente recomendado)*** | **1 a 2 prints de gráficos prontos** (do Origin, Excel ou artigo científico). | **1 a 2 prints de gráficos prontos** (arrastados/anexados na conversa). | Faz a IA acertar de primeira escalas (`linear` vs. `log`), unidades, posição de legendas, agrupamento de curvas e formato dos eixos. |
| **Fórmulas e cálculos *(opcional)*** | Foto de caderno, print de artigo ou explicação informal no texto. | Foto de caderno, print de artigo ou explicação informal no texto. | Evita ambiguidade em derivadas, normalizações, áreas ou definições físicas específicas do seu grupo. |

> **Nota sobre planilhas Excel (`.xls` / `.xlsx`):** se enviar dados em planilhas Excel, avise a IA se o arquivo tem várias abas ou linhas de cabeçalho deslocadas. No `lab-suite`, a leitura nativa cobre `.csv`, `.txt`, `.tsv`, `.dat` e `.xls` (via `xlrd`, já incluso em `requirements.txt`); arquivos `.xlsx` funcionam quando o pacote opcional `openpyxl` está instalado no ambiente Python (caso contrário, basta exportar a planilha como `.csv`).

---

## 2. O Que **NÃO** Anexar

Para não poluir o limite de contexto nem confundir a IA com código irrelevante, **não envie**:

- A pasta `.venv/` (contém milhares de arquivos das bibliotecas instaladas).
- A pasta `tests/`.
- O arquivo `app.py`.
- Outros add-ons de `addons/` que não têm relação com a sua técnica.
- Dezenas de arquivos experimentais brutos de uma única vez (1 ou 2 representativos bastam).

---

## 3. Como Explicar Seu Pedido (Checklist Humano em 5 Pontos)

Não precisa falar em "funções", "dataframes" ou "widgets". Responda de forma direta a estes 5 pontos no seu prompt:

1. **O que é o experimento:** qual técnica/equipamento gerou os dados e qual material/dispositivo está sendo analisado.
2. **O que significa cada coluna e sua unidade:** ex.: *"Coluna 1 é `Vg` em Volts; Coluna 2 é `Id` em Amperes, mas quero plotar em µA ou mA"*.
3. **Como você quer o(s) gráfico(s):** referencie o print anexado e diga o que vai no eixo X, o que vai no eixo Y, se algum eixo é logarítmico e o que deve aparecer junto no mesmo gráfico vs. separado por amostra.
4. **Quais métricas e tabela final você precisa:** quais números quer calculados (ex.: máximo, razão On/Off, histerese, inclinação, área, média por condição) e o que deve ir para a tabela resumo e para o pacote `.zip`.
5. **Quais variações existem entre arquivos:** separador decimal (vírgula/ponto), linhas de metadados no topo exportadas pelo equipamento, arquivos com varredura ida/volta, ou como amostra e condição aparecem no nome do arquivo (ex.: `OFET_P3HT_antes_Vd-20V.csv`).

---

## 4. Prompt-Molde Pronto para Copiar e Colar

Copie o bloco abaixo, preencha os campos entre `[colchetes]` e apague as instruções entre parênteses conforme o seu caso:

```text
Quero criar um novo add-on para o `lab-suite` seguindo estritamente as regras do projeto.

*(Se estiver em Agente na IDE, mantenha a linha abaixo; se estiver em Chat na Web, apague-a e anexe `AGENTS.md`, `addons/_template_addon.py` e `core/addon_utils.py`.)*
Antes de escrever código, leia `AGENTS.md`, `addons/_template_addon.py` e `community_addons/README.md` no repositório.

Dados do novo módulo:
- Nome na aba e ordem sugerida: `[ex.: Transistores Sustentáveis (OFET)]`, arquivo `[ex.: community_addons/addon_ofet_transistores.py — em snake_case, sem numeração fixa e sem _ inicial; se for apenas privado/local, use addons/addon_<nome>.py]`, `ORDER = [ex.: 90]`.

1. O que é o experimento:
[Explique brevemente a técnica, o equipamento e o tipo de amostra.]

2. Colunas e unidades nos arquivos anexos:
[Liste o nome/posição de cada coluna relevante, unidade original e unidade desejada na análise/gráfico.]

3. Gráficos desejados (ver print(s) em anexo):
[Descreva cada gráfico desejado: X vs. Y, escala linear ou log, módulo |Y| se aplicável, agrupamento por amostra/condição, marcadores ou anotações.]

4. Métricas, tabela resumo e exportação:
[Liste os parâmetros que devem ser calculados automaticamente por curva/amostra e exibidos na tabela resumo e no pacote `.zip`.]

5. Variações esperadas nos arquivos:
[Informe se há cabeçalhos extras do equipamento, variações no nome das colunas, ida e volta na mesma tabela, ou padrões no nome do arquivo para inferir amostra/condição.]

Requisitos técnicos e de entrega:
- Baseie-se em `addons/_template_addon.py` e reutilize `core/addon_utils.py`, `core/ui.py` (`painel_entrada`/`uploader_arquivos`) e `core/presets_export.py`.
- Separe funções puras de cálculo/plotagem da UI (`render(cfg_plot)`), sem `st.sidebar`, sem caminhos locais hardcoded, sem imports privados (`_...`) de `core/`, fechando figuras Matplotlib em `try...finally: plt.close(fig)` e respeitando `cfg_plot`.
- Salve o módulo diretamente em `community_addons/addon_<nome>.py` (pronto para commitar em uma branch e abrir Pull Request), sem alterar `app.py`, `core/`, add-ons existentes em `addons/` nem `requirements.txt` sem necessidade.
- Atualize a tabela-catálogo em `community_addons/README.md` (`Arquivo`, `Técnica / Área`, `Autor`, `Dependências Extras`, `Descrição`).
- Escreva testes unitários das funções puras em `tests/test_<nome>.py` importando de `community_addons.addon_<nome>` e valide tudo com `.venv\Scripts\python.exe -m pytest tests -v`.
```

### Exemplo Breve Preenchido *(Transistores Sustentáveis / OFET)*

> - **Aba / arquivo:** `Transistores (OFET)`, arquivo `community_addons/addon_ofet_transistores.py` *(nome descritivo em `snake_case`, sem numeração fixa e sem `_` inicial)*, `ORDER = 90`. Testes em `tests/test_ofet_transistores.py` importando de `community_addons.addon_ofet_transistores`, mais linha adicionada no catálogo de `community_addons/README.md`.
> - **1. Experimento:** Caracterização elétrica de transistores orgânicos biodegradáveis (curvas de transferência $I_d \times V_g$ com varredura ida/volta e curvas de saída $I_d \times V_d$ em diferentes $V_g$).
> - **2. Colunas:** `Vg` (V), `Vd` (V), `Id` (A) e `Ig` (A). Nos gráficos de transferência em escala log, plotar $|I_d|$ em A; na curva de saída, mostrar $I_d$ em µA.
> - **3. Gráficos *(prints anexos)*:**
>   1. Transferência semi-log ($|I_d|$ em escala `log` no Y vs. $V_g$ linear no X) comparando condições da mesma amostra e indicando ida/volta.
>   2. Curva de saída ($I_d$ vs. $V_d$ para cada $V_g$ constante).
>   3. Transcondutância ($g_m = |\partial I_d / \partial V_g|$ vs. $V_g$).
> - **4. Métricas:** razão $I_{\text{on}}/I_{\text{off}}$, corrente máxima $|I_{d,\max}|$, transcondutância máxima $g_{m,\max}$, estimativa de histerese ($\Delta V$ entre ida e volta em meia altura) e tabela resumo exportável no `.zip`.
> - **5. Variações:** arquivos `.csv` ou `.txt` com `;` ou `\t`, às vezes com `Vgs`/`Ids` no cabeçalho e nomes como `Celulose_P3HT_antes_Vd-20V.csv`.

---

## 5. Como Salvar, Testar Localmente, Validar e Enviar Pull Request

### Passo A — Onde salvar o arquivo (Comunidade/Equipe vs. Privado)

- **Padrão para contribuir com a equipe ou comunidade (via branch + Pull Request):**
  - Crie uma branch separada antes de commitar (nunca envie direto para a `main`), por exemplo:
    ```bash
    git checkout -b feat/addon-ofet
    ```
  - Gere e mantenha versionados apenas os arquivos da sua contribuição:
    - `community_addons/addon_<nome>.py` *(nome em `snake_case`, sem numeração fixa e sem `_` no início)*;
    - linha correspondente na tabela de [`community_addons/README.md`](../community_addons/README.md);
    - testes unitários em `tests/test_<nome>.py` importando de `community_addons.addon_<nome>`.
  - Assim o módulo já nasce no lugar certo para commit e Pull Request, sem precisar mover arquivos depois.

- **Se for estritamente privado / experimental apenas na sua máquina:**
  - Salve localmente em `addons/addon_<nome>.py` *(sem numeração fixa e sem `_` no início — arquivos iniciados por `_`, como `_template_addon.py`, são ignorados pelo `app.py`)* e **não** adicione esse arquivo privado aos commits da suíte padrão.

### Passo B — Testar localmente na interface sem quebrar o repositório

O `app.py` **não** carrega os módulos de `community_addons/` automaticamente ao iniciar. Para abrir e testar seu novo add-on na interface com arquivos reais do laboratório:

1. Inicie a aplicação:
   - **Windows:** dê dois cliques em `Iniciar_Suite.bat` (ou rode `.venv\Scripts\streamlit.exe run app.py`).
   - **Linux / macOS:** ative a `.venv` e rode `.venv/bin/streamlit run app.py`.
2. Escolha uma das formas abaixo para carregar o add-on na interface:
   - **Opção 1 (recomendada — sem copiar arquivos):** na barra lateral esquerda, abra **🌐 Biblioteca da Comunidade** e habilite o seu add-on diretamente a partir de `community_addons/`.
   - **Opção 2 (instalador da interface):** em **🧩 Instalar / Gerenciar Add-ons**, selecione `community_addons/addon_<nome>.py` e clique em **📥 Validar e Instalar Add-on(s)**.
   - **Opção 3 (cópia temporária manual):** copie `community_addons/addon_<nome>.py` para `addons/addon_<nome>.py` e clique em **🔄 Recarregar Pasta addons/** na barra lateral.
3. Confirme que a nova aba aparece na posição definida por `ORDER`, teste com 2 ou 3 arquivos reais e confira os gráficos, presets visuais e o botão **📦 Gerar Pacote Consolidado (.ZIP)**.

> **Importante antes do commit:** se você usou as **Opções 2 ou 3**, elas criam uma cópia local em `addons/addon_<nome>.py` apenas para o teste interativo. Garanta que a versão final está salva em `community_addons/addon_<nome>.py` e **apague a cópia temporária de `addons/` antes de fazer o `git commit`**, mantendo versionado apenas o arquivo de `community_addons/`.

### Passo C — Rodar a validação automática (`pytest`)
No terminal, dentro da pasta do repositório, execute:

```bash
# Windows:
.venv\Scripts\python.exe -m pytest tests -v

# Linux / macOS:
.venv/bin/python -m pytest tests -v
```

*(Se o `pytest` ainda não estiver instalado na `.venv`, instale uma única vez antes com `.venv\Scripts\python.exe -m pip install -r requirements-dev.txt`.)*

O teste [`tests/test_addon_contract.py`](../tests/test_addon_contract.py) valida automaticamente todos os arquivos de `addons/` e de `community_addons/`, e [`tests/test_headless_core.py`](../tests/test_headless_core.py) bloqueia imports privados cruzados (`from core.<mod> import _...`) — ambos rodam no GitHub Actions em todo Pull Request para `main`:
- se o módulo importa sem erros no `app.py`;
- se `TITLE`, `ICON`, `ORDER` e `render(cfg_plot)` estão definidos com os tipos corretos;
- se não há nenhuma chamada proibida a `st.sidebar`.

Se algum erro aparecer na tela ou no `pytest`, **copie a mensagem de erro completa e cole de volta para a IA** — normalmente ela corrige em uma única iteração.

### Passo D — Checklist rápido pré-commit (antes de `git commit` / `git push`)

Antes de gravar o commit e enviar sua branch para o Pull Request, confira estes 5 itens rápidos:

- [ ] **Branch correta:** execute `git branch --show-current` e confirme que **não** está na `main`.
- [ ] **Apenas os arquivos do seu add-on na branch:** rode `git status` e verifique que somente `community_addons/addon_<nome>.py`, `community_addons/README.md` e `tests/test_<nome>.py` serão commitados *(sem cópia temporária esquecida em `addons/` e sem edições desnecessárias em `app.py`, `core/` ou nos add-ons padrão de `addons/`)*.
- [ ] **Dependências enxutas:** confirme que `requirements.txt` não foi modificado/inflado sem real necessidade *(se precisar de biblioteca extra indispensável, documente-a na coluna **Dependências Extras** de `community_addons/README.md`)*.
- [ ] **Testes passando:** `.venv\Scripts\python.exe -m pytest tests -v` passou sem falhas após o último ajuste.
- [ ] **Envio limpo:** adicione apenas os arquivos esperados e envie sua branch:
  ```bash
  git add community_addons/addon_<nome>.py community_addons/README.md tests/test_<nome>.py
  git commit -m "feat: adiciona community_addons/addon_<nome>"
  git push -u origin HEAD
  ```
  Em seguida, abra o Pull Request seguindo [`.github/PULL_REQUEST_TEMPLATE.md`](../.github/PULL_REQUEST_TEMPLATE.md).

---

## Veja Também

- [`AGENTS.md`](../AGENTS.md) — especificação técnica concisa lida pelos agentes de IA.
- [`docs/CRIANDO_ADDONS.md`](CRIANDO_ADDONS.md) — referência técnica detalhada de helpers de `core/`.
- [`addons/_template_addon.py`](../addons/_template_addon.py) — modelo oficial copiável com camada pura + UI em `@st.fragment`.
