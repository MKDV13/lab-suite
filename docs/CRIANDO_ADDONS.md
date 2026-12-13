# Guia Rápido: Criando um Novo Add-on no `lab-suite`

Este guia mostra como adicionar qualquer nova técnica de caracterização em Ciência de Materiais (ex.: transistores orgânicos/sustentáveis, DSC/TGA, perfilometria, efeito Hall) mantendo compatibilidade com o `app.py`, `@st.fragment`, presets visuais e exportação em `.zip`.

> **Vai criar seu add-on com ajuda de IA (IDE ou Chat na Web)?** Consulte o guia prático em [docs/CRIAR_ADDON_COM_IA.md](CRIAR_ADDON_COM_IA.md) (com tabela do que anexar, prompt-molde e checklist) e a especificação concisa para agentes de código em [AGENTS.md](../AGENTS.md).

---

## 1. Comece pelo Template Copiável

1. Copie [`addons/_template_addon.py`](../addons/_template_addon.py) para um novo arquivo em `snake_case`, **sem numeração fixa no nome** e **sem `_` inicial** (ex.: `addon_ofet_transistores.py`):
   - **Padrão para compartilhar com a equipe / comunidade via Pull Request:** salve em [`community_addons/`](../community_addons/README.md) (ex.: `community_addons/addon_ofet_transistores.py`), pronto para commitar em uma branch separada sem alterar a instalação padrão de `addons/`.
   - **Uso estritamente privado / experimental no seu computador:** salve localmente em `addons/` (ex.: `addons/addon_ofet_transistores.py`) e não inclua esse arquivo privado na suíte padrão.
   > **Regra do carregador (`app.py`):** arquivos iniciados por `_` (como `_template_addon.py`) são ignorados automaticamente na inicialização da suíte, e `community_addons/` **não** é carregado automaticamente. Não coloque números no nome do arquivo — a ordem das abas na interface é controlada exclusivamente por `ORDER` (faixa livre `90`–`970`; `70` é usado pelo EGT comunitário, `80` por Impedância, e `980`/`990`/`995` ficam reservados para Lote, Relatório Consolidado e Montador de Painéis).

2. Defina o contrato obrigatório no topo do arquivo:
   ```python
   TITLE = "7. Transistores (OFET)"
   ICON = "🔌"
   ORDER = 90

   def render(cfg_plot: dict) -> None:
       ...
   ```

3. **Regras de isolamento (`@st.fragment`):**
   - Cada aba executa isoladamente dentro de um `@st.fragment` criado pelo `app.py`.
   - **Não** use `st.sidebar` nem `st.rerun()` dentro do add-on.
   - **Não** use caminhos locais hardcoded: leia uploads em memória com `painel_entrada` / `uploader_arquivos` (`persistir=True` preserva os arquivos entre abas via `core/upload_store.py`), gere downloads em memória (`io.BytesIO`) e feche figuras com `try...finally: plt.close(fig)`.

---

## 2. Separe Lógica Pura da Interface

Para manter o código limpo e testável no `pytest` sem depender do servidor Streamlit:

- **Funções puras de cálculo/física** (no topo do add-on ou em `core/<sua_tecnica>_core.py`): recebem `DataFrame`/`ndarray` e devolvem métricas, curvas ou figuras Matplotlib (`Figure`).
- **Camada de UI (`_render_corpo` / `render(cfg_plot)`)**: apenas coleta widgets, chama as funções puras via `executar_com_aviso_ui(...)` e exibe resultados/downloads.

---

## 3. Utilitários Disponíveis em `core/`

O uso é **100% opcional** — use apenas o que ajudar a sua técnica:

- **`core/addon_utils.py`** (helpers leves para qualquer add-on):
  - `namespace_estado("ofet")`: gera chaves isoladas (`ofet_<nome>`) em `st.session_state` sem colisão entre abas.
  - `ler_arquivos_flexiveis_ui(entrada, ...)` / `ler_tabela_flexivel(...)`: lê `.csv`, `.txt`, `.tsv`, `.dat`, `.xls` (nativo via `xlrd`) e `.xlsx` (opcional via `openpyxl`), detectando separador, decimal e encoding, mapeando colunas por aliases (`aliases_colunas`) e validando colunas obrigatórias com mensagens claras.
  - `extrair_metadados_nome(...)` + `editar_metadados_ui(...)`: infere amostra, condição e parâmetros pelo nome do arquivo (extensível com `tokens_condicao` e `padroes_extras`) com edição em grade.
  - `seletor_preset_ui(cfg_plot, estado)` + `aplicar_estilo_figura(...)`: aplica presets de publicação e paletas adequadas a daltonismo sem tocar na barra lateral.
  - `exportar_resultados_zip(...)` + `render_botao_exportacao_zip(...)`: empacota tabelas `.csv`, figuras de alta resolução e `MANIFEST.json` em um único `.zip` em memória.
  - `executar_com_aviso_ui(...)`: exibe `st.warning` / `st.error` legível na aba se um arquivo ou ajuste falhar.

- **`core/ui.py`, `core/estilo.py` e `core/parsers.py`**: `painel_entrada()`, `uploader_arquivos()`, `render_controle_series()`, `cabecalho_secao()`, `linha_metricas()`, `nova_figura_origin()`, `legenda_origin()`.
- **`core/upload_store.py`**: persistência automática de uploads (50 MB/slot, 150 MB globais) e helpers para parâmetros fixos entre abas (Padrão A: `obter_indice_opcao_sessao` / `obter_numero_sessao` / `obter_bool_sessao` + `salvar_param_sessao`; Padrão B: `restaurar_widgets_sem_default_sessao`; em add-ons bimodais, espelhar `modo_trabalho` em `modo_salvo`).
- **`core/presets_export.py`**: `PacoteExportacaoZip`, `aplicar_preset_cfg()`, `cor_da_paleta()`, `estilo_serie_cfg()`.
- **`core/resultados.py`** *(opcional)*: envolva `_render_corpo` com `with sessao_resultados("MinhaTecnica", "addon_ofet_transistores", cfg_plot, "ofet_reg") as coletor:` para enviar métricas escalares ao **Relatório Consolidado** (`addons/addon_relatorio_consolidado.py`).
- **`core/eis_share.py`** *(técnicas de impedância)*: publicação/consumo opcional de espectros EIS entre abas.

### Exemplo Mínimo (ex.: Transistores Sustentáveis)

```python
from core.addon_utils import (
    executar_com_aviso_ui,
    exportar_resultados_zip,
    ler_arquivos_flexiveis_ui,
    namespace_estado,
    render_botao_exportacao_zip,
    seletor_preset_ui,
)

ALIASES_OFET = {
    "Vg": ("Vg", "V_g", "Gate Voltage"),
    "Id": ("Id", "I_d", "Drain Current"),
}
```

Passe `aliases_colunas=ALIASES_OFET, colunas_obrigatorias=("Vg", "Id")` em `ler_arquivos_flexiveis_ui(...)` para validar colunas automaticamente antes de calcular transcondutância ($g_m = \partial I_d / \partial V_g$), razão $I_{\text{on}}/I_{\text{off}}$ e histerese.

---

## 4. Integração Opcional ao Processamento em Lote (`addon_lote_amostras`)

A integração com o **Processamento em Lote** é **plug-and-play**: não edite `core/lote.py`, `core/lote_tecnicas.py` nem `addons/addon_lote_amostras.py`. Basta expor a função opcional `get_batch_spec()` no seu add-on (tanto em `addons/` quanto em `community_addons/`):

1. Mantenha todas as funções de parsing, cálculo e plotagem de lote na **Camada 1 pura** (**zero `st.*`**) e importe `TecnicaLote`, `SaidaLote`, `ParametroLote` e `SubResultado` de `core.lote` **dentro** das funções (`get_batch_spec()`, `calcular`) para sobreviver ao hot-reload do `app.py`.
2. Defina parâmetros configuráveis de forma declarativa via `parametros_schema` usando `ParametroLote` (`"bool"`, `"int"`, `"float"`, `"select"`, `"text"`, `"range_optional"`, com suporte a `visivel_se`).
3. Use os ganchos opcionais conforme a necessidade da técnica:
   - `gerar_saida(sub, id_saida, cfg_plot)` e `gerar_figura_grupo(series, id_saida, cfg_plot, rotulos_custom=..., titulo_custom=...)` (garantindo fundo branco `fig.patch.set_facecolor("white")`).
   - `preparar_subs_exibicao(amostra, subs, ids_saida)` para deduplicar/ajustar sub-resultados antes de gerar figuras na UI.
   - `exportar_zip_extra(pacote, itens_subs, cfg_plot, params)` (opcionalmente com `substitui_zip_figuras_padrao=True`) para gerar tabelas/figuras extras no `.zip` consolidado do lote.
   - `render_parametros(tid, atuais, chave_fn)` apenas se `parametros_schema` não atender à UI.

```python
def get_batch_spec():
    from core.lote import ParametroLote, SaidaLote, TecnicaLote

    return TecnicaLote(
        id="ofet",
        rotulo="Transistores (OFET)",
        tecnica_resultados="OFET",
        extensoes=(".csv", ".txt", ".dat"),
        palavras_chave=("ofet", "transfer", "vg"),
        saidas=(SaidaLote("transfer", "Curva de Transferência"),),
        saidas_padrao=("transfer",),
        parametros_padrao={"fator": 1.0},
        parsear=_ofet_parsear,
        calcular=_ofet_calcular,
        gerar_saida=_ofet_figura,
        parametros_schema=(
            ParametroLote("fator", "Fator de escala", "float", 1.0, min_val=0.01),
        ),
        ordem=float(ORDER),
    )
```

Consulte [`addons/_template_addon.py`](../addons/_template_addon.py) para um exemplo completo pronto para copiar.

---

## 5. Testes Automatizados, Contrato e Fluxo de Contribuição

Antes de abrir um Pull Request ou compartilhar o novo add-on, execute a suíte completa no ambiente virtual `.venv`:

```bash
.venv\Scripts\python.exe -m pytest tests -v
```

O arquivo [`tests/test_addon_contract.py`](../tests/test_addon_contract.py) valida automaticamente todos os módulos em `addons/` e em `community_addons/` (ignorando arquivos iniciados por `_`), e [`tests/test_headless_core.py`](../tests/test_headless_core.py) impede imports privados cruzados (`from core.<mod> import _...`):
- carregamento sem erros pelo `app.py`;
- presença e tipos válidos de `TITLE`, `ICON`, `ORDER` e `render(cfg_plot)`;
- ausência de chamadas a `st.sidebar` e de imports privados cruzados de `core/`.

### Fluxo de Testes Locais, Commit e Pull Request
- **Testes unitários:** para add-ons da comunidade, salve os testes das funções puras em `tests/test_<nome>.py` importando de `community_addons.addon_<nome>` (por exemplo, `from community_addons import addon_ofet_transistores`).
- **Teste interativo na interface (`app.py`):** como `community_addons/` não carrega automaticamente, habilite o módulo na barra lateral em **🌐 Biblioteca da Comunidade** (sem copiar arquivos para `addons/`) ou, se testar por cópia/instalação em `addons/`, **remova a cópia temporária antes do commit** para manter versionado apenas o módulo em `community_addons/`.
- **Não faça commit direto na `main`:** crie uma branch separada e abra um **Pull Request** direcionado à `main`, que roda automaticamente o CI em [`.github/workflows/tests.yml`](../.github/workflows/tests.yml).
- **Add-ons da comunidade** devem ir exclusivamente para [`community_addons/`](../community_addons/README.md) (atualizando a tabela-catálogo de `community_addons/README.md` e seguindo o checklist de [`.github/PULL_REQUEST_TEMPLATE.md`](../.github/PULL_REQUEST_TEMPLATE.md)), mantendo `addons/` enxuto por padrão.
- **Checklist rápido pré-commit:** rode `git status` e confirme que entram na branch **apenas** `community_addons/addon_<nome>.py`, `community_addons/README.md` e `tests/test_<nome>.py` — sem cópia temporária em `addons/`, sem mudanças acidentais em `app.py`/`core/` e sem inflar `requirements.txt` sem necessidade.
- **Add-ons privados ou experimentais** devem permanecer apenas localmente na sua pasta `addons/`.
