# AGENTS.md — Regras de Arquitetura para Agentes de Código (`lab-suite`)

Este arquivo define as regras inegociáveis para criar ou manter módulos na plataforma modular `lab-suite` (Streamlit + análise científica em Ciência de Materiais). Leia-o integralmente antes de escrever código.

---

## 1. Mapa Rápido do Repositório

- `app.py`: carregador dinâmico (`_listar_arquivos_addons`, `_importar_addons`), ignora arquivos iniciados por `_`, ordena abas por `(ORDER, TITLE.lower(), filename)`, envolve cada `render(cfg_plot)` em `@st.fragment`, gerencia a barra lateral global (`render_sidebar_global`) e descarta `core` / `core.*` de `sys.modules` a cada reimportação.
- `core/`: motor compartilhado da suíte:
  - `core/addon_utils.py`: estado isolado, leitura tabular flexível, extração/edição de metadados, presets na UI, estilo OriginPro, tratamento de erros e exportação `.zip`.
  - `core/presets_export.py`: presets visuais, paletas (incluindo Okabe-Ito e Paul Tol para daltonismo) e `PacoteExportacaoZip` / `empacotar_zip_em_memoria`.
  - `core/ui.py` & `core/plotting.py`: componentes visuais (`painel_entrada`, `cabecalho_secao`, `linha_metricas`, `sessao_resultados`, `aplicar_estilo_origin`, `legenda_origin`, `botao_download_csv`, `botao_download_figura`, `fmt_num`, `fmt_cientifico`).
  - `core/parsers.py`: detector multi-dialeto de tabelas científicas (`ler_arquivo_cientifico`, `OpcoesParser`).
  - `core/resultados.py`, `core/lote.py`, `core/lote_tecnicas.py`: registro consolidado entre abas (`addon_relatorio_consolidado.py`) e processamento em lote (`addon_lote_amostras.py`). O motor de lote descobre as técnicas dinamicamente via `get_batch_spec()` nos add-ons ativos (`core/lote_tecnicas.py` atua apenas como fachada fina de descoberta em `addons/` e retrocompatibilidade).
  - `core/eis_core.py`, `core/iv_core.py`: núcleos quantitativos puros (EIS e I×V DC universal).
- `addons/`: módulos ativos carregados como abas sem numeração no nome do arquivo (`addon_iv_dc.py`, `addon_it_transiente.py`, `addon_eis_solartron.py`, `addon_zview_preditor.py`, `addon_uvvis.py`, `addon_eis_quantitativo.py`, `addon_impedancia_solartron.py` com `ORDER` `10`..`80`; `addon_lote_amostras.py` com `ORDER = 980`; `addon_relatorio_consolidado.py` com `ORDER = 990`) e template oficial `addons/_template_addon.py`.
  - **Regra de nomenclatura:** novos módulos **não devem** usar numeração fixa no nome do arquivo (use apenas nome descritivo em `snake_case`, sem `_` inicial, ex.: `addon_ofet_transistores.py`), controlando a posição da aba exclusivamente por `ORDER` (faixa livre `70`–`970`).
- `community_addons/`: biblioteca opcional de add-ons da comunidade (`community_addons/README.md`). **Não** é carregada automaticamente pelo `app.py` (o usuário instala sob demanda copiando para `addons/` ou pela barra lateral), mas é validada automaticamente por `tests/test_addon_contract.py`.
- `tests/`: suíte `pytest` (`tests/test_addon_contract.py`, `tests/test_addon_utils.py`, `tests/test_presets_export.py`, `tests/test_eis_core.py`, `tests/test_iv_core.py`, `tests/test_parsers.py`).
- `docs/`: `docs/CRIANDO_ADDONS.md` e `docs/CRIAR_ADDON_COM_IA.md`.
- `.github/`: CI automatizado em `.github/workflows/tests.yml` (`push` e `pull_request` para `main`) e `.github/PULL_REQUEST_TEMPLATE.md`.

---

## 2. Contrato Obrigatório de Todo Add-on

Todo módulo em `addons/addon_<tecnica>.py` ou `community_addons/addon_<tecnica>.py` (nome descritivo em `snake_case`, **sem numeração fixa** no arquivo e sem `_` inicial) **deve** definir no nível de módulo:

1. `TITLE`: `str` não vazia (ex.: `"7. Transistores (OFET)"`).
2. `ICON`: `str` não vazia (ex.: `"🔌"`).
3. `ORDER`: `int` ou `float` finito, **nunca `bool`** (ex.: `70`).
4. `def render(cfg_plot: dict) -> None:` aceitando ao menos 1 parâmetro posicional (`cfg_plot`).

**Ponto de partida obrigatório:** copie e adapte [`addons/_template_addon.py`](addons/_template_addon.py). Não invente uma estrutura paralela do zero.

### Contrato Opcional de Integração em Lote (`get_batch_spec()`)

Para que um add-on (oficial em `addons/` ou comunitário ativo em `community_addons/`) participe do **Processamento em Lote** sem alterar `core/`, exponha no nível de módulo a função `get_batch_spec() -> TecnicaLote` (Camada 1 pura, **sem chamadas `st.*`**):

- **Imports lazy para sobreviver ao hot-reload:** importe `TecnicaLote`, `SaidaLote`, `ParametroLote`, `SubResultado` e helpers (`por_arquivo_e_media`, `rotulo_serie_grupo`, `aplicar_titulo_se_houver`, `MARCADORES_CONJUNTA`) de `core.lote` **dentro** de `get_batch_spec()` e de `calcular`/`gerar_figura_grupo`, nunca no topo do arquivo.
- **Campos obrigatórios de `TecnicaLote`:** `id` (`^[a-z0-9][a-z0-9_-]*$`), `rotulo`, `tecnica_resultados`, `extensoes`, `palavras_chave`, `saidas` (`SaidaLote`), `saidas_padrao`, `parametros_padrao`, `parsear(conteudo, nome, opcoes_parser, params)` e `calcular(grupo, params) -> List[SubResultado]`.
- **Parâmetros declarativos (`parametros_schema`):** tupla de `ParametroLote` nos tipos `"bool"`, `"int"`, `"float"`, `"select"`, `"text"` e `"range_optional"` (com suporte a `visivel_se=(chave_controladora, valor)` declarando o controlador antes dos dependentes). Evite `render_parametros` salvo necessidade real de UI condicional complexa.
- **Ganchos opcionais:** `gerar_saida`, `gerar_figura_grupo`, `preparar_subs_exibicao`, `exportar_zip_extra` e `substitui_zip_figuras_padrao`. Mantenha fundo branco (`fig.patch.set_facecolor("white")`) nas figuras geradas em lote.

---

## 3. Regras Inegociáveis e Proibições Estritas

1. **PROIBIDO usar `st.sidebar` dentro de add-ons.**
   - `tests/test_addon_contract.py` falha automaticamente via inspeção AST (`_usa_st_sidebar`) se qualquer arquivo em `addons/` referenciar `st.sidebar`.
   - Controles específicos da técnica devem ficar dentro da própria aba (`st.expander`, `st.columns`, `st.tabs`).
2. **PROIBIDO usar caminhos locais hardcoded.**
   - Nunca leia ou grave em `C:\...`, `/Users/...` ou diretórios locais fixos.
   - Toda entrada deve vir de memória via `painel_entrada(...)` / `st.file_uploader` (`arq.getvalue()`), e toda exportação deve usar `io.BytesIO` + `st.download_button`.
3. **PROIBIDO chamar `st.rerun()` desnecessariamente.**
   - Cada aba já roda isolada em `@st.fragment` criado pelo `app.py`. Chamar `st.rerun()` sem motivo quebra o fluxo reativo do fragmento.
4. **PROIBIDO guardar instâncias de classes customizadas em `st.session_state` (ou retorná-las de `@st.cache_data`).**
   - Como `app.py` remove `core` e `core.*` de `sys.modules` ao recarregar, instâncias antigas causam erros de tipo/pickle. Armazene apenas tipos primitivos, `bytes`, `dict`, `list`, `tuple` ou `pd.DataFrame` (padrão de `render_botao_exportacao_zip`).
5. **OBRIGATÓRIO fechar figuras Matplotlib.**
   - Chame `plt.close(fig)` após `st.pyplot(fig)` e mantenha `fechar_figuras=True` / `fechar=True` nas exportações para evitar vazamento de memória.
6. **Não altere add-ons existentes, `app.py` nem `core/`** ao criar um add-on novo, a menos que o usuário peça explicitamente (ex.: integração em lote). Nunca mute `cfg_plot` in-place.
7. **Dependências oficiais (`requirements.txt`):** `streamlit`, `numpy`, `pandas`, `matplotlib`, `scipy`. Não adicione pacotes fora disso sem solicitação explícita; note que `.xlsx`/`.xls` em `ler_tabela_flexivel` depende opcionalmente de `openpyxl` e já emite aviso claro se ausente.

---

## 4. Arquitetura Obrigatória em Duas Camadas

Separe estritamente cálculo científico de interface gráfica:

1. **Camada 1 — Funções puras (física, matemática, parsing de domínio e plotagem):**
   - Declaradas no topo do add-on (ou em `core/<tecnica>_core.py` se reutilizadas pelo lote).
   - **Zero chamadas `st.*`.** Recebem `pd.DataFrame`, `np.ndarray` e `cfg_plot` e retornam métricas (`dict`/`pd.DataFrame`) ou `matplotlib.figure.Figure`.
   - Devem ser testáveis diretamente via `pytest` sem servidor Streamlit.
2. **Camada 2 — Camada de UI (`_render_corpo(cfg_plot)` + `render(cfg_plot)`):**
   - Apenas coleta arquivos/parâmetros na aba, executa as funções puras via `executar_com_aviso_ui(...)` e exibe gráficos, tabelas e botões de download.

---

## 5. Helpers Obrigatórios do `core/` (Reutilize, Não Reinvente Boilerplate)

Use os utilitários já existentes e testados do repositório:

### `core/addon_utils.py`
- **Estado isolado (`session_state`):**
  - `estado = namespace_estado("<prefixo_unico>")` (retorna `EstadoAddon` com `.key(*partes)`, `.get()`, `.set()`, `.setdefault()`, `.pop()`, `.has()`, `.keys()`, `.limpar(manter=())`).
  - Nunca use chaves genéricas sem prefixo (ex.: `"uploader"`, `"col_x"`); sempre passe `estado.key(...)`.
- **Leitura flexível e validação sem `KeyError` cru:**
  - `ler_arquivos_flexiveis_ui(entrada, contexto_erro="...", aliases_colunas=..., colunas_obrigatorias=..., min_linhas=..., min_colunas_numericas=...)`
  - `ler_tabela_flexivel(conteudo_bytes, nome_arquivo="...", opcoes=..., aliases_colunas=..., colunas_obrigatorias=..., min_linhas=..., min_colunas_numericas=...)` -> retorna `TabelaCarregada` (preserva apóstrofos em cabeçalhos como `Z'`, detecta `,`/`;`/`\t`/espaços, decimais `.`/`,` e encodings, inclusive tabelas mistas texto+numérico).
  - `mapear_colunas_por_alias(colunas, aliases)` e `validar_colunas_tabela(df, obrigatorias, numericas=..., min_pontos_validos=..., contexto=...)`.
- **Metadados do nome do arquivo + edição na UI:**
  - `extrair_metadados_nome(nome_arquivo, tokens_condicao=..., tokens_ignorar=..., padroes_extras=...)` -> retorna `MetadadosArquivo`.
  - `editar_metadados_ui(metadados_lista, estado, extra_colunas_leitura=..., expanded=False)` -> retorna `(metadados_editados, ativos)`.
- **Presets visuais, estilização e exportação `.zip` em memória:**
  - `cfg_efetivo = seletor_preset_ui(cfg_plot, estado, mostrar_paleta=True)`
  - `aplicar_estilo_figura(fig, ax, cfg_efetivo, xlabel=..., ylabel=..., titulo=..., log_x=..., log_y=..., legenda_loc="best")`
  - `exportar_resultados_zip(cfg_efetivo, tabelas=..., figuras=..., arquivos_texto=..., metadados=..., avisos=..., fechar_figuras=True)` -> retorna `bytes`.
  - `render_botao_exportacao_zip(estado, cfg_efetivo, construtor_zip, assinatura=..., nome_arquivo="...")`
- **Tratamento seguro de erros na UI:**
  - `executar_com_aviso_ui(fn, *args, contexto="...", fallback=None, mostrar_detalhes=False, **kwargs)` — converte falhas numéricas/de coluna em `st.warning` / `st.error` claros sem derrubar a aba.

### `core/presets_export.py`
- `aplicar_preset_cfg(cfg_plot, preset_id, palette_override=..., formato_override=..., dpi_override=...)`
- `cor_da_paleta(idx, cfg_plot)` e `estilo_serie_cfg(cfg_plot)` para cores acessíveis a daltonismo e espessuras consistentes.
- `PacoteExportacaoZip(cfg_plot, preset_id=..., metadados=...)` (`.adicionar_csv`, `.adicionar_figura`, `.adicionar_texto`, `.adicionar_json`, `.registrar_aviso`, `.finalizar()`) e `empacotar_zip_em_memoria(...)`.
- `nome_seguro_arquivo(texto)`, `dataframe_para_csv_bytes(df, cfg_plot)`, `figura_para_bytes(fig, cfg_plot)`.
- Presets disponíveis: `sidebar_global`, `artigo_nature_okabe`, `artigo_duplo_tol`, `tese_abnt`, `apresentacao_slides`, `impressao_pb`.
- Paletas disponíveis: `origin_classico`, `okabe_ito`, `tol_bright`, `tol_muted`, `grayscale_pub`.

### `core/ui.py` & `core/plotting.py`
- `painel_entrada(...)`, `cabecalho_secao(...)`, `linha_metricas(...)`, `msg_sem_dados(...)`, `msg_aviso(...)`, `msg_erro_leitura(...)`, `legenda_origin(...)`.
- `aplicar_estilo_origin(...)`, `botao_download_csv(...)`, `botao_download_figura(...)`, `fmt_num(...)`, `fmt_cientifico(...)`.
- Opcional: `with sessao_resultados("Tecnica", "id_addon", cfg_efetivo, estado.key("reg")) as coletor:` para publicar métricas escalares no `addon_relatorio_consolidado.py`.

---

## 6. Respeito Integral a `cfg_plot`

Todo gráfico e exportação deve respeitar as chaves recebidas em `cfg_plot` (ou `cfg_efetivo` devolvido por `seletor_preset_ui`):
- **Tipografia e eixos:** `font_family`, `font_labels`, `font_ticks`, `font_legend`, `spine_lw`, `tick_dir`, `ticks_top_right`, `minor_ticks`, `grid_style`.
- **Formatação numérica:** `usar_virgula` (nos ticks/métricas/tabelas exibidas) e `csv_br` (nos CSVs baixados: `;` + `,` + `utf-8-sig` vs. `,` + `.` + `utf-8`).
- **Figura e exportação:** `fig_w`, `fig_h`, `export_dpi`, `export_fmt` (`PNG`, `PDF`, `SVG`, `TIFF`), `transparent_bg`.
- **Extras de preset:** `palette`, `palette_id`, `line_width`, `marker_size`, `preset_id`, `preset_nome`.

---

## 7. Validação Final Obrigatória

Antes de considerar qualquer novo add-on ou modificação concluída:

1. Escreva testes unitários das funções puras (cálculo + geração de figura com backend `Agg` e `plt.close(fig)`) em `tests/test_<modulo>.py`.
2. Execute a suíte completa no ambiente virtual do projeto:
   ```bash
   # Windows:
   .venv\Scripts\python.exe -m pytest tests -v

   # Linux / macOS:
   .venv/bin/python -m pytest tests -v
   ```
3. Confirme que `tests/test_addon_contract.py` e todos os demais testes passam sem falhas antes de responder ao usuário.

---

## 8. Fluxo de Contribuição e Branches

1. **Sem commit direto na `main`:** toda contribuição deve ocorrer em uma branch separada e entrar via **Pull Request**, validado pelo workflow `.github/workflows/tests.yml` (que executa `pytest tests -v`).
2. **Add-ons da comunidade entram em `community_addons/`:** nunca envie novos add-ons diretamente em `addons/` por padrão — salve o arquivo em `community_addons/<nome>.py`, atualize a tabela em `community_addons/README.md` e preencha o checklist de `.github/PULL_REQUEST_TEMPLATE.md`.
3. **Add-ons privados ou experimentais:** permanecem apenas localmente na pasta `addons/` do pesquisador (fora do controle de versão compartilhado / sem poluir os módulos padrão da suíte).
