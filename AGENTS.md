# AGENTS.md — Regras de Arquitetura para Agentes de Código (`lab-suite`)

Este arquivo define as regras inegociáveis para criar ou manter módulos na plataforma modular `lab-suite` (Streamlit + análise científica em Ciência de Materiais). Leia-o integralmente antes de escrever código.

---

## 1. Mapa Rápido do Repositório

- `app.py`: carregador dinâmico (`_listar_arquivos_addons`, `_importar_addons`), ignora arquivos iniciados por `_`, ordena abas por `(ORDER, TITLE.lower(), filename)`, envolve cada `render(cfg_plot)` em `@st.fragment`, gerencia a barra lateral global (`render_sidebar_global`) e descarta `core` / `core.*` de `sys.modules` a cada reimportação.
- `core/`: motor compartilhado da suíte:
  - `core/addon_utils.py`: estado isolado, leitura tabular flexível, metadados, presets na UI, estilo OriginPro e exportação `.zip`.
  - `core/estilo.py` & `core/presets_export.py`: motor puro/headless de estilo OriginPro, formatação numérica, paletas acessíveis (Okabe-Ito, Paul Tol) e `PacoteExportacaoZip`.
  - `core/i18n.py`: catálogo de internacionalização 100% *headless* (sem importar `streamlit`), carregando `locales/{pt_br,en,es,fr,ru}.json`.
  - `core/ui.py` & `core/plotting.py`: `painel_entrada`, `uploader_arquivos`, `render_controle_series`, `cabecalho_secao`, `linha_metricas`, `sessao_resultados`, `botao_download_csv`/`figura` e `aplicar_estilo_origin`/`fmt_num`.
  - `core/upload_store.py`: persistência headless em sessão para uploads (`_suite_uploads_sessao`) e parâmetros fixos (`_suite_params_sessao`) apenas com tipos primitivos.
  - `core/parsers.py`: detector multi-dialeto de tabelas científicas (`ler_arquivo_cientifico`, `OpcoesParser`).
  - `core/resultados.py`, `core/eis_share.py`, `core/ui_theme.py`, `core/versao.py`, `core/lote.py`, `core/lote_tecnicas.py`: registro consolidado entre abas, compartilhamento EIS, temas/preferências e motor de lote dinâmico via `get_batch_spec()`.
  - `core/eis_core.py`, `core/iv_core.py`, `core/it_core.py`, `core/uvvis_core.py`: núcleos quantitativos puros (EIS, I×V, I×t e UV-Vis).
- `locales/`: catálogos JSON de tradução da interface (`pt_br.json`, `en.json`, `es.json`, `fr.json` e `ru.json`).
- `addons/`: módulos ativos carregados como abas sem numeração no arquivo (`addon_iv_dc.py`, `addon_it_transiente.py`, `addon_eis_solartron.py`, `addon_zview_preditor.py`, `addon_uvvis.py`, `addon_eis_quantitativo.py`, `addon_impedancia_solartron.py` com `ORDER` `10`–`80`; `addon_lote_amostras.py` `980`; `addon_relatorio_consolidado.py` `990`; `addon_montador_paineis.py` `995`) e `addons/_template_addon.py`.
  - **Regra de nomenclatura:** novos módulos **não devem** usar numeração fixa no nome do arquivo (use `snake_case`, sem `_` inicial, ex.: `addon_ofet_transistores.py`), controlando a posição da aba por `ORDER` (faixa livre `90`–`970`; `70` é usado pelo EGT comunitário).
- `community_addons/`: biblioteca opcional de add-ons da comunidade (`community_addons/README.md`), ativável pela barra lateral (**🌐 Biblioteca da Comunidade**) sem copiar para `addons/` e validada por `tests/test_addon_contract.py`.
- `report_extensions/`: scripts opcionais acopláveis ao Relatório Consolidado (`addon_relatorio_consolidado.py`).
- `tests/`: suíte `pytest` cobrindo contratos (`test_addon_contract.py`), pureza *headless* (`test_headless_core.py`), persistência (`test_persistencia_uploads.py`, `test_persistencia_parametros.py`), i18n (`test_i18n.py`), núcleos, parsers, lote e casos de borda.
- `docs/`: `docs/CRIANDO_ADDONS.md` e `docs/CRIAR_ADDON_COM_IA.md`.
- `.github/`: CI automatizado em `.github/workflows/tests.yml` (`push` e `pull_request` para `main`) e `.github/PULL_REQUEST_TEMPLATE.md`.

---

## 2. Contrato Obrigatório de Todo Add-on

Todo módulo em `addons/addon_<tecnica>.py` ou `community_addons/addon_<tecnica>.py` (nome descritivo em `snake_case`, **sem numeração fixa** no arquivo e sem `_` inicial) **deve** definir no nível de módulo:

1. `TITLE`: `str` não vazia (ex.: `"7. Transistores (OFET)"`).
2. `ICON`: `str` não vazia (ex.: `"🔌"`).
3. `ORDER`: `int` ou `float` finito, **nunca `bool`** (ex.: `90`).
4. `def render(cfg_plot: dict) -> None:` aceitando ao menos 1 parâmetro posicional (`cfg_plot`).

**Ponto de partida obrigatório:** copie e adapte [`addons/_template_addon.py`](addons/_template_addon.py). Não invente uma estrutura paralela do zero.

### Contrato de Internacionalização

- Toda string visível ao usuário em add-ons e helpers de UI deve passar por `_tr(...)` / `core.i18n.t(...)`, usando chaves presentes nos cinco catálogos em `locales/`.
- Em seletores (`st.radio`, `st.selectbox`, `st.multiselect`), mantenha valores internos estáveis e traduza somente a exibição via `format_func`.
- Traduza cabeçalhos exibidos em `st.dataframe` por `column_config`, sem renomear as colunas exportadas.
- Inclua o idioma ativo em caches e assinaturas de arquivos `.zip`.
- Toda chave nova deve existir nos cinco catálogos e ter paridade validada por `tests/test_i18n.py`.

### Contrato Opcional de Integração em Lote (`get_batch_spec()`)

Para que um add-on (oficial em `addons/` ou comunitário ativo em `community_addons/`) participe do **Processamento em Lote** sem alterar `core/`, exponha no nível de módulo a função `get_batch_spec() -> TecnicaLote` (Camada 1 pura, **sem chamadas `st.*`**):

- **Imports lazy para sobreviver ao hot-reload:** importe `TecnicaLote`, `SaidaLote`, `ParametroLote`, `SubResultado` e helpers (`por_arquivo_e_media`, `rotulo_serie_grupo`, `aplicar_titulo_se_houver`, `MARCADORES_CONJUNTA`) de `core.lote` **dentro** de `get_batch_spec()` e de `calcular`/`gerar_figura_grupo`, nunca no topo do arquivo.
- **Campos obrigatórios de `TecnicaLote`:** `id` (`^[a-z0-9][a-z0-9_-]*$`), `rotulo`, `tecnica_resultados`, `extensoes`, `palavras_chave`, `saidas` (`SaidaLote`), `saidas_padrao`, `parametros_padrao`, `parsear(conteudo, nome, opcoes_parser, params)` e `calcular(grupo, params) -> List[SubResultado]`.
- **Parâmetros declarativos (`parametros_schema`):** tupla de `ParametroLote` nos tipos `"bool"`, `"int"`, `"float"`, `"select"`, `"text"` e `"range_optional"` (com suporte a `visivel_se=(chave_controladora, valor)` declarando o controlador antes dos dependentes). Evite `render_parametros` salvo necessidade real de UI condicional complexa.
- **Ganchos opcionais:** `gerar_saida`, `gerar_figura_grupo`, `preparar_subs_exibicao`, `exportar_zip_extra` e `substitui_zip_figuras_padrao`. Mantenha fundo branco (`fig.patch.set_facecolor("white")`) nas figuras geradas em lote.

---

## 3. Regras Inegociáveis e Proibições Estritas

1. **PROIBIDO usar `st.sidebar` dentro de add-ons.**
   - `tests/test_addon_contract.py` falha por AST (`_usa_st_sidebar`) em `addons/` e `community_addons/`; os validadores AST de `app.py` e `addon_relatorio_consolidado.py` também bloqueiam `st.rerun` e aliases de `streamlit`.
   - Controles específicos da técnica devem ficar dentro da própria aba (`st.expander`, `st.columns`, `st.tabs`).
2. **PROIBIDO usar caminhos locais hardcoded.**
   - Nunca leia ou grave em `C:\...`, `/Users/...` ou diretórios locais fixos.
   - Use `painel_entrada(...)` ou `uploader_arquivos(...)` (`persistir=True`) para arquivos analíticos em memória (`arq.getvalue()`), e exporte via `io.BytesIO` + `st.download_button`.
3. **PROIBIDO chamar `st.rerun()` desnecessariamente.**
   - Cada aba já roda isolada em `@st.fragment` criado pelo `app.py`. Chamar `st.rerun()` sem motivo quebra o fluxo reativo do fragmento.
4. **PROIBIDO guardar instâncias de classes customizadas em `st.session_state` (ou retorná-las de `@st.cache_data`).**
   - Como `app.py` remove `core` e `core.*` de `sys.modules` ao recarregar, armazene apenas primitivos, `bytes`, `dict`, `list`, `tuple` ou `pd.DataFrame` (`core/upload_store.py` instancia `ArquivoEmMemoria` apenas fora do `session_state`).
5. **OBRIGATÓRIO fechar figuras Matplotlib.**
   - Use `try...finally: plt.close(fig)` após `st.pyplot(fig)`, `try...except: plt.close(fig); raise` em plotadores puros, `fig.tight_layout()` (nunca `plt.tight_layout()` global) e `fechar_figuras=True` nas exportações.
6. **Não altere add-ons existentes, `app.py` nem `core/`** ao criar um add-on novo, a menos que o usuário peça explicitamente (ex.: integração em lote). Nunca mute `cfg_plot` in-place.
7. **Dependências oficiais (`requirements.txt`):** `streamlit`, `numpy`, `pandas`, `matplotlib`, `scipy`, `xlrd`. `.xls` usa `xlrd` nativamente; apenas `.xlsx` depende do `openpyxl` opcional (que emite aviso se ausente).
8. **Pureza *headless* de `core/` e zero imports privados cruzados:** módulos científicos/estruturais de `core/` devem importar com `sys.modules["streamlit"] = None`, e `from core.<mod> import _...` entre módulos é proibido em todo o repositório (`tests/test_headless_core.py`).

---

## 4. Arquitetura Obrigatória em Duas Camadas

Separe estritamente cálculo científico de interface gráfica:

1. **Camada 1 — Funções puras (física, matemática, parsing de domínio, plotagem e i18n):**
   - Declaradas no topo do add-on (ou em `core/<tecnica>_core.py` se reutilizadas pelo lote).
   - **Zero chamadas `st.*`.** Recebem `pd.DataFrame`, `np.ndarray` e `cfg_plot` e retornam métricas (`dict`/`pd.DataFrame`) ou `matplotlib.figure.Figure`.
   - `core/i18n.py` também pertence à Camada 1: é 100% *headless*, não importa `streamlit` e carrega os catálogos JSON de `locales/`.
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

### `core/estilo.py`, `core/ui.py` & `core/plotting.py`
- `core/estilo.py`: `aplicar_estilo_origin`, `legenda_origin`, `fmt_num`, `fmt_cientifico`, `formatar_eixo_freq_bode` (100% *headless*, reexportados em `plotting.py`).
- `core/ui.py`: `painel_entrada(...)`, `uploader_arquivos(...)`, `render_controle_series(...)`, `cabecalho_secao(...)`, `linha_metricas(...)`, `msg_sem_dados(...)`, `msg_aviso(...)`, `msg_erro_leitura(...)`.
- `core/plotting.py`: `botao_download_csv(...)`, `botao_download_figura(...)`.
- Opcional: `with sessao_resultados("Tecnica", "id_addon", cfg_efetivo, estado.key("reg")) as coletor:` para publicar no `addon_relatorio_consolidado.py`.

### `core/upload_store.py` (Persistência entre Abas)
- **Uploads (`_suite_uploads_sessao`):** automático em `painel_entrada`/`uploader_arquivos` (`persistir=True`, tetos de **50 MB/slot** e **150 MB globais**, somente primitivos em sessão + `ArquivoEmMemoria` efêmero na resolução).
- **Parâmetros fixos (`_suite_params_sessao`):** persista apenas geometria, constantes físicas, `OpcoesParser` e opções fechadas de método (nunca sliders de domínio, `data_editor` ou seletores dinâmicos de arquivos):
  - **Padrão A (widgets com `value=`/`index=`):** nunca pré-escreva `st.session_state[key]`; leia/sanitize via `obter_indice_opcao_sessao` / `obter_numero_sessao` / `obter_bool_sessao`, passe em `value=`/`index=` e grave o retorno via `salvar_param_sessao`.
  - **Padrão B (somente widgets sem `value=`/`index=`):** restaure com `restaurar_widgets_sem_default_sessao` apenas quando `key not in st.session_state`.
  - **Preservação e modos:** não limpe parâmetros fixos em *Limpar arquivos* ou `_podar_estado_*`; em add-ons bimodais, espelhe `modo_trabalho` em chave não-widget (`modo_salvo`) antes do `st.radio`.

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
3. Confirme que `tests/test_addon_contract.py`, `tests/test_headless_core.py` e todos os demais testes passam sem falhas antes de responder ao usuário.

---

## 8. Fluxo de Contribuição e Branches

1. **Sem commit direto na `main`:** toda contribuição deve ocorrer em uma branch separada e entrar via **Pull Request**, validado pelo workflow `.github/workflows/tests.yml` (que executa `pytest tests -v`).
2. **Add-ons da comunidade entram em `community_addons/`:** nunca envie novos add-ons diretamente em `addons/` por padrão — salve o arquivo em `community_addons/<nome>.py`, atualize a tabela em `community_addons/README.md` e preencha o checklist de `.github/PULL_REQUEST_TEMPLATE.md`.
3. **Add-ons privados ou experimentais:** permanecem apenas localmente na pasta `addons/` do pesquisador (fora do controle de versão compartilhado / sem poluir os módulos padrão da suíte).
