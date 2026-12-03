## Resumo

<!-- Descreva brevemente o add-on ou melhoria submetida (técnica, equipamento, métricas e gráficos gerados). -->

- **Técnica / Área:**
- **Arquivo(s) principal(is):**

## Checklist Obrigatório para Add-ons da Comunidade

- [ ] Novo add-on salvo em `community_addons/` (sem `_` no início do nome e **não** diretamente em `addons/`).
- [ ] Tabela-catálogo em `community_addons/README.md` atualizada (`Arquivo`, `Técnica / Área`, `Autor`, `Dependências Extras`, `Descrição`).
- [ ] Contrato obrigatório respeitado (`TITLE`, `ICON`, `ORDER`, `render(cfg_plot)` baseado em `addons/_template_addon.py`), sem `st.sidebar`, sem `st.rerun()` desnecessário e sem caminhos locais hardcoded.
- [ ] Testes automatizados executados localmente com sucesso (`pytest tests -v`, incluindo `tests/test_addon_contract.py`).
- [ ] Nenhuma alteração não solicitada em `app.py`, `core/` ou add-ons existentes em `addons/`.
