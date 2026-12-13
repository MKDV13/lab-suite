# Biblioteca de Add-ons da Comunidade (`community_addons/`)

Esta pasta reúne **add-ons opcionais criados pela comunidade** de Ciência de Materiais para o `lab-suite`.

> **Importante:** o `app.py` **não** carrega os arquivos de `community_addons/` automaticamente ao iniciar a aplicação. Isso mantém a instalação padrão enxuta e permite que cada pesquisador instale apenas as técnicas que precisa. Todos os módulos submetidos aqui são validados automaticamente por [`tests/test_addon_contract.py`](../tests/test_addon_contract.py) e pelo CI do GitHub.

---

## Como Instalar um Add-on da Comunidade

Escolha uma das formas abaixo:

1. **Ativação direta na barra lateral (recomendado — sem copiar arquivos):**
   - Abra a aplicação, expanda **🌐 Biblioteca da Comunidade** na barra lateral esquerda e ative o módulo desejado (preserva atualizações via Git).
2. **Pelo instalador da interface:**
   - Expanda **🧩 Instalar / Gerenciar Add-ons** na barra lateral, selecione o arquivo `.py` desejado dentro de `community_addons/` e clique em **📥 Validar e Instalar Add-on(s)**.
3. **Por cópia manual:**
   - Copie o arquivo `.py` desejado de `community_addons/` para a pasta `addons/` (sem `_` no início do nome).
   - Inicie o `lab-suite` ou clique em **🔄 Recarregar Pasta addons/** na barra lateral.

> Se o add-on listar bibliotecas na coluna **Dependências Extras** abaixo, instale-as no ambiente virtual (`.venv`) antes de executá-lo.

---

## Catálogo de Add-ons da Comunidade

| Arquivo | Técnica / Área | Autor | Dependências Extras | Descrição |
| :--- | :--- | :--- | :--- | :--- |
| [`addon_egt_transferencia.py`](addon_egt_transferencia.py) | Transistores de Porta Eletrolítica (EGTs) / Transferência | [@oOmoringa](https://github.com/oOmoringa) | `xlrd` *(incluso no `requirements.txt`)* | Leitura nativa de planilhas multi-aba (`.xls`) do Keithley 4200, plotagem Double-Y (IDS e IGS vs. VGS) com diferenciação Ida/Volta e legenda isolada para publicação no padrão Origin, segmentação Ida/Volta, análise de histerese, comparação de figuras de mérito (por curva ou média ± DP por amostra) e extração de Ion/Ioff, SS, Vth, mobilidade de saturação ($\mu_{\text{sat}}$ e $\mu C_i$) e gm,max. |
<!-- Adicione uma linha acima no seu Pull Request ao submeter um novo add-on -->

---

## Como Contribuir com um Novo Add-on

- **Sem commits diretos na `main`:** crie uma branch e envie sua contribuição via **Pull Request**.
- Salve o novo módulo em **`community_addons/`** (e não diretamente em `addons/`) usando nome descritivo em `snake_case` **sem numeração fixa** e sem `_` inicial (ex.: `addon_ofet_transistores.py`, com `ORDER` na faixa livre `90`–`970`). Add-ons privados ou experimentais devem ficar apenas localmente na sua pasta `addons/`.
- Baseie-se em [`addons/_template_addon.py`](../addons/_template_addon.py) e siga as regras de [`AGENTS.md`](../AGENTS.md) (veja também [`docs/CRIAR_ADDON_COM_IA.md`](../docs/CRIAR_ADDON_COM_IA.md) e [`docs/CRIANDO_ADDONS.md`](../docs/CRIANDO_ADDONS.md)).
- Atualize a tabela-catálogo acima com os dados do seu add-on.
- Antes de abrir o Pull Request, valide tudo localmente:
  ```bash
  .venv\Scripts\python.exe -m pytest tests -v
  ```
