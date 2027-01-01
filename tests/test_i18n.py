# -*- coding: utf-8 -*-
"""
tests/test_i18n.py
Testes da fundação de internacionalização (i18n) do Lab Suite:
  1. Pureza 100% headless de `core.i18n` (e `core.plotting`) sem `streamlit`.
  2. Paridade exata de chaves e placeholders `{...}` entre todos os idiomas em `SUPPORTED_LOCALES`.
  3. Fallbacks seguros de `t()` e `translate_addon_title()`, normalização e interpolação.
  4. Persistência e retrocompatibilidade de `"idioma"` em `.lab_suite_prefs.json` + callback de `app.py`.
  5. Integração de tradução em EN para `app._rotulos_abas_unicos`, `core.plotting` e `core.ui`,
     preservando nomes técnicos de arquivos exportados.
"""

from __future__ import annotations

import json
import re
import string
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Set

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

import app  # noqa: E402
from core import i18n  # noqa: E402
from core import plotting as CP  # noqa: E402
from core import ui as UI  # noqa: E402
from core import ui_theme  # noqa: E402


def _extrair_placeholders(texto: str) -> Set[str]:
    """Extrai o conjunto de nomes de placeholders `{...}` de uma string de formato Python."""
    formatter = string.Formatter()
    nomes: Set[str] = set()
    for _literal, field_name, _format_spec, _conversion in formatter.parse(texto):
        if field_name is not None:
            nomes.add(field_name)
    return nomes


class TestHeadlessI18n:
    def test_importa_e_usa_core_i18n_sem_streamlit(self):
        script = r"""
import sys
sys.modules["streamlit"] = None

from core import i18n
from core import plotting

assert i18n.DEFAULT_LOCALE == "pt_br"
assert i18n.SUPPORTED_LOCALES == ("pt_br", "en", "es", "fr", "ru")
assert i18n.t("app.page_title", lang="en") == "Modular Analytical Suite"
assert i18n.t("app.page_title", lang="es") != "app.page_title"
assert i18n.t("app.page_title", lang="fr") != "app.page_title"
assert i18n.t("app.page_title", lang="ru") != "app.page_title"
assert i18n.translate_addon_title("addon_lote_amostras", "Fallback", lang="en") == "Batch Processing"
assert plotting is not None
assert sys.modules.get("streamlit") is None
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(RAIZ_PROJETO),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Falha headless em core.i18n:\n{proc.stderr}\n{proc.stdout}"

    def test_importa_core_parsers_sem_streamlit(self):
        script = r"""
import sys
sys.modules["streamlit"] = None

from core import parsers

assert parsers.OpcoesParser().sep == "auto"
assert sys.modules.get("streamlit") is None
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(RAIZ_PROJETO),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Falha ao importar core.parsers sem streamlit:\n{proc.stderr}\n{proc.stdout}"


class TestParidadeCatalogos:
    def test_paridade_exata_das_chaves_core_parsers_nos_idiomas_suportados(self):
        esperadas = {
            "core.parsers.expander_title",
            "core.parsers.option_sep_auto",
            "core.parsers.option_sep_comma",
            "core.parsers.option_sep_semicolon",
            "core.parsers.option_sep_tab",
            "core.parsers.option_sep_spaces",
            "core.parsers.option_decimal_auto",
            "core.parsers.option_decimal_point",
            "core.parsers.option_decimal_comma",
            "core.parsers.option_encoding_auto",
            "core.parsers.option_encoding_utf8",
            "core.parsers.option_encoding_cp1252",
            "core.parsers.option_encoding_latin1",
            "core.parsers.option_encoding_utf16",
            "core.parsers.label_separator",
            "core.parsers.label_decimal",
            "core.parsers.label_encoding",
            "core.parsers.label_skip_extra",
            "core.parsers.diagnostic_sep_tab",
            "core.parsers.diagnostic_sep_spaces",
            "core.parsers.diagnostic_sep_comma",
            "core.parsers.diagnostic_sep_semicolon",
            "core.parsers.diagnostic_caption",
            "core.parsers.default_first_file",
            "core.parsers.diagnostic_yes",
            "core.parsers.diagnostic_no",
            "core.parsers.raw_lines_title",
            "core.parsers.raw_preview_title",
        }
        i18n.clear_locale_cache()
        for locale in i18n.SUPPORTED_LOCALES:
            catalogo = i18n.load_locale(locale)
            declaradas = {chave for chave in catalogo if chave.startswith("core.parsers.")}
            assert declaradas == esperadas, (
                f"Chaves core.parsers divergentes em {locale}: "
                f"faltando={sorted(esperadas - declaradas)}, sobrando={sorted(declaradas - esperadas)}"
            )

    def test_paridade_exata_de_chaves_e_placeholders_entre_todos_idiomas(self):
        assert i18n.SUPPORTED_LOCALES == ("pt_br", "en", "es", "fr", "ru")
        i18n.clear_locale_cache()

        catalogos = {loc: i18n.load_locale(loc) for loc in i18n.SUPPORTED_LOCALES}
        pt = catalogos["pt_br"]
        assert len(pt) > 0
        chaves_pt = set(pt.keys())

        for loc, cat in catalogos.items():
            assert len(cat) > 0, f"Catálogo vazio: {loc}"
            chaves_loc = set(cat.keys())
            assert chaves_pt == chaves_loc, (
                f"Diferença de chaves entre pt_br e {loc}:\n"
                f"  Apenas em pt_br: {sorted(chaves_pt - chaves_loc)}\n"
                f"  Apenas em {loc}: {sorted(chaves_loc - chaves_pt)}"
            )

            # Todos os valores devem ser strings não vazias e manter os mesmos placeholders
            for chave in sorted(chaves_pt):
                assert isinstance(cat[chave], str) and cat[chave].strip(), f"Valor vazio em {loc}: {chave}"
                assert _extrair_placeholders(pt[chave]) == _extrair_placeholders(cat[chave]), (
                    f"Placeholders divergentes para '{chave}': "
                    f"pt_br={_extrair_placeholders(pt[chave])} vs {loc}={_extrair_placeholders(cat[chave])}"
                )

        # Todos os namespaces obrigatórios estão presentes
        for prefixo in ("app.", "sidebar.", "ui.", "plotting.", "addons."):
            assert any(k.startswith(prefixo) for k in chaves_pt), f"Namespace ausente: {prefixo}"

        # Todos os add-ons oficiais e comunitários atuais possuem título traduzido em todos os idiomas
        for pasta in ("addons", "community_addons"):
            for arq in sorted((RAIZ_PROJETO / pasta).glob("*.py")):
                if arq.name.startswith("_"):
                    continue
                chave_addon = f"addons.{arq.stem}.title"
                for loc, cat in catalogos.items():
                    assert chave_addon in cat, f"Faltando tradução {loc} para {chave_addon}"

    def test_arquivos_json_sao_validos_e_utf8(self):
        for loc in i18n.SUPPORTED_LOCALES:
            caminho = i18n.LOCALES_DIR / f"{loc}.json"
            assert caminho.is_file()
            dados = json.loads(caminho.read_text(encoding="utf-8"))
            assert isinstance(dados, dict)


class TestFallbacksEInterpolacao:
    def test_normalizacao_labels_e_fallbacks_seguros(self):
        assert i18n.normalize_locale("en") == "en"
        assert i18n.normalize_locale("  EN ") == "en"
        assert i18n.normalize_locale("pt-BR") == "pt_br"
        assert i18n.normalize_locale("es") == "es"
        assert i18n.normalize_locale("  ES ") == "es"
        assert i18n.normalize_locale("fr") == "fr"
        assert i18n.normalize_locale("  FR ") == "fr"
        assert i18n.normalize_locale("ru") == "ru"
        assert i18n.normalize_locale("  RU ") == "ru"
        assert i18n.normalize_locale("de") == "pt_br"
        assert i18n.normalize_locale(None) == "pt_br"
        assert i18n.normalize_locale(123) == "pt_br"

        assert i18n.get_locale_label("pt_br") == "Português (BR)"
        assert i18n.get_locale_label("en") == "English"
        assert i18n.get_locale_label("es") == "Español"
        assert i18n.get_locale_label("fr") == "Français"
        assert i18n.get_locale_label("ru") == "Русский"
        assert i18n.get_locale_label("invalido") == "Português (BR)"

        # Chave ausente -> própria chave
        assert i18n.t("chave.inexistente.xyz", lang="pt_br") == "chave.inexistente.xyz"
        assert i18n.t("chave.inexistente.xyz", lang="en") == "chave.inexistente.xyz"

        # Idioma inválido -> fallback pt_br
        assert i18n.t("app.page_title", lang="klingon") == i18n.t("app.page_title", lang="pt_br")

        # Interpolação correta e erro de formatação sem exceção
        assert i18n.t("plotting.download_figure_label", lang="en", fmt="PNG", dpi=300) == "📥 Download Figure (PNG • 300 DPI)"
        # Placeholder faltando não lança KeyError
        assert "{dpi}" in i18n.t("plotting.download_figure_label", lang="en", fmt="PNG")
        # Chave vazia/None
        assert i18n.t("") == ""
        assert i18n.t(None) == ""  # type: ignore[arg-type]

    def test_fallback_de_chave_ausente_em_en_cai_para_pt_br(self, monkeypatch):
        i18n.clear_locale_cache()
        orig_load = i18n.load_locale

        def _fake_load(lang: str):
            if lang == "en":
                return {"only.en": "Hello"}
            return {"only.pt": "Somente PT", "only.en": "Olá"}

        monkeypatch.setattr(i18n, "load_locale", _fake_load)
        assert i18n.t("only.en", lang="en") == "Hello"
        assert i18n.t("only.pt", lang="en") == "Somente PT"
        assert i18n.t("missing.key", lang="en") == "missing.key"
        monkeypatch.setattr(i18n, "load_locale", orig_load)

    def test_translate_addon_title(self):
        assert i18n.translate_addon_title("addon_lote_amostras", "Fallback", lang="pt_br") == "Processamento em Lote"
        assert i18n.translate_addon_title("addon_lote_amostras", "Fallback", lang="en") == "Batch Processing"
        assert i18n.translate_addon_title("addons.addon_montador_paineis", "Fallback", lang="en") == "Panel Builder"
        assert i18n.translate_addon_title("addon_relatorio_consolidado.py", "Fallback", lang="en") == "Consolidated Report"
        assert i18n.translate_addon_title("addon_desconhecido", "Título Original", lang="en") == "Título Original"
        assert i18n.translate_addon_title("", "Título Original", lang="en") == "Título Original"


class TestPersistenciaIdioma:
    def test_retrocompatibilidade_sem_chave_idioma_e_roundtrip(self, tmp_path):
        arq = tmp_path / ".lab_suite_prefs.json"

        # Arquivo antigo sem "idioma" continua exatamente retrocompatível
        arq.write_text(
            json.dumps({"theme": "lab_light", "enabled_community_addons": ["a.py"]}),
            encoding="utf-8",
        )
        lido_antigo = ui_theme.carregar_preferencias(arq)
        assert lido_antigo == {"theme": "lab_light", "enabled_community_addons": ["a.py"]}
        assert ui_theme.obter_idioma(lido_antigo) == "pt_br"

        # Idioma inválido no JSON é normalizado para "pt_br"
        arq.write_text(
            json.dumps({"theme": "lab_dark", "enabled_community_addons": [], "idioma": "jp"}),
            encoding="utf-8",
        )
        lido_inv = ui_theme.carregar_preferencias(arq)
        assert lido_inv["idioma"] == "pt_br"

        # Atualização e roundtrip preservam theme, community add-ons e plot_prefs
        prefs_com_plot, _ = ui_theme.atualizar_plot_prefs(lido_antigo, {"export_dpi": 600})
        prefs_en, mudou = ui_theme.atualizar_idioma(prefs_com_plot, "en")
        assert mudou is True
        assert prefs_en["idioma"] == "en"
        assert prefs_en["theme"] == "lab_light"
        assert prefs_en["enabled_community_addons"] == ["a.py"]
        assert ui_theme.obter_plot_prefs(prefs_en)["export_dpi"] == 600

        # Sem mudança -> mudou=False
        _, mudou_igual = ui_theme.atualizar_idioma(prefs_en, "EN")
        assert mudou_igual is False

        assert ui_theme.salvar_preferencias(prefs_en, arq) is True
        recarregado = ui_theme.carregar_preferencias(arq)
        assert recarregado["idioma"] == "en"
        assert ui_theme.obter_idioma(recarregado) == "en"

        # resetar_plot_prefs preserva "idioma"
        resetado = ui_theme.resetar_plot_prefs(recarregado)
        assert resetado["idioma"] == "en"

    def test_callback_ao_trocar_idioma_salva_em_disco_sem_rerun(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            app.st,
            "rerun",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("st.rerun não deve ser chamado")),
        )
        arq = tmp_path / ".lab_suite_prefs.json"
        ui_theme.salvar_preferencias({"theme": "lab_dark", "enabled_community_addons": []}, arq)

        estado: Dict[str, Any] = {"glb_ui_idioma": "en"}
        app._ao_trocar_idioma(estado=estado, caminho_prefs=arq)

        assert estado["idioma"] == "en"
        assert ui_theme.carregar_preferencias(arq)["idioma"] == "en"

    @pytest.mark.parametrize("idioma", ["es", "fr", "ru"])
    def test_normalizacao_e_persistencia_es_fr_e_ru(self, tmp_path, idioma):
        arq = tmp_path / ".lab_suite_prefs.json"

        assert ui_theme.IDIOMAS_VALIDOS == ("pt_br", "en", "es", "fr", "ru")
        assert ui_theme.normalizar_idioma(idioma) == idioma
        assert ui_theme.normalizar_idioma(f"  {idioma.upper()} ") == idioma

        sanit = ui_theme.sanitizar_preferencias(
            {"theme": "lab_light", "enabled_community_addons": [], "idioma": f" {idioma.upper()} "}
        )
        assert sanit["idioma"] == idioma

        base = {"theme": "lab_dark", "enabled_community_addons": ["x.py"]}
        prefs, mudou = ui_theme.atualizar_idioma(base, idioma)
        assert mudou is True
        assert prefs["idioma"] == idioma
        assert ui_theme.salvar_preferencias(prefs, arq) is True

        recarregado = ui_theme.carregar_preferencias(arq)
        assert recarregado["idioma"] == idioma
        assert ui_theme.obter_idioma(recarregado) == idioma

        _, mudou_igual = ui_theme.atualizar_idioma(recarregado, idioma.upper())
        assert mudou_igual is False

        resetado = ui_theme.resetar_plot_prefs(recarregado)
        assert resetado["idioma"] == idioma


class TestIntegracaoTraducaoShellECore:
    def test_rotulos_abas_unicos_traduz_em_ingles(self):
        addons = [
            {"stem": "addon_lote_amostras", "filename": "addon_lote_amostras.py", "icon": "🗂️", "title": "Processamento em Lote", "order": 980},
            {"stem": "addon_montador_paineis", "filename": "addon_montador_paineis.py", "icon": "🧩", "title": "Montador de Painéis", "order": 995},
            {"stem": "addon_custom_xyz", "filename": "addon_custom_xyz.py", "icon": "🧪", "title": "Custom XYZ", "order": 500},
        ]
        assert app._rotulos_abas_unicos(addons, lang="pt_br") == [
            "🗂️ Processamento em Lote",
            "🧩 Montador de Painéis",
            "🧪 Custom XYZ",
        ]
        assert app._rotulos_abas_unicos(addons, lang="en") == [
            "🗂️ Batch Processing",
            "🧩 Panel Builder",
            "🧪 Custom XYZ",
        ]

    def test_plotting_e_ui_traduzem_em_ingles_sem_alterar_nomes_de_arquivo(self, monkeypatch):
        estado_fake: Dict[str, Any] = {"idioma": "en"}
        downloads: List[Dict[str, Any]] = []
        botoes: List[Dict[str, Any]] = []
        infos: List[str] = []

        monkeypatch.setattr(CP.st, "session_state", estado_fake)
        monkeypatch.setattr(CP.st, "columns", lambda spec: tuple(CP.st for _ in spec))
        monkeypatch.setattr(CP.st, "download_button", lambda **kw: downloads.append(kw))
        monkeypatch.setattr(CP.st, "button", lambda label, **kw: botoes.append({"label": label, **kw}) or False)

        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        try:
            ax.plot([0, 1], [0, 1], label="Sample A")
            cfg = {"export_fmt": "PNG", "export_dpi": 150, "legend_mode": "interna", "csv_br": False}
            CP.botao_download_figura(fig, "Curva_Teste", cfg, "k_i18n", permitir_painel=True)
            assert downloads[0]["label"] == "📥 Download Figure (PNG • 150 DPI)"
            assert downloads[0]["file_name"] == "Curva_Teste.png"
            assert downloads[1]["label"] == "🏷️ Legend (PNG)"
            assert downloads[1]["file_name"] == "Curva_Teste_legenda.png"
            assert botoes[0]["label"] == "➕ Panel"

            downloads.clear()
            CP.botao_download_csv(pd.DataFrame({"x": [1]}), "Dados_Teste", cfg, "k_csv")
            assert downloads[0]["label"] == "📊 Download Consolidated Table (.CSV)"
            assert downloads[0]["file_name"] == "Dados_Teste.csv"
        finally:
            plt.close(fig)

        # core/ui.py em EN
        monkeypatch.setattr(UI.st, "session_state", estado_fake)
        monkeypatch.setattr(UI.st, "info", lambda msg, **kw: infos.append(str(msg)))
        UI.msg_sem_dados()
        assert infos == ["Upload a file above to view the data."]

        # uploader_arquivos restaurado em EN
        captions: List[str] = []
        botoes_up: List[str] = []
        monkeypatch.setattr(
            UI.st,
            "file_uploader",
            lambda *a, **kw: [] if kw.get("accept_multiple_files") else None,
        )
        monkeypatch.setattr(
            UI.st,
            "columns",
            lambda spec: (
                SimpleNamespace(caption=lambda txt, **kw: captions.append(str(txt))),
                SimpleNamespace(button=lambda lbl, **kw: botoes_up.append(str(lbl)) or False),
            ),
        )
        from core import upload_store as US

        US.salvar_uploads_slot(
            estado_fake,
            "i18n_slot",
            [SimpleNamespace(name="sample.csv", getvalue=lambda: b"x,y\n1,2\n")],
        )
        UI.uploader_arquivos("i18n", "Upload", multiplos=True, key_uploader="i18n_slot")
        assert any("file(s) retained in session" in c for c in captions)
        assert botoes_up == ["🗑️ Clear files"]
        assert plt.get_fignums() == []


class TestChavesAddonsInternacionalizados:
    def test_chaves_usadas_pelo_addon_iv_dc_existem_em_pt_br_e_en(self):
        fonte = (RAIZ_PROJETO / "addons" / "addon_iv_dc.py").read_text(encoding="utf-8")
        usadas = set(re.findall(r'\b_tr\(\s*["\']([a-z0-9_]+)["\']', fonte))
        assert usadas, "Nenhuma chamada _tr(...) encontrada em addon_iv_dc.py"

        i18n.clear_locale_cache()
        for loc in i18n.SUPPORTED_LOCALES:
            catalogo = i18n.load_locale(loc)
            faltando = sorted(k for k in usadas if f"addons.iv_dc.{k}" not in catalogo)
            assert not faltando, f"Chaves ausentes em {loc}: {faltando}"
            declaradas = {k[len("addons.iv_dc."):] for k in catalogo if k.startswith("addons.iv_dc.")}
            sobrando = sorted(declaradas - usadas)
            assert not sobrando, f"Chaves sem uso em {loc}: {sobrando}"

    def test_chaves_usadas_pelo_addon_it_transiente_existem_em_pt_br_e_en(self):
        fonte = (RAIZ_PROJETO / "addons" / "addon_it_transiente.py").read_text(encoding="utf-8")
        usadas = set(re.findall(r'\b_tr\(\s*["\']([a-z0-9_]+)["\']', fonte))
        assert usadas, "Nenhuma chamada _tr(...) encontrada em addon_it_transiente.py"

        i18n.clear_locale_cache()
        for loc in i18n.SUPPORTED_LOCALES:
            catalogo = i18n.load_locale(loc)
            faltando = sorted(k for k in usadas if f"addons.it_transiente.{k}" not in catalogo)
            assert not faltando, f"Chaves ausentes em {loc}: {faltando}"
            declaradas = {k[len("addons.it_transiente."):] for k in catalogo if k.startswith("addons.it_transiente.")}
            sobrando = sorted(declaradas - usadas)
            assert not sobrando, f"Chaves sem uso em {loc}: {sobrando}"

    def test_chaves_usadas_pelo_addon_eis_solartron_existem_em_pt_br_e_en(self):
        fonte = (RAIZ_PROJETO / "addons" / "addon_eis_solartron.py").read_text(encoding="utf-8")
        usadas = set(re.findall(r'\b_tr\(\s*["\']([a-z0-9_]+)["\']', fonte))
        assert usadas, "Nenhuma chamada _tr(...) encontrada em addon_eis_solartron.py"

        i18n.clear_locale_cache()
        for loc in i18n.SUPPORTED_LOCALES:
            catalogo = i18n.load_locale(loc)
            faltando = sorted(k for k in usadas if f"addons.eis_solartron.{k}" not in catalogo)
            assert not faltando, f"Chaves ausentes em {loc}: {faltando}"
            declaradas = {k[len("addons.eis_solartron."):] for k in catalogo if k.startswith("addons.eis_solartron.")}
            sobrando = sorted(declaradas - usadas)
            assert not sobrando, f"Chaves sem uso em {loc}: {sobrando}"

    def test_chaves_usadas_pelo_addon_zview_preditor_existem_em_pt_br_e_en(self):
        fonte = (RAIZ_PROJETO / "addons" / "addon_zview_preditor.py").read_text(encoding="utf-8")
        usadas = set(re.findall(r'\b_tr\(\s*["\']([a-z0-9_]+)["\']', fonte))
        assert usadas, "Nenhuma chamada _tr(...) encontrada em addon_zview_preditor.py"

        i18n.clear_locale_cache()
        for loc in i18n.SUPPORTED_LOCALES:
            catalogo = i18n.load_locale(loc)
            faltando = sorted(k for k in usadas if f"addons.zview_preditor.{k}" not in catalogo)
            assert not faltando, f"Chaves ausentes em {loc}: {faltando}"
            declaradas = {k[len("addons.zview_preditor."):] for k in catalogo if k.startswith("addons.zview_preditor.")}
            sobrando = sorted(declaradas - usadas)
            assert not sobrando, f"Chaves sem uso em {loc}: {sobrando}"

    def test_chaves_usadas_pelo_addon_eis_quantitativo_existem_em_pt_br_e_en(self):
        fonte = (RAIZ_PROJETO / "addons" / "addon_eis_quantitativo.py").read_text(encoding="utf-8")
        usadas = set(re.findall(r'\b_tr\(\s*["\']([a-z0-9_]+)["\']', fonte))
        assert usadas, "Nenhuma chamada _tr(...) encontrada em addon_eis_quantitativo.py"

        i18n.clear_locale_cache()
        for loc in i18n.SUPPORTED_LOCALES:
            catalogo = i18n.load_locale(loc)
            faltando = sorted(k for k in usadas if f"addons.eis_quantitativo.{k}" not in catalogo)
            assert not faltando, f"Chaves ausentes em {loc}: {faltando}"
            declaradas = {k[len("addons.eis_quantitativo."):] for k in catalogo if k.startswith("addons.eis_quantitativo.")}
            sobrando = sorted(declaradas - usadas)
            assert not sobrando, f"Chaves sem uso em {loc}: {sobrando}"

    def test_chaves_usadas_pelo_addon_impedancia_solartron_existem_em_pt_br_e_en(self):
        fonte = (RAIZ_PROJETO / "addons" / "addon_impedancia_solartron.py").read_text(encoding="utf-8")
        usadas = set(re.findall(r'\b_tr\(\s*["\']([a-z0-9_]+)["\']', fonte))
        assert usadas, "Nenhuma chamada _tr(...) encontrada em addon_impedancia_solartron.py"

        i18n.clear_locale_cache()
        for loc in i18n.SUPPORTED_LOCALES:
            catalogo = i18n.load_locale(loc)
            faltando = sorted(k for k in usadas if f"addons.impedancia_solartron.{k}" not in catalogo)
            assert not faltando, f"Chaves ausentes em {loc}: {faltando}"
            declaradas = {k[len("addons.impedancia_solartron."):] for k in catalogo if k.startswith("addons.impedancia_solartron.")}
            sobrando = sorted(declaradas - usadas)
            assert not sobrando, f"Chaves sem uso em {loc}: {sobrando}"

    def test_chaves_usadas_pelo_addon_uvvis_existem_em_pt_br_e_en(self):
        fonte = (RAIZ_PROJETO / "addons" / "addon_uvvis.py").read_text(encoding="utf-8")
        usadas = set(re.findall(r'\b_tr\(\s*["\']([a-z0-9_]+)["\']', fonte))
        assert usadas, "Nenhuma chamada _tr(...) encontrada em addon_uvvis.py"

        i18n.clear_locale_cache()
        for loc in i18n.SUPPORTED_LOCALES:
            catalogo = i18n.load_locale(loc)
            faltando = sorted(k for k in usadas if f"addons.uvvis.{k}" not in catalogo)
            assert not faltando, f"Chaves ausentes em {loc}: {faltando}"
            declaradas = {k[len("addons.uvvis."):] for k in catalogo if k.startswith("addons.uvvis.")}
            sobrando = sorted(declaradas - usadas)
            assert not sobrando, f"Chaves sem uso em {loc}: {sobrando}"

    def test_chaves_usadas_pelo_addon_lote_amostras_existem_em_pt_br_e_en(self):
        fonte = (RAIZ_PROJETO / "addons" / "addon_lote_amostras.py").read_text(encoding="utf-8")
        usadas = set(re.findall(r'\b_tr\(\s*["\']([a-z0-9_]+)["\']', fonte))
        assert usadas, "Nenhuma chamada _tr(...) encontrada em addon_lote_amostras.py"

        i18n.clear_locale_cache()
        for loc in i18n.SUPPORTED_LOCALES:
            catalogo = i18n.load_locale(loc)
            faltando = sorted(k for k in usadas if f"addons.lote_amostras.{k}" not in catalogo)
            assert not faltando, f"Chaves ausentes em {loc}: {faltando}"
            declaradas = {k[len("addons.lote_amostras."):] for k in catalogo if k.startswith("addons.lote_amostras.")}
            sobrando = sorted(declaradas - usadas)
            assert not sobrando, f"Chaves sem uso em {loc}: {sobrando}"

    def test_chaves_usadas_pelo_addon_relatorio_consolidado_existem_em_pt_br_e_en(self):
        fonte = (RAIZ_PROJETO / "addons" / "addon_relatorio_consolidado.py").read_text(encoding="utf-8")
        usadas = set(re.findall(r'\b_tr\(\s*["\']([a-z0-9_]+)["\']', fonte))
        assert usadas, "Nenhuma chamada _tr(...) encontrada em addon_relatorio_consolidado.py"

        i18n.clear_locale_cache()
        for loc in i18n.SUPPORTED_LOCALES:
            catalogo = i18n.load_locale(loc)
            faltando = sorted(k for k in usadas if f"addons.relatorio_consolidado.{k}" not in catalogo)
            assert not faltando, f"Chaves ausentes em {loc}: {faltando}"
            declaradas = {k[len("addons.relatorio_consolidado."):] for k in catalogo if k.startswith("addons.relatorio_consolidado.")}
            sobrando = sorted(declaradas - usadas)
            assert not sobrando, f"Chaves sem uso em {loc}: {sobrando}"

    def test_chaves_usadas_pelo_addon_montador_paineis_existem_em_pt_br_e_en(self):
        fonte = (RAIZ_PROJETO / "addons" / "addon_montador_paineis.py").read_text(encoding="utf-8")
        usadas = set(re.findall(r'\b_tr\(\s*["\']([a-z0-9_]+)["\']', fonte))
        assert usadas, "Nenhuma chamada _tr(...) encontrada em addon_montador_paineis.py"

        i18n.clear_locale_cache()
        for loc in i18n.SUPPORTED_LOCALES:
            catalogo = i18n.load_locale(loc)
            faltando = sorted(k for k in usadas if f"addons.montador_paineis.{k}" not in catalogo)
            assert not faltando, f"Chaves ausentes em {loc}: {faltando}"
            declaradas = {k[len("addons.montador_paineis."):] for k in catalogo if k.startswith("addons.montador_paineis.")}
            sobrando = sorted(declaradas - usadas)
            assert not sobrando, f"Chaves sem uso em {loc}: {sobrando}"

    def test_chaves_usadas_pelo_core_addon_utils_existem_em_pt_br_e_en(self):
        fonte = (RAIZ_PROJETO / "core" / "addon_utils.py").read_text(encoding="utf-8")
        usadas = set(re.findall(r'\b_tr\(\s*["\']([a-z0-9_]+)["\']', fonte))
        assert usadas, "Nenhuma chamada _tr(...) encontrada em core/addon_utils.py"

        i18n.clear_locale_cache()
        for loc in i18n.SUPPORTED_LOCALES:
            catalogo = i18n.load_locale(loc)
            faltando = sorted(k for k in usadas if f"core.addon_utils.{k}" not in catalogo)
            assert not faltando, f"Chaves ausentes em {loc}: {faltando}"
            declaradas = {k[len("core.addon_utils."):] for k in catalogo if k.startswith("core.addon_utils.")}
            sobrando = sorted(declaradas - usadas)
            assert not sobrando, f"Chaves sem uso em {loc}: {sobrando}"

    def test_chaves_usadas_pelo_core_eis_share_existem_em_pt_br_e_en(self):
        fonte = (RAIZ_PROJETO / "core" / "eis_share.py").read_text(encoding="utf-8")
        usadas = set(re.findall(r'\b_tr\(\s*["\']([a-z0-9_]+)["\']', fonte))
        assert usadas, "Nenhuma chamada _tr(...) encontrada em core/eis_share.py"

        i18n.clear_locale_cache()
        for loc in i18n.SUPPORTED_LOCALES:
            catalogo = i18n.load_locale(loc)
            faltando = sorted(k for k in usadas if f"core.eis_share.{k}" not in catalogo)
            assert not faltando, f"Chaves ausentes em {loc}: {faltando}"
            declaradas = {k[len("core.eis_share."):] for k in catalogo if k.startswith("core.eis_share.")}
            sobrando = sorted(declaradas - usadas)
            assert not sobrando, f"Chaves sem uso em {loc}: {sobrando}"

    def test_chaves_usadas_pelo_addon_egt_transferencia_existem_em_pt_br_e_en(self):
        fonte = (RAIZ_PROJETO / "community_addons" / "addon_egt_transferencia.py").read_text(encoding="utf-8")
        usadas = set(re.findall(r'\b_tr\(\s*["\']([a-z0-9_]+)["\']', fonte))
        assert usadas, "Nenhuma chamada _tr(...) encontrada em addon_egt_transferencia.py"

        i18n.clear_locale_cache()
        for loc in i18n.SUPPORTED_LOCALES:
            catalogo = i18n.load_locale(loc)
            faltando = sorted(k for k in usadas if f"addons.egt_transferencia.{k}" not in catalogo)
            assert not faltando, f"Chaves ausentes em {loc}: {faltando}"
            declaradas = {k[len("addons.egt_transferencia."):] for k in catalogo if k.startswith("addons.egt_transferencia.")}
            sobrando = sorted(declaradas - usadas)
            assert not sobrando, f"Chaves sem uso em {loc}: {sobrando}"


class TestComportamentoI18nCoreEEgt:
    def test_addon_utils_e_eis_share_continuam_headless_sem_streamlit(self):
        script = r"""
import sys
sys.modules["streamlit"] = None

from core import addon_utils as AU
from core import eis_share as ES

assert AU._tr("preset_select_label") == "Preset de Visualização e Exportação"
assert ES._tr("btn_link") == "🔗 Vincular espectros"
assert sys.modules.get("streamlit") is None
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(RAIZ_PROJETO),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Falha headless:\n{proc.stderr}\n{proc.stdout}"

    def test_addon_utils_renderiza_em_en_preservando_ids_e_arquivos(self, monkeypatch):
        from contextlib import nullcontext
        from core import addon_utils as AU

        store: Dict[str, Any] = {"idioma": "en"}
        chamadas_sel: List[Dict[str, Any]] = []
        expanders: List[str] = []
        botoes: List[str] = []
        downloads: List[Dict[str, Any]] = []
        avisos: List[str] = []
        erros: List[str] = []

        class _Col:
            def selectbox(self, label, **kw):
                opts = list(kw["options"])
                fmt_fn = kw.get("format_func", lambda x: x)
                chamadas_sel.append(
                    {
                        "label": label,
                        "options": opts,
                        "formatted": [fmt_fn(o) for o in opts],
                        "help": kw.get("help"),
                    }
                )
                return opts[kw.get("index", 0)]

        class _ColCfg:
            def CheckboxColumn(self, label, **kw):
                return ("chk", label)

            def TextColumn(self, label, **kw):
                return ("txt", label)

        col_configs: List[Dict[str, Any]] = []
        fake_st = SimpleNamespace(
            session_state=store,
            columns=lambda spec: tuple(_Col() for _ in spec),
            expander=lambda title, **kw: (expanders.append(str(title)) or nullcontext()),
            column_config=_ColCfg(),
            data_editor=lambda df_in, **kw: (col_configs.append(kw["column_config"]) or df_in),
            button=lambda label, **kw: (botoes.append(str(label)) or True),
            download_button=lambda label, **kw: downloads.append({"label": label, "file_name": kw["file_name"]}),
            error=lambda msg: erros.append(str(msg)),
            code=lambda *a, **kw: None,
        )
        monkeypatch.setattr(AU, "_obter_streamlit", lambda: fake_st)
        monkeypatch.setattr(AU, "msg_aviso", lambda msg: avisos.append(str(msg)))

        estado = AU.namespace_estado("tst_i18n_au", store=store)
        cfg_eff = AU.seletor_preset_ui({"palette_id": "origin_classico"}, estado, mostrar_paleta=True)
        assert cfg_eff["preset_id"] == "sidebar_global"
        assert chamadas_sel[0]["label"] == "Visualization and Export Preset"
        assert chamadas_sel[0]["options"][0] == "sidebar_global"
        assert chamadas_sel[0]["formatted"][0] == "Global Default (Sidebar)"
        assert chamadas_sel[1]["label"] == "Color Palette"
        assert chamadas_sel[1]["options"][0] == "_preset_"
        assert chamadas_sel[1]["formatted"][0] == "Automatic from Preset"

        AU.editar_metadados_ui([AU.MetadadosArquivo(arquivo="a.dat", amostra="a")], estado)
        assert expanders[0] == "🏷️ Inferred Metadata (editable per file)"
        assert col_configs[0]["Ativo"] == ("chk", "Active")
        assert col_configs[0]["Arquivo"] == ("txt", "File")

        AU.render_botao_exportacao_zip(
            estado,
            cfg_eff,
            lambda: b"PK\x05\x06",
            assinatura="sig1",
            nome_arquivo="pacote_dados.zip",
        )
        assert botoes[0] == "📦 Build Consolidated Package (.ZIP)"
        assert downloads[0]["label"] == "📥 Download Package (.ZIP)"
        assert downloads[0]["file_name"] == "pacote_dados.zip"

        AU.executar_com_aviso_ui(
            lambda: (_ for _ in ()).throw(ValueError("bad value")),
            contexto="fitting",
        )
        assert avisos == ["During fitting: bad value"]

        AU.executar_com_aviso_ui(
            lambda: (_ for _ in ()).throw(RuntimeError("boom")),
            contexto="export",
            mostrar_detalhes=True,
        )
        assert erros == ["During export: RuntimeError: boom"]
        assert "🔍 View technical details" in expanders

    def test_eis_share_renderiza_em_en_preservando_origem_id(self, monkeypatch):
        from contextlib import nullcontext
        from core import eis_share as ES

        estado: Dict[str, Any] = {"idioma": "en"}
        df = pd.DataFrame({"Freq": [100.0, 10.0], "Z_real": [10.0, 20.0], "Z_imag": [-5.0, -8.0]})
        ES.publicar_espectros_eis(
            "eis_solartron",
            "EIS Plots",
            [ES.normalizar_item_compartilhado("a.z", conteudo_bytes=b"1,2,3\n", df=df)],
            estado=estado,
        )

        expanders: List[str] = []
        sel_calls: List[Dict[str, Any]] = []
        botoes: List[str] = []
        infos: List[str] = []

        class _Slot:
            def selectbox(self, label, options=(), index=0, format_func=None, key=None, **kw):
                sel_calls.append(
                    {
                        "label": label,
                        "options": list(options),
                        "formatted": [format_func(o) for o in options] if format_func else list(options),
                    }
                )
                return options[index]

            def button(self, label, **kw):
                botoes.append(str(label))
                return False

        monkeypatch.setattr(ES.st, "expander", lambda title, **kw: (expanders.append(str(title)) or nullcontext()))
        monkeypatch.setattr(ES.st, "columns", lambda spec: tuple(_Slot() for _ in spec))
        monkeypatch.setattr(ES.st, "info", lambda msg: infos.append(str(msg)))

        ES.render_seletor_vinculo_eis("impedancia_solartron", "imp_link", tem_upload_proprio=False, estado=estado)
        assert expanders == ["🔗 Reuse spectra from another EIS module (optional)"]
        assert sel_calls[0]["options"] == ["eis_solartron"]
        assert "1 active" in sel_calls[0]["formatted"][0]
        assert botoes == ["🔗 Link spectra"]

        estado["imp_link_share_origem"] = "eis_solartron"
        botoes.clear()
        ES.render_seletor_vinculo_eis("impedancia_solartron", "imp_link", tem_upload_proprio=True, estado=estado)
        assert any("Active shared source" in m and "own upload paused while linked" in m for m in infos)
        assert botoes == ["🔄 Sync order, labels, and colors", "🔓 Unlink / Use own upload"]

    def test_egt_assinatura_zip_muda_com_idioma_e_batch_spec_headless(self):
        import ast
        import inspect
        import numpy as np
        from community_addons import addon_egt_transferencia as egt

        df = pd.DataFrame(
            {
                "VGS": np.linspace(-0.5, 2.0, 21),
                "IDS": np.maximum(1e-9, 1e-4 * np.maximum(0.0, np.linspace(-0.5, 2.0, 21) - 0.5) ** 2),
                "VDS": np.full(21, 1.0),
                "IGS": np.full(21, 1e-9),
            }
        )
        curva = egt.CurvaEGTCarregada(arquivo="a.csv", amostra="A1", aba="Data", vds=1.0, df=df)
        res = egt.analisar_curva_egt(curva)
        cfg = {"fig_w": 6.4, "fig_h": 4.6, "export_dpi": 150, "export_fmt": "PNG"}

        sig_pt = egt._assinatura_pacote_zip_egt(
            [res],
            ["id0"],
            modo_trabalho="comparacao",
            tipo_canal="n",
            preset_geo="personalizado",
            origem_geometria="Nominal (desenho)",
            unidade_w="mm",
            unidade_l="µm",
            unidade_ci="µF/cm²",
            janela_ss=6,
            r2_min_ss=0.98,
            janela_vth=8,
            r2_min_vth=0.99,
            suavizar_gm=False,
            savgol_win=7,
            ignorar_bordas_gm=0,
            overrides_por_curva={},
            opts_plot={},
            cfg_efetivo=cfg,
            idioma="pt_br",
        )
        sig_en = egt._assinatura_pacote_zip_egt(
            [res],
            ["id0"],
            modo_trabalho="comparacao",
            tipo_canal="n",
            preset_geo="personalizado",
            origem_geometria="Nominal (desenho)",
            unidade_w="mm",
            unidade_l="µm",
            unidade_ci="µF/cm²",
            janela_ss=6,
            r2_min_ss=0.98,
            janela_vth=8,
            r2_min_vth=0.99,
            suavizar_gm=False,
            savgol_win=7,
            ignorar_bordas_gm=0,
            overrides_por_curva={},
            opts_plot={},
            cfg_efetivo=cfg,
            idioma="en",
        )
        assert sig_pt != sig_en

        spec = egt.get_batch_spec()
        for fn in (egt.get_batch_spec, spec.parsear, spec.calcular, spec.gerar_saida, spec.gerar_figura_grupo):
            if not callable(fn):
                continue
            tree = ast.parse(inspect.getsource(fn))
            hits = [
                n.attr
                for n in ast.walk(tree)
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st"
            ]
            assert hits == [], f"addon_egt_transferencia.{fn.__name__} referenciou st.*: {hits}"
