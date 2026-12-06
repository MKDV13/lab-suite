# -*- coding: utf-8 -*-
"""
tests/test_ui_theme_and_community.py
Testes unitários para persistência local (`.lab_suite_prefs.json`),
temas trocáveis (`core/ui_theme.py` + `.streamlit/config.toml`) e
gerenciador não destrutivo de `community_addons/` em `app.py`.
"""

import sys
from pathlib import Path

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

import app  # noqa: E402
from core import ui_theme  # noqa: E402


class TestPreferenciasLocais:
    def test_carregar_fallback_quando_ausente_corrompido_ou_invalido(self, tmp_path):
        arq = tmp_path / ".lab_suite_prefs.json"

        # Ausente
        p_ausente = ui_theme.carregar_preferencias(arq)
        assert p_ausente == {"theme": "lab_dark", "enabled_community_addons": []}

        # JSON corrompido
        arq.write_text("{invalido", encoding="utf-8")
        assert ui_theme.carregar_preferencias(arq) == {
            "theme": "lab_dark",
            "enabled_community_addons": [],
        }

        # JSON não-dict
        arq.write_text('["lista"]', encoding="utf-8")
        assert ui_theme.carregar_preferencias(arq) == {
            "theme": "lab_dark",
            "enabled_community_addons": [],
        }

        # Tema desconhecido e entradas duplicadas/vazias
        arq.write_text(
            '{"theme": "neon_roxo", "enabled_community_addons": ["", "a.py", "a.py", 123, " b.py "]}',
            encoding="utf-8",
        )
        assert ui_theme.carregar_preferencias(arq) == {
            "theme": "lab_dark",
            "enabled_community_addons": ["a.py", "b.py"],
        }

    def test_salvar_e_recarregar_roundtrip(self, tmp_path):
        assert ui_theme.normalizar_tema(" CLASSIC_DARK ") == "classic_dark"
        assert ui_theme.normalizar_tema(" BRASIL ") == "brasil"

        arq = tmp_path / ".lab_suite_prefs.json"
        for tema in ("lab_light", "classic_dark", "brasil"):
            ok = ui_theme.salvar_preferencias(
                {
                    "theme": tema,
                    "enabled_community_addons": ["addon_egt_transferencia.py"],
                },
                arq,
            )
            assert ok is True
            assert arq.is_file()

            lido = ui_theme.carregar_preferencias(arq)
            assert lido == {
                "theme": tema,
                "enabled_community_addons": ["addon_egt_transferencia.py"],
            }

    def test_gitignore_e_config_toml_existem_com_defaults_esperados(self):
        gitignore = (RAIZ_PROJETO / ".gitignore").read_text(encoding="utf-8")
        assert ".lab_suite_prefs.json" in gitignore

        cfg_toml = RAIZ_PROJETO / ".streamlit" / "config.toml"
        assert cfg_toml.is_file()
        toml_txt = cfg_toml.read_text(encoding="utf-8")
        assert 'base = "dark"' in toml_txt
        assert "#0B1220" in toml_txt
        assert "#131C2E" in toml_txt
        assert "#06B6D4" in toml_txt


class TestCommunityAddonsManager:
    def test_descoberta_e_filtragem_padrao_desativada_sem_copiar_para_addons(self):
        oficiais_antes = {p.name for p in app._listar_arquivos_addons(app.ADDONS_DIR)}
        comunidade, erros_comm = app._importar_addons(
            app.COMMUNITY_ADDONS_DIR, limpar_core=False, prefixo_modulo="community_addons"
        )
        assert erros_comm == []
        nomes_comm = {m["filename"] for m in comunidade}
        assert "addon_egt_transferencia.py" in nomes_comm

        # Começam desativados por padrão
        ativos_padrao = app.filtrar_community_addons_ativos(comunidade, [])
        assert ativos_padrao == []

        # Ativação explícita por nome de arquivo (ou stem) sem copiar nada para addons/
        ativos_sel = app.filtrar_community_addons_ativos(comunidade, ["addon_egt_transferencia.py"])
        assert [m["filename"] for m in ativos_sel] == ["addon_egt_transferencia.py"]

        oficiais_mock = [
            {"filename": "addon_iv_dc.py", "stem": "addon_iv_dc", "title": "Curvas I x V", "icon": "⚡", "order": 10.0},
            {"filename": "addon_lote_amostras.py", "stem": "addon_lote_amostras", "title": "Lote", "icon": "🗂️", "order": 980.0},
        ]
        combinados = app.combinar_addons_ativos(oficiais_mock, ativos_sel)
        assert [m["filename"] for m in combinados] == [
            "addon_iv_dc.py",
            "addon_egt_transferencia.py",
            "addon_lote_amostras.py",
        ]

        # Evita duplicação caso o mesmo arquivo já exista em addons/
        oficiais_com_egt = oficiais_mock + [{"filename": "addon_egt_transferencia.py", "stem": "addon_egt_transferencia", "title": "EGT", "icon": "⚡", "order": 70.0}]
        sem_dup = app.combinar_addons_ativos(oficiais_com_egt, ativos_sel)
        assert [m["filename"] for m in sem_dup].count("addon_egt_transferencia.py") == 1

        oficiais_depois = {p.name for p in app._listar_arquivos_addons(app.ADDONS_DIR)}
        assert oficiais_depois == oficiais_antes

    def test_alternar_community_addon_prefs_liga_e_desliga(self):
        prefs = {"theme": "lab_dark", "enabled_community_addons": []}
        ligado = app.alternar_community_addon_prefs(prefs, "addon_egt_transferencia.py", True)
        assert ligado["enabled_community_addons"] == ["addon_egt_transferencia.py"]
        assert ligado["theme"] == "lab_dark"

        desligado = app.alternar_community_addon_prefs(ligado, "addon_egt_transferencia.py", False)
        assert desligado["enabled_community_addons"] == []


class TestUIThemeCSS:
    def test_temas_dark_e_light_tokens_e_css(self):
        assert ui_theme.TEMAS_VALIDOS == ("lab_dark", "classic_dark", "lab_light", "brasil")
        assert ui_theme.ROTULOS_TEMAS == {
            "lab_dark": "Lab Dark",
            "classic_dark": "Preto Clássico",
            "lab_light": "Lab Light",
            "brasil": "🇧🇷 Brasil",
        }
        assert ui_theme.obter_tokens_tema("classic_dark")["id"] == "classic_dark"
        assert ui_theme.obter_tokens_tema("brasil")["id"] == "brasil"

        css_dark = ui_theme.gerar_css_tema("lab_dark")
        css_classic = ui_theme.gerar_css_tema("classic_dark")
        css_light = ui_theme.gerar_css_tema("lab_light")
        css_brasil = ui_theme.gerar_css_tema("brasil")
        css_fallback = ui_theme.gerar_css_tema("desconhecido")

        assert css_fallback == css_dark

        for hex_cor in ("#0B1220", "#131C2E", "rgba(148, 163, 184, 0.16)", "#06B6D4", "#38BDF8"):
            assert hex_cor in css_dark
        for hex_cor in ("#0E1117", "#161B22", "#262730", "rgba(250, 250, 250, 0.12)", "#FAFAFA"):
            assert hex_cor in css_classic
        for hex_cor in ("#F8FAFC", "#FFFFFF", "#0F172A", "#06B6D4"):
            assert hex_cor in css_light
        for hex_cor in ("#062417", "#0B3623", "#10452D", "#FACC15", "#3B82F6", "#F8FAFC"):
            assert hex_cor in css_brasil

        for css in (css_dark, css_classic, css_light, css_brasil):
            assert "border-radius: 10px" in css
            assert '[data-testid="stFileUploader"]' in css
            assert "dashed" in css
            assert '[data-testid="stFooter"]' in css
            assert '[data-testid="stDeployButton"]' in css
            assert "display: none" in css
            # Não inverte nem escurece figuras Matplotlib
            assert "invert(" not in css
            assert "stPyplot" not in css

    def test_carregar_icone_base64_valido_e_fallback_ausente(self, tmp_path):
        b64 = ui_theme.carregar_icone_base64(RAIZ_PROJETO / "assets" / "icons" / "lab_suite.ico")
        assert isinstance(b64, str) and len(b64) > 100
        assert ui_theme.carregar_icone_base64(tmp_path / "nao_existe.ico") is None
