# -*- coding: utf-8 -*-
"""
tests/test_app_visibility.py
Testes unitários para o controle não destrutivo de visibilidade de add-ons na barra lateral (`app.py`).
"""

import sys
from pathlib import Path
from typing import Any, Dict, List

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

import app  # noqa: E402


def _addons_exemplo() -> List[Dict[str, Any]]:
    return [
        {"stem": "addon_iv_dc", "filename": "addon_iv_dc.py", "icon": "⚡", "title": "1. Curvas I × V", "order": 10},
        {"stem": "addon_it_transiente", "filename": "addon_it_transiente.py", "icon": "⏱️", "title": "2. I × t", "order": 20},
        {"stem": "addon_uvvis", "filename": "addon_uvvis.py", "icon": "🌈", "title": "5. UV-Vis", "order": 50},
    ]


class TestVisibilidadeAddons:
    def test_sincronizacao_padrao_true_preserva_escolhas_e_habilita_novo_addon(self):
        addons = _addons_exemplo()[:2]
        estado: Dict[str, Any] = {}

        app._sincronizar_visibilidade_addons(addons, estado)
        assert estado[app._chave_visibilidade_addon("addon_iv_dc")] is True
        assert estado[app._chave_visibilidade_addon("addon_it_transiente")] is True

        # Usuário oculta I × t; nova sincronização mantém False e habilita novo módulo em True
        estado[app._chave_visibilidade_addon("addon_it_transiente")] = False
        addons_com_novo = _addons_exemplo()
        app._sincronizar_visibilidade_addons(addons_com_novo, estado)

        assert estado[app._chave_visibilidade_addon("addon_iv_dc")] is True
        assert estado[app._chave_visibilidade_addon("addon_it_transiente")] is False
        assert estado[app._chave_visibilidade_addon("addon_uvvis")] is True

    def test_marcar_e_desmarcar_todos_preserva_lista_e_ordem_originais(self):
        addons = _addons_exemplo()
        stems = [a["stem"] for a in addons]
        estado: Dict[str, Any] = {}

        app._sincronizar_visibilidade_addons(addons, estado)
        assert [a["stem"] for a in app._filtrar_addons_visiveis(addons, estado)] == stems

        app._definir_visibilidade_todos_addons(stems, False, estado=estado)
        assert app._filtrar_addons_visiveis(addons, estado) == []
        # Lista original permanece intacta
        assert len(addons) == 3

        app._definir_visibilidade_todos_addons(stems, True, estado=estado)
        visiveis = app._filtrar_addons_visiveis(addons, estado)
        assert [a["stem"] for a in visiveis] == stems

    def test_rotulos_abas_unicos_desambigua_apenas_quando_duplicado(self):
        addons = [
            {"stem": "a", "filename": "addon_a.py", "icon": "🧪", "title": "Teste", "order": 70},
            {"stem": "b", "filename": "addon_b.py", "icon": "🧪", "title": "Teste", "order": 80},
            {"stem": "c", "filename": "addon_c.py", "icon": "🌈", "title": "UV-Vis", "order": 50},
        ]
        rotulos = app._rotulos_abas_unicos(addons)
        assert rotulos == [
            "🧪 Teste (addon_a.py)",
            "🧪 Teste (addon_b.py)",
            "🌈 UV-Vis",
        ]

    def test_resolver_aba_ativa_redireciona_quando_ativa_e_ocultada_e_limpa_se_vazio(self):
        estado: Dict[str, Any] = {}
        rotulos = ["⚡ A", "⏱️ B", "🌈 C"]

        assert app._resolver_aba_ativa(rotulos, estado) == "⚡ A"
        # Usuário muda para B
        estado[app._CHAVE_ABA_ATIVA] = "⏱️ B"
        assert app._resolver_aba_ativa(rotulos, estado) == "⏱️ B"

        # Usuário oculta aba inativa A -> continua em B
        assert app._resolver_aba_ativa(["⏱️ B", "🌈 C"], estado) == "⏱️ B"
        assert estado[app._CHAVE_ABA_ATIVA] == "⏱️ B"

        # Usuário oculta aba ativa B -> redireciona com segurança para primeira visível ("🌈 C")
        assert app._resolver_aba_ativa(["🌈 C"], estado) == "🌈 C"
        assert estado[app._CHAVE_ABA_ATIVA] == "🌈 C"

        # Usuário desmarca todas -> estado limpo com retorno None
        assert app._resolver_aba_ativa([], estado) is None
        assert app._CHAVE_ABA_ATIVA not in estado

        # Reativação após vazio seleciona a primeira visível
        assert app._resolver_aba_ativa(rotulos, estado) == "⚡ A"

    def test_criar_abas_addons_delega_com_key_ou_fallback_legado(self, monkeypatch):
        chamadas = []

        def fake_tabs_moderno(tabs, *, key=None, on_change="ignore"):
            chamadas.append((list(tabs), key, on_change))
            return tuple(tabs)

        estado: Dict[str, Any] = {}
        monkeypatch.setattr(app.st, "tabs", fake_tabs_moderno)
        res = app._criar_abas_addons(["⚡ A", "🌈 C"], estado=estado)
        assert list(res) == ["⚡ A", "🌈 C"]
        assert chamadas == [(["⚡ A", "🌈 C"], app._CHAVE_ABA_ATIVA, "rerun")]

        chamadas.clear()

        def fake_tabs_legado(tabs):
            chamadas.append(list(tabs))
            return tuple(tabs)

        monkeypatch.setattr(app.st, "tabs", fake_tabs_legado)
        res_leg = app._criar_abas_addons(["⚡ A"], estado=estado)
        assert list(res_leg) == ["⚡ A"]
        assert chamadas == [["⚡ A"]]
