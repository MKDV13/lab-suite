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
from core import ui as UI  # noqa: E402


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

    def test_selecionar_aba_ativa_usa_segmented_control_ou_fallback_radio_e_recupera_none(self, monkeypatch):
        estado: Dict[str, Any] = {}
        chamadas_seg = []

        def fake_seg(label, options, *, key=None, default=None, selection_mode="single", required=False, label_visibility="visible", wrap=None):
            chamadas_seg.append(
                {
                    "label": label,
                    "options": list(options),
                    "key": key,
                    "default": default,
                    "selection_mode": selection_mode,
                    "required": required,
                    "label_visibility": label_visibility,
                    "wrap": wrap,
                }
            )
            return None if estado.get("_simular_none") else "⏱️ B"

        monkeypatch.setattr(app.st, "segmented_control", fake_seg, raising=False)
        res = app._selecionar_aba_ativa(["⚡ A", "⏱️ B", "🌈 C"], estado=estado)
        assert res == "⏱️ B"
        assert chamadas_seg[0]["required"] is True
        assert chamadas_seg[0]["wrap"] is True
        assert chamadas_seg[0]["selection_mode"] == "single"
        assert chamadas_seg[0]["key"] == app._CHAVE_ABA_ATIVA
        assert estado[app._CHAVE_ULTIMA_ABA_VALIDA] == "⏱️ B"

        # Se o segmented_control devolver None momentaneamente, recupera última aba válida sem retornar None
        estado["_simular_none"] = True
        estado[app._CHAVE_ABA_ATIVA] = "⏱️ B"
        res_none = app._selecionar_aba_ativa(["⚡ A", "⏱️ B", "🌈 C"], estado=estado)
        assert res_none == "⏱️ B"

        # Sem segmented_control -> fallback para st.radio horizontal
        chamadas_radio = []

        def fake_radio(label, options, *, horizontal=False, key=None, index=0, label_visibility="visible"):
            chamadas_radio.append(
                {
                    "label": label,
                    "options": list(options),
                    "horizontal": horizontal,
                    "key": key,
                    "index": index,
                    "label_visibility": label_visibility,
                }
            )
            return options[index]

        monkeypatch.setattr(app.st, "segmented_control", None, raising=False)
        monkeypatch.setattr(app.st, "radio", fake_radio)
        estado_fb: Dict[str, Any] = {app._CHAVE_ABA_ATIVA: "🌈 C"}
        res_fb = app._selecionar_aba_ativa(["⚡ A", "⏱️ B", "🌈 C"], estado=estado_fb)
        assert res_fb == "🌈 C"
        assert chamadas_radio[0]["horizontal"] is True
        assert chamadas_radio[0]["index"] == 2

    def test_executar_aba_ativa_executa_somente_addon_selecionado(self, monkeypatch):
        import types

        contadores = {"a": 0, "b": 0, "c": 0}
        addons = []
        for stem in ("a", "b", "c"):
            mod = types.ModuleType(f"addon_{stem}")

            def _make_render(k: str):
                def _render(cfg_plot):
                    contadores[k] += 1

                return _render

            mod.render = _make_render(stem)
            addons.append(
                {
                    "stem": f"addon_{stem}",
                    "filename": f"addon_{stem}.py",
                    "icon": "🧪",
                    "title": stem.upper(),
                    "order": 10,
                    "module": mod,
                }
            )

        rotulos = app._rotulos_abas_unicos(addons)
        # Neutraliza cache/wrapper de fragmento para contar execução direta
        monkeypatch.setattr(app, "_FRAGMENT", None)

        app._executar_aba_ativa(addons, rotulos, rotulos[1], {"fig_w": 7.8})
        assert contadores == {"a": 0, "b": 1, "c": 0}

        app._executar_aba_ativa(addons, rotulos, rotulos[2], {"fig_w": 7.8})
        assert contadores == {"a": 0, "b": 1, "c": 1}

    def test_seletor_abas_lazy_segmented_e_fallback_radio(self, monkeypatch):
        estado: Dict[str, Any] = {"sub": "op_invalida"}
        chamadas = []

        def fake_seg(label, options, *, key=None, default=None, selection_mode="single", required=False, label_visibility="visible", wrap=None):
            chamadas.append((label, list(options), key, default, required, wrap))
            return None

        monkeypatch.setattr(UI.st, "segmented_control", fake_seg, raising=False)
        sel = UI.seletor_abas_lazy(["Nyquist", "Bode", "Resíduos"], key="sub", estado=estado)
        # Estado inválido foi sanitizado para o 1º item e None devolve esse padrão válido
        assert sel == "Nyquist"
        assert chamadas[0][3] == "Nyquist"
        assert chamadas[0][4] is True

        # Fallback radio horizontal quando segmented_control não existe
        monkeypatch.setattr(UI.st, "segmented_control", None, raising=False)
        monkeypatch.setattr(UI.st, "radio", lambda label, options, **kw: options[1])
        sel_rad = UI.seletor_abas_lazy(["Nyquist", "Bode"], key="sub2", estado=estado)
        assert sel_rad == "Bode"


class TestCallbacksSemRerunGlobalApp:
    def test_ast_app_sem_st_rerun_e_funcoes_puras_livres_de_st(self):
        import ast
        import inspect

        caminho_app = RAIZ_PROJETO / "app.py"
        tree_app = ast.parse(caminho_app.read_text(encoding="utf-8"), filename=str(caminho_app))
        reruns = [
            node.lineno
            for node in ast.walk(tree_app)
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "st"
            and node.attr == "rerun"
        ]
        assert reruns == [], f"app.py não deve chamar st.rerun() globalmente (linhas: {reruns})"
        assert app._FRAGMENT is not None or callable(app._criar_fragmento_aba)

        for nome_fn in (
            "_chave_visibilidade_addon",
            "_sincronizar_visibilidade_addons",
            "_filtrar_addons_visiveis",
            "_rotulos_abas_unicos",
            "_resolver_aba_ativa",
            "validar_codigo_addon",
            "filtrar_community_addons_ativos",
            "combinar_addons_ativos",
            "extrair_descritores_modulos_ativos",
            "alternar_community_addon_prefs",
            "_sincronizar_widgets_plot_prefs",
            "_aplicar_preset_dimensao_no_estado",
        ):
            fn = getattr(app, nome_fn)
            tree_fn = ast.parse(inspect.getsource(fn))
            hits = [
                n.attr
                for n in ast.walk(tree_fn)
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st"
            ]
            assert hits == [], f"app.{nome_fn} referenciou st.*: {hits}"

    def test_callbacks_sidebar_atualizam_estado_e_disco_sem_st_rerun(self, monkeypatch, tmp_path):
        from types import SimpleNamespace
        from core import ui_theme

        monkeypatch.setattr(
            app.st,
            "rerun",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("st.rerun não deve ser chamado")),
        )

        arq_prefs = tmp_path / ".lab_suite_prefs.json"
        ui_theme.salvar_preferencias({"theme": "lab_dark", "enabled_community_addons": []}, arq_prefs)

        estado: Dict[str, Any] = {"glb_ui_theme": "brasil"}
        app._ao_trocar_tema(estado=estado, caminho_prefs=arq_prefs)
        assert ui_theme.carregar_preferencias(arq_prefs)["theme"] == "brasil"

        chave_tog = app._chave_toggle_comunidade("addon_egt_transferencia.py")
        estado[chave_tog] = True
        estado[app._chave_visibilidade_addon("addon_egt_transferencia")] = False
        app._ao_alternar_community_addon(
            "addon_egt_transferencia.py",
            "addon_egt_transferencia",
            chave_tog,
            estado=estado,
            caminho_prefs=arq_prefs,
        )
        assert ui_theme.carregar_preferencias(arq_prefs)["enabled_community_addons"] == [
            "addon_egt_transferencia.py"
        ]
        assert estado[app._chave_visibilidade_addon("addon_egt_transferencia")] is True

        estado[chave_tog] = False
        app._ao_alternar_community_addon(
            "addon_egt_transferencia.py",
            "addon_egt_transferencia",
            chave_tog,
            estado=estado,
            caminho_prefs=arq_prefs,
        )
        assert ui_theme.carregar_preferencias(arq_prefs)["enabled_community_addons"] == []

        limpos: List[str] = []
        monkeypatch.setattr(app._carregar_addons_cacheado, "clear", lambda: limpos.append("addons"))
        monkeypatch.setattr(app._carregar_suite_cacheada, "clear", lambda: limpos.append("suite"))
        app._ao_recarregar_addons()
        assert limpos == ["addons", "suite"]

        limpos.clear()
        pasta_addons = tmp_path / "addons_custom"
        arq_ok = SimpleNamespace(
            name="meu_modulo.py",
            getvalue=lambda: b"TITLE = 'Custom'\nICON = 'T'\nORDER = 75\ndef render(cfg_plot):\n    return None\n",
        )
        arq_bad = SimpleNamespace(
            name="invalido.py",
            getvalue=lambda: b"def outro():\n    pass\n",
        )
        estado["glb_addon_uploader"] = [arq_ok, arq_bad]
        estado["glb_addon_overwrite"] = True
        instalados, falhas = app._ao_instalar_addons(
            estado=estado, pasta_addons=pasta_addons, limpar_cache=True
        )
        assert instalados == ["meu_modulo.py"]
        assert len(falhas) == 1
        assert (pasta_addons / "meu_modulo.py").is_file()
        assert estado[app._chave_visibilidade_addon("meu_modulo")] is True
        assert "meu_modulo.py" in estado["msg_addon_sucesso"]
        assert "invalido.py" in estado["msg_addon_erro"]
        assert limpos == ["addons", "suite"]
