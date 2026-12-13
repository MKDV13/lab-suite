# -*- coding: utf-8 -*-
"""
tests/test_persistencia_parametros.py
Testes determinísticos da Etapa 2 de persistência de parâmetros fixos entre trocas de add-on:
  1. Execução headless de `core.upload_store` (`sys.modules["streamlit"] = None`) e armazenamento
     exclusivo de tipos primitivos finitos em `_suite_params_sessao`.
  2. Sanitização rigorosa de faixas `[min_val, max_val]`, `NaN`/`inf`, tipos `int` vs. `float` vs. `bool`
     e pertencimento em `opcoes`.
  3. `render_painel_override_parser` compatível com mocks sem `.session_state` (`StFalso`) e com
     argumento posicional de `number_input`, restaurando via Padrão A.
  4. Padrão A sem pré-escrever chaves de widget em `session_state` e preservação após "Limpar arquivos"
     e `_podar_estado_*` nos add-ons analíticos.
  5. Padrão B em `seletor_preset_ui` (sem `index=` duplicado) e no bloco `egt_mob_*` com trava
     `mob_preset_prev` protegendo `W`/`L`/`Ci` customizados ao voltar para a aba.
"""

from __future__ import annotations

import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from core import addon_utils as AU  # noqa: E402
from core import parsers as P  # noqa: E402
from core import ui as UI  # noqa: E402
from core import upload_store as US  # noqa: E402
from addons import addon_eis_quantitativo as A_EISQ  # noqa: E402
from addons import addon_eis_solartron as A_EIS  # noqa: E402
from addons import addon_impedancia_solartron as A_IMP  # noqa: E402
from addons import addon_it_transiente as A_IT  # noqa: E402
from addons import addon_iv_dc as A_IV  # noqa: E402
from addons import addon_uvvis as A_UV  # noqa: E402
from addons import addon_zview_preditor as A_ZV  # noqa: E402
from community_addons import addon_egt_transferencia as A_EGT  # noqa: E402


def _somente_primitivos_json_like(obj: Any) -> bool:
    if obj is None or isinstance(obj, (str, bytes, int, float, bool)):
        return True
    if isinstance(obj, list):
        return all(_somente_primitivos_json_like(x) for x in obj)
    if isinstance(obj, dict):
        return all(isinstance(k, str) and _somente_primitivos_json_like(v) for k, v in obj.items())
    return False


def _cfg_plot_min() -> Dict[str, Any]:
    return {
        "font_family": "sans-serif",
        "usar_virgula": False,
        "tick_dir": "in",
        "ticks_top_right": True,
        "minor_ticks": True,
        "grid_style": "Desativada (Padrão Origin)",
        "font_labels": 11,
        "font_ticks": 9,
        "font_legend": 9,
        "spine_lw": 1.1,
        "fig_w": 6.4,
        "fig_h": 4.6,
        "export_dpi": 150,
        "export_fmt": "PNG",
        "transparent_bg": False,
        "csv_br": False,
    }


def _registrar_captura_widgets(
    monkeypatch,
    store: Dict[str, Any],
    *,
    chamadas: List[Dict[str, Any]],
    modulos_st: tuple,
    arqs_fixos: Any = None,
) -> None:
    """
    Mock de Streamlit que registra `key_estava_no_store` ANTES de cada widget executar,
    permitindo provar que o Padrão A nunca pré-injeta a key do widget no `session_state`.
    """

    def _tratar_widget(kind: str, args: tuple, kwargs: Dict[str, Any], default_fallback: Any):
        k = kwargs.get("key")
        estava_no_store = bool(k and k in store)
        if kind == "selectbox" or kind == "radio":
            opts = list(kwargs.get("options", args[1] if len(args) > 1 else []))
            has_idx = "index" in kwargs
            idx_val = kwargs.get("index", 0)
            chamadas.append(
                {
                    "kind": kind,
                    "key": k,
                    "estava_no_store": estava_no_store,
                    "has_index": has_idx,
                    "index": idx_val,
                    "options": opts,
                }
            )
            if k and k in store and store[k] in opts:
                return store[k]
            idx_uso = int(idx_val) if idx_val is not None else 0
            val = opts[idx_uso] if opts else None
            if k:
                store[k] = val
            return val

        if kind == "number_input":
            if "value" in kwargs:
                val_arg = kwargs["value"]
            elif len(args) >= 4:
                val_arg = args[3]
            else:
                val_arg = default_fallback
            chamadas.append(
                {
                    "kind": kind,
                    "key": k,
                    "estava_no_store": estava_no_store,
                    "has_value": "value" in kwargs or len(args) >= 4,
                    "value": val_arg,
                }
            )
            if k and k in store:
                return store[k]
            if k:
                store[k] = val_arg
            return val_arg

        if kind == "checkbox":
            val_arg = kwargs.get("value", default_fallback)
            chamadas.append(
                {
                    "kind": kind,
                    "key": k,
                    "estava_no_store": estava_no_store,
                    "has_value": "value" in kwargs,
                    "value": val_arg,
                }
            )
            if k and k in store:
                return store[k]
            if k:
                store[k] = val_arg
            return val_arg

        # Outros widgets genéricos
        if "value" in kwargs:
            val_arg = kwargs["value"]
        elif "default" in kwargs:
            val_arg = kwargs["default"]
        elif kind == "slider" and len(args) >= 4:
            val_arg = args[3]
        else:
            val_arg = default_fallback
        if k and k in store:
            return store[k]
        if k:
            store[k] = val_arg
        return val_arg

    class _Col:
        def selectbox(self, *a, **kw):
            return _tratar_widget("selectbox", a, kw, None)

        def radio(self, *a, **kw):
            return _tratar_widget("radio", a, kw, None)

        def number_input(self, *a, **kw):
            return _tratar_widget("number_input", a, kw, 0.0)

        def checkbox(self, *a, **kw):
            return _tratar_widget("checkbox", a, kw, False)

        def text_input(self, *a, **kw):
            return _tratar_widget("text_input", a, kw, "")

        def slider(self, *a, **kw):
            return _tratar_widget("slider", a, kw, (0.0, 1.0))

        def color_picker(self, *a, **kw):
            return _tratar_widget("color_picker", a, kw, "#000000")

        def multiselect(self, *a, **kw):
            return _tratar_widget("multiselect", a, kw, [])

        def caption(self, *a, **kw):
            return None

        def button(self, *a, **kw):
            return False

        def info(self, *a, **kw):
            return None

        def warning(self, *a, **kw):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    col_singleton = _Col()

    def _fake_columns(spec):
        n = spec if isinstance(spec, int) else len(spec)
        return tuple(_Col() for _ in range(n))

    def _fake_uploader(*a, **kw):
        k = kw.get("key")
        if arqs_fixos is None:
            res = [] if kw.get("accept_multiple_files") else None
        else:
            res = arqs_fixos
        if k:
            store[k] = res
        return res

    for st_obj in modulos_st:
        if st_obj is None:
            continue
        monkeypatch.setattr(st_obj, "session_state", store, raising=False)
        monkeypatch.setattr(st_obj, "columns", _fake_columns, raising=False)
        monkeypatch.setattr(st_obj, "expander", lambda *a, **kw: nullcontext(), raising=False)
        monkeypatch.setattr(st_obj, "container", lambda *a, **kw: nullcontext(), raising=False)
        monkeypatch.setattr(st_obj, "spinner", lambda *a, **kw: nullcontext(), raising=False)
        monkeypatch.setattr(st_obj, "empty", lambda *a, **kw: col_singleton, raising=False)
        monkeypatch.setattr(st_obj, "file_uploader", _fake_uploader, raising=False)
        monkeypatch.setattr(st_obj, "selectbox", col_singleton.selectbox, raising=False)
        monkeypatch.setattr(st_obj, "radio", col_singleton.radio, raising=False)
        monkeypatch.setattr(st_obj, "number_input", col_singleton.number_input, raising=False)
        monkeypatch.setattr(st_obj, "checkbox", col_singleton.checkbox, raising=False)
        monkeypatch.setattr(st_obj, "text_input", col_singleton.text_input, raising=False)
        monkeypatch.setattr(st_obj, "slider", col_singleton.slider, raising=False)
        monkeypatch.setattr(st_obj, "color_picker", col_singleton.color_picker, raising=False)
        monkeypatch.setattr(st_obj, "multiselect", col_singleton.multiselect, raising=False)
        monkeypatch.setattr(st_obj, "caption", lambda *a, **kw: None, raising=False)
        monkeypatch.setattr(st_obj, "markdown", lambda *a, **kw: None, raising=False)
        monkeypatch.setattr(st_obj, "subheader", lambda *a, **kw: None, raising=False)
        monkeypatch.setattr(st_obj, "info", lambda *a, **kw: None, raising=False)
        monkeypatch.setattr(st_obj, "warning", lambda *a, **kw: None, raising=False)
        monkeypatch.setattr(st_obj, "divider", lambda *a, **kw: None, raising=False)
        monkeypatch.setattr(st_obj, "button", lambda *a, **kw: False, raising=False)


class TestParamStoreHeadlessESanitizacao:
    def test_headless_sem_streamlit_e_apenas_primitivos(self):
        script = r"""
import sys
sys.modules["streamlit"] = None

from core.upload_store import (
    CHAVE_STORE_PARAMS,
    obter_bool_sessao,
    obter_indice_opcao_sessao,
    obter_numero_sessao,
    obter_param_sessao,
    restaurar_widgets_sem_default_sessao,
    salvar_param_sessao,
)
import core.parsers
import core.addon_utils

class _ObjNaoPrimitivo:
    pass

estado = {}
assert salvar_param_sessao(estado, "iv_dc", "k_geom", 12.5) is True
assert salvar_param_sessao(estado, "iv_dc", "usar_j", True) is True
assert salvar_param_sessao(estado, "iv_dc", "unid_v", "mV") is True
assert salvar_param_sessao(estado, "iv_dc", "ruido_nan", float("nan")) is False
assert salvar_param_sessao(estado, "iv_dc", "ruido_inf", float("inf")) is False
assert salvar_param_sessao(estado, "iv_dc", "ruido_obj", _ObjNaoPrimitivo()) is False

assert obter_param_sessao(estado, "iv_dc", "k_geom") == 12.5
assert obter_numero_sessao(estado, "iv_dc", "k_geom", 5.1, min_val=0.1, max_val=100.0, tipo=float) == 12.5
assert obter_bool_sessao(estado, "iv_dc", "usar_j", False) is True
assert obter_indice_opcao_sessao(estado, "iv_dc", "unid_v", ["V", "mV"], 0) == 1

assert salvar_param_sessao(estado, "egt_mob", "mob_w", 4.5) is True
n_rest = restaurar_widgets_sem_default_sessao(
    estado,
    "egt_mob",
    {"egt_mob_w": {"param": "mob_w", "tipo": "float", "min_val": 0.0}},
)
assert n_rest == 1 and estado["egt_mob_w"] == 4.5
assert CHAVE_STORE_PARAMS in estado
assert sys.modules.get("streamlit") is None
"""
        res = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(RAIZ_PROJETO),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Falha headless:\n{res.stderr}\n{res.stdout}"

    def test_sanitizacao_rigorosa_limites_nan_tipos_e_opcoes(self):
        estado: Dict[str, Any] = {
            US.CHAVE_STORE_PARAMS: {
                "ns": {
                    "n_baixo": -5.0,
                    "n_alto": 9999.0,
                    "n_nan": float("nan"),
                    "n_inf": float("-inf"),
                    "n_bool": True,
                    "n_float_para_int": 3.5,
                    "n_str": "10",
                    "b_int": 1,
                    "b_str": "True",
                    "opt_invalida": "INEXISTENTE",
                    "opt_bool_true": True,
                }
            }
        }
        assert _somente_primitivos_json_like(estado) is True

        # Faixas, NaN/inf, bool e string rejeitados em numérico
        assert US.obter_numero_sessao(estado, "ns", "n_baixo", 10.0, min_val=0.0, max_val=100.0) == 10.0
        assert US.obter_numero_sessao(estado, "ns", "n_alto", 10.0, min_val=0.0, max_val=100.0) == 10.0
        assert US.obter_numero_sessao(estado, "ns", "n_nan", 10.0, min_val=0.0, max_val=100.0) == 10.0
        assert US.obter_numero_sessao(estado, "ns", "n_inf", 10.0, min_val=0.0, max_val=100.0) == 10.0
        assert US.obter_numero_sessao(estado, "ns", "n_bool", 10.0, min_val=0.0, max_val=100.0) == 10.0
        assert US.obter_numero_sessao(estado, "ns", "n_str", 10.0, min_val=0.0, max_val=100.0) == 10.0

        # Float não-inteiro rejeitado para tipo=int (evita StreamlitMixedNumericTypesError)
        v_int = US.obter_numero_sessao(estado, "ns", "n_float_para_int", 6, min_val=1, max_val=20, tipo=int)
        assert v_int == 6 and type(v_int) is int

        # Booleano rejeita int/str
        assert US.obter_bool_sessao(estado, "ns", "b_int", False) is False
        assert US.obter_bool_sessao(estado, "ns", "b_str", True) is True

        # Opção ausente cai em padrao_index e True não casa com 1
        assert US.obter_indice_opcao_sessao(estado, "ns", "opt_invalida", ["A", "B", "C"], padrao_index=2) == 2
        assert US.obter_indice_opcao_sessao(estado, "ns", "opt_bool_true", [0, 1, 2], padrao_index=0) == 0

        # restaurar_widgets_sem_default_sessao rejeita entradas inválidas e respeita keys já presentes
        estado["ja_existe"] = 99
        US.salvar_param_sessao(estado, "ns", "ja_existe", 12)
        n = US.restaurar_widgets_sem_default_sessao(
            estado,
            "ns",
            {
                "ja_existe": {"param": "ja_existe", "tipo": "int", "min_val": 0, "max_val": 100},
                "w_nan": {"param": "n_nan", "tipo": "float", "min_val": 0.0},
                "w_float_int": {"param": "n_float_para_int", "tipo": "int", "min_val": 0, "max_val": 10},
                "w_bool_num": {"param": "n_bool", "tipo": "int", "min_val": 0, "max_val": 10},
                "w_opt_bad": {"param": "opt_invalida", "tipo": "opcao", "opcoes": ["A", "B"]},
                "w_opt_bool": {"param": "opt_bool_true", "tipo": "opcao", "opcoes": [0, 1]},
            },
        )
        assert n == 0
        assert estado["ja_existe"] == 99
        assert "w_nan" not in estado and "w_float_int" not in estado


class TestParserEPresetsPersistencia:
    def test_render_painel_override_parser_sem_session_state_e_com_troca_de_aba(self, monkeypatch):
        # 1) Mock sem .session_state e number_input estritamente posicional (padrão StFalso)
        chamadas_pos: List[tuple] = []

        class _Ctx:
            def __init__(self, st_pai):
                self._st = st_pai

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def selectbox(self, rotulo, opcoes, index=0, key=None):
                chamadas_pos.append(("selectbox", key, index))
                return list(opcoes)[index]

            def number_input(self, rotulo, minimo, maximo, valor, step=1, key=None):
                chamadas_pos.append(("number_input", key, valor))
                return valor

        class _StSemSessionState:
            def expander(self, *a, **kw):
                return _Ctx(self)

            def columns(self, spec):
                return [_Ctx(self) for _ in range(int(spec))]

            def container(self):
                return _Ctx(self)

        monkeypatch.setattr(P, "st", _StSemSessionState())
        op_sem_ss, _ = P.render_painel_override_parser("sem_ss")
        assert op_sem_ss == P.OpcoesParser()
        assert ("number_input", "p_skp_sem_ss", 0) in chamadas_pos

        # 2) Mock com session_state dict: seleciona overrides -> troca aba (pop keys) -> restaura Padrão A
        store: Dict[str, Any] = {
            "p_sep_iv": "Ponto-e-vírgula ( ; )",
            "p_dec_iv": "Vírgula ( , )",
            "p_enc_iv": "Windows-1252 (Latin / Lab PC)",
            "p_skp_iv": 4,
        }
        chamadas: List[Dict[str, Any]] = []
        _registrar_captura_widgets(
            monkeypatch,
            store,
            chamadas=chamadas,
            modulos_st=(P._obter_streamlit(),),
        )
        op1, _ = P.render_painel_override_parser("iv")
        assert op1 == P.OpcoesParser(sep=";", decimal=",", encoding="cp1252", skip_extra=4)

        # Simula GC de chaves de widget ao sair da aba
        for k in ("p_sep_iv", "p_dec_iv", "p_enc_iv", "p_skp_iv"):
            store.pop(k, None)
        chamadas.clear()

        op2, _ = P.render_painel_override_parser("iv")
        assert op2 == P.OpcoesParser(sep=";", decimal=",", encoding="cp1252", skip_extra=4)
        # Padrão A: keys não estavam pré-injetadas antes de renderizar os widgets
        for c in chamadas:
            assert c["estava_no_store"] is False

    def test_seletor_preset_ui_padrao_b_sem_index_duplicado(self, monkeypatch):
        store: Dict[str, Any] = {}
        chamadas: List[Dict[str, Any]] = []
        _registrar_captura_widgets(
            monkeypatch,
            store,
            chamadas=chamadas,
            modulos_st=(AU._obter_streamlit(),),
        )
        estado = AU.namespace_estado("uv", store=store)
        store[estado.key("preset_vis")] = "artigo_nature_okabe"
        store[estado.key("preset_pal")] = "okabe_ito"

        cfg_1 = AU.seletor_preset_ui(_cfg_plot_min(), estado, mostrar_paleta=True)
        assert cfg_1["preset_id"] == "artigo_nature_okabe"
        assert cfg_1["palette_id"] == "okabe_ito"

        # Simula troca de aba
        store.pop(estado.key("preset_vis"), None)
        store.pop(estado.key("preset_pal"), None)
        chamadas.clear()

        cfg_2 = AU.seletor_preset_ui(_cfg_plot_min(), estado, mostrar_paleta=True)
        assert cfg_2["preset_id"] == "artigo_nature_okabe"
        assert cfg_2["palette_id"] == "okabe_ito"
        # Padrão B: estava_no_store==True e has_index==False (sem warning de default duplicado)
        for c in chamadas:
            assert c["estava_no_store"] is True
            assert c["has_index"] is False


class TestAddonsPadraoAEPadraoB:
    def test_limpar_arquivos_e_podar_estado_preservam_params_sessao(self):
        store: Dict[str, Any] = {}
        US.salvar_uploads_slot(
            store,
            "uv_uploader",
            [SimpleNamespace(name="a.csv", getvalue=lambda: b"wl,A\n400,0.5\n")],
        )
        US.salvar_param_sessao(store, "uvvis", "wl00", 612.0)
        US.salvar_param_sessao(store, "iv_dc", "k_geom", 9.8)
        US.salvar_param_sessao(store, "impsol", "area_cm2", 0.25)
        US.salvar_param_sessao(store, "egt_mob", "mob_w", 6.0)

        US.limpar_uploads_slot(store, "uv_uploader", incrementar_rev=True)
        A_IV._podar_estado_iv(AU.namespace_estado("iv", store=store), limpar_series=True, store=store)
        A_IT._podar_estado_it("it", modo_ativo=A_IT._MODO_SENSORES_IT, limpar_series=True, store=store)
        A_UV._podar_estado_uv(AU.namespace_estado("uv", store=store), limpar_series=True, store=store)
        A_IMP._podar_estado_impsol(AU.namespace_estado("impsol", store=store), limpar_tudo=True, store=store)
        A_EISQ._podar_estado_eisq(limpar_tudo=True, store=store)
        A_EGT._podar_estado_egt(AU.namespace_estado("egt", store=store), limpar_zip=True, store=store)

        assert US.obter_param_sessao(store, "uvvis", "wl00") == 612.0
        assert US.obter_param_sessao(store, "iv_dc", "k_geom") == 9.8
        assert US.obter_param_sessao(store, "impsol", "area_cm2") == 0.25
        assert US.obter_param_sessao(store, "egt_mob", "mob_w") == 6.0

    def test_padrao_a_restaura_via_value_index_nos_addons_sem_escrever_na_key(self, monkeypatch):
        cfg = _cfg_plot_min()
        coletor = SimpleNamespace(adicionar=lambda *a, **kw: None)

        # 1) addon_eis_solartron (para logo após widgets antes da leitura)
        store_eis: Dict[str, Any] = {
            US.CHAVE_STORE_PARAMS: {
                "eis_sol": {
                    "eis_unid_z": "MΩ",
                    "eis_inv_zim": "Forçar inversão (-Z'')",
                }
            }
        }
        ch_eis: List[Dict[str, Any]] = []
        _registrar_captura_widgets(monkeypatch, store_eis, chamadas=ch_eis, modulos_st=(A_EIS.st, UI.st, P._obter_streamlit()))
        monkeypatch.setattr(A_EIS, "render_seletor_vinculo_eis", lambda *a, **kw: (None, False))
        monkeypatch.setattr(A_EIS, "_podar_estado_curvas_eis", lambda *a, **kw: 0)
        monkeypatch.setattr(A_EIS, "_registrar_resultados_eis", lambda *a, **kw: None)
        monkeypatch.setattr(A_EIS, "_publicar_para_aba4", lambda *a, **kw: None)
        monkeypatch.setattr(A_EIS, "publicar_espectros_eis_ui", lambda *a, **kw: None)
        A_EIS.render(cfg)
        mapa_eis = {c["key"]: c for c in ch_eis if c["key"]}
        assert mapa_eis["eis_unid_z"]["estava_no_store"] is False and mapa_eis["eis_unid_z"]["index"] == 2
        assert mapa_eis["eis_inv_zim"]["estava_no_store"] is False and mapa_eis["eis_inv_zim"]["index"] == 1

        # 2) addon_impedancia_solartron (forçando StopIteration na leitura após bloco de geometria)
        store_imp: Dict[str, Any] = {
            US.CHAVE_STORE_PARAMS: {
                "impsol": {
                    "sinal_zim": "inverter",
                    "exc_duv": True,
                    "use_area": True,
                    "area_cm2": 0.42,
                    "use_esp": True,
                    "esp_nm": 280.0,
                }
            }
        }
        ch_imp: List[Dict[str, Any]] = []
        arq_imp = [SimpleNamespace(name="imp.csv", getvalue=lambda: b"Freq,Z',Z''\n10,100,-20\n")]
        _registrar_captura_widgets(monkeypatch, store_imp, chamadas=ch_imp, modulos_st=(A_IMP.st, UI.st, P._obter_streamlit(), AU._obter_streamlit()), arqs_fixos=arq_imp)
        monkeypatch.setattr(A_IMP, "cabecalho_secao", lambda *a, **kw: None)
        monkeypatch.setattr(A_IMP, "render_seletor_vinculo_eis", lambda *a, **kw: (None, False))
        monkeypatch.setattr(A_IMP, "executar_com_aviso_ui", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("stop_imp")))
        with pytest.raises(RuntimeError, match="stop_imp"):
            A_IMP._render_corpo(cfg, coletor)
        mapa_imp = {c["key"]: c for c in ch_imp if c["key"]}
        assert mapa_imp["impsol_sinal_zim"]["estava_no_store"] is False and mapa_imp["impsol_sinal_zim"]["index"] == 1
        assert mapa_imp["impsol_exc_duv"]["value"] is True
        assert mapa_imp["impsol_use_area"]["value"] is True
        assert mapa_imp["impsol_area_cm2"]["value"] == 0.42
        assert mapa_imp["impsol_use_esp"]["value"] is True
        assert mapa_imp["impsol_esp_nm"]["value"] == 280.0

        # 3) addon_eis_quantitativo (modelo_eec padrão=1, mas restaurado para 0; tol_kk=4.5)
        store_eisq: Dict[str, Any] = {
            US.CHAVE_STORE_PARAMS: {
                "eisq": {
                    "modelo_eec": list(A_EISQ.MODELOS_EEC.keys())[0],
                    "tol_kk": 4.5,
                    "kk_ind": False,
                }
            }
        }
        ch_eisq: List[Dict[str, Any]] = []
        arq_eisq = [SimpleNamespace(name="q.csv", getvalue=lambda: b"Freq,Z',Z''\n10,100,-20\n")]
        _registrar_captura_widgets(monkeypatch, store_eisq, chamadas=ch_eisq, modulos_st=(A_EISQ.st, UI.st, P._obter_streamlit()), arqs_fixos=arq_eisq)
        monkeypatch.setattr(A_EISQ, "cabecalho_secao", lambda *a, **kw: None)
        monkeypatch.setattr(A_EISQ, "render_seletor_vinculo_eis", lambda *a, **kw: (None, False))
        monkeypatch.setattr(A_EISQ, "_ler_csv_eis_ui", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("stop_eisq")))
        monkeypatch.setattr(A_EISQ, "msg_erro_leitura", lambda *a, **kw: None)
        A_EISQ._render_corpo(cfg, coletor)
        mapa_eisq = {c["key"]: c for c in ch_eisq if c["key"]}
        assert mapa_eisq["eisq_modelo_eec"]["estava_no_store"] is False and mapa_eisq["eisq_modelo_eec"]["index"] == 0
        assert mapa_eisq["eisq_tol_kk"]["estava_no_store"] is False and mapa_eisq["eisq_tol_kk"]["value"] == 4.5
        assert mapa_eisq["eisq_kk_ind"]["value"] is False

        # 4) addon_it_transiente (it_z_t0, it_t_out e it_drop_last)
        store_it: Dict[str, Any] = {
            US.CHAVE_STORE_PARAMS: {
                "it_trans": {
                    "it_z_t0": False,
                    "it_t_out": "Segundos (s)",
                    "it_drop_last": False,
                }
            }
        }
        ch_it: List[Dict[str, Any]] = []
        arq_it = SimpleNamespace(name="it.dat", getvalue=lambda: b"t\tI\n0\t1e-6\n0\t2e-6\n0\t3e-6\n")
        _registrar_captura_widgets(monkeypatch, store_it, chamadas=ch_it, modulos_st=(A_IT.st, UI.st, P._obter_streamlit(), AU._obter_streamlit()), arqs_fixos=arq_it)
        monkeypatch.setattr(A_IT, "cabecalho_secao", lambda *a, **kw: None)
        df_fake_it = A_IT.pd.DataFrame({"Time_raw": [0.0, 0.0, 0.0, 0.0], "Current_raw": [1e-6, 1e-6, 1e-6, 1e-6]})
        monkeypatch.setattr(
            A_IT,
            "extrair_keithley_it",
            lambda *a, **kw: (
                df_fake_it,
                SimpleNamespace(
                    decimal_usado=".",
                    linhas_brutas_topo=[],
                    df=df_fake_it,
                    sep_usado="\t",
                    encoding_usado="utf-8",
                    linha_inicio_dados=0,
                    tem_cabecalho=True,
                ),
                {
                    "col_t": "Time_raw",
                    "col_i": "Current_raw",
                    "unidade_sugerida": "A (Ampere — Padrão Keithley)",
                    "mediana_abs_bruta": 1e-6,
                },
            ),
        )
        monkeypatch.setattr(P, "exibir_diagnostico_leitura", lambda *a, **kw: None)
        monkeypatch.setattr(A_IT, "seletor_preset_ui", lambda c, *a, **kw: c)
        monkeypatch.setattr(A_IT, "msg_aviso", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("stop_it")))
        with pytest.raises(RuntimeError, match="stop_it"):
            A_IT._render_corpo(cfg, coletor)
        mapa_it = {c["key"]: c for c in ch_it if c["key"]}
        assert mapa_it["it_z_t0"]["estava_no_store"] is False and mapa_it["it_z_t0"]["value"] is False
        assert mapa_it["it_t_out"]["estava_no_store"] is False and mapa_it["it_t_out"]["index"] == 1
        assert mapa_it["it_drop_last"]["estava_no_store"] is False and mapa_it["it_drop_last"]["value"] is False

        # 5) addon_iv_dc (geometria k_geom e unid_v)
        store_iv: Dict[str, Any] = {
            US.CHAVE_STORE_PARAMS: {
                "iv_dc": {
                    "unid_v": "mV",
                    "usar_j": True,
                    "area_j_cm2": 0.35,
                    "k_geom": 12.7,
                }
            }
        }
        ch_iv: List[Dict[str, Any]] = []
        arq_iv = [SimpleNamespace(name="iv.dat", getvalue=lambda: b"V\tI\n0\t1e-6\n1\t2e-6\n")]
        _registrar_captura_widgets(monkeypatch, store_iv, chamadas=ch_iv, modulos_st=(A_IV.st, UI.st, P._obter_streamlit(), AU._obter_streamlit()), arqs_fixos=arq_iv)
        monkeypatch.setattr(A_IV, "cabecalho_secao", lambda *a, **kw: None)
        monkeypatch.setattr(A_IV, "seletor_preset_ui", lambda c, *a, **kw: (_ for _ in ()).throw(RuntimeError("stop_iv")))
        curva_iv_fake = SimpleNamespace(
            nome_arquivo="iv.dat",
            colunas_numericas=["Voltage", "Current"],
            col_v_origem="Voltage",
            col_i_origem="Current",
            fator_v_origem=1.0,
            fator_i_origem=1.0,
            origem_parser="teste",
            meta_leitura=None,
            metadados=SimpleNamespace(amostra="A", condicao="Padrão"),
            df=A_IV.pd.DataFrame({"Voltage": [0.0, 1.0], "Current": [0.0, 1e-6], "Sweep_Sign": [1, 1]}),
        )
        monkeypatch.setattr(A_IV, "ler_arquivo_iv_universal", lambda *a, **kw: curva_iv_fake)
        monkeypatch.setattr(A_IV, "exibir_diagnostico_leitura", lambda *a, **kw: None)
        with pytest.raises(RuntimeError, match="stop_iv"):
            A_IV._render_corpo(cfg, coletor)
        mapa_iv = {c["key"]: c for c in ch_iv if c["key"]}
        assert mapa_iv["iv_unid_v"]["estava_no_store"] is False and mapa_iv["iv_unid_v"]["index"] == 1
        assert mapa_iv["iv_usar_j"]["value"] is True
        assert mapa_iv["iv_area_j_cm2"]["value"] == 0.35
        assert mapa_iv["iv_k_geom"]["value"] == 12.7

        # 6) addon_uvvis (wl00 posicional, ep_ev e sub_off)
        store_uv: Dict[str, Any] = {
            US.CHAVE_STORE_PARAMS: {
                "uvvis": {
                    "sub_off": True,
                    "wl00": 615.0,
                    "wl01": 565.0,
                    "ep_ev": 0.195,
                }
            }
        }
        ch_uv: List[Dict[str, Any]] = []
        arq_uv = [SimpleNamespace(name="uv.csv", getvalue=lambda: b"Wavelength,Abs\n400,0.2\n600,0.8\n800,0.01\n")]
        _registrar_captura_widgets(monkeypatch, store_uv, chamadas=ch_uv, modulos_st=(A_UV.st, UI.st, P._obter_streamlit(), AU._obter_streamlit()), arqs_fixos=arq_uv)
        monkeypatch.setattr(A_UV, "cabecalho_secao", lambda *a, **kw: None)
        monkeypatch.setattr(A_UV, "seletor_preset_ui", lambda c, *a, **kw: (_ for _ in ()).throw(RuntimeError("stop_uv")))
        with pytest.raises(RuntimeError, match="stop_uv"):
            A_UV._render_corpo(cfg, coletor)
        mapa_uv = {c["key"]: c for c in ch_uv if c["key"]}
        assert mapa_uv["uv_sub_off"]["estava_no_store"] is False and mapa_uv["uv_sub_off"]["value"] is True
        assert mapa_uv["uv_wl00"]["estava_no_store"] is False and mapa_uv["uv_wl00"]["value"] == 615.0
        assert mapa_uv["uv_wl01"]["value"] == 565.0
        assert mapa_uv["uv_ep_ev"]["value"] == 0.195

        # 7) addon_zview_preditor (zv_peso, zv_l1_mode, zv_unid_p)
        store_zv: Dict[str, Any] = {
            US.CHAVE_STORE_PARAMS: {
                "zview": {
                    "zv_peso": "Proporcional à Escala Máxima",
                    "zv_l1_mode": "Forçar inclusão de L1 em série",
                    "zv_unid_p": "Ω",
                }
            }
        }
        ch_zv: List[Dict[str, Any]] = []
        freq_zv = [1e5, 1e4, 1e3, 1e2, 1e1, 1.0, 0.5, 0.2, 0.1]
        linhas_zv = ["Freq(Hz),Z'(Ohm),Z''(Ohm)"] + [f"{f},100,-{10 + i}" for i, f in enumerate(freq_zv)]
        raw_zv = "\n".join(linhas_zv).encode("utf-8")
        arq_zv = SimpleNamespace(name="zv.csv", getvalue=lambda: raw_zv)
        _registrar_captura_widgets(monkeypatch, store_zv, chamadas=ch_zv, modulos_st=(A_ZV.st, UI.st, P._obter_streamlit()), arqs_fixos=arq_zv)
        monkeypatch.setattr(A_ZV, "cabecalho_secao", lambda *a, **kw: None)
        monkeypatch.setattr(A_ZV, "listar_origens_eis_disponiveis", lambda *a, **kw: [])
        monkeypatch.setattr(A_ZV, "msg_aviso", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("stop_zv")))
        monkeypatch.setattr(A_ZV, "executar_predicao_cnls_cached", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("stop_zv")))
        with pytest.raises(RuntimeError, match="stop_zv"):
            A_ZV._render_corpo(cfg, coletor)
        mapa_zv = {c["key"]: c for c in ch_zv if c["key"]}
        assert mapa_zv["zv_peso"]["estava_no_store"] is False and mapa_zv["zv_peso"]["index"] == 1
        assert mapa_zv["zv_l1_mode"]["estava_no_store"] is False and mapa_zv["zv_l1_mode"]["index"] == 1
        assert mapa_zv["zv_unid_p"]["estava_no_store"] is False and mapa_zv["zv_unid_p"]["index"] == 1

    def test_egt_padrao_b_preserva_w_l_ci_customizados_com_trava_mob_preset_prev(self, monkeypatch):
        cfg = _cfg_plot_min()
        coletor = SimpleNamespace(adicionar=lambda *a, **kw: None)
        preset_comercial = next(k for k, _, c in A_EGT.PRESETS_GEOMETRIA_EGT if c is not None)
        csv_egt = b"VGS\tIDS\n-0.5\t1e-8\n0.0\t5e-8\n0.5\t1e-5\n"
        arq_egt = [SimpleNamespace(name="egt.csv", getvalue=lambda: csv_egt)]

        store: Dict[str, Any] = {
            "egt_mob_preset": preset_comercial,
            "egt_mob_preset_prev": preset_comercial,
            "egt_mob_tipo_entrada": "direto",
            "egt_mob_origem": A_EGT.OPCOES_ORIGEM_GEOMETRIA[0],
            # Valores customizados diferentes do preset comercial!
            "egt_mob_w": 7.5,
            "egt_mob_un_w": "mm",
            "egt_mob_l": 250.0,
            "egt_mob_un_l": "µm",
            "egt_mob_ci": 12.3,
            "egt_mob_un_ci": "µF/cm²",
        }
        ch: List[Dict[str, Any]] = []
        _registrar_captura_widgets(
            monkeypatch,
            store,
            chamadas=ch,
            modulos_st=(A_EGT.st, UI.st, P._obter_streamlit(), AU._obter_streamlit()),
            arqs_fixos=arq_egt,
        )
        monkeypatch.setattr(A_EGT, "cabecalho_secao", lambda *a, **kw: None)
        monkeypatch.setattr(A_EGT, "seletor_preset_ui", lambda c, *a, **kw: c)
        monkeypatch.setattr(
            A_EGT,
            "ler_arquivo_egt",
            lambda *a, **kw: SimpleNamespace(
                nome_arquivo="egt.csv",
                settings_por_aba={},
                abas_ignoradas=[],
                curvas=[SimpleNamespace(cid="c1", amostra="A1")],
            ),
        )

        # Interrompe logo após resumir_geometria_canal para isolar somente o bloco de parâmetros/geometria
        capturado: Dict[str, Any] = {}

        def _spy_resumo(w, uw, l, ul, **kw):
            capturado["w"] = w
            capturado["l"] = l
            capturado["ci"] = store.get("egt_mob_ci")
            raise RuntimeError("stop_after_mob")

        monkeypatch.setattr(A_EGT, "resumir_geometria_canal", _spy_resumo)

        with pytest.raises(RuntimeError, match="stop_after_mob"):
            A_EGT._render_corpo(cfg, coletor)
        assert capturado == {"w": 7.5, "l": 250.0, "ci": 12.3}

        # Simula saída para outra aba (todas as widget keys são removidas; apenas chaves não-widget ficam)
        for k in list(store.keys()):
            if k.startswith("egt_") and k not in ("egt_modo_salvo", "egt_modo_prev", "egt_mob_preset_prev"):
                store.pop(k, None)
        ch.clear()

        with pytest.raises(RuntimeError, match="stop_after_mob"):
            A_EGT._render_corpo(cfg, coletor)

        # Customizações W/L/Ci sobreviveram intactas e mob_preset ficou alinhado com mob_preset_prev
        assert capturado == {"w": 7.5, "l": 250.0, "ci": 12.3}
        assert store["egt_mob_preset"] == preset_comercial
        assert store["egt_mob_preset_prev"] == preset_comercial

        # Enquanto na mesma aba, trocar de preset DEVE atualizar W/L para os defaults do novo preset
        # (por exemplo, voltar de 'personalizado' -> 'ossila_ito_ide', ou escolher qualquer outro preset com dict)
        store["egt_mob_preset"] = "personalizado"
        with pytest.raises(RuntimeError, match="stop_after_mob"):
            A_EGT._render_corpo(cfg, coletor)
        assert store["egt_mob_preset_prev"] == "personalizado"
        cfg_comercial = next(c for k, _, c in A_EGT.PRESETS_GEOMETRIA_EGT if k == preset_comercial)
        store["egt_mob_preset"] = preset_comercial
        with pytest.raises(RuntimeError, match="stop_after_mob"):
            A_EGT._render_corpo(cfg, coletor)
        assert capturado["w"] == float(cfg_comercial["w"])
        assert capturado["l"] == float(cfg_comercial["l"])
