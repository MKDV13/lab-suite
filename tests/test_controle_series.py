# -*- coding: utf-8 -*-
"""
tests/test_controle_series.py
Testes unitários do helper reutilizável de ordem, rótulos de legenda e cores por série (`core/ui.py`)
e da integração com `core/eis_core.py` + os 4 add-ons de impedância (sem `st.*` na Camada 1).
"""

from __future__ import annotations

import ast
import importlib
import inspect
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from core import eis_core as E  # noqa: E402
from core import ui as UI  # noqa: E402


def _cfg_plot(**extras: Any) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "font_family": "sans-serif",
        "font_labels": 12,
        "font_ticks": 10,
        "font_legend": 10,
        "spine_lw": 1.1,
        "tick_dir": "in",
        "ticks_top_right": True,
        "minor_ticks": True,
        "grid_style": "Desativada (Padrão Origin)",
        "usar_virgula": True,
        "fig_w": 7.8,
        "fig_h": 5.5,
        "export_dpi": 150,
        "export_fmt": "PNG",
        "transparent_bg": False,
        "legend_mode": "interna",
    }
    cfg.update(extras)
    return cfg


class TestControleSeriesCamada1:
    def test_sincronizar_ordem_series_preserva_remove_adiciona_e_deduplica(self):
        ordem_antiga = ["B", "A", "Removida", "B"]
        atuais = ["A", "B", "C", "A", "", "  ", "D"]
        res = UI.sincronizar_ordem_series(ordem_antiga, atuais)
        assert res == ["B", "A", "C", "D"]
        assert UI.sincronizar_ordem_series(["A", "B"], []) == []

    def test_mover_serie_limites_e_nao_mutacao(self):
        orig = ["A", "B", "C"]
        assert UI.mover_serie(orig, 0, -1) == ["A", "B", "C"]
        assert UI.mover_serie(orig, 2, 1) == ["A", "B", "C"]
        assert UI.mover_serie(orig, 1, 0) == ["A", "B", "C"]
        assert UI.mover_serie(orig, -1, 1) == ["A", "B", "C"]
        assert UI.mover_serie(orig, 5, -1) == ["A", "B", "C"]

        assert UI.mover_serie(orig, 1, -1) == ["B", "A", "C"]
        assert UI.mover_serie(orig, 1, 1) == ["A", "C", "B"]
        assert orig == ["A", "B", "C"]

    def test_resolver_config_series_fallbacks_e_reordenacao_paleta(self):
        paleta = ("#111111", "#222222", "#333333")
        rotulos = {"A": "  ", "B": "Amostra B (40% UR)", "C": None}
        cores = {"A": "azul", "B": "#ab12ef", "C": "#123"}

        cfg1 = UI.resolver_config_series(["A", "B", "C"], rotulos, cores, paleta)
        assert cfg1 == [
            {"nome_original": "A", "rotulo": "A", "cor": "#111111"},
            {"nome_original": "B", "rotulo": "Amostra B (40% UR)", "cor": "#AB12EF"},
            {"nome_original": "C", "rotulo": "C", "cor": "#333333"},
        ]

        # Ao reordenar, séries sem cor manual travada acompanham a cor da nova posição na paleta
        cfg2 = UI.resolver_config_series(["C", "B", "A"], rotulos, cores, paleta)
        assert cfg2 == [
            {"nome_original": "C", "rotulo": "C", "cor": "#111111"},
            {"nome_original": "B", "rotulo": "Amostra B (40% UR)", "cor": "#AB12EF"},
            {"nome_original": "A", "rotulo": "A", "cor": "#333333"},
        ]

    def test_aplicar_preset_series_validos_fallbacks_extras_e_nao_mutacao(self):
        paleta = ("#111111", "#222222", "#333333")
        nomes = ["S1", "S2", "S3"]
        rot_in = {"S1": "  S1 Seco  ", "S2": "   ", "S_EXTRA": "Ignorada", None: "Ignorar"}
        cor_in = {"S1": " #aa12bb ", "S2": "vermelho", "S_EXTRA": "#ABCDEF"}

        nomes_snap = list(nomes)
        rot_snap = dict(rot_in)
        cor_snap = dict(cor_in)

        limpo = UI.sanitizar_preset_series(rot_in, cor_in)
        assert limpo == {
            "rotulos": {"S1": "S1 Seco", "S_EXTRA": "Ignorada"},
            "cores": {"S1": "#AA12BB", "S_EXTRA": "#ABCDEF"},
        }

        res = UI.aplicar_preset_series(nomes, rot_in, cor_in, paleta)
        assert res == [
            {"nome_original": "S1", "rotulo": "S1 Seco", "cor": "#AA12BB"},
            {"nome_original": "S2", "rotulo": "S2", "cor": "#222222"},
            {"nome_original": "S3", "rotulo": "S3", "cor": "#333333"},
        ]
        # Equivalência entre aplicar_preset_series e extrair_mapas_preset_series + resolver_config_series
        rot_est, cor_est = UI.extrair_mapas_preset_series(nomes, rot_in, cor_in, paleta)
        assert rot_est == {"S1": "S1 Seco"}
        assert cor_est == {"S1": "#AA12BB"}
        assert UI.resolver_config_series(nomes, rot_est, cor_est, paleta) == res

        # Entradas não mutadas
        assert nomes == nomes_snap
        assert rot_in == rot_snap
        assert cor_in == cor_snap


class TestControleSeriesUI:
    def test_render_controle_series_vazio_nao_abre_expander(self, monkeypatch):
        expanders: List[str] = []
        monkeypatch.setattr(UI.st, "expander", lambda tit, **kw: (expanders.append(tit) or nullcontext()))
        assert UI.render_controle_series([], _cfg_plot(), "pref_vazio", estado={}) == []
        assert expanders == []

    def test_render_controle_series_reordena_isola_e_reseta(self, monkeypatch):
        estado: Dict[str, Any] = {}
        botoes: Dict[str, Any] = {}

        class _Slot:
            def button(self, label, key=None, **kw):
                botoes[key] = (kw.get("on_click"), kw.get("args", ()))
                return False

            def text_input(self, label, value="", key=None, **kw):
                estado.setdefault(key, value)
                return estado[key]

            def color_picker(self, label, value="#000000", key=None, **kw):
                estado.setdefault(key, value)
                return estado[key]

        monkeypatch.setattr(UI.st, "expander", lambda tit, **kw: nullcontext())
        monkeypatch.setattr(UI.st, "caption", lambda *a, **kw: None)
        monkeypatch.setattr(UI.st, "columns", lambda spec: tuple(_Slot() for _ in spec))
        monkeypatch.setattr(UI.st, "button", lambda label, key=None, **kw: botoes.setdefault(key, (kw.get("on_click"), kw.get("args", ()))) and False)

        pal = ("#AA0000", "#00BB00", "#0000CC")
        res1 = UI.render_controle_series(["S1", "S2"], _cfg_plot(), "eis_a", paleta_padrao=pal, estado=estado)
        assert [r["nome_original"] for r in res1] == ["S1", "S2"]
        assert [r["cor"] for r in res1] == ["#AA0000", "#00BB00"]

        # Outro prefixo não interfere no estado de "eis_a"
        res_b = UI.render_controle_series(["X", "Y"], _cfg_plot(), "eis_b", paleta_padrao=pal, estado=estado)
        assert [r["nome_original"] for r in res_b] == ["X", "Y"]
        assert "eis_a_series_ordem" in estado and "eis_b_series_ordem" in estado

        # Move S2 para cima via callback do botão ⬆️
        key_up_s2 = next(k for k in botoes if k.startswith("eis_a_ser_up_") and botoes[k][1] == (1, -1))
        cb_up, args_up = botoes[key_up_s2]
        cb_up(*args_up)

        # Trava cor manual em S2 após mover
        estado["eis_a_series_cores"]["S2"] = "#FF00FF"
        estado["eis_a_series_rotulos"]["S2"] = "S2 Custom"

        res2 = UI.render_controle_series(["S1", "S2"], _cfg_plot(), "eis_a", paleta_padrao=pal, estado=estado)
        assert res2 == [
            {"nome_original": "S2", "rotulo": "S2 Custom", "cor": "#FF00FF"},
            {"nome_original": "S1", "rotulo": "S1", "cor": "#00BB00"},
        ]

        # Restaura padrão de "eis_a" sem afetar "eis_b"
        key_reset = next(k for k in botoes if k.startswith("eis_a_ser_reset_"))
        cb_rst, args_rst = botoes[key_reset]
        cb_rst(*args_rst)

        res3 = UI.render_controle_series(["S1", "S2"], _cfg_plot(), "eis_a", paleta_padrao=pal, estado=estado)
        assert res3 == [
            {"nome_original": "S1", "rotulo": "S1", "cor": "#AA0000"},
            {"nome_original": "S2", "rotulo": "S2", "cor": "#00BB00"},
        ]

    def test_render_controle_series_salva_aplica_exclui_e_isola_presets(self, monkeypatch):
        import json

        estado: Dict[str, Any] = {}
        botoes: Dict[str, Any] = {}

        class _Slot:
            def button(self, label, key=None, **kw):
                botoes[key] = (kw.get("on_click"), kw.get("args", ()))
                return False

            def text_input(self, label, value="", key=None, **kw):
                estado.setdefault(key, value)
                return estado[key]

            def color_picker(self, label, value="#000000", key=None, **kw):
                estado.setdefault(key, value)
                return estado[key]

            def selectbox(self, label, options=(), index=0, key=None, **kw):
                if key not in estado and options:
                    estado[key] = options[index]
                return estado.get(key)

        monkeypatch.setattr(UI.st, "expander", lambda tit, **kw: nullcontext())
        monkeypatch.setattr(UI.st, "caption", lambda *a, **kw: None)
        monkeypatch.setattr(UI.st, "columns", lambda spec: tuple(_Slot() for _ in spec))
        monkeypatch.setattr(
            UI.st,
            "button",
            lambda label, key=None, **kw: botoes.setdefault(key, (kw.get("on_click"), kw.get("args", ()))) and False,
        )

        pal = ("#AA0000", "#00BB00", "#0000CC")
        UI.render_controle_series(["S1", "S2"], _cfg_plot(), "eis_a", paleta_padrao=pal, estado=estado)
        UI.render_controle_series(["X", "Y"], _cfg_plot(), "eis_b", paleta_padrao=pal, estado=estado)

        # Personaliza séries de "eis_a" e salva preset "Artigo"
        estado["eis_a_series_rotulos"]["S1"] = "Filme Seco"
        estado["eis_a_series_cores"]["S2"] = "#123456"
        estado["eis_a_ser_preset_nome_0"] = "Artigo"
        cb_save, args_save = botoes["eis_a_ser_preset_save_0"]
        cb_save(*args_save)

        assert "eis_a_presets_series" in estado
        assert "eis_b_presets_series" not in estado
        # Presets 100% JSON-safe
        json.dumps(estado["eis_a_presets_series"])
        assert estado["eis_a_presets_series"]["Artigo"] == {
            "rotulos": {"S1": "Filme Seco"},
            "cores": {"S1": "#AA0000", "S2": "#123456"},
        }

        # Restaura padrão de "eis_a" -> rev=1
        cb_rst, args_rst = botoes["eis_a_ser_reset_0"]
        cb_rst(*args_rst)
        res_rst = UI.render_controle_series(["S1", "S2", "S3"], _cfg_plot(), "eis_a", paleta_padrao=pal, estado=estado)
        assert [r["rotulo"] for r in res_rst] == ["S1", "S2", "S3"]

        # Aplica preset "Artigo" -> rev=2, chaves _1 podadas, S3 recebe fallback da paleta
        estado["eis_a_ser_preset_sel_1"] = "Artigo"
        cb_ap, args_ap = botoes["eis_a_ser_preset_apply_1"]
        cb_ap(*args_ap)
        assert estado["eis_a_series_rev"] == 2
        assert [k for k in estado if k.startswith("eis_a_ser_") and k.endswith("_1")] == []

        res_ap = UI.render_controle_series(["S1", "S2", "S3"], _cfg_plot(), "eis_a", paleta_padrao=pal, estado=estado)
        assert res_ap == [
            {"nome_original": "S1", "rotulo": "Filme Seco", "cor": "#AA0000"},
            {"nome_original": "S2", "rotulo": "S2", "cor": "#123456"},
            {"nome_original": "S3", "rotulo": "S3", "cor": "#0000CC"},
        ]

        # Excluir preset remove eis_a_presets_series mantendo "eis_b" intacto
        estado["eis_a_ser_preset_sel_2"] = "Artigo"
        cb_del, args_del = botoes["eis_a_ser_preset_del_2"]
        cb_del(*args_del)
        assert "eis_a_presets_series" not in estado

        # Re-salva, limpa séries vazias e confirma preservação do preset isolado por prefixo
        UI.render_controle_series(["S1", "S2"], _cfg_plot(), "eis_a", paleta_padrao=pal, estado=estado)
        estado["eis_a_ser_preset_nome_2"] = "Persistente"
        cb_s2, args_s2 = botoes["eis_a_ser_preset_save_2"]
        cb_s2(*args_s2)
        assert UI.render_controle_series([], _cfg_plot(), "eis_a", paleta_padrao=pal, estado=estado) == []
        assert not any(k.startswith("eis_a_ser") for k in estado)
        assert "Persistente" in estado["eis_a_presets_series"]


class TestIntegracaoEisCoreECamada1Pura:
    def _analise_sintetica(self, amostra: str, condicao: str, arquivo: str, r_val: float):
        freqs = np.logspace(1, 5, 16)
        w = 2.0 * np.pi * freqs
        z = 50.0 + r_val / (1.0 + 1j * w * r_val * 1e-7)
        df = pd.DataFrame(
            {
                "Freq": freqs,
                "Z_real": z.real,
                "Z_imag": z.imag,
                "minus_Z_imag": -z.imag,
                "Z_mod": np.abs(z),
                "Phase_deg": np.rad2deg(np.angle(z)),
            }
        )
        esp = E.EspectroEIS(
            df=df,
            metadados=E.MetadadosEIS(arquivo=arquivo, amostra=amostra, condicao=condicao),
            colunas_mapeadas={"Freq": "Freq", "Z_real": "Z_real", "Z_imag": "Z_imag"},
            sinal_zim_invertido=False,
            leitura_meta=None,
        )
        return E.analisar_espectro_eis(esp, modelo="R_RC", tolerancia_kk_pct=5.0)

    def test_eis_core_respeita_rotulos_e_cores_custom_sem_quebrar_padrao(self):
        a1 = self._analise_sintetica("P3HT", "Seco", "p3ht_seco.csv", 1000.0)
        a2 = self._analise_sintetica("P3HT", "Úmido", "p3ht_umido.csv", 600.0)
        cfg = _cfg_plot()

        # Ordem invertida + rótulo/cor customizados
        analises_ord = [a2, a1]
        chaves = E._rotulo_unico_condicoes(analises_ord, incluir_amostra=True)
        rot_nyq = {chaves[0]: "Alta UR (60%)", chaves[1]: "Referência Seca"}
        cores = {chaves[0]: "#FF1122", chaves[1]: "#1122FF"}

        figs_nyq = E.gerar_figuras_nyquist_por_amostra(
            analises_ord,
            cfg,
            rotulos_custom=rot_nyq,
            cores_custom=cores,
        )
        try:
            fig_n = figs_nyq["P3HT"]
            leg_texts = [t.get_text() for t in fig_n.axes[0].get_legend().get_texts()]
            assert leg_texts == ["Alta UR (60%)", "Referência Seca"]
            cores_pts = [
                str(ln.get_markerfacecolor()).upper()
                for ln in fig_n.axes[0].lines
                if str(ln.get_linestyle()).lower() == "none"
            ]
            assert cores_pts == ["#FF1122", "#1122FF"]
        finally:
            for f in figs_nyq.values():
                plt.close(f)

        fig_bode = E.plotar_bode_comparativo(
            analises_ord,
            cfg,
            rotulos_custom=["Alta UR (60%)", "Referência Seca"],
            cores_custom=["#FF1122", "#1122FF"],
        )
        try:
            leg_bode = [t.get_text() for t in fig_bode.axes[0].get_legend().get_texts()]
            assert leg_bode == ["Alta UR (60%)", "Referência Seca"]
        finally:
            plt.close(fig_bode)

        # Retrocompatibilidade sem kwargs customizados
        figs_pad = E.gerar_figuras_nyquist_por_amostra([a1, a2], cfg)
        for f in figs_pad.values():
            plt.close(f)

        assert plt.get_fignums() == []

    def test_camada1_ui_e_batch_specs_impedancia_sem_chamadas_st(self):
        # Funções puras em core/ui.py
        for fn in (
            UI.sincronizar_ordem_series,
            UI.mover_serie,
            UI.resolver_config_series,
            UI.sanitizar_preset_series,
            UI.aplicar_preset_series,
            UI.extrair_mapas_preset_series,
        ):
            tree = ast.parse(inspect.getsource(fn))
            hits = [
                n.attr
                for n in ast.walk(tree)
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st"
            ]
            assert hits == [], f"{fn.__name__} referenciou st.*: {hits}"

        # get_batch_spec() e callbacks dos 4 add-ons de impedância
        mod_nomes = (
            "addons.addon_eis_solartron",
            "addons.addon_impedancia_solartron",
            "addons.addon_eis_quantitativo",
            "addons.addon_zview_preditor",
        )
        for mod_nome in mod_nomes:
            mod = importlib.import_module(mod_nome)
            spec = mod.get_batch_spec()
            fns = [
                mod.get_batch_spec,
                spec.parsear,
                spec.calcular,
                spec.gerar_saida,
                spec.gerar_figura_grupo,
                spec.preparar_subs_exibicao,
                spec.exportar_zip_extra,
            ]
            for fn in [f for f in fns if callable(f)]:
                tree = ast.parse(inspect.getsource(fn))
                hits = [
                    n.attr
                    for n in ast.walk(tree)
                    if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st"
                ]
                assert hits == [], f"{mod_nome}.{fn.__name__} referenciou st.*: {hits}"
