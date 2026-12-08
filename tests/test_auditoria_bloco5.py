# -*- coding: utf-8 -*-
"""
tests/test_auditoria_bloco5.py
Testes de regressão para os itens 1 a 7 (Críticos e Altos) da auditoria técnica
do Bloco 5 (`core/uvvis_core.py` e `addons/addon_uvvis.py`).
"""

from __future__ import annotations

import ast
import inspect
import math
import sys
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from addons import addon_uvvis as uv  # noqa: E402
from core import uvvis_core as uvc  # noqa: E402
from core.addon_utils import namespace_estado, render_botao_exportacao_zip  # noqa: E402
from core.lote import ArquivoParseado, SubResultado  # noqa: E402
from core.parsers import OpcoesParser  # noqa: E402


def _cfg_teste() -> dict:
    return {
        "preset_id": "sidebar_global",
        "palette_id": "origin_classico",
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


class TestItem1AssinaturasZipEBeerLambert:
    def test_assinatura_zip_e_bl_invalidam_com_dados_origem_parser_e_offset(self):
        wl = np.linspace(400.0, 800.0, 41)
        ab = np.exp(-0.5 * ((wl - 550.0) / 35.0) ** 2)
        sp_base = {
            "nome_canonico": "P3HT",
            "label": "P3HT",
            "color": "#1f77b4",
            "origem": "p3ht_v1.csv",
            "wl": wl,
            "abs_real": ab,
        }
        cfg = _cfg_teste()
        kw_zip = dict(
            wl_min=400.0,
            wl_max=800.0,
            subtrair_offset=False,
            modo_norm_id="nenhuma",
            marcar_vibronicas=True,
            busca_local_vib="Valor exato nos λ informados",
            wl_00=605.0,
            wl_01=555.0,
            ep_spano_ev=0.180,
            sp_alvo=sp_base,
            tipo_transicao="Direta Permitida — (αhν)² [Padrão P3HT/P3DT]",
            modo_ajuste_eg="Automático (Máxima Inflexão na Borda)",
            modo_base_tauc="Interseção com eixo Y = 0 (Tauc Clássico)",
            usar_espessura=False,
            espessura_nm=None,
            sobrepor_todas_tauc=False,
            e_plot_min=1.55,
            e_plot_max=3.10,
            e_busca_min=1.75,
            e_busca_max=2.25,
            e_fit_1=1.90,
            e_fit_2=2.10,
            e_base_1=1.55,
            e_base_2=1.55,
            ativar_derivada=False,
            suav_janela="none",
            ativar_beer_lambert=False,
            assinatura_bl="none",
            opcoes_parser=OpcoesParser(),
            cfg_efetivo=cfg,
        )
        sig_0 = uv._assinatura_pacote_zip_uv([sp_base], **kw_zip)

        sig_dados = uv._assinatura_pacote_zip_uv([{**sp_base, "abs_real": ab * 1.25}], **kw_zip)
        sig_orig = uv._assinatura_pacote_zip_uv([{**sp_base, "origem": "p3ht_v2.csv"}], **kw_zip)
        sig_parser = uv._assinatura_pacote_zip_uv(
            [sp_base], **{**kw_zip, "opcoes_parser": OpcoesParser(sep=";", decimal=",")}
        )
        assert len({sig_0, sig_dados, sig_orig, sig_parser}) == 4

        # Invalida cache_zip no session_state ao mudar assinatura
        store: dict = {}
        est = namespace_estado("uv", store=store)
        with patch("core.addon_utils.st.button", return_value=False), patch("core.addon_utils.st.download_button") as dl_mock:
            est.set("cache_zip", ("sig_antiga", b"zip_antigo", "Pacote_UVVis_P3HT.zip"))
            render_botao_exportacao_zip(
                est,
                cfg,
                lambda: b"zip_novo",
                assinatura=sig_dados,
                nome_arquivo="Pacote_UVVis_P3HT.zip",
            )
            assert not est.has("cache_zip")
            assert dl_mock.call_count == 0

        # sig_bl muda com subtrair_offset e abs_real
        sig_bl_0 = uv._assinatura_editor_bl_uv(
            [sp_base], modo_wl_bl="Pico", wl_ref_bl=550.0, wl_min=400.0, wl_max=800.0, subtrair_offset=False
        )
        sig_bl_off = uv._assinatura_editor_bl_uv(
            [sp_base], modo_wl_bl="Pico", wl_ref_bl=550.0, wl_min=400.0, wl_max=800.0, subtrair_offset=True
        )
        sig_bl_dados = uv._assinatura_editor_bl_uv(
            [{**sp_base, "abs_real": ab - 0.1}],
            modo_wl_bl="Pico",
            wl_ref_bl=550.0,
            wl_min=400.0,
            wl_max=800.0,
            subtrair_offset=False,
        )
        assert len({sig_bl_0, sig_bl_off, sig_bl_dados}) == 3


class TestItem2DeteccaoAbsorbanciaSemFalsoPositivo:
    def test_od_exige_fronteira_de_palavra_e_nao_casa_mode_ou_code(self):
        for col_nao_abs in ("Mode", "Code", "Method", "Period", "Photodiode", "Model"):
            assert uv._col_eh_absorbancia(col_nao_abs) is False
        for col_abs in ("Abs", "Absorbance", "OD", "OD (600 nm)", "A", "Densidade Óptica"):
            assert uv._col_eh_absorbancia(col_abs) is True

        csv_bytes = (
            b"Wavelength (nm),Mode,Absorbance_A,Absorbance_B\n"
            b"400,1,0.10,0.20\n"
            b"500,1,0.80,0.60\n"
            b"600,1,0.50,0.40\n"
            b"700,1,0.05,0.04\n"
        )
        esps, _ = uv.carregar_espectros_uvvis_seguro(csv_bytes, "exp.csv")
        nomes = [e["nome"] for e in esps]
        assert nomes == ["Absorbance_A", "Absorbance_B"]
        assert "Mode" not in nomes

        csv_sem_abs = (
            b"Wavelength (nm),Mode,Curva_A,Curva_B\n"
            b"400,1,0.10,0.20\n"
            b"500,1,0.80,0.60\n"
            b"600,1,0.50,0.40\n"
            b"700,1,0.05,0.04\n"
        )
        esps_sem, _ = uv.carregar_espectros_uvvis_seguro(csv_sem_abs, "exp2.csv")
        assert [e["nome"] for e in esps_sem] == ["Mode", "Curva_A", "Curva_B"]


class TestItem3TaucValidacaoESanitizacaoMetricas:
    def test_tauc_rejeita_makula_slope_menor_que_m0_fora_dominio_negativo_e_curva_nula(self):
        # 1) Makuła com base sub-gap mais inclinada que a borda (slope <= m0)
        e_m = np.linspace(1.5, 2.5, 51)
        y_m = np.where(e_m < 2.0, 2.0 * (e_m - 1.5), 1.0 + 0.5 * (e_m - 2.0))
        res_mk = uv.ajustar_eg_tauc_uvvis(
            e_m,
            y_m,
            usar_auto=False,
            e_busca_min=2.0,
            e_busca_max=2.4,
            e_fit_1=2.05,
            e_fit_2=2.45,
            usar_makula=True,
            e_base_1=1.55,
            e_base_2=1.95,
        )
        assert res_mk["valido"] is False
        assert math.isnan(float(res_mk["eg"]))
        assert math.isnan(float(res_mk["lambda_onset"]))
        assert math.isnan(float(res_mk["r2"]))

        # 2) Eg muito fora do domínio (eg = 1000 eV)
        e_d = np.linspace(1.5, 3.0, 50)
        y_ood = 1e-9 * e_d - 1e-6
        res_ood = uv.ajustar_eg_tauc_uvvis(
            e_d, y_ood, usar_auto=False, e_busca_min=1.6, e_busca_max=2.5, e_fit_1=1.8, e_fit_2=2.2
        )
        assert res_ood["valido"] is False
        assert math.isnan(float(res_ood["eg"]))
        assert math.isnan(float(res_ood["lambda_onset"]))
        assert math.isnan(float(res_ood["r2"]))

        # 3) Eg negativo e curva plana nula
        res_neg = uv.ajustar_eg_tauc_uvvis(
            e_d, 0.5 * e_d + 2.0, usar_auto=False, e_busca_min=1.6, e_busca_max=2.5, e_fit_1=1.8, e_fit_2=2.2
        )
        assert res_neg["valido"] is False
        assert math.isnan(float(res_neg["eg"]))
        assert math.isnan(float(res_neg["r2"]))

        res_zero = uv.ajustar_eg_tauc_uvvis(
            e_d, np.zeros_like(e_d), usar_auto=False, e_busca_min=1.6, e_busca_max=2.5, e_fit_1=1.8, e_fit_2=2.2
        )
        assert res_zero["valido"] is False
        assert math.isnan(float(res_zero["eg"]))
        assert math.isnan(float(res_zero["r2"]))

        # 4) _sanitizar_metricas_uv_registro e _uv_lote_calcular_arquivo omitem NaN/inf e R2_tauc inválido
        payload, unids = uv._sanitizar_metricas_uv_registro(
            {"lambda_max": 550.0, "Eg": float("nan"), "W_Spano": float("inf"), "regime": "Sinal insuficiente"}
        )
        assert payload == {"lambda_max": 550.0, "regime": "Sinal insuficiente"}
        assert unids == {"lambda_max": "nm"}

        csv_nulo = "\n".join(["Wavelength (nm),Abs"] + [f"{wl},0.0" for wl in np.linspace(400.0, 800.0, 25)]).encode("utf-8")
        esp_nulo = uv._uv_lote_parsear(csv_nulo, "nulo.csv", OpcoesParser(), dict(uv.UV_PARAMETROS))
        subs = uv._uv_lote_calcular_arquivo(ArquivoParseado(nome="nulo.csv", dados=esp_nulo), dict(uv.UV_PARAMETROS))
        assert len(subs) == 1
        met = subs[0].metricas
        assert "Eg" not in met
        assert "lambda_onset" not in met
        assert "R2_tauc" not in met
        assert "W_Spano" not in met
        for v in met.values():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                assert math.isfinite(v)


class TestItem4LimitesTaucLoteETangente:
    def test_tauc_lote_enquadra_uv_e_nir_sem_inverter_e_omite_tangente_invalida(self):
        cfg = _cfg_teste()

        # Material UV largo (3.3..6.0 eV, ex.: ZnO) com Eg inválido negativo no dicionário
        e_uv = np.linspace(3.3, 6.0, 40)
        y_uv = np.maximum(0.0, (e_uv - 3.4) ** 2)
        sub_uv = SubResultado(
            dados={
                "wl": uv.HC_EV_NM / e_uv[::-1],
                "abs": np.ones(40),
                "e_tauc": e_uv,
                "y_tauc": y_uv,
                "eg": {"eg": -4.0, "ef2": 4.0, "slope": 0.5, "intercept": 2.0, "valido": False},
                "wl_00": 605.0,
                "wl_01": 555.0,
                "nome": "ZnO",
            }
        )
        fig_u = uv._uv_lote_figura(sub_uv, "tauc", cfg)
        ax_u = fig_u.axes[0]
        assert not ax_u.xaxis_inverted()
        assert ax_u.get_xlim()[0] <= 3.31 and ax_u.get_xlim()[1] >= 5.99
        assert len(ax_u.lines) == 1
        assert all("Eg =" not in l.get_label() for l in ax_u.lines)
        plt.close(fig_u)

        fig_gu = uv._uv_lote_figura_grupo([("ZnO", sub_uv)], "tauc", cfg)
        ax_gu = fig_gu.axes[0]
        assert not ax_gu.xaxis_inverted()
        assert ax_gu.get_xlim()[0] <= 3.31 and ax_gu.get_xlim()[1] >= 5.99
        plt.close(fig_gu)

        # Material NIR (0.75..1.35 eV)
        e_nir = np.linspace(0.75, 1.35, 30)
        sub_nir = SubResultado(
            dados={
                "wl": uv.HC_EV_NM / e_nir[::-1],
                "abs": np.ones(30),
                "e_tauc": e_nir,
                "y_tauc": np.maximum(0.0, (e_nir - 0.9) ** 2),
                "eg": {"eg": 0.9, "ef2": 1.25, "slope": 1.0, "intercept": -0.9, "valido": True},
                "wl_00": 605.0,
                "wl_01": 555.0,
                "nome": "NIR",
            }
        )
        fig_n = uv._uv_lote_figura(sub_nir, "tauc", cfg)
        ax_n = fig_n.axes[0]
        assert not ax_n.xaxis_inverted()
        assert ax_n.get_xlim()[0] <= 0.76 and ax_n.get_xlim()[1] >= 1.34
        assert len(ax_n.lines) == 2
        plt.close(fig_n)
        assert len(plt.get_fignums()) == 0


class TestItem5ConversaoComprimentoOndaParaNm:
    def test_converte_um_e_angstrom_para_nm_sem_falso_positivo_em_spectrum(self):
        assert uv._escala_wl_para_nm("Wavelength (um)") == pytest.approx(1000.0)
        assert uv._escala_wl_para_nm("λ [µm]") == pytest.approx(1000.0)
        assert uv._escala_wl_para_nm("Wavelength (Angstrom)") == pytest.approx(0.1)
        assert uv._escala_wl_para_nm("λ (Å)") == pytest.approx(0.1)
        assert uv._escala_wl_para_nm("Spectrum (nm)") == pytest.approx(1.0)

        csv_um = b"Wavelength (um),Abs\n0.400,0.1\n0.500,0.8\n0.600,0.5\n0.700,0.05\n"
        esps_um, _ = uv.carregar_espectros_uvvis_seguro(csv_um, "nir_um.csv")
        assert np.allclose(esps_um[0]["df"]["wl"].to_numpy(), [400.0, 500.0, 600.0, 700.0])

        csv_ang = b"Wavelength (Angstrom),Abs\n4000,0.1\n5000,0.8\n6000,0.5\n7000,0.05\n"
        esps_ang, _ = uv.carregar_espectros_uvvis_seguro(csv_ang, "uv_ang.csv")
        assert np.allclose(esps_ang[0]["df"]["wl"].to_numpy(), [400.0, 500.0, 600.0, 700.0])


class TestItem6FechamentoFigurasETightLayout:
    def test_sem_vazamento_de_figuras_em_erro_e_sem_plt_tight_layout_global(self):
        cfg = _cfg_teste()

        with pytest.raises(KeyError):
            uvc.plotar_derivada_uvvis([{"sem_wl": 1}], cfg)
        assert plt.get_fignums() == []

        with pytest.raises(KeyError):
            uvc.plotar_beer_lambert({"c_ordenado": [1, 2], "a_ordenado": [1, 2], "a_fit_ordenado": [1, 2]}, cfg)
        assert plt.get_fignums() == []

        with pytest.raises(KeyError):
            uv._uv_lote_figura(SubResultado(dados={"invalido": 1}), "tauc", cfg)
        assert plt.get_fignums() == []

        with pytest.raises(ValueError, match="Nenhuma série"):
            uv._uv_lote_figura_grupo([], "espectro", cfg)
        assert plt.get_fignums() == []

        # AST: _plotar_espectros_uv e _plotar_tauc_uvvis não devem chamar plt.tight_layout()
        for fn in (uv._plotar_espectros_uv, uv._plotar_tauc_uvvis):
            tree = ast.parse(inspect.getsource(fn))
            chamadas_plt_tl = [
                n
                for n in ast.walk(tree)
                if isinstance(n, ast.Attribute)
                and isinstance(n.value, ast.Name)
                and n.value.id == "plt"
                and n.attr == "tight_layout"
            ]
            assert chamadas_plt_tl == []


class TestItem7PodaEstadoUVEMultiselectVazio:
    def test_preserva_sel_specs_ativa_em_multiselect_vazio_e_limpa_cache_zip_e_bl_unid(self):
        store = {
            "uv_sel_specs_sig1": [],
            "uv_sel_specs_sig_old": [0],
            "uv_bl_editor_old": "x",
            "uv_cache_zip": ("h", b"zip", "p.zip"),
            "uv_bl_unid": "uM",
            "uv_tauc_sample_can": "A1",
            f"{uv._KEY_SERIES_UV}_series_ordem": ["A1"],
            f"{uv._KEY_SERIES_UV}_ser_lbl_1234_0": "A1",
        }
        est = namespace_estado("uv", store=store)

        # Ao desmarcar tudo no multiselect atual, sig1 é mantida enquanto órfãos e cache_zip/bl_unid são limpos
        uv._podar_estado_uv(est, sig_cat_ativa="sig1", podar_cat=True, limpar_series=True, store=store)
        assert "uv_sel_specs_sig1" in store
        assert store["uv_sel_specs_sig1"] == []
        assert "uv_sel_specs_sig_old" not in store
        assert "uv_cache_zip" not in store
        assert "uv_bl_unid" not in store
        assert "uv_tauc_sample_can" not in store

        # Quando sig_cat_ativa=None (uploader vazio/falha), tudo inclusive sel_specs_sig1 é removido
        store["uv_cache_zip"] = ("h2", b"zip2", "p2.zip")
        store["uv_bl_unid"] = "mg/mL"
        uv._podar_estado_uv(est, limpar_series=True, store=store)
        assert store == {}
