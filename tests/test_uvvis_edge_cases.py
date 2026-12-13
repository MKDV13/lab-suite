# -*- coding: utf-8 -*-
"""
tests/test_uvvis_edge_cases.py
Testes de borda genéricos (agnósticos a equipamento e material) para o módulo UV-Vis:
  - Varreduras λ decrescentes (800 -> 200 nm) e desordenadas
  - Leituras negativas pequenas perto de zero (-0,0282 Abs, -0,003 %T, >100 %T) e linha de base
  - Detecção/sinalização de picos saturados/achatados sem descarte de pontos
  - Cabeçalhos longos de relatório (Scan Analysis Report / Report Time / Batch), múltiplos traços e unidades
  - Valores não finitos / status / OFLO intercalados na varredura (ex.: transição em 350 nm)
  - Finitude em métricas/gráficos e ausência de vazamento de figuras Matplotlib após exceções
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from addons import addon_uvvis as uv  # noqa: E402
from core import uvvis_core as uvc  # noqa: E402
from core.lote import ArquivoParseado, SubResultado  # noqa: E402
from core.parsers import OpcoesParser, extrair_cary_uvvis  # noqa: E402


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


class TestOrdenacaoEixoEspectral:
    def test_varredura_decrescente_800_para_200_equivale_a_crescente(self):
        wl_asc = np.linspace(200.0, 800.0, 121)
        abs_asc = (
            1.1 * np.exp(-0.5 * ((wl_asc - 280.0) / 25.0) ** 2)
            + 0.7 * np.exp(-0.5 * ((wl_asc - 520.0) / 35.0) ** 2)
            + 0.0109
        )
        wl_desc = wl_asc[::-1]
        abs_desc = abs_asc[::-1]

        csv_asc = "\n".join(["Wavelength (nm),Abs"] + [f"{w:.2f},{a:.6f}" for w, a in zip(wl_asc, abs_asc)]).encode("utf-8")
        csv_desc = "\n".join(["Wavelength (nm),Abs"] + [f"{w:.2f},{a:.6f}" for w, a in zip(wl_desc, abs_desc)]).encode("utf-8")

        esp_a, _ = uv.carregar_espectros_uvvis_seguro(csv_asc, "asc.csv")
        esp_d, _ = uv.carregar_espectros_uvvis_seguro(csv_desc, "desc.csv")

        df_a = esp_a[0]["df"]
        df_d = esp_d[0]["df"]
        assert np.all(np.diff(df_d["wl"].to_numpy()) > 0.0)
        assert df_d["wl"].iloc[0] == pytest.approx(200.0)
        assert df_d["wl"].iloc[-1] == pytest.approx(800.0)
        assert np.allclose(df_d["wl"].to_numpy(), df_a["wl"].to_numpy())
        assert np.allclose(df_d["abs"].to_numpy(), df_a["abs"].to_numpy())

        # Subtração de offset deve usar a cauda de λ longo (780-880 nm) mesmo se DataFrame não ordenado entrar direto
        df_desord = pd.DataFrame({"wl": df_d["wl"].to_numpy()[::-1], "abs": df_d["abs"].to_numpy()[::-1]})
        df_prep_d, off_d = uv.preparar_espectro_uvvis(df_desord, wl_min=200.0, wl_max=800.0, subtrair_offset=True)
        df_prep_a, off_a = uv.preparar_espectro_uvvis(df_a, wl_min=200.0, wl_max=800.0, subtrair_offset=True)
        assert off_d == pytest.approx(0.0109, abs=1e-4)
        assert off_d == pytest.approx(off_a, abs=1e-12)
        assert np.allclose(df_prep_d["abs_corr"].to_numpy(), df_prep_a["abs_corr"].to_numpy())

        # Derivada e Tauc também devem coincidir independentemente da ordenação inicial
        der_d = uvc.calcular_derivada_espectral(wl_desc, abs_desc, suavizar_janela=7)
        der_a = uvc.calcular_derivada_espectral(wl_asc, abs_asc, suavizar_janela=7)
        assert np.allclose(der_d["da_dl"], der_a["da_dl"], rtol=1e-9, atol=1e-9)

        e_d, y_d = uv.converter_para_tauc_uvvis(wl_desc, abs_desc, gamma_exp=2.0)
        e_a, y_a = uv.converter_para_tauc_uvvis(wl_asc, abs_asc, gamma_exp=2.0)
        assert np.allclose(e_d, e_a)
        assert np.allclose(y_d, y_a)

    def test_preparar_espectro_sem_banda_800nm_usa_cauda_de_maior_lambda_quando_decrescente(self):
        # Espectro apenas entre 250 e 500 nm: borda UV alta em 250 nm, cauda transparente em 500 nm
        wl_desc = np.linspace(500.0, 250.0, 51)
        abs_desc = np.exp(-0.5 * ((wl_desc - 260.0) / 18.0) ** 2) + 0.015
        df_raw = pd.DataFrame({"wl": wl_desc, "abs": abs_desc})

        df_prep, off = uv.preparar_espectro_uvvis(df_raw, subtrair_offset=True)
        assert np.all(np.diff(df_prep["wl"].to_numpy()) > 0.0)
        # Offset deve ser ~0.015 (extremidade de 500 nm), jamais ~1.0 (extremidade UV de 250 nm)
        assert off == pytest.approx(0.015, abs=5e-4)


class TestLeiturasNegativasPequenasEBanco:
    def test_preserva_absorbancias_negativas_pequenas_e_trata_transmitancia_negativa_perto_de_zero(self):
        csv_abs_neg = (
            "Wavelength (nm),Abs\n"
            "800.00,-0.0282\n"
            "700.00,-0.0105\n"
            "600.00,0.0109\n"
            "500.00,0.4500\n"
            "400.00,0.1200\n"
        ).encode("utf-8")
        esps, _ = uv.carregar_espectros_uvvis_seguro(csv_abs_neg, "neg_branco.csv")
        assert len(esps) == 1
        df = esps[0]["df"]
        assert len(df) == 5
        assert float(df.loc[df["wl"] == 800.0, "abs"].iloc[0]) == pytest.approx(-0.0282)
        assert float(df.loc[df["wl"] == 700.0, "abs"].iloc[0]) == pytest.approx(-0.0105)

        # Não deve inventar regime excitônico com sinal negativo em A0-0/A0-1
        vib = uv.extrair_metricas_vibronicas_uvvis(
            df["wl"].to_numpy(), df["abs"].to_numpy(), wl_00=800.0, wl_01=700.0
        )
        assert vib["regime"] == "Sinal insuficiente"
        assert math.isnan(vib["w_spano"])

        # Tauc converte mantendo eixo estável (clamp a >= 0 apenas na potência de Tauc)
        e_t, y_t = uv.converter_para_tauc_uvvis(df["wl"].to_numpy(), df["abs"].to_numpy(), gamma_exp=2.0)
        assert len(e_t) == 5
        assert np.all(np.isfinite(y_t))
        assert y_t[0] == pytest.approx(0.0)  # 800 nm -> menor energia, A = -0.0282 -> 0

        # %T com pequeno negativo (-0.003 %T) e >100% (100.5 %T): omite T <= 0 sem abortar e preserva pequeno negativo Abs
        csv_trans = (
            "Wavelength (nm),%T\n"
            "800.00,100.500\n"
            "700.00,50.000\n"
            "600.00,10.000\n"
            "500.00,-0.003\n"
            "400.00,25.000\n"
        ).encode("utf-8")
        esps_t, _ = uv.carregar_espectros_uvvis_seguro(csv_trans, "trans_neg.csv")
        df_t = esps_t[0]["df"]
        assert len(df_t) == 4
        assert 500.0 not in df_t["wl"].tolist()
        abs_800 = float(df_t.loc[df_t["wl"] == 800.0, "abs"].iloc[0])
        assert abs_800 == pytest.approx(-math.log10(1.005), rel=1e-9)


class TestSaturacaoPicos:
    def test_detecta_pico_saturado_achatado_sem_descartar_pontos_e_evita_falso_positivo(self):
        wl = np.linspace(300.0, 700.0, 81)
        # Pico gaussiano normal abaixo de 2.5 Abs
        ab_normal = 1.4 * np.exp(-0.5 * ((wl - 480.0) / 30.0) ** 2)
        diag_norm = uvc.detectar_saturacao_uvvis(wl, ab_normal)
        assert diag_norm["saturado"] is False

        # Pico truncado em platô alto (4.000 Abs entre 460 e 500 nm)
        ab_sat = np.minimum(4.0, 6.0 * np.exp(-0.5 * ((wl - 480.0) / 40.0) ** 2))
        diag_sat = uvc.detectar_saturacao_uvvis(wl, ab_sat)
        assert diag_sat["saturado"] is True
        assert diag_sat["n_pontos"] >= 5
        assert diag_sat["abs_max"] == pytest.approx(4.0)
        assert "saturação" in diag_sat["aviso"].lower()

        # No fluxo do lote, deve sinalizar em SubResultado.avisos mantendo todos os pontos originais
        csv_sat = "\n".join(["Wavelength (nm),Abs"] + [f"{w:.1f},{a:.5f}" for w, a in zip(wl, ab_sat)]).encode("utf-8")
        params = dict(uv.UV_PARAMETROS, wl_min=300.0, wl_max=700.0)
        dados = uv._uv_lote_parsear(csv_sat, "amostra_sat.csv", OpcoesParser(), params)
        subs = uv._uv_lote_calcular_arquivo(ArquivoParseado(nome="amostra_sat.csv", dados=dados), params)
        assert len(subs) == 1
        assert len(subs[0].dados["wl"]) == len(wl)
        assert subs[0].meta["pico_saturado"] is True
        assert any("saturação" in av.lower() for av in subs[0].avisos)


class TestCabecalhosRelatorioMultiplosTracosEUnidades:
    def test_relatorio_com_mais_de_30_linhas_e_multipares_misturando_abs_e_transmitancia(self):
        cab = ["Scan Analysis Report", "Report Time: 2026-04-01 11:20:00", "Batch: UV_Run_01"]
        cab += [f"Instrument Parameter {k}: value_{k}" for k in range(1, 33)]
        cab += [
            "Sample_Abs,,Sample_Trans,",
            "Wavelength (nm),Abs,Wavelength (nm),%T",
            "800,0.01,800,100.0",
            "600,0.50,600,10.0",
            "400,0.10,400,1.0",
            "",
            "Report Time: 2026-04-01 11:25:00",
            "Scan Rate (nm/min),600.0",
        ]
        conteudo = ("\n".join(cab) + "\n").encode("utf-8")
        esps, _ = uv.carregar_espectros_uvvis_seguro(conteudo, "cary_longo.csv")
        assert [e["nome"] for e in esps] == ["Sample_Abs", "Sample_Trans"]
        assert np.allclose(esps[0]["df"]["abs"].to_numpy(), [0.10, 0.50, 0.01])
        assert np.allclose(esps[1]["df"]["abs"].to_numpy(), [2.0, 1.0, 0.0], atol=1e-9)

    def test_multiplos_tracos_sequenciais_com_cabecalhos_de_relatorio_no_mesmo_arquivo(self):
        linhas = [
            "Scan Analysis Report",
            "Report Time: 2026-04-01 09:00:00",
            "Batch: Filme_Batch_02",
            "Filme_01",
            "Wavelength (nm),Abs",
            "800.0,0.0109",
            "600.0,0.4000",
            "400.0,0.1500",
            "200.0,0.8000",
            "",
            "Scan Analysis Report",
            "Report Time: 2026-04-01 09:05:00",
            "Batch: Filme_Batch_02",
            "Filme_02_Trans",
            "Wavelength (um),%T",
            "0.800,100.0",
            "0.600,10.0",
            "0.400,1.0",
            "0.200,50.0",
        ]
        conteudo = ("\n".join(linhas) + "\n").encode("utf-8")
        esps, _ = uv.carregar_espectros_uvvis_seguro(conteudo, "batch_seq.csv")
        assert [e["nome"] for e in esps] == ["Filme_01", "Filme_02_Trans"]
        assert np.allclose(esps[0]["df"]["wl"].to_numpy(), [200.0, 400.0, 600.0, 800.0])
        assert np.allclose(esps[1]["df"]["wl"].to_numpy(), [200.0, 400.0, 600.0, 800.0])
        assert np.allclose(
            esps[1]["df"]["abs"].to_numpy(),
            [-math.log10(0.5), 2.0, 1.0, 0.0],
            atol=1e-9,
        )


class TestNaoFinitosEDescontinuidade:
    def test_nan_oflo_inf_no_meio_da_varredura_nao_aborta_e_preserva_antes_e_depois(self):
        # Simula changeover/sinal inválido em ~350 nm em varredura decrescente com rodapé
        linhas_single = [
            "Wavelength (nm),Abs",
            "800.0,0.010",
            "600.0,0.450",
            "400.0,0.300",
            "350.0,OFLO",
            "349.0,NaN",
            "300.0,0.950",
            "250.0,inf",
            "220.0,1.100",
            "",
            "Collection Time: 2026-04-01",
            "Scan Rate (nm/min),600.0",
        ]
        esps_s, _ = uv.carregar_espectros_uvvis_seguro(("\n".join(linhas_single) + "\n").encode("utf-8"), "changeover.csv")
        assert len(esps_s) == 1
        wls_s = esps_s[0]["df"]["wl"].tolist()
        assert wls_s == pytest.approx([220.0, 300.0, 400.0, 600.0, 800.0])

        # Multi-pair também não deve truncar após linha OFLO/NaN em 350 nm
        linhas_multi = [
            "S1,,S2,",
            "Wavelength (nm),Abs,Wavelength (nm),Abs",
            "600,0.30,600,0.20",
            "400,0.50,400,0.40",
            "350,OFLO,350,NaN",
            "300,0.80,300,0.70",
            "250,0.90,250,0.85",
            "Report Time: 2026-04-01",
        ]
        esps_m, _ = extrair_cary_uvvis(("\n".join(linhas_multi) + "\n").encode("utf-8"), "multi_nf.csv")
        assert len(esps_m) == 2
        assert esps_m[0]["df"]["wl"].tolist() == pytest.approx([250.0, 300.0, 400.0, 600.0])
        assert esps_m[1]["df"]["wl"].tolist() == pytest.approx([250.0, 300.0, 400.0, 600.0])

    def test_derivada_com_wl_duplicado_nao_gera_divisao_por_zero_e_plot_bl_aceita_nan(self):
        wl = np.array([600.0, 550.0, 550.0, 500.0, 450.0, 0.0, -10.0])
        ab = np.array([0.1, 0.5, 0.7, 0.8, 0.3, 1.0, 1.0])
        res = uvc.calcular_derivada_espectral(wl, ab)
        assert np.all(res["wl"] > 0.0)
        assert res["wl"].tolist() == pytest.approx([450.0, 500.0, 550.0, 600.0])
        assert np.all(np.isfinite(res["da_dl"]))

        cfg = _cfg_teste()
        fig_bl = uvc.plotar_beer_lambert(
            {
                "c_ordenado": np.array([1.0, 2.0]),
                "a_ordenado": np.array([0.1, 0.2]),
                "a_fit_ordenado": np.array([0.1, 0.2]),
                "slope": float("nan"),
                "intercept": float("inf"),
                "eps_efetivo": float("nan"),
                "r2": float("nan"),
            },
            cfg,
        )
        assert len(fig_bl.axes) == 1
        plt.close(fig_bl)


class TestFechamentoFigurasEAssinaturaZipUVVis:
    def test_sem_vazamento_de_figuras_em_excecao_nos_fluxos_de_plotagem(self):
        cfg = _cfg_teste()
        sp_ruim = [{"wl": [400.0, 500.0], "abs_plot": [0.1, 0.2], "color": "cor_invalida_xyz", "label": "X"}]
        with pytest.raises(ValueError):
            uv._plotar_espectros_uv(
                sp_ruim,
                cfg,
                ylabel_abs="Abs",
                wl_min=400.0,
                wl_max=500.0,
                wl_00=605.0,
                wl_01=555.0,
                marcar_vibronicas=False,
            )
        assert plt.get_fignums() == []

        with pytest.raises(Exception):
            uv._plotar_tauc_uvvis(
                np.array([1.5, 2.0, 2.5]),
                np.array([0.1, 0.5, 1.0]),
                {"valido": False, "ef1": 1.6, "ef2": 2.4},
                cfg,
                rotulo_alvo="X",
                cor_alvo="cor_invalida_xyz",
                gamma_exp=2.0,
                usar_espessura=False,
                e_plot_min=1.5,
                e_plot_max=2.5,
            )
        assert plt.get_fignums() == []

        sub_ok = SubResultado(
            dados={
                "wl": np.array([400.0, 500.0, 600.0]),
                "abs": np.array([0.1, 0.8, 0.2]),
                "e_tauc": np.array([2.0, 2.5, 3.0]),
                "y_tauc": np.array([0.1, 0.5, 1.0]),
                "eg": {"valido": False},
                "wl_00": 605.0,
                "wl_01": 555.0,
                "nome": "S1",
            }
        )
        with patch.object(uv, "legenda_origin", side_effect=RuntimeError("erro_legenda")):
            with pytest.raises(RuntimeError, match="erro_legenda"):
                uv._uv_lote_figura(sub_ok, "espectro", cfg)
            assert plt.get_fignums() == []

            with pytest.raises(RuntimeError, match="erro_legenda"):
                uv._uv_lote_figura_grupo([("S1", sub_ok)], "tauc", cfg)
            assert plt.get_fignums() == []

    def test_assinatura_zip_uv_inclui_chaves_visuais_de_cfg_efetivo(self):
        cfg = _cfg_teste()
        sp = {
            "nome_canonico": "A1",
            "label": "A1",
            "color": "#1f77b4",
            "origem": "a1.csv",
            "wl": np.linspace(400.0, 800.0, 21),
            "abs_real": np.linspace(0.1, 0.8, 21),
        }
        kw = dict(
            wl_min=400.0,
            wl_max=800.0,
            subtrair_offset=False,
            modo_norm_id="nenhuma",
            marcar_vibronicas=True,
            busca_local_vib="Valor exato nos λ informados",
            wl_00=605.0,
            wl_01=555.0,
            ep_spano_ev=0.180,
            sp_alvo=sp,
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
        )
        s_base = uv._assinatura_pacote_zip_uv([sp], cfg_efetivo=cfg, **kw)
        s_fw = uv._assinatura_pacote_zip_uv([sp], cfg_efetivo={**cfg, "fig_w": 8.0}, **kw)
        s_bg = uv._assinatura_pacote_zip_uv([sp], cfg_efetivo={**cfg, "transparent_bg": True}, **kw)
        s_gr = uv._assinatura_pacote_zip_uv([sp], cfg_efetivo={**cfg, "grid_style": "Grade Principal"}, **kw)
        assert len({s_base, s_fw, s_bg, s_gr}) == 4
