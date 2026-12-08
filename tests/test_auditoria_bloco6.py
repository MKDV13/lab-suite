# -*- coding: utf-8 -*-
"""
tests/test_auditoria_bloco6.py
Testes de regressão para a Parte A (itens 1 a 4 — Críticos) da auditoria técnica
do Bloco 6 (`community_addons/addon_egt_transferencia.py` e
`report_extensions/metricas_opv_fotoresposta.py`).
"""

from __future__ import annotations

import io
import math
import sys
import zipfile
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

from community_addons import addon_egt_transferencia as egt  # noqa: E402
from core.lote import SubResultado  # noqa: E402
from core.parsers import OpcoesParser  # noqa: E402
from core.presets_export import PacoteExportacaoZip  # noqa: E402
from report_extensions import metricas_opv_fotoresposta as ext_opv  # noqa: E402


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
        "legend_mode": "auto_compacta",
        "font_labels": 11,
        "font_ticks": 9,
        "font_legend": 9,
        "spine_lw": 1.1,
        "line_width": 1.5,
        "marker_size": 4.5,
        "fig_w": 6.4,
        "fig_h": 4.6,
        "export_dpi": 150,
        "export_fmt": "PNG",
        "transparent_bg": False,
        "csv_br": False,
    }


def _curva_quadratica_egt(
    *,
    arquivo: str = "egt.csv",
    amostra: str = "Amostra",
    aba: str = "Data",
    vds: float = 0.5,
    dupla: bool = False,
    k: float = 1e-3,
    vth: float = 0.5,
) -> egt.CurvaEGTCarregada:
    v_ida = np.linspace(-0.5, 2.0, 41)
    i_ida = np.where(v_ida > vth, k * (v_ida - vth) ** 2, 1e-10)
    if dupla:
        v_vol = v_ida[::-1].copy()
        i_vol = np.where(v_vol > (vth - 0.15), k * (v_vol - (vth - 0.15)) ** 2, 1e-10)
        v_all = np.concatenate([v_ida, v_vol])
        i_all = np.concatenate([i_ida, i_vol])
    else:
        v_all = v_ida
        i_all = i_ida
    df = pd.DataFrame(
        {
            "VGS": v_all,
            "IDS": i_all,
            "VDS": np.full_like(v_all, vds),
            "IGS": np.full_like(v_all, 1e-9),
        }
    )
    return egt.CurvaEGTCarregada(arquivo=arquivo, amostra=amostra, aba=aba, vds=vds, df=df)


class TestItem1EscalaSqrtIdsAuditoria:
    def test_eixo_sqrt_ids_plotado_em_ma_meio_sem_erro_de_raiz_1000(self):
        curva = _curva_quadratica_egt(dupla=True, k=1e-3, vth=0.5)
        res = egt.analisar_curva_egt(curva, faixa_vth_ida=(1.0, 2.0))
        cfg = _cfg_teste()

        fig = egt.plotar_auditoria_ajustes(res, cfg, mostrar_volta=True)
        try:
            ax_b = fig.axes[1]
            assert "mA" in ax_b.get_ylabel()

            # Para |IDS|_max = 1e-3 * (2.0 - 0.5)^2 = 2.25 mA -> sqrt(|IDS|) = 1.500 mA^(1/2)
            escala_esperada = math.sqrt(1e3)
            y_ida_plot = ax_b.lines[0].get_ydata()
            y_volta_plot = ax_b.lines[1].get_ydata()
            assert float(np.max(y_ida_plot)) == pytest.approx(1.5, rel=1e-6)
            assert np.allclose(y_ida_plot, res.ida.sqrt_ids_ord * escala_esperada)
            assert res.volta is not None
            assert np.allclose(y_volta_plot, res.volta.sqrt_ids_ord * escala_esperada)

            # Reta extrapolada até Vth
            linha_ext = next(ln for ln in ax_b.lines if "Extrapolação" in ln.get_label())
            aj_v = res.ida.vth_ajuste
            assert aj_v is not None
            assert float(np.max(linha_ext.get_ydata())) == pytest.approx(
                (aj_v.slope * aj_v.vgs_max + aj_v.intercept) * escala_esperada,
                rel=1e-6,
            )
            assert float(np.min(linha_ext.get_ydata())) == pytest.approx(0.0, abs=1e-9)
        finally:
            plt.close(fig)
        assert plt.get_fignums() == []


class TestItem2AliasesSeguroEConversaoUnidade:
    def test_ignora_pointid_sampleid_signal_e_converte_ma_ua_na_pa(self):
        # 1) PointID e Signal numéricos não podem ser mapeados como IDS ou IGS
        csv_fp = (
            "PointID,VGS (V),IDS (A),Signal\n"
            "1,-0.5,1e-10,99\n"
            "2,0.0,1e-9,99\n"
            "3,0.5,1e-7,99\n"
            "4,1.0,1e-5,99\n"
            "5,1.5,1e-4,99\n"
            "6,2.0,5e-4,99\n"
        ).encode("utf-8")
        arq_fp = egt.ler_arquivo_egt(csv_fp, nome_arquivo="dispositivo.csv")
        curva_fp = arq_fp.curvas[0]
        assert curva_fp.colunas_mapeadas["VGS"] == "VGS (V)"
        assert curva_fp.colunas_mapeadas["IDS"] == "IDS (A)"
        assert curva_fp.colunas_mapeadas["IGS"] is None
        assert curva_fp.df["IDS"].tolist() == pytest.approx([1e-10, 1e-9, 1e-7, 1e-5, 1e-4, 5e-4])

        # 2) SampleID textual não pode bloquear a leitura do fallback tabular
        csv_str_id = (
            "SampleID,VGS (V),IDS (A)\n"
            "S1,-0.5,1e-10\n"
            "S2,0.0,1e-9\n"
            "S3,0.5,1e-7\n"
            "S4,1.0,1e-5\n"
            "S5,1.5,1e-4\n"
            "S6,2.0,5e-4\n"
        ).encode("utf-8")
        arq_str = egt.ler_arquivo_egt(csv_str_id, nome_arquivo="sampleid.csv")
        assert len(arq_str.curvas) == 1
        assert arq_str.curvas[0].colunas_mapeadas["IDS"] == "IDS (A)"

        # 3) ID explícito ao lado de IDS (A) prioriza o alias mais específico IDS (A)
        csv_id_e_ids = (
            "ID,VGS (V),IDS (A)\n"
            "10,-0.5,1e-9\n"
            "11,0.0,1e-8\n"
            "12,0.5,1e-6\n"
            "13,1.0,1e-5\n"
            "14,1.5,2e-4\n"
        ).encode("utf-8")
        arq_prio = egt.ler_arquivo_egt(csv_id_e_ids, nome_arquivo="prio.csv")
        assert arq_prio.curvas[0].colunas_mapeadas["IDS"] == "IDS (A)"
        assert arq_prio.curvas[0].df["IDS"].iloc[-1] == pytest.approx(2e-4)

        # 4) Conversões de unidades de corrente e filtragem de não-finitos (inf)
        casos_unid = [
            ("IDS (mA)", "IGS (nA)", 1e-3, 1e-9),
            ("IDS (µA)", "IGS (pA)", 1e-6, 1e-12),
            ("IDS (uA)", "IGS (μA)", 1e-6, 1e-6),
        ]
        for col_i, col_g, fat_i, fat_g in casos_unid:
            csv_u = (
                f"VGS (V),{col_i},{col_g}\n"
                "-0.5,inf,10\n"
                "0.0,0.001,20\n"
                "0.5,0.1,30\n"
                "1.0,0.5,40\n"
                "1.5,1.2,50\n"
                "2.0,2.5,60\n"
            ).encode("utf-8")
            arq_u = egt.ler_arquivo_egt(csv_u, nome_arquivo="unid.csv")
            df_u = arq_u.curvas[0].df
            assert len(df_u) == 5
            assert np.all(np.isfinite(df_u["VGS"]))
            assert np.all(np.isfinite(df_u["IDS"]))
            assert df_u["IDS"].tolist() == pytest.approx(
                [0.001 * fat_i, 0.1 * fat_i, 0.5 * fat_i, 1.2 * fat_i, 2.5 * fat_i]
            )
            assert df_u["IGS"].tolist() == pytest.approx(
                [20 * fat_g, 30 * fat_g, 40 * fat_g, 50 * fat_g, 60 * fat_g]
            )


class TestItem3AssinaturaZipESlugsCaseInsensitive:
    def test_assinatura_zip_invalida_com_dados_amostra_opcoes_parser_e_cfg_efetivo(self):
        c_base = _curva_quadratica_egt(arquivo="a.csv", amostra="A1", aba="Data", vds=0.5)
        r_base = egt.analisar_curva_egt(c_base, rotulo="Curva 1")
        cfg = _cfg_teste()
        opts_plot = {"mostrar_trechos": "ida_volta", "legenda_loc": "lower right"}

        def _sig(res_list, cfg_arg, opts_p):
            return egt._assinatura_pacote_zip_egt(
                res_list,
                ["id0:None:None:1:None"],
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
                opts_plot=opts_plot,
                cfg_efetivo=cfg_arg,
                opcoes_parser=opts_p,
            )

        sig0 = _sig([r_base], cfg, OpcoesParser())

        # Alteração somente nos arrays numéricos (mesmo arquivo/aba/rótulo)
        df_mod = c_base.df.copy()
        df_mod["IDS"] = df_mod["IDS"] * 2.0
        r_dados = egt.analisar_curva_egt(
            egt.CurvaEGTCarregada(arquivo="a.csv", amostra="A1", aba="Data", vds=0.5, df=df_mod),
            rotulo="Curva 1",
        )
        assert _sig([r_dados], cfg, OpcoesParser()) != sig0

        # Alteração somente em curva.amostra mantendo mesmo rótulo
        r_amostra = egt.analisar_curva_egt(
            egt.CurvaEGTCarregada(arquivo="a.csv", amostra="A2_editada", aba="Data", vds=0.5, df=c_base.df),
            rotulo="Curva 1",
        )
        assert _sig([r_amostra], cfg, OpcoesParser()) != sig0

        # Alteração em opcoes_parser
        assert _sig([r_base], cfg, OpcoesParser(sep=";", decimal=",")) != sig0

        # Alteração em estilos globais de cfg_efetivo
        for chave, novo_val in (
            ("fig_w", 9.0),
            ("font_labels", 16),
            ("grid_style", "Tracejada"),
            ("tick_dir", "out"),
            ("transparent_bg", True),
        ):
            cfg_mod = dict(cfg)
            cfg_mod[chave] = novo_val
            assert _sig([r_base], cfg_mod, OpcoesParser()) != sig0

    def test_slugs_case_insensitive_sem_sobrescrita_no_zip_egt_e_lote(self):
        cfg = _cfg_teste()
        c1 = _curva_quadratica_egt(arquivo="a.csv", amostra="A", aba="Data", vds=0.5)
        c2 = _curva_quadratica_egt(arquivo="b.csv", amostra="A", aba="Data", vds=0.5)
        c3 = _curva_quadratica_egt(arquivo="c.csv", amostra="A", aba="Data_2", vds=0.5)
        c4 = _curva_quadratica_egt(arquivo="d.csv", amostra="a", aba="data", vds=0.5)

        resultados = [egt.analisar_curva_egt(c) for c in (c1, c2, c3, c4)]
        df_res = egt.montar_tabela_resumo_egt(resultados, usar_virgula=False)

        zbytes = egt.construir_pacote_zip_egt(resultados, df_res, cfg)
        with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
            nomes = zf.namelist()
            assert len(nomes) == len({n.casefold() for n in nomes})
            dados_csvs = [n for n in nomes if n.startswith("dados/")]
            aud_figs = [n for n in nomes if n.startswith("figuras/auditoria_")]
            assert len(dados_csvs) == 4
            assert len(aud_figs) == 4

        # Mesmo cenário via _egt_lote_zip_extra
        itens_subs = [
            (r.curva.amostra, [SubResultado(sufixo=r.curva.aba, dados={"resultado": r})])
            for r in resultados
        ]
        with PacoteExportacaoZip(cfg) as pacote:
            egt._egt_lote_zip_extra(pacote, itens_subs, cfg, {})
            zbytes_lote = pacote.finalizar()

        with zipfile.ZipFile(io.BytesIO(zbytes_lote)) as zf_lote:
            nomes_lote = zf_lote.namelist()
            assert len(nomes_lote) == len({n.casefold() for n in nomes_lote})
            dados_lote = [n for n in nomes_lote if n.startswith("dados/egt/")]
            assert len(dados_lote) == 4

        assert plt.get_fignums() == []


class TestItem4ResetCheckboxApenasCruzadas:
    def test_reseta_checkbox_preso_em_true_quando_n_cruzadas_cai_para_zero(self):
        df_opv = pd.DataFrame(
            {
                "Amostra": ["A1", "A2"],
                "I×V · J_sc (mA/cm²)": [12.5, 10.2],
                "I×V · V_oc (V)": [0.78, 0.74],
            }
        )
        session_state_mock = {"ext_opv_foto_apenas_cruzadas": True}
        df_renderizados = []
        checkbox_calls = []

        class _ColFake:
            def metric(self, *args, **kwargs):
                pass

        def _fake_columns(n):
            return [_ColFake() for _ in range(int(n))]

        def _fake_checkbox(label, value=False, disabled=False, key=None, **kwargs):
            del label, kwargs
            if key is not None and key not in session_state_mock:
                session_state_mock[key] = value
            val = bool(session_state_mock.get(key, value))
            checkbox_calls.append({"key": key, "value": val, "disabled": disabled})
            return val

        with (
            patch.object(ext_opv.st, "session_state", session_state_mock, create=True),
            patch.object(ext_opv.st, "columns", side_effect=_fake_columns),
            patch.object(ext_opv.st, "checkbox", side_effect=_fake_checkbox),
            patch.object(ext_opv.st, "info"),
            patch.object(ext_opv.st, "dataframe", side_effect=lambda df, **kw: df_renderizados.append(df)),
            patch.object(ext_opv, "botao_download_csv"),
        ):
            ext_opv.render_extensao({"df_consolidado": df_opv, "registros": []}, _cfg_teste())

        assert session_state_mock["ext_opv_foto_apenas_cruzadas"] is False
        assert checkbox_calls == [{"key": "ext_opv_foto_apenas_cruzadas", "value": False, "disabled": True}]
        assert len(df_renderizados) == 1
        assert list(df_renderizados[0]["Amostra"]) == ["A1", "A2"]
