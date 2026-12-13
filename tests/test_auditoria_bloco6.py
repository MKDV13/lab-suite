# -*- coding: utf-8 -*-
"""
tests/test_auditoria_bloco6.py
Testes de regressão para as Partes A, B e C (itens 1 a 11) da auditoria técnica
do Bloco 6 (`community_addons/addon_egt_transferencia.py`,
`report_extensions/metricas_opv_fotoresposta.py`,
`report_extensions/exemplo_extensao_pesquisa.py`,
`addons/addon_relatorio_consolidado.py` e `app.py`).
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

import app as app_mod  # noqa: E402
from addons import addon_relatorio_consolidado as rel  # noqa: E402
from community_addons import addon_egt_transferencia as egt  # noqa: E402
from core.addon_utils import namespace_estado  # noqa: E402
from core.lote import SubResultado  # noqa: E402
from core.parsers import OpcoesParser  # noqa: E402
from core.presets_export import PacoteExportacaoZip  # noqa: E402
from report_extensions import exemplo_extensao_pesquisa as ext_ex  # noqa: E402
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


class TestItem5RcParamsEFechamentoFigurasEGT:
    def test_legenda_isolada_preserva_rcparams_e_excecoes_nao_vazam_figuras(self):
        cfg = _cfg_teste()
        c1 = _curva_quadratica_egt(arquivo="a.csv", amostra="A1", aba="Data", vds=0.5)
        c2 = _curva_quadratica_egt(arquivo="b.csv", amostra="A2", aba="Data", vds=0.5)
        r1 = egt.analisar_curva_egt(c1)
        r2 = egt.analisar_curva_egt(c2)

        plt.rcParams["font.family"] = ["sans-serif"]
        plt.rcParams["mathtext.fontset"] = "dejavusans"
        try:
            cfg_serif = dict(cfg, font_family="serif")
            fig_leg = egt.plotar_legenda_isolada([r1], cfg_serif)
            plt.close(fig_leg)
            assert plt.rcParams["font.family"] == ["sans-serif"]
            assert plt.rcParams["mathtext.fontset"] == "dejavusans"
        finally:
            plt.rcParams["font.family"] = ["sans-serif"]
            plt.rcParams["mathtext.fontset"] = "dejavusans"

        # Exceção dentro de plotar_transferencia_double_y fecha a figura
        with pytest.raises(ValueError):
            egt.plotar_transferencia_double_y([r1], cfg, legenda_loc="posicao_invalida_xyz")
        assert plt.get_fignums() == []

        # Exceção no passo 3 de construir_pacote_zip_egt fecha as figuras 1 e 2 já criadas
        df_res = egt.montar_tabela_resumo_egt([r1, r2], usar_virgula=False)
        with pytest.raises(ValueError, match="modo_comparacao"):
            egt.construir_pacote_zip_egt([r1, r2], df_res, cfg, opts_plot={"cmp_modo": "invalido"})
        assert plt.get_fignums() == []

        # Exceção em _egt_lote_figura_grupo após plotar_transferencia_double_y fecha a figura
        sub1 = SubResultado(dados={"resultado": r1, "params": {}})
        with patch.object(egt, "plotar_evolucao_vds", wraps=egt.plotar_evolucao_vds):
            with pytest.raises(ValueError):
                egt._egt_lote_figura_grupo([("A1", sub1)], "transferencia_double_y", {"font_labels": "nao_int"})  # type: ignore[dict-item]
        assert plt.get_fignums() == []

        # Exceção em adicionar_figura dentro de _egt_lote_zip_extra fecha fig_leg e fig_cmp
        class _PacoteErro:
            def __init__(self, fail_on: str):
                self.fail_on = fail_on

            def adicionar_csv(self, *args, **kwargs):
                pass

            def adicionar_figura(self, nome, fig, fechar=True):
                if self.fail_on in nome:
                    raise RuntimeError("falha simulada no zip")
                if fechar:
                    plt.close(fig)

            def registrar_aviso(self, *args, **kwargs):
                pass

        itens_subs = [("A1", [SubResultado(dados={"resultado": r1})]), ("A2", [SubResultado(dados={"resultado": r2})])]
        with pytest.raises(RuntimeError, match="falha simulada"):
            egt._egt_lote_zip_extra(_PacoteErro("egt_legenda"), itens_subs, cfg, {})
        assert plt.get_fignums() == []

        with pytest.raises(RuntimeError, match="falha simulada"):
            egt._egt_lote_zip_extra(_PacoteErro("egt_comparacao"), itens_subs, cfg, {})
        assert plt.get_fignums() == []


class TestItem6SanitizacaoMetricasEPolaridadeManual:
    def test_omite_nao_finitos_no_registro_e_bloqueia_mobilidade_com_polaridade_invertida(self):
        # 1) <3 VGS distintos gera gm_max = nan, e vds = nan -> ambos omitidos em _metricas_e_unidades_egt
        df_2v = pd.DataFrame(
            {
                "VGS": [0.0, 0.0, 1.0, 1.0, 1.0],
                "IDS": [1e-8, 1e-8, 1e-5, 1e-5, 1e-5],
            }
        )
        c_2v = egt.CurvaEGTCarregada(arquivo="t.csv", amostra="T", aba="Data", vds=float("nan"), df=df_2v)
        r_2v = egt.analisar_curva_egt(c_2v)
        met, unid, _ = egt._metricas_e_unidades_egt(r_2v)
        assert "gm_max_ida_uS" not in met
        assert "VDS_V" not in met
        assert set(unid.keys()).issubset(set(met.keys()))
        for v in met.values():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                assert math.isfinite(v)

        # 2) Override manual sobre curva decrescente para tipo-n (dir_on * slope < 0)
        vgs_dec = np.linspace(0.0, 2.0, 25)
        ids_dec = 1e-3 * np.exp(-2.5 * vgs_dec)
        c_inv = egt.CurvaEGTCarregada(
            arquivo="inv.csv",
            amostra="Inv",
            aba="Data",
            vds=0.5,
            df=pd.DataFrame({"VGS": vgs_dec, "IDS": ids_dec}),
        )
        r_inv = egt.analisar_curva_egt(
            c_inv,
            tipo_canal="n",
            faixa_ss_ida=(0.2, 1.8),
            faixa_vth_ida=(0.2, 1.8),
            w=30.0,
            l=50.0,
            unidade_w="mm",
            unidade_l="µm",
            ci=10.0,
        )
        assert r_inv.ida.ss_ajuste is not None
        assert math.isnan(r_inv.ida.ss_ajuste.valor_parametro)
        assert math.isnan(r_inv.ida.ss_ajuste.slope)
        assert r_inv.ida.vth_ajuste is not None
        assert math.isnan(r_inv.ida.vth_ajuste.valor_parametro)
        assert math.isnan(r_inv.ida.vth_ajuste.slope)
        assert r_inv.ida.mobilidade is None
        assert any("polaridade" in av.lower() for av in r_inv.avisos)


class TestItem7SlidersGradeEPodaEstadoEGT:
    def test_sliders_vgs_constante_sanitizacao_assinatura_grade_e_poda_estado(self):
        # 1) Slider com VGS constante (v_max <= v_min) retorna None e limpa chave obsoleta
        store_sl = {"egt_ovr_ss_ida_rng_abc": (-1.0, 2.0)}
        est = namespace_estado("egt", store=store_sl)
        assert egt._sanitizar_intervalo_slider_egt(est, "ovr_ss_ida_rng_abc", 1.0, 1.0, (1.0, 1.0)) is None
        assert not est.has("ovr_ss_ida_rng_abc")

        # 2) Slider após troca de arquivo (intervalo antigo fora de [v_min, v_max]) é sanitizado
        est.set("ovr_vth_ida_rng_abc", (-5.0, 1.5))
        res_sl = egt._sanitizar_intervalo_slider_egt(est, "ovr_vth_ida_rng_abc", 0.0, 3.0, (0.5, 2.0))
        assert res_sl == (0.5, 2.0)
        assert est.get("ovr_vth_ida_rng_abc") == (0.0, 1.5)

        # Intervalo salvo completamente fora do novo domínio reverte para default válido
        est.set("ovr_vth_ida_rng_abc", (-5.0, -1.0))
        egt._sanitizar_intervalo_slider_egt(est, "ovr_vth_ida_rng_abc", 0.0, 3.0, (0.5, 2.0))
        assert est.get("ovr_vth_ida_rng_abc") == (0.5, 2.0)

        # 3) Sanitização de células numéricas de W/L/Canais/Ci (sem OverflowError)
        assert egt._sanitizar_canais_egt(float("inf")) == 1
        assert egt._sanitizar_canais_egt(float("nan")) == 1
        assert egt._sanitizar_canais_egt(True) == 1
        assert egt._sanitizar_canais_egt(4.0) == 4
        assert egt._sanitizar_celula_float_pos_egt(float("inf")) is None
        assert egt._sanitizar_celula_float_pos_egt(-2.0) is None
        assert egt._sanitizar_celula_float_pos_egt(15.0) == pytest.approx(15.0)

        # 4) Assinatura da grade muda com dados, preset e unidades
        c_base = _curva_quadratica_egt(arquivo="a.csv", amostra="A", aba="Data", vds=0.5)
        df_alt = c_base.df.copy()
        df_alt["IDS"] = df_alt["IDS"] * 3.0
        c_alt = egt.CurvaEGTCarregada(arquivo="a.csv", amostra="A", aba="Data", vds=0.5, df=df_alt)

        ag0 = egt._assinatura_grade_egt([c_base], preset_geo="personalizado", unidade_w="mm", unidade_l="µm", unidade_ci="µF/cm²")
        assert egt._assinatura_grade_egt([c_alt], preset_geo="personalizado", unidade_w="mm", unidade_l="µm", unidade_ci="µF/cm²") != ag0
        assert egt._assinatura_grade_egt([c_base], preset_geo="ossila_ito_ide", unidade_w="mm", unidade_l="µm", unidade_ci="µF/cm²") != ag0
        assert egt._assinatura_grade_egt([c_base], preset_geo="personalizado", unidade_w="µm", unidade_l="µm", unidade_ci="µF/cm²") != ag0

        # 5) Poda de chaves órfãs (grade_curvas_*, ovr_*) e cache_zip
        store_poda = {
            "egt_grade_curvas_comparacao_old": "x",
            "egt_grade_curvas_comparacao_new": "y",
            "egt_ovr_ss_ida_on_cidold": True,
            "egt_ovr_ss_ida_rng_cidold": (0.1, 0.5),
            "egt_ovr_ss_ida_on_cidativo": True,
            "egt_ovr_ss_ida_rng_cidativo": (0.2, 0.8),
            "egt_cache_zip": ("h", b"zip", "p.zip"),
            "egt_modo": "Modo 1",
        }
        est_poda = namespace_estado("egt", store=store_poda)
        egt._podar_estado_egt(
            est_poda,
            chave_grade_ativa="grade_curvas_comparacao_new",
            cids_ativos=["cidativo"],
            limpar_zip=True,
            store=store_poda,
        )
        assert "egt_grade_curvas_comparacao_old" not in store_poda
        assert "egt_grade_curvas_comparacao_new" in store_poda
        assert "egt_ovr_ss_ida_on_cidold" not in store_poda
        assert "egt_ovr_ss_ida_rng_cidold" not in store_poda
        assert "egt_ovr_ss_ida_on_cidativo" in store_poda
        assert "egt_cache_zip" not in store_poda
        assert store_poda["egt_modo"] == "Modo 1"


class TestItem8ValidacaoASTSysModulesEExtensoes:
    def test_ast_bloqueia_alias_sidebar_rerun_limpa_sys_modules_e_isola_extensoes(self, tmp_path):
        # 1) app.validar_codigo_addon bloqueia st.rerun() e alias import streamlit as s
        for codigo in (
            "import streamlit as st\ndef render(cfg):\n    st.rerun()\n",
            "import streamlit as s\ndef render(cfg):\n    s.sidebar.write(1)\n",
            "import streamlit as s\ndef render(cfg):\n    s.rerun()\n",
            "from streamlit import rerun\ndef render(cfg):\n    rerun()\n",
            "import streamlit.sidebar\ndef render(cfg):\n    pass\n",
        ):
            ok, msg = app_mod.validar_codigo_addon(codigo.encode("utf-8"), "addon_teste.py")
            assert ok is False
            assert "proibido" in msg.lower()

        # 2) app._importar_addons remove módulo de sys.modules em erro de exec_module e em render ausente
        pasta_mods = tmp_path / "mods_quebrados"
        pasta_mods.mkdir()
        (pasta_mods / "addon_boom.py").write_text("X = 1\nraise RuntimeError('falha')\n", encoding="utf-8")
        (pasta_mods / "addon_sem_render.py").write_text("TITLE = 'X'\n", encoding="utf-8")

        pref = "addons_tmp_bloco6_audit"
        mods, errs = app_mod._importar_addons(pasta_mods, limpar_core=False, prefixo_modulo=pref)
        assert mods == []
        assert len(errs) == 2
        assert f"{pref}.addon_boom" not in sys.modules
        assert f"{pref}.addon_sem_render" not in sys.modules

        # 3) _validar_codigo_extensao e _carregar_extensoes bloqueiam alias sidebar/rerun diretamente da pasta
        pasta_ext = tmp_path / "exts"
        pasta_ext.mkdir()
        (pasta_ext / "ext_alias_bad.py").write_text(
            "import streamlit as s\n\ndef render_extensao(contexto, cfg_plot):\n    s.sidebar.write('x')\n    s.rerun()\n",
            encoding="utf-8",
        )
        exts_carregadas, errs_ext = rel._carregar_extensoes(pasta_ext)
        assert exts_carregadas == []
        assert len(errs_ext) == 1
        assert "proibido" in errs_ext[0]["erro"].lower()

        # 4) _clonar_contexto_extensao isola DataFrames/listas e _executar_extensao_isolada fecha figuras em exceção
        df_orig = pd.DataFrame({"Amostra": ["A1"], "Val": [1.0]})
        ctx_orig = {
            "df_consolidado": df_orig,
            "amostras": ["A1"],
            "tecnicas": ["I×V"],
        }
        cfg_orig = _cfg_teste()

        def _ext_mutadora_e_com_erro(ctx, cfg):
            ctx["df_consolidado"].loc[0, "Val"] = 999.0
            ctx["amostras"].append("INVADIDA")
            cfg["fig_w"] = 99.0
            plt.figure()
            raise RuntimeError("erro proposital na extensao")

        with (
            patch.object(rel.st, "error"),
            patch.object(rel.st, "expander"),
            patch.object(rel.st, "code"),
        ):
            rel._executar_extensao_isolada(
                {"filename": "ext_err.py", "render_fn": _ext_mutadora_e_com_erro},
                ctx_orig,
                cfg_orig,
            )

        assert float(df_orig.loc[0, "Val"]) == pytest.approx(1.0)
        assert ctx_orig["amostras"] == ["A1"]
        assert cfg_orig["fig_w"] == pytest.approx(6.4)
        assert plt.get_fignums() == []


class TestItem9EvolucaoVdsMultiAmostraEFiltroVds:
    def test_plotar_evolucao_vds_separa_series_por_amostra_sem_ziguezague(self):
        # Curvas intercaladas entre duas amostras para garantir separação e ordenação individual por amostra
        res_a2 = egt.analisar_curva_egt(
            _curva_quadratica_egt(arquivo="a2.csv", amostra="Amostra_A", vds=0.6, k=1.2e-3, vth=0.45)
        )
        res_b1 = egt.analisar_curva_egt(
            _curva_quadratica_egt(arquivo="b1.csv", amostra="Amostra_B", vds=0.2, k=0.8e-3, vth=0.65)
        )
        res_a1 = egt.analisar_curva_egt(
            _curva_quadratica_egt(arquivo="a1.csv", amostra="Amostra_A", vds=0.2, k=0.7e-3, vth=0.40)
        )
        res_b2 = egt.analisar_curva_egt(
            _curva_quadratica_egt(arquivo="b2.csv", amostra="Amostra_B", vds=0.6, k=1.5e-3, vth=0.70)
        )

        fig = egt.plotar_evolucao_vds([res_a2, res_b1, res_a1, res_b2], _cfg_teste())
        try:
            ax00 = fig.axes[0]
            ax01 = fig.axes[1]
            # 1 linha por amostra em Ion/Ioff e SS (não 1 polilinha zigue-zague conectando todas)
            assert len(ax00.lines) == 2
            assert len(ax01.lines) == 2
            rotulos_00 = [ln.get_label() for ln in ax00.lines]
            assert rotulos_00 == ["Amostra_A", "Amostra_B"]
            for ln in ax00.lines + ax01.lines:
                xs = np.asarray(ln.get_xdata(), dtype=float)
                assert np.all(np.diff(xs) > 0.0)
            assert ax00.get_legend() is not None
            assert ax01.get_legend() is not None
            assert fig._suptitle is not None
            assert "Múltiplas Amostras" in fig._suptitle.get_text()
        finally:
            plt.close(fig)

    def test_filtrar_resultados_por_vds_distingue_passos_em_mv(self):
        r1 = egt.analisar_curva_egt(_curva_quadratica_egt(arquivo="v1.csv", amostra="A1", vds=0.001))
        r2 = egt.analisar_curva_egt(_curva_quadratica_egt(arquivo="v2.csv", amostra="A1", vds=0.002))

        sel_1 = egt.filtrar_resultados_por_vds([r1, r2], 0.001)
        sel_2 = egt.filtrar_resultados_por_vds([r1, r2], 0.002)

        assert [r.curva.arquivo for r in sel_1] == ["v1.csv"]
        assert [r.curva.arquivo for r in sel_2] == ["v2.csv"]


class TestItem10ContencaoVthESavgolGmFinito:
    def test_auditoria_ajustes_contem_extrapolacao_vth_extrema_no_dominio(self):
        from dataclasses import replace

        res = egt.analisar_curva_egt(_curva_quadratica_egt(vds=0.5, k=1e-3, vth=0.5))
        assert res.ida.vth_ajuste is not None
        aj_extremo = replace(
            res.ida.vth_ajuste,
            slope=1e-7,
            intercept=2.5e-3,
            valor_parametro=-25000.0,
        )
        res_ext = replace(res, ida=replace(res.ida, vth_ajuste=aj_extremo))

        fig = egt.plotar_auditoria_ajustes(res_ext, _cfg_teste())
        try:
            ax_b = fig.axes[1]
            x_lo, x_hi = ax_b.get_xlim()
            # Domínio real de VGS em _curva_quadratica_egt é [-0.5, 2.0] (span = 2.5 -> margem +-1.25 -> [-1.75, 3.25])
            assert x_lo >= -3.0
            assert x_hi <= 4.0
        finally:
            plt.close(fig)

    def test_savgol_polyorder_negativo_nao_lanca_e_pico_gm_ignora_nan(self):
        vgs = np.linspace(-0.5, 2.0, 25)
        ids = np.where(vgs > 0.4, 1e-3 * (vgs - 0.4) ** 2, 1e-10)
        df_ramo = pd.DataFrame({"VGS": vgs, "IDS": ids})

        # 1) savgol_polyorder < 0 deve registrar aviso em vez de falhar com ValueError
        ramo_poly_neg = egt.extrair_parametros_ramo(
            df_ramo,
            trecho="ida",
            suavizar_gm=True,
            savgol_window=7,
            savgol_polyorder=-1,
        )
        assert np.isfinite(ramo_poly_neg.gm_max_uS)
        assert any("polyorder" in av.lower() or "inválida" in av.lower() for av in ramo_poly_neg.avisos)

        # 2) Se np.gradient devolver NaNs intercalados, escolhe maior ponto finito de gm_uS
        grad_orig = np.gradient

        def _grad_com_nans(y, *args, **kwargs):
            out = grad_orig(y, *args, **kwargs)
            out_mod = np.array(out, dtype=float, copy=True)
            out_mod[0] = np.nan
            out_mod[-1] = np.nan
            out_mod[len(out_mod) // 2] = np.nan
            return out_mod

        with patch.object(egt.np, "gradient", side_effect=_grad_com_nans):
            ramo_nan = egt.extrair_parametros_ramo(
                df_ramo,
                trecho="ida",
                suavizar_gm=False,
                ignorar_bordas_gm=0,
            )
        assert np.isfinite(ramo_nan.gm_max_uS)
        assert np.isfinite(ramo_nan.vgs_gm_max)


class TestItem11RazaoSeguraInfEEspelhoSessaoApp:
    def test_razao_segura_rejeita_inf_e_minus_inf(self):
        num = pd.Series([10.0, np.inf, -np.inf, 5.0, np.nan, 4.0])
        den = pd.Series([2.0, 1.0, 2.0, 0.0, 3.0, np.inf])

        out = ext_ex._razao_segura(num, den)
        assert out.iloc[0] == pytest.approx(5.0)
        assert pd.isna(out.iloc[1])
        assert pd.isna(out.iloc[2])
        assert pd.isna(out.iloc[3])
        assert pd.isna(out.iloc[4])
        assert pd.isna(out.iloc[5])

    def test_espelho_sessao_prefs_preserva_toggle_comunitario_quando_disco_somente_leitura(self, monkeypatch, tmp_path):
        from core import ui_theme

        arq_prefs = tmp_path / ".lab_suite_prefs.json"
        ui_theme.salvar_preferencias({"theme": "lab_dark", "enabled_community_addons": []}, arq_prefs)

        # Simula sistema de arquivos somente leitura na gravação
        monkeypatch.setattr(ui_theme, "salvar_preferencias", lambda *a, **kw: False)

        estado = {}
        chave_tog_1 = app_mod._chave_toggle_comunidade("addon_egt_transferencia.py")
        estado[chave_tog_1] = True
        app_mod._ao_alternar_community_addon(
            "addon_egt_transferencia.py",
            "addon_egt_transferencia",
            chave_tog_1,
            estado=estado,
            caminho_prefs=arq_prefs,
        )

        # Disco continua vazio, mas sessão mantém espelho e emite aviso
        assert ui_theme.carregar_preferencias(arq_prefs)["enabled_community_addons"] == []
        assert app_mod._CHAVE_AVISO_PREFS in estado
        assert estado[app_mod._CHAVE_PREFS_SESSAO]["enabled_community_addons"] == ["addon_egt_transferencia.py"]
        assert app_mod._carregar_prefs_efetivas(estado, caminho_prefs=arq_prefs)[
            "enabled_community_addons"
        ] == ["addon_egt_transferencia.py"]

        # Segunda alternância acumula sobre o espelho da sessão mesmo com disco intocado
        chave_tog_2 = app_mod._chave_toggle_comunidade("addon_outro.py")
        estado[chave_tog_2] = True
        app_mod._ao_alternar_community_addon(
            "addon_outro.py",
            "addon_outro",
            chave_tog_2,
            estado=estado,
            caminho_prefs=arq_prefs,
        )
        assert app_mod._carregar_prefs_efetivas(estado, caminho_prefs=arq_prefs)[
            "enabled_community_addons"
        ] == ["addon_egt_transferencia.py", "addon_outro.py"]

        # Desativar um item reflete imediatamente no espelho da sessão
        estado[chave_tog_1] = False
        app_mod._ao_alternar_community_addon(
            "addon_egt_transferencia.py",
            "addon_egt_transferencia",
            chave_tog_1,
            estado=estado,
            caminho_prefs=arq_prefs,
        )
        assert app_mod._carregar_prefs_efetivas(estado, caminho_prefs=arq_prefs)[
            "enabled_community_addons"
        ] == ["addon_outro.py"]


