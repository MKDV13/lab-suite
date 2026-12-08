# -*- coding: utf-8 -*-
"""
tests/test_auditoria_bloco3.py
Testes específicos para os itens 1 a 12 (Críticos, Altos e Médios) da auditoria do Bloco 3 (Família EIS).
"""

from __future__ import annotations

import ast
import inspect
import io
import json
import subprocess
import sys
import warnings
import zipfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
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

from addons import addon_eis_quantitativo as A06  # noqa: E402
from addons import addon_eis_solartron as A03  # noqa: E402
from addons import addon_zview_preditor as A04  # noqa: E402
from core import eis_core as E  # noqa: E402
from core import eis_share as ES  # noqa: E402
from core import lote as L  # noqa: E402
from core import parsers as P  # noqa: E402
from core import presets_export as PE  # noqa: E402
from core import resultados as R  # noqa: E402


def _cfg_plot_padrao() -> Dict[str, Any]:
    return {
        "font_family": "sans-serif",
        "usar_virgula": False,
        "tick_dir": "in",
        "ticks_top_right": True,
        "minor_ticks": True,
        "grid_style": "Desativada (Padrão Origin)",
        "font_labels": 12,
        "font_ticks": 10,
        "font_legend": 10,
        "spine_lw": 1.1,
        "fig_w": 7.8,
        "fig_h": 5.5,
        "export_dpi": 150,
        "export_fmt": "PNG",
        "transparent_bg": False,
        "csv_br": False,
    }


def _analise_sintetica(amostra: str, condicao: str = "antes") -> E.AnaliseEspectroEIS:
    params = {"R_s": 50.0, "R_1": 1500.0, "Q_1": 2.0e-6, "n_1": 0.85}
    freq = np.logspace(5, 0, 30)
    z = E.calcular_impedancia_modelo(freq, "randles_cpe", params)
    df = pd.DataFrame(
        {
            "Freq": freq,
            "Z_real": z.real,
            "Z_imag": z.imag,
            "minus_Z_imag": -z.imag,
            "Z_mod": np.abs(z),
            "Phase_deg": np.rad2deg(np.angle(z)),
        }
    )
    esp = E.EspectroEIS(
        df=df,
        metadados=E.MetadadosEIS(arquivo=f"{amostra}_{condicao}.csv", amostra=amostra, condicao=condicao),
        colunas_mapeadas={"Freq": "Freq", "Z_real": "Z_real", "Z_imag": "Z_imag"},
        sinal_zim_invertido=False,
        avisos=[],
        leitura_meta=P.ResultadoLeituraTabela(df=df),
    )
    return E.analisar_espectro_eis(esp, modelo="randles_cpe")


# ==============================================================================
# ITEM 1: troca canônica de param_erros_pct junto com param_valores em Duplo Voigt
# ==============================================================================
class TestItem1IncertezasDuploVoigt:
    @pytest.mark.parametrize("modelo_id", ["VOIGT_2_NO_RS", "RS_VOIGT_2"])
    def test_erros_pct_seguem_troca_canonica_de_arcos(self, monkeypatch, modelo_id):
        f = np.logspace(6, -1, 40)
        w = 2.0 * np.pi * f
        # Espectro sintético base de dois arcos
        z = 40.0 + A04.z_rcpe(w, 100.0, 1e-9, 0.90) + A04.z_rcpe(w, 5000.0, 1e-4, 0.85)

        def _fake_least_squares(fun, x0, bounds, **kw):
            k = len(x0)
            # Identifica o modelo pelo nº de parâmetros (6 = VOIGT_2_NO_RS, 7 = RS_VOIGT_2)
            esperado_k = 6 if modelo_id == "VOIGT_2_NO_RS" else 7
            if k == esperado_k:
                # Arco 1 bruto tem tau GRANDE (5000 * 1e-4), Arco 2 bruto tem tau PEQUENO (100 * 1e-9)
                # Portanto a ordenação canônica DEVE trocar Arco 1 <-> Arco 2.
                if modelo_id == "VOIGT_2_NO_RS":
                    x_raw = np.array(
                        [np.log10(5000.0), np.log10(1e-4), 0.82, np.log10(100.0), np.log10(1e-9), 0.94],
                        dtype=float,
                    )
                    # Colunas de Arco 1 bruto (idx 0..2) têm sensibilidade ALTÍSSIMA (erro minúsculo),
                    # colunas de Arco 2 bruto (idx 3..5) têm sensibilidade BAIXA (erro grande).
                    diag_jac = np.array([1000.0, 1000.0, 1000.0, 4.0, 4.0, 4.0])
                else:
                    x_raw = np.array(
                        [np.log10(40.0), np.log10(5000.0), np.log10(1e-4), 0.82, np.log10(100.0), np.log10(1e-9), 0.94],
                        dtype=float,
                    )
                    diag_jac = np.array([200.0, 1000.0, 1000.0, 1000.0, 4.0, 4.0, 4.0])
                jac = np.zeros((2 * len(f), k), dtype=float)
                for j in range(k):
                    jac[j, j] = diag_jac[j]
                return SimpleNamespace(x=x_raw, fun=np.full(2 * len(f), 0.05), jac=jac, success=True)
            raise RuntimeError("Ignorar outros modelos neste teste focalizado")

        monkeypatch.setattr(A04, "least_squares", _fake_least_squares)

        ranking, _ = A04._executar_predicao_cnls_puro(
            tuple(float(v) for v in f),
            tuple(float(v) for v in z.real),
            tuple(float(v) for v in z.imag),
            modo_peso=A04.ZV_PESOS[0],
            modo_indutor="Sem indutor L1 (Apenas R/C/CPE/W)",
        )
        alvos = [r for r in ranking if r["id_modelo"] == modelo_id]
        assert len(alvos) == 1
        res = alvos[0]

        # Valores trocados para R1/CPE1 = alta freq (menor R=100, T=1e-9, P=0.94)
        assert res["param_valores"]["R1"] == pytest.approx(100.0, rel=1e-6)
        assert res["param_valores"]["R2"] == pytest.approx(5000.0, rel=1e-6)
        assert res["param_valores"]["CPE1-T"] == pytest.approx(1e-9, rel=1e-6)
        assert res["param_valores"]["CPE2-T"] == pytest.approx(1e-4, rel=1e-6)
        assert res["param_valores"]["CPE1-P"] == pytest.approx(0.94, rel=1e-6)
        assert res["param_valores"]["CPE2-P"] == pytest.approx(0.82, rel=1e-6)

        # Incertezas TAMBÉM devem ter sido trocadas (Arco 1 canônico recebeu o erro alto do Arco 2 bruto)
        err = res["param_erros_pct"]
        assert err["R1"] > err["R2"] * 10.0
        assert err["CPE1-T"] > err["CPE2-T"] * 10.0
        assert err["CPE1-P"] > err["CPE2-P"] * 10.0


# ==============================================================================
# ITEM 2: ZView Camada 1 pura e get_batch_spec() sem wrappers @st.cache_data
# ==============================================================================
class TestItem2Camada1PuraZView:
    def test_funcoes_puras_e_lote_sem_st_ou_wrappers_cacheados(self, monkeypatch):
        for fn in (
            A04._calcular_residuo_linkk_puro,
            A04._diagnosticar_topologia_espectro,
            A04._executar_predicao_cnls_puro,
            A04._zv_lote_parsear,
            A04._zv_lote_calcular,
            A04._zv_lote_figura,
            A04._zv_lote_figura_grupo,
            A04.get_batch_spec,
        ):
            tree = ast.parse(inspect.getsource(fn))
            hits = [
                n.attr
                for n in ast.walk(tree)
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st"
            ]
            assert hits == [], f"A função pura {fn.__name__} referenciou st.*: {hits}"

        # Bloquear os wrappers @st.cache_data para provar que o lote usa apenas Camada 1 pura
        monkeypatch.setattr(
            A04,
            "executar_predicao_cnls_cached",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Não pode chamar wrapper cacheado")),
        )
        monkeypatch.setattr(
            A04,
            "calcular_residuo_linkk_cached",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Não pode chamar wrapper cacheado")),
        )

        raw = A04.gerar_espectro_sintetico_solartron("1_arco_po")
        df_parseado = A04._zv_lote_parsear(raw, "S1_teste.z", P.OpcoesParser(), A04.ZV_PARAMETROS)
        arq = L.ArquivoParseado(nome="S1_teste.z", dados=df_parseado)
        subs = A04._zv_lote_calcular([arq], dict(A04.ZV_PARAMETROS))
        assert len(subs) == 1
        assert subs[0].metricas["modelo"] in ("(R1 || CPE1)", "Rs - (R1 || CPE1)", "Rs - (R1 || C1)")


# ==============================================================================
# ITEM 3: Fechamento seguro de figuras Matplotlib e ZipFile em exceções
# ==============================================================================
class TestItem3FechamentoSeguroFigurasEZip:
    def test_sem_vazamento_de_figuras_em_excecoes_e_zip_fechado(self, monkeypatch):
        plt.close("all")
        cfg = _cfg_plot_padrao()
        an1 = _analise_sintetica("S1")
        an2 = _analise_sintetica("S2")

        # 3a. gerar_figuras_nyquist_por_amostra fecha figura da 1ª amostra se a 2ª falhar
        orig_plot_nyq = E.plotar_nyquist_por_amostra
        chamadas = {"n": 0}

        def _plot_nyq_falha_segunda(amostra, grupo, cfg_p, **kw):
            chamadas["n"] += 1
            if chamadas["n"] >= 2:
                raise RuntimeError("falha simulada na 2a amostra")
            return orig_plot_nyq(amostra, grupo, cfg_p, **kw)

        monkeypatch.setattr(E, "plotar_nyquist_por_amostra", _plot_nyq_falha_segunda)
        with pytest.raises(RuntimeError, match="2a amostra"):
            E.gerar_figuras_nyquist_por_amostra([an1, an2], cfg)
        assert plt.get_fignums() == []
        monkeypatch.setattr(E, "plotar_nyquist_por_amostra", orig_plot_nyq)

        # 3b. plotar_nyquist_por_amostra fecha sua própria figura se legenda falhar
        orig_leg_eis = E.legenda_origin
        monkeypatch.setattr(E, "legenda_origin", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("erro legenda")))
        with pytest.raises(RuntimeError, match="erro legenda"):
            E.plotar_nyquist_por_amostra("S1", [an1], cfg)
        assert plt.get_fignums() == []
        monkeypatch.setattr(E, "legenda_origin", orig_leg_eis)

        # 3c. desenhar_esquema_zview fecha figura em exceção interna
        res_zv = A04.ResultadoCircuito(
            id_modelo="RS_R_C",
            tem_l1=False,
            codigo_zview="Rs - (R1 || C1)",
            nome_curto="Debye",
            interpretacao_fisica="",
            param_nomes=["Rs", "R1", "C1"],
            param_valores={"Rs": 10.0, "R1": 100.0, "C1": 1e-6},
            param_erros_pct={"Rs": 1.0, "R1": 1.0, "C1": 1.0},
            derivados={},
            z_calc_real=np.array([10.0]),
            z_calc_imag=np.array([-1.0]),
            chi2_red=1e-4,
            erro_medio_pct=0.1,
            aic=1.0,
            bic=2.0,
            score_selecao=2.0,
            penalidade_motivo="ok",
            passos_zview=[],
        )
        orig_box = A04._draw_box_elem
        monkeypatch.setattr(A04, "_draw_box_elem", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("erro box")))
        with pytest.raises(RuntimeError, match="erro box"):
            A04.desenhar_esquema_zview(res_zv)
        assert plt.get_fignums() == []
        monkeypatch.setattr(A04, "_draw_box_elem", orig_box)

        # 3d. _eis_lote_figura e _zv_lote_figura fecham fig se faltar coluna no DataFrame
        sub_quebrado = SimpleNamespace(dados={"df": pd.DataFrame({"Z_real": [1.0, 2.0]}), "melhor": res_zv})
        with pytest.raises(KeyError):
            A03._eis_lote_figura(sub_quebrado, "nyquist", cfg)
        assert plt.get_fignums() == []
        with pytest.raises(KeyError):
            A04._zv_lote_figura(sub_quebrado, "nyquist", cfg)
        assert plt.get_fignums() == []

        # 3e. exportar_pacote_zip_eis fecha PacoteExportacaoZip em caso de lista vazia
        fechou = []
        orig_fechar = PE.PacoteExportacaoZip.fechar

        def _spy_fechar(self):
            fechou.append(True)
            return orig_fechar(self)

        monkeypatch.setattr(PE.PacoteExportacaoZip, "fechar", _spy_fechar)
        with pytest.raises(ValueError, match="Nenhuma análise"):
            E.exportar_pacote_zip_eis([], cfg)
        assert fechou == [True]


# ==============================================================================
# ITEM 4: eis_share.py combina digest de df + conteudo_bytes e valida exigir_bytes
# ==============================================================================
class TestItem4EisShareAssinaturaEExigirBytes:
    def test_alterar_df_com_mesmos_bytes_atualiza_versao_e_dados(self):
        estado: Dict[str, Any] = {}
        raw = b"Freq,Z',Z''\n100,10,-5\n10,20,-8\n"
        df1 = pd.DataFrame({"Freq": [100.0, 10.0], "Z_real": [10.0, 20.0], "Z_imag": [-5.0, -8.0]})
        df2 = pd.DataFrame({"Freq": [100.0, 10.0], "Z_real": [10.0, 20.0], "Z_imag": [5.0, 8.0]})

        it1 = ES.normalizar_item_compartilhado("amostra.csv", conteudo_bytes=raw, df=df1)
        it2 = ES.normalizar_item_compartilhado("amostra.csv", conteudo_bytes=raw, df=df2)
        assert it1["sha1"] != it2["sha1"]

        v1 = ES.publicar_espectros_eis("eis_solartron", "Gráficos EIS", [it1], estado=estado)
        v2 = ES.publicar_espectros_eis("eis_solartron", "Gráficos EIS", [it2], estado=estado)
        assert v1 == 1
        assert v2 == 2
        pac = ES.obter_espectros_compartilhados("eis_solartron", estado=estado)
        assert pac is not None
        assert float(pac["itens"][0]["df"]["Z_imag"].iloc[0]) == pytest.approx(5.0)

    def test_render_seletor_vinculo_encerra_quando_exigir_bytes_e_origem_perde_bytes(self, monkeypatch):
        estado: Dict[str, Any] = {}
        df = pd.DataFrame({"Freq": [100.0, 10.0], "Z_real": [10.0, 20.0], "Z_imag": [-5.0, -8.0]})
        ES.publicar_espectros_eis(
            "zview_preditor",
            "Preditor ZView",
            [ES.normalizar_item_compartilhado("sim.z", conteudo_bytes=None, df=df)],
            estado=estado,
        )
        estado["eisq_link_share_origem"] = "zview_preditor"
        estado["eisq_link_share_sync_sig"] = "sig_antiga"

        infos: List[str] = []
        desv: List[str] = []
        monkeypatch.setattr(ES.st, "expander", lambda *a, **kw: nullcontext())
        monkeypatch.setattr(ES.st, "info", lambda msg: infos.append(str(msg)))

        pac, forcar = ES.render_seletor_vinculo_eis(
            "eis_quantitativo",
            "eisq_link",
            tem_upload_proprio=False,
            exigir_bytes=True,
            on_desvincular=lambda: desv.append("ok"),
            estado=estado,
        )
        assert pac is None and forcar is False
        assert desv == ["ok"]
        assert not any(k.startswith("eisq_link_share_") for k in estado)
        assert any("automaticamente" in m for m in infos)


# ==============================================================================
# ITEM 5: ZView estabilidade numérica (n_pts=4, crescente, zeros e sub-ohm 0.05 Ω)
# ==============================================================================
class TestItem5ZViewEstabilidadeNumerica:
    def test_n_pts_4_nao_crasha_e_impedancia_nula_rejeitada(self):
        f4 = (1e5, 1e3, 10.0, 0.1)
        w4 = 2.0 * np.pi * np.asarray(f4)
        z4 = 25.0 + A04.z_rc(w4, 1000.0, 1e-7)

        diag = A04._diagnosticar_topologia_espectro(np.asarray(f4), z4.real, z4.imag)
        assert diag["n_picos"] >= 1
        ranking, _ = A04._executar_predicao_cnls_puro(
            f4,
            tuple(float(v) for v in z4.real),
            tuple(float(v) for v in z4.imag),
            modo_peso=A04.ZV_PESOS[0],
            modo_indutor="Sem indutor L1 (Apenas R/C/CPE/W)",
        )
        assert len(ranking) >= 1
        assert all(np.isfinite(r["score_selecao"]) for r in ranking)

        with pytest.raises(ValueError, match="nula"):
            A04._executar_predicao_cnls_puro(
                (1e4, 1e3, 1e2, 1e1),
                (0.0, 0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0, 0.0),
                modo_peso=A04.ZV_PESOS[0],
                modo_indutor=A04.ZV_INDUTORES[0],
            )

    def test_frequencias_crescentes_equivalem_as_decrescentes_e_arco_subohm(self):
        f_desc = np.logspace(5, -1, 45)
        w_desc = 2.0 * np.pi * f_desc
        z_desc = 50.0 + A04.z_rc(w_desc, 2000.0, 1e-7)

        f_asc = f_desc[::-1]
        z_asc = z_desc[::-1]

        diag_d = A04._diagnosticar_topologia_espectro(f_desc, z_desc.real, z_desc.imag)
        diag_a = A04._diagnosticar_topologia_espectro(f_asc, z_asc.real, z_asc.imag)
        assert diag_a["zr_hf"] == pytest.approx(diag_d["zr_hf"], rel=1e-6)
        assert diag_a["kk_erro_pct"] == pytest.approx(diag_d["kk_erro_pct"], rel=1e-4)

        rank_a, _ = A04._executar_predicao_cnls_puro(
            tuple(float(v) for v in f_asc),
            tuple(float(v) for v in z_asc.real),
            tuple(float(v) for v in z_asc.imag),
            modo_peso=A04.ZV_PESOS[0],
            modo_indutor="Sem indutor L1 (Apenas R/C/CPE/W)",
        )
        assert rank_a
        assert rank_a[0]["param_valores"]["R1"] == pytest.approx(2000.0, rel=0.05)

        # Arco sub-ohm (R1 = 0.05 Ω, Rs = 0.005 Ω, C1 = 0.02 F): não deve travar em 1.0 Ω
        f_sub = np.logspace(4, -1, 45)
        w_sub = 2.0 * np.pi * f_sub
        z_sub = 0.005 + A04.z_rc(w_sub, 0.05, 0.02)
        rank_sub, diag_sub = A04._executar_predicao_cnls_puro(
            tuple(float(v) for v in f_sub),
            tuple(float(v) for v in z_sub.real),
            tuple(float(v) for v in z_sub.imag),
            modo_peso=A04.ZV_PESOS[0],
            modo_indutor="Sem indutor L1 (Apenas R/C/CPE/W)",
        )
        assert rank_sub
        melhor_sub = rank_sub[0]
        assert melhor_sub["param_valores"]["R1"] == pytest.approx(0.05, rel=0.05)
        assert melhor_sub["erro_medio_pct"] < 1.0
        assert diag_sub["kk_erro_pct"] < 1.0


# ==============================================================================
# ITEM 6: validar_kramers_kronig (duplicadas, tolerancia NaN/<=0, faixa extrema)
# ==============================================================================
class TestItem6ValidarKramersKronigBordas:
    def test_frequencias_duplicadas_respeitam_n_unicas(self):
        f_unicas = np.array([1e4, 1e2, 1.0, 1e-2])
        f_rep = np.repeat(f_unicas, 10)
        z_rep = 50.0 + E.calcular_impedancia_modelo(f_rep, "randles_c", {"R_s": 50.0, "R_1": 1000.0, "C_1": 1e-6})
        kk = E.validar_kramers_kronig(f_rep, z_rep.real, z_rep.imag)
        assert kk.n_elementos_voigt <= len(f_unicas) - 1

    @pytest.mark.parametrize("tol_inv", [float("nan"), float("inf"), 0.0, -2.0])
    def test_tolerancia_invalida_levanta_valueerror(self, tol_inv):
        f = np.logspace(4, 0, 16)
        z = E.calcular_impedancia_modelo(f, "randles_c", {"R_s": 50.0, "R_1": 1000.0, "C_1": 1e-7})
        with pytest.raises(ValueError, match="tolerancia_pct"):
            E.validar_kramers_kronig(f, z.real, z.imag, tolerancia_pct=tol_inv)

    def test_faixa_extrema_de_frequencia_sem_overflow(self):
        f = np.logspace(160, -160, 25)
        zr = np.full_like(f, 100.0)
        zi = np.zeros_like(f)
        kk = E.validar_kramers_kronig(f, zr, zi, tolerancia_pct=2.0)
        assert np.isfinite(kk.rms_total_pct)
        assert np.all(np.isfinite(kk.residuo_re_pct))
        assert np.all(np.isfinite(kk.residuo_im_pct))


# ==============================================================================
# ITEM 7: assinatura completa do cache .zip (EISQ) e colisão de Nyquist no .zip
# ==============================================================================
class TestItem7CacheZipEColisaoNyquist:
    def test_assinatura_zip_eisq_sensivel_a_cfg_digest_sinal_e_parser(self):
        an = _analise_sintetica("S1")
        cfg = _cfg_plot_padrao()
        series = [{"nome_original": "S1 — antes", "rotulo": "S1 — antes", "cor": "#111111"}]
        kw = dict(
            analises_ord=[an],
            digests_arqs=["100:aaaa1111bbbb2222"],
            cfg_series=series,
            cfg_efetivo=cfg,
            modelo_eec="randles_cpe",
            modo_peso="modulus",
            tolerancia_kk=2.0,
            faixa_log_f=None,
            incluir_ind_kk=True,
            incluir_cap_kk=True,
            aspecto_1_1=True,
            unificar_limites=False,
            notacao_pot=True,
            flag_zim=None,
            opcoes_parser=P.OpcoesParser(),
        )
        sig_base = A06._assinatura_zip_eisq(**kw)

        cfg_w = dict(cfg, fig_w=9.5)
        assert A06._assinatura_zip_eisq(**{**kw, "cfg_efetivo": cfg_w}) != sig_base

        cfg_font = dict(cfg, font_labels=16)
        assert A06._assinatura_zip_eisq(**{**kw, "cfg_efetivo": cfg_font}) != sig_base

        assert A06._assinatura_zip_eisq(**{**kw, "digests_arqs": ["100:cccc3333dddd4444"]}) != sig_base
        assert A06._assinatura_zip_eisq(**{**kw, "flag_zim": True}) != sig_base
        assert A06._assinatura_zip_eisq(**{**kw, "opcoes_parser": P.OpcoesParser(decimal=",")}) != sig_base

    def test_colisao_de_nomes_nyquist_desambiguada_no_zip(self):
        an_a = _analise_sintetica("S1/A", "antes")
        an_b = _analise_sintetica("S1 A", "depois")
        cfg = _cfg_plot_padrao()

        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            zbytes = E.exportar_pacote_zip_eis(
                [an_a, an_b],
                cfg,
                incluir_bode=False,
                incluir_residuos=False,
            )

        dup_warns = [w for w in captured if "Duplicate name" in str(w.message)]
        assert dup_warns == []

        with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
            nomes = zf.namelist()
            assert "figuras/nyquist/nyquist_S1_A.png" in nomes
            assert "figuras/nyquist/nyquist_S1_A_2.png" in nomes


# ==============================================================================
# ITEM 8: exportação .z com índice textual, filtros finitos e ordenação decrescente
# ==============================================================================
class TestItem8ExportacaoZPlotRobusta:
    def test_indice_textual_nan_e_ordem_crescente_sanitizados_no_z(self):
        df = pd.DataFrame(
            {
                "Freq": [0.1, 100.0, 0.0, -5.0, 1000.0, 10.0, 50.0],
                "Z_real": [500.0, 120.0, 10.0, 10.0, 50.0, np.nan, 200.0],
                "Z_imag": [-200.0, -40.0, 0.0, 0.0, -5.0, -10.0, np.inf],
            },
            index=["a", "b", "c", "d", "e", "f", "g"],
        )
        raw = A04._exportar_formato_zplot_ascii(df)
        texto = raw.decode("utf-8")
        assert "nan" not in texto.lower()
        assert "inf" not in texto.lower()

        linhas_dados = texto.splitlines()[4:]
        assert len(linhas_dados) == 3  # Apenas Freq in {1000, 100, 0.1} com Z finito
        freqs_out = [float(ln.split("\t")[0]) for ln in linhas_dados]
        tempos_out = [ln.split("\t")[3] for ln in linhas_dados]
        assert freqs_out == [pytest.approx(1000.0), pytest.approx(100.0), pytest.approx(0.1)]
        assert tempos_out == ["0.00", "1.00", "2.00"]


# ==============================================================================
# ITEM 9: Brug (Rs <= 1 Ω, Arco 2 = Rs + R1) e sanitização para Registro Central
# ==============================================================================
class TestItem9BrugESanitizacaoRegistro:
    def test_brug_sub_ohm_sem_rs_e_arco2(self):
        c_hm, c_br = A04.calc_c_efetiva_brug(1000.0, 1e-6, 0.85, rs=0.5)
        esperado_hm, esperado_br = E.calcular_capacitancia_efetiva(1000.0, 1e-6, 0.85, rs=0.5)
        assert c_hm == pytest.approx(esperado_hm, rel=1e-12)
        assert c_br == pytest.approx(esperado_br, rel=1e-12)
        assert c_br != pytest.approx(c_hm, rel=1e-2)

        _, c_br_sem_rs = A04.calc_c_efetiva_brug(1000.0, 1e-6, 0.85, rs=0.0)
        assert np.isnan(c_br_sem_rs)

        # Arco 2 no ZView deve usar rs_val + R1 em C2_brug
        f = np.logspace(6, -1, 50)
        w = 2.0 * np.pi * f
        z = 40.0 + A04.z_rcpe(w, 800.0, 2e-9, 0.90) + A04.z_rcpe(w, 4000.0, 2e-6, 0.85)
        ranking, _ = A04._executar_predicao_cnls_puro(
            tuple(float(v) for v in f),
            tuple(float(v) for v in z.real),
            tuple(float(v) for v in z.imag),
            modo_peso=A04.ZV_PESOS[0],
            modo_indutor="Sem indutor L1 (Apenas R/C/CPE/W)",
        )
        rs_v2 = next(r for r in ranking if r["id_modelo"] == "RS_VOIGT_2")
        pv = rs_v2["param_valores"]
        _, c2_br_esp = A04.calc_c_efetiva_brug(
            pv["R2"], pv["CPE2-T"], pv["CPE2-P"], rs=pv["Rs"] + pv["R1"]
        )
        assert rs_v2["derivados"]["C2_brug (F)"] == pytest.approx(c2_br_esp, rel=1e-12)

    def test_metricas_e_zview_payload_convertem_nao_finitos_para_none(self):
        an = _analise_sintetica("S_NAN")
        an.kk.mu = float("nan")
        an.ajuste.chi2_red = float("inf")
        an.ajuste.c_eff_brug["1"] = float("nan")

        met = E.metricas_para_registro(an)
        assert met["kk_mu"] is None
        assert met["chi2_red"] is None
        assert met["C_eff_Brug_1"] is None
        json.dumps(met, allow_nan=False)

        R.limpar(tecnica=R.TEC_EIS_EEC)
        unid_met = {k: v for k, v in E.UNIDADES_EIS_EEC.items() if k in met}
        R.registrar("S_NAN", R.TEC_EIS_EEC, met, unidades=unid_met, substituir=True)
        reg = R.obter("S_NAN", R.TEC_EIS_EEC)
        assert reg is not None and reg.metricas["C_eff_Brug_1"] is None
        R.limpar(tecnica=R.TEC_EIS_EEC)

        res_zv = A04.ResultadoCircuito(
            id_modelo="R_CPE_NO_RS",
            tem_l1=False,
            codigo_zview="(R1 || CPE1)",
            nome_curto="1 Arco",
            interpretacao_fisica="",
            param_nomes=["R1", "CPE1-T", "CPE1-P"],
            param_valores={"R1": 1000.0, "CPE1-T": 1e-6, "CPE1-P": 0.85},
            param_erros_pct={"R1": float("nan"), "CPE1-T": 2.0, "CPE1-P": float("inf")},
            derivados={"C1_eff (F)": 5e-7, "C1_brug (F)": float("nan"), "tau1 (s)": 5e-4, "f_pico1 (Hz)": 300.0},
            z_calc_real=np.array([10.0]),
            z_calc_imag=np.array([-1.0]),
            chi2_red=float("inf"),
            erro_medio_pct=0.5,
            aic=1.0,
            bic=2.0,
            score_selecao=2.0,
            penalidade_motivo="ok",
            passos_zview=[],
        )
        m_zv, u_zv, meta_zv = A04._montar_payload_registro_zview(
            [res_zv],
            {"zr_hf": float("nan"), "kk_erro_pct": float("nan"), "n_picos": 1},
            {"arquivo": "teste.z"},
        )
        assert m_zv["C1_brug"] is None
        assert m_zv["chi2_red"] is None
        assert m_zv["KK_erro"] is None
        assert meta_zv["incertezas_pct"]["R1"] is None
        assert meta_zv["incertezas_pct"]["CPE1-P"] is None
        json.dumps({"m": m_zv, "meta": meta_zv}, allow_nan=False)

        R.limpar(tecnica=R.TEC_ZVIEW)
        R.registrar("S_ZV_NAN", R.TEC_ZVIEW, m_zv, unidades=u_zv, meta=meta_zv, substituir=True)
        assert R.obter("S_ZV_NAN", R.TEC_ZVIEW) is not None
        R.limpar(tecnica=R.TEC_ZVIEW)


# ==============================================================================
# ITEM 10: Lin-KK do ZView respeita n_unicas (8 pts) e sub-ohm sem piso 1.0 Ω
# ==============================================================================
class TestItem10ZViewLinKKPuro:
    def test_linkk_zview_8_pontos_e_subohm_sem_mascaramento(self):
        f8 = np.logspace(4, 0, 8)
        z8_causal = E.calcular_impedancia_modelo(f8, "randles_c", {"R_s": 50.0, "R_1": 1000.0, "C_1": 1e-6})
        z8_nc = z8_causal.real + 1j * (z8_causal.imag - 0.35 * z8_causal.real)

        err_8_ok = A04._calcular_residuo_linkk_puro(
            tuple(float(v) for v in f8),
            tuple(float(v) for v in z8_causal.real),
            tuple(float(v) for v in z8_causal.imag),
        )
        err_8_nc = A04._calcular_residuo_linkk_puro(
            tuple(float(v) for v in f8),
            tuple(float(v) for v in z8_nc.real),
            tuple(float(v) for v in z8_nc.imag),
        )
        assert np.isfinite(err_8_ok) and err_8_ok < 6.0
        assert np.isfinite(err_8_nc) and err_8_nc > 10.0 and err_8_nc > err_8_ok

        # Espectro sub-ohm (R1 = 0.05 Ω): sem piso absoluto 1.0 Ω mascarando desvio não-causal
        f_sub = np.logspace(4, 0, 45)
        z_sub_ok = E.calcular_impedancia_modelo(f_sub, "randles_c", {"R_s": 0.005, "R_1": 0.05, "C_1": 0.02})
        z_sub_nc = z_sub_ok.real + 1j * (z_sub_ok.imag - 0.35 * z_sub_ok.real)

        err_sub_ok = A04._calcular_residuo_linkk_puro(
            tuple(float(v) for v in f_sub),
            tuple(float(v) for v in z_sub_ok.real),
            tuple(float(v) for v in z_sub_ok.imag),
        )
        err_sub_nc = A04._calcular_residuo_linkk_puro(
            tuple(float(v) for v in f_sub),
            tuple(float(v) for v in z_sub_nc.real),
            tuple(float(v) for v in z_sub_nc.imag),
        )
        assert np.isfinite(err_sub_ok) and err_sub_ok < 1.0
        assert np.isfinite(err_sub_nc) and err_sub_nc > 5.0

    def test_linkk_zview_entradas_invalidas_retornam_nan(self):
        assert np.isnan(A04._calcular_residuo_linkk_puro((100.0, 100.0, 10.0, 10.0), (1, 2, 3, 4), (-1, -2, -3, -4)))
        assert np.isnan(A04._calcular_residuo_linkk_puro((1e3, 1e2, 1e1, 0.0), (1, 1, 1, 1), (-1, -1, -1, -1)))
        assert np.isnan(A04._calcular_residuo_linkk_puro((1e4, 1e3, 1e2, 1e1), (0, 0, 0, 0), (0, 0, 0, 0)))


# ==============================================================================
# ITEM 11: _escala_impedancia_header (\u2126, mOHM), fase 'grad' e janela estreita two_arcs_cpe
# ==============================================================================
class TestItem11EisCoreUnidadesFaseEJanelaEstreita:
    @pytest.mark.parametrize(
        "col,esperado",
        [
            ("Z' (m\u2126)", 1e-3),
            ("Z' (mOHM)", 1e-3),
            ("Z' (M\u2126)", 1e6),
            ("Z' (k\u2126)", 1e3),
            ("Z' (G\u2126)", 1e9),
        ],
    )
    def test_escala_impedancia_header_unicode_ohm_e_mohm_maiusculo(self, col, esperado):
        assert E._escala_impedancia_header(col) == pytest.approx(esperado)

    def test_ler_csv_eis_nao_confunde_grad_com_radianos(self):
        freq = np.logspace(5, 1, 20)
        z = E.calcular_impedancia_modelo(freq, "randles_c", {"R_s": 50.0, "R_1": 1000.0, "C_1": 1e-7})
        mods = np.abs(z)
        ang_deg = np.rad2deg(np.angle(z))
        ang_rad = np.angle(z)

        # 'grad' / 'grados' devem ser lidos em graus (não radianos)
        for col_ph in ("Phase (grad)", "Fase (grados)"):
            linhas = [f"Freq (Hz),|Z| (Ohm),{col_ph}"]
            for fi, mi, ph in zip(freq, mods, ang_deg):
                linhas.append(f"{fi:.8g},{mi:.8g},{ph:.8g}")
            esp = E.ler_csv_eis(("\n".join(linhas) + "\n").encode("utf-8"), nome_arquivo="polar_grad.csv")
            assert esp.df["Z_real"].to_numpy() == pytest.approx(z.real, rel=1e-4)
            assert esp.df["Z_imag"].to_numpy() == pytest.approx(z.imag, rel=1e-4)

        # 'Phase (rad)' e 'Phase_rad' devem ser lidos em radianos
        for col_ph in ("Phase (rad)", "Phase_rad"):
            linhas = [f"Freq (Hz),|Z| (Ohm),{col_ph}"]
            for fi, mi, ph in zip(freq, mods, ang_rad):
                linhas.append(f"{fi:.8g},{mi:.8g},{ph:.8g}")
            esp = E.ler_csv_eis(("\n".join(linhas) + "\n").encode("utf-8"), nome_arquivo="polar_rad.csv")
            assert esp.df["Z_real"].to_numpy() == pytest.approx(z.real, rel=1e-4)
            assert esp.df["Z_imag"].to_numpy() == pytest.approx(z.imag, rel=1e-4, abs=1e-4)

    def test_two_arcs_cpe_janela_estreita_nao_inverte_limites_de_clip(self, monkeypatch):
        f = np.logspace(np.log10(150.0), np.log10(100.0), 14)  # razão 1.5 < 1.875
        z = E.calcular_impedancia_modelo(
            f,
            "two_arcs_cpe",
            {"R_s": 20.0, "R_1": 200.0, "Q_1": 1e-5, "n_1": 0.9, "R_2": 400.0, "Q_2": 2e-4, "n_2": 0.85},
        )
        # Ruído leve + max_nfev=1 força avaliação das 3 sementes (chute_base + 2 alternativas)
        z_ruido = z.real * 1.05 + 1j * (z.imag * 0.90)
        chutes_vistos: List[Dict[str, float]] = []
        orig_emp = E._empacotar_vetor_otimizacao

        def _spy_emp(modelo, chute):
            chutes_vistos.append(dict(chute))
            return orig_emp(modelo, chute)

        monkeypatch.setattr(E, "_empacotar_vetor_otimizacao", _spy_emp)
        aj_alt = E.ajustar_circuito_equivalente(f, z_ruido.real, z_ruido.imag, modelo="two_arcs_cpe", max_nfev=1)

        assert len(chutes_vistos) >= 3
        for ch in chutes_vistos[1:3]:
            f1 = E.calcular_freq_relaxacao(ch["R_1"], ch["Q_1"], ch["n_1"])
            f2 = E.calcular_freq_relaxacao(ch["R_2"], ch["Q_2"], ch["n_2"])
            assert f.min() * (1.0 - 1e-12) <= f1 <= f.max() * (1.0 + 1e-12)
            assert f.min() * (1.0 - 1e-12) <= f2 <= f.max() * (1.0 + 1e-12)
        assert all(np.isfinite(v) for v in aj_alt.parametros.values())

        aj = E.ajustar_circuito_equivalente(f, z.real, z.imag, modelo="two_arcs_cpe")
        assert all(np.isfinite(v) for v in aj.parametros.values())


# ==============================================================================
# ITEM 12: eis_share headless, bordas do EIS Quantitativo e ID estável zv_src_sel
# ==============================================================================
class TestItem12DesacoplamentoEEstadoCompartilhamento:
    def test_import_core_eis_share_headless_nao_carrega_streamlit(self, monkeypatch):
        script = (
            "import sys, core.eis_share as ES; "
            "assert 'streamlit' not in sys.modules; "
            "estado = {}; "
            "it = ES.normalizar_item_compartilhado('a.z', conteudo_bytes=b'f,zr,zi\\n1,2,-3\\n'); "
            "assert ES.publicar_espectros_eis('o1', 'Origem 1', [it], estado=estado) == 1; "
            "assert ES.aplicar_sincronia_series_se_necessario('ser', 'lnk', 'o1', 1, [it], ['a'], {}, estado=estado); "
            "assert 'streamlit' not in sys.modules"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(RAIZ_PROJETO),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

        # Hook de teste atribuído em ES.st continua funcional
        estado_hook: Dict[str, Any] = {}
        fake_st = SimpleNamespace(session_state=estado_hook, info=lambda *a, **kw: None)
        monkeypatch.setattr(ES, "st", fake_st)
        ver = ES.publicar_espectros_eis_ui(
            "eis_solartron",
            "EIS",
            [ES.normalizar_item_compartilhado("a.z", conteudo_bytes=b"1,2,-3\n")],
        )
        assert ver == 1
        assert ES.obter_espectros_compartilhados("eis_solartron", estado=estado_hook) is not None

    def test_eisq_limpa_pool_em_faixa_invalida_e_saneia_res_modo(self, monkeypatch):
        # 1. _sanear_modo_residuos_eisq limpa modo antigo de ajuste quando espectro não tem ajuste
        store: Dict[str, Any] = {"eisq_res_modo": "ajuste"}
        opcoes = A06._sanear_modo_residuos_eisq(store, "eisq_res_modo", tem_ajuste=False)
        assert opcoes == ["kk"]
        assert store["eisq_res_modo"] == "kk"

        store2: Dict[str, Any] = {"eisq_res_modo": "ajuste"}
        opcoes2 = A06._sanear_modo_residuos_eisq(store2, "eisq_res_modo", tem_ajuste=True)
        assert opcoes2 == ["ambos", "kk", "ajuste"]
        assert store2["eisq_res_modo"] == "ajuste"

        # 2. Verificar na fonte que o retorno antecipado `if f_hi <= f_lo:` limpa publicar_espectros_eis_ui
        src_render = inspect.getsource(A06._render_corpo)
        assert "if f_hi <= f_lo:\n                publicar_espectros_eis_ui(_ID_SHARE_EISQ, f\"{ICON} {TITLE}\", [])" in src_render

    def test_zv_src_sel_mantem_identificador_estavel_ao_renomear_legenda_na_origem(self):
        estado: Dict[str, Any] = {}
        raw_a = b"Freq,Z',Z''\n100,10,-5\n10,20,-8\n"
        it_v1 = ES.normalizar_item_compartilhado(
            "amostra_1.z",
            conteudo_bytes=raw_a,
            nome_canonico="amostra_1",
            rotulo="Legenda Inicial",
        )
        ES.publicar_espectros_eis("eis_solartron", "Gráficos EIS", [it_v1], estado=estado)
        origens_1 = ES.listar_origens_eis_disponiveis(A04._ID_SHARE_ZVIEW, estado=estado)
        pac_1 = {"eis_solartron": ES.obter_espectros_compartilhados("eis_solartron", estado=estado)}
        ids_1, lbls_1, mapa_1, _ = A04._construir_opcoes_fonte_zview(origens_1, pac_1, [])

        id_sel = next(oid for oid in ids_1 if oid.startswith("share::eis_solartron::"))
        assert "Legenda Inicial" in lbls_1[id_sel]

        # Renomeia apenas o rótulo na aba de origem mantendo mesmo arquivo
        it_v2 = ES.normalizar_item_compartilhado(
            "amostra_1.z",
            conteudo_bytes=raw_a,
            nome_canonico="amostra_1",
            rotulo="Legenda Renomeada P3HT",
        )
        ES.publicar_espectros_eis("eis_solartron", "Gráficos EIS", [it_v2], estado=estado)
        origens_2 = ES.listar_origens_eis_disponiveis(A04._ID_SHARE_ZVIEW, estado=estado)
        pac_2 = {"eis_solartron": ES.obter_espectros_compartilhados("eis_solartron", estado=estado)}
        ids_2, lbls_2, mapa_2, _ = A04._construir_opcoes_fonte_zview(origens_2, pac_2, [])

        assert id_sel in ids_2
        assert id_sel in mapa_2
        assert "Legenda Renomeada P3HT" in lbls_2[id_sel]
        assert lbls_2[id_sel] != lbls_1[id_sel]

        # Dois itens com o mesmo nome_arquivo na mesma origem recebem IDs estáveis distintos via sha1
        it_dup = ES.normalizar_item_compartilhado(
            "amostra_1.z",
            conteudo_bytes=b"Freq,Z',Z''\n100,99,-12\n10,150,-20\n",
            nome_canonico="amostra_1_b",
            rotulo="Cópia Diferente",
        )
        ES.publicar_espectros_eis("eis_solartron", "Gráficos EIS", [it_v2, it_dup], estado=estado)
        origens_3 = ES.listar_origens_eis_disponiveis(A04._ID_SHARE_ZVIEW, estado=estado)
        pac_3 = {"eis_solartron": ES.obter_espectros_compartilhados("eis_solartron", estado=estado)}
        ids_3, _, _, n_comp = A04._construir_opcoes_fonte_zview(origens_3, pac_3, [])
        share_ids = [oid for oid in ids_3 if oid.startswith("share::eis_solartron::")]
        assert n_comp == 2
        assert len(share_ids) == 2 and len(set(share_ids)) == 2
        assert id_sel == share_ids[0]
