# -*- coding: utf-8 -*-
"""
tests/test_addon_utils.py
Testes unitários para core/addon_utils.py (namespace de estado, leitura e
validação tabular flexível, extração de metadados, estilo/exportação .zip
em memória e tratamento padronizado de erros).
"""

import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from core import addon_utils as AU  # noqa: E402
from core.parsers import OpcoesParser  # noqa: E402
from core.presets_export import aplicar_preset_cfg  # noqa: E402


def _cfg_plot_base() -> dict:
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


class TestNamespaceEstado:
    def test_isolamento_crud_e_limpeza_por_addon(self):
        store = {}
        est_a = AU.namespace_estado("ofet-v1", store=store)
        est_b = AU.namespace_estado("dsc", store=store)

        assert est_a.key("col x") == "ofet_v1_col_x"
        assert est_b.key("col x") == "dsc_col_x"

        est_a.set("col_x", "Vg")
        est_a.setdefault("modelo", "linear")
        est_b.set("col_x", "Temp")

        assert est_a.get("col_x") == "Vg"
        assert est_b.get("col_x") == "Temp"
        assert est_a.has("modelo") is True
        assert est_a.pop("modelo") == "linear"
        assert est_a.has("modelo") is False

        est_a.set("cache_zip", b"123")
        removidas = est_a.limpar(manter=("col_x",))
        assert removidas == 1
        assert est_a.get("col_x") == "Vg"
        assert est_b.get("col_x") == "Temp"

    def test_prefixo_ou_chave_vazia_levanta_valueerror(self):
        with pytest.raises(ValueError, match="vazio"):
            AU.namespace_estado("   ", store={})
        est = AU.namespace_estado("ok", store={})
        with pytest.raises(ValueError, match="parte"):
            est.key("!!!")


class TestLeituraTabularFlexivel:
    @pytest.mark.parametrize(
        "texto,encoding,sep_esp",
        [
            ("Vg (V),Id (A)\n-10,1.2e-9\n0,5.4e-8\n10,3.1e-6\n", "utf-8", ","),
            ("Vg (V);Id (A)\n-10;1,2e-9\n0;5,4e-8\n10;3,1e-6\n", "cp1252", ";"),
            ("Vg\tId\tLabel\n-10\t1.2e-9\toff\n0\t5.4e-8\ttrans\n10\t3.1e-6\ton\n", "utf-8-sig", "\t"),
            ("# Medida OFET\nVg   Id\n-10  1.2e-9\n0    5.4e-8\n10   3.1e-6\n", "utf-8", r"\s+"),
        ],
    )
    def test_dialetos_e_encodings_variados(self, texto, encoding, sep_esp):
        tab = AU.ler_tabela_flexivel(texto.encode(encoding), nome_arquivo="transfer.csv")
        assert tab.meta_leitura.sep_usado == sep_esp
        assert len(tab.df) == 3
        assert len(tab.colunas_numericas) >= 2
        if "Label" in tab.df.columns:
            assert "Label" not in tab.colunas_numericas
            assert list(tab.df["Label"]) == ["off", "trans", "on"]

    def test_preserva_apostrofos_e_mapeia_aliases(self):
        raw = b"V',I'',Observacao\n-5,1.0e-7,a\n0,2.5e-6,b\n5,8.0e-5,c\n"
        aliases = {"Vg": ("V'", "Gate Voltage"), "Id": ("I''", "Drain Current")}
        tab = AU.ler_tabela_flexivel(
            raw,
            nome_arquivo="curva.csv",
            aliases_colunas=aliases,
            colunas_obrigatorias=("Vg", "Id"),
        )
        assert "V'" in tab.df.columns
        assert "I''" in tab.df.columns
        assert tab.colunas_mapeadas == {"Vg": "V'", "Id": "I''"}

    def test_colunas_obrigatorias_ausentes_levantam_valueerror_descritivo(self):
        raw = b"Tempo,Tensao\n0,1.0\n1,2.0\n2,3.0\n"
        with pytest.raises(ValueError, match="Coluna\\(s\\) obrigatória\\(s\\) ausente\\(s\\)"):
            AU.ler_tabela_flexivel(
                raw,
                nome_arquivo="medida.csv",
                colunas_obrigatorias=("Tempo", "Corrente"),
            )

        df = pd.DataFrame({"A": [1.0, np.nan], "B": [2.0, 3.0]})
        with pytest.raises(ValueError, match="mínimo exigido: 2"):
            AU.validar_colunas_tabela(df, ["A", "B"], numericas=["A"], min_pontos_validos=2)

    @pytest.mark.parametrize(
        "conteudo,nome",
        [
            (b"", "vazio.csv"),
            (b"somente,texto\nabc,def\nghi,jkl\n", "texto.csv"),
            (b"X,Y\n1,2\n", "curto.csv"),
            (b"\x00\x01\x02\xff\xfe\xfd\x80", "binario.dat"),
        ],
    )
    def test_entradas_malformadas_levantam_valueerror(self, conteudo, nome):
        with pytest.raises(ValueError):
            AU.ler_tabela_flexivel(conteudo, nome_arquivo=nome, min_linhas=2)

    def test_excel_sem_openpyxl_levanta_valueerror_orientativo(self, monkeypatch):
        monkeypatch.setattr(AU.importlib.util, "find_spec", lambda name: None if name == "openpyxl" else object())
        with pytest.raises(ValueError, match="openpyxl"):
            AU.ler_tabela_flexivel(b"PK\x03\x04fake_xlsx", nome_arquivo="planilha.xlsx")


class TestExtracaoMetadados:
    def test_inferencia_ofet_e_extensao_por_dominio(self):
        meta = AU.extrair_metadados_nome(
            "OFET_celulose_A1_transfer_Vds-20V_2026-12-01.csv",
            padroes_extras={"substrato": r"_(celulose|vidro)_"},
        )
        assert meta.amostra == "OFET_celulose_A1"
        assert meta.condicao == "transfer"
        assert meta.parametros_nome == "Vds-20V"
        assert meta.data_iso == "2026-12-01"
        assert meta.extras["substrato"] == "celulose"

        meta_custom = AU.extrair_metadados_nome(
            "FilmeB_recocao_300K.txt",
            tokens_condicao=("recocao",),
        )
        assert meta_custom.amostra == "FilmeB"
        assert meta_custom.condicao == "recocao"
        assert meta_custom.parametros_nome == "300K"

        meta_fb = AU.extrair_metadados_nome("amostra_simples.csv")
        assert meta_fb.amostra == "amostra_simples"
        assert meta_fb.condicao == "Padrão"


class TestExportacaoETratamentoErros:
    def test_aplicar_estilo_e_exportar_zip_em_memoria(self):
        cfg = aplicar_preset_cfg(_cfg_plot_base(), "artigo_nature_okabe")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot([0.0, 1.0, 2.0], [1.0, 4.0, 9.0], "o-", label="Curva 1")
        AU.aplicar_estilo_figura(fig, ax, cfg, xlabel="V (V)", ylabel="I (A)", titulo="Teste")

        df_tab = pd.DataFrame({"V": [0.0, 1.0, 2.0], "I": [1.0, 4.0, 9.0]})
        raw_zip = AU.exportar_resultados_zip(
            cfg,
            tabelas={"tabelas/dados.csv": df_tab},
            figuras={"figuras/curva": fig},
            metadados={"modulo": "teste"},
        )
        assert not plt.fignum_exists(fig.number)

        with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
            nomes = set(zf.namelist())
            assert "tabelas/dados.csv" in nomes
            assert "figuras/curva.png" in nomes
            assert "MANIFEST.json" in nomes
            manifesto = json.loads(zf.read("MANIFEST.json").decode("utf-8"))
            assert manifesto["preset"]["id"] == "artigo_nature_okabe"

    def test_executar_com_aviso_ui_e_leitura_isolada(self, monkeypatch):
        avisos = []
        erros = []
        monkeypatch.setattr(AU, "msg_aviso", lambda msg: avisos.append(msg))
        monkeypatch.setattr(AU.st, "error", lambda msg: erros.append(msg))
        monkeypatch.setattr(AU, "msg_erro_leitura", lambda nome, exc, contexto="": erros.append(f"{nome}: {exc}"))

        def _falha_valor():
            raise ValueError("Coluna X inválida.")

        def _falha_inesperada():
            raise RuntimeError("Erro numérico inesperado.")

        assert AU.executar_com_aviso_ui(_falha_valor, contexto="cálculo", fallback=-1) == -1
        assert len(avisos) == 1 and "Coluna X" in avisos[0]

        assert AU.executar_com_aviso_ui(_falha_inesperada, contexto="ajuste", fallback=None) is None
        assert len(erros) == 1 and "RuntimeError" in erros[0]

        arq_ok = SimpleNamespace(name="ok.csv", getvalue=lambda: b"X,Y\n1,2\n2,4\n3,6\n")
        arq_bad = SimpleNamespace(name="bad.csv", getvalue=lambda: b"so_texto\na\n")
        entrada = AU.EntradaArquivos(
            arquivos=[arq_bad, arq_ok],
            opcoes=OpcoesParser(),
            slot_diag=None,
            key_prefix="tst",
        )
        lidos = AU.ler_arquivos_flexiveis_ui(entrada, mostrar_diagnostico=False)
        assert len(lidos) == 1
        assert lidos[0].nome_arquivo == "ok.csv"
        assert any("bad.csv" in e for e in erros)
