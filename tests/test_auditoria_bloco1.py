# -*- coding: utf-8 -*-
"""
tests/test_auditoria_bloco1.py
Testes unitários e de regressão para os 9 itens de correção do Bloco 1:
  1. `_formatador_linear_origin` em escalas sub-pA/fA (1e-15) e ruído relativo
  2. `empacotar_zip_em_memoria` / `PacoteExportacaoZip` sem vazamento em exceções
  3. `render_botao_exportacao_zip` invalidando cache por `cfg_plot` e `nome_arquivo`
  4. `sessao_resultados` preservando registros em exceção
  5. `salvar_preferencias` thread-safe com arquivo temporário exclusivo + aviso em `app.py`
  6. `fmt_num`, `fmt_cientifico`, `fmt_eng_zview` com `pd.NA`, `bool` e strings
  7. `ler_tabela_flexivel` para `.xls` (`xlrd`), `.xlsx` (`openpyxl`) e `sheet_name=None`
  8. `seletor_amostra` e `seletor_amostras` sanitizando `session_state`
  9. `aplicar_estilo_origin`, `nova_figura_origin` e `aplicar_estilo_figura` (fonte + fechamento)
"""

from __future__ import annotations

import io
import json
import math
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

import app  # noqa: E402
from core import addon_utils as AU  # noqa: E402
from core import plotting as CP  # noqa: E402
from core import presets_export as PE  # noqa: E402
from core import resultados as R  # noqa: E402
from core import ui as UI  # noqa: E402
from core import ui_theme  # noqa: E402
from core import versao  # noqa: E402


class TestItem1FormatadorLinearEscalaPequena:
    def test_preserva_ticks_femtoampere_e_zera_ruido_relativo(self):
        # Escala 1e-15 (femtoampere) com aplicar_estilo_origin
        fig, ax = plt.subplots()
        try:
            ax.plot([0.0, 1.0], [0.0, 2.0e-15])
            CP.aplicar_estilo_origin(ax, {"usar_virgula": True})
            fmt_y = ax.yaxis.get_major_formatter()
            assert fmt_y(1.0e-15, 0) == "1e-15"
            assert fmt_y(2.5e-15, 1) == "2,5e-15"
            assert fmt_y(-5.0e-13, 2) == "-5e-13"
            assert fmt_y(-0.0, 3) == "0"
        finally:
            plt.close(fig)

        # Escala unitária [-1, 1]: ruído numérico ~1e-16 vira "0"
        fig2, ax2 = plt.subplots()
        try:
            ax2.plot([-1.0, 1.0], [-1.0, 1.0])
            CP.aplicar_estilo_origin(ax2, {"usar_virgula": False})
            fmt_y2 = ax2.yaxis.get_major_formatter()
            assert fmt_y2(1.11e-16, 0) == "0"
            assert fmt_y2(-1.0e-16, 1) == "0"
            assert fmt_y2(0.5, 2) == "0.5"
        finally:
            plt.close(fig2)

        assert plt.get_fignums() == []


class TestItem2FechamentoZipEmExcecao:
    def test_excecoes_fecham_todas_as_figuras_e_zipfile(self):
        plt.close("all")

        # Caso A: exceção ao adicionar tabela com caminho vazio
        f1, _ = plt.subplots()
        f2, _ = plt.subplots()
        with pytest.raises(ValueError):
            PE.empacotar_zip_em_memoria(
                {},
                tabelas={"": pd.DataFrame({"x": [1.0]})},
                figuras={"a": f1, "b": f2},
                fechar_figuras=True,
            )
        assert plt.get_fignums() == []

        # Caso B: exceção na primeira figura não vaza a segunda
        f_quebrada, _ = plt.subplots()
        f_ok, _ = plt.subplots()

        def _falhar_savefig(*args, **kwargs):
            raise RuntimeError("falha savefig")

        f_quebrada.savefig = _falhar_savefig  # type: ignore[method-assign]

        with pytest.raises(RuntimeError, match="falha savefig"):
            PE.empacotar_zip_em_memoria(
                {},
                figuras={"quebrada": f_quebrada, "ok": f_ok},
                fechar_figuras=True,
            )
        assert plt.get_fignums() == []

        # Caso C: context manager fecha ZipFile ao sair com exceção
        with pytest.raises(RuntimeError, match="erro interno"):
            with PE.PacoteExportacaoZip({}) as pkg:
                pkg.adicionar_texto("a.txt", "conteudo")
                assert not pkg._finalizado
                raise RuntimeError("erro interno")
        assert pkg._finalizado is True
        assert pkg.zipfile.fp is None


class TestItem3CacheBotaoZipCfgPlot:
    def test_invalida_cache_quando_cfg_plot_ou_nome_muda(self, monkeypatch):
        store = {}
        estado = AU.namespace_estado("tst_zip", store=store)
        chamadas_btn = []
        downloads = []

        class _FlagBtn:
            valor = False

        flag = _FlagBtn()
        monkeypatch.setattr(AU.st, "button", lambda *a, **kw: flag.valor)
        monkeypatch.setattr(
            AU.st,
            "download_button",
            lambda _lbl="", **kw: downloads.append((kw["file_name"], kw["data"])),
        )

        def _construtor():
            chamadas_btn.append(len(chamadas_btn) + 1)
            return f"zip_{len(chamadas_btn)}".encode("utf-8")

        cfg1 = {"fig_w": 7.8, "legend_mode": "interna", "usar_virgula": True}
        flag.valor = True
        AU.render_botao_exportacao_zip(
            estado,
            cfg1,
            _construtor,
            assinatura="mesma_sig",
            nome_arquivo="pacote_a.zip",
        )
        assert len(chamadas_btn) == 1
        assert downloads[-1] == ("pacote_a.zip", b"zip_1")

        # Mesmo cfg_plot e mesma assinatura -> mantém cache sem reconstruir
        flag.valor = False
        AU.render_botao_exportacao_zip(
            estado,
            dict(cfg1),
            _construtor,
            assinatura="mesma_sig",
            nome_arquivo="pacote_a.zip",
        )
        assert len(chamadas_btn) == 1
        assert len(downloads) == 2

        # Muda apenas legend_mode/fig_w em cfg_plot mantendo assinatura igual -> invalida cache
        cfg2 = {"fig_w": 6.4, "legend_mode": "fora_direita", "usar_virgula": True}
        AU.render_botao_exportacao_zip(
            estado,
            cfg2,
            _construtor,
            assinatura="mesma_sig",
            nome_arquivo="pacote_a.zip",
        )
        assert len(downloads) == 2  # cache antigo invalidado

        # Reconstrói com novo cfg_plot, depois muda nome_arquivo -> invalida novamente
        flag.valor = True
        AU.render_botao_exportacao_zip(
            estado,
            cfg2,
            _construtor,
            assinatura="mesma_sig",
            nome_arquivo="pacote_a.zip",
        )
        assert len(chamadas_btn) == 2
        flag.valor = False
        AU.render_botao_exportacao_zip(
            estado,
            cfg2,
            _construtor,
            assinatura="mesma_sig",
            nome_arquivo="pacote_b.zip",
        )
        assert len(downloads) == 3  # nao aumentou


class TestItem4SessaoResultadosEmExcecao:
    def test_nao_apaga_registros_validos_quando_render_lanca_excecao(self):
        R.limpar(tudo=True)
        try:
            R.registrar("Amostra_OK", R.TEC_IV, {"R": 100.0}, origem="addon_iv_dc")
            assert R.obter("Amostra_OK", R.TEC_IV) is not None

            with pytest.raises(RuntimeError, match="falha inesperada"):
                with UI.sessao_resultados(
                    R.TEC_IV, "addon_iv_dc", {}, "iv_reg", exibir_painel=False
                ) as _col:
                    raise RuntimeError("falha inesperada")

            # Registro anterior deve continuar intacto
            preservado = R.obter("Amostra_OK", R.TEC_IV)
            assert preservado is not None
            assert preservado.metricas["R"] == 100.0

            # Retorno normal sem coletor.adicionar continua limpando (espelhamento)
            with UI.sessao_resultados(
                R.TEC_IV, "addon_iv_dc", {}, "iv_reg", exibir_painel=False
            ) as _col2:
                pass
            assert R.obter("Amostra_OK", R.TEC_IV) is None
        finally:
            R.limpar(tudo=True)


class TestItem5PreferenciasConcorrentesEAvisoApp:
    def test_escritas_concorrentes_em_threads_e_aviso_em_falha_disco(self, tmp_path, monkeypatch):
        arq = tmp_path / ".lab_suite_prefs.json"
        temas = ["lab_dark", "classic_dark", "lab_light", "brasil"]

        def _worker(i: int) -> bool:
            return ui_theme.salvar_preferencias(
                {"theme": temas[i % len(temas)], "enabled_community_addons": []},
                arq,
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            resultados = list(pool.map(_worker, range(24)))

        assert all(resultados)
        dados = json.loads(arq.read_text(encoding="utf-8"))
        assert dados["theme"] in temas
        assert list(tmp_path.glob(".*.tmp")) == []

        # Simula falha de disco em _ao_trocar_tema (garantindo mudança de tema) e recuperação posterior
        assert ui_theme.salvar_preferencias({"theme": "lab_dark", "enabled_community_addons": []}, arq)
        estado = {"glb_ui_theme": "brasil"}
        monkeypatch.setattr(app.ui_theme, "salvar_preferencias", lambda *a, **kw: False)
        app._ao_trocar_tema(estado=estado, caminho_prefs=arq)
        assert app._CHAVE_AVISO_PREFS in estado

        estado["glb_ui_theme"] = "lab_light"
        monkeypatch.setattr(app.ui_theme, "salvar_preferencias", lambda *a, **kw: True)
        app._ao_trocar_tema(estado=estado, caminho_prefs=arq)
        assert app._CHAVE_AVISO_PREFS not in estado


class TestItem6FormatadoresNumericosSeguros:
    def test_rejeita_pd_na_none_bool_e_strings_invalidas(self):
        for invalido in (None, pd.NA, np.nan, np.inf, -np.inf, True, False, np.bool_(True), "", "abc"):
            assert CP.fmt_num(invalido) == "—"
            assert CP.fmt_cientifico(invalido) == "—"
            assert CP.fmt_eng_zview(invalido) == "0"

        assert CP.fmt_num(12.345, 2, True) == "12,35"
        assert CP.fmt_cientifico(1.5e-5, 2, usar_virgula=True) == "1,50 × 10$^{-5}$"
        assert CP.fmt_cientifico(1e-300, 2, usar_virgula=False) == "1.00 × 10$^{-300}$"
        subnormal_fmt = CP.fmt_cientifico(1e-320, 2, usar_virgula=False)
        assert "× 10$^{-" in subnormal_fmt
        assert CP.fmt_cientifico(1.0, 2, exp_fixo=-400) == "—"
        assert CP.fmt_eng_zview(1200.0) == "1200"
        assert CP.fmt_eng_zview(1.23e-6) == "1.2300e-06"


class TestItem7LeituraExcelXlsVsXlsx:
    def test_xls_usa_xlrd_sem_exigir_openpyxl_e_valida_sheet_name_none(self, monkeypatch):
        chamadas_engine = []

        def _fake_read_excel(buf, sheet_name=0, engine=None):
            chamadas_engine.append((sheet_name, engine))
            if sheet_name is None:
                return {"Sheet1": pd.DataFrame({"X": [1.0, 2.0], "Y": [3.0, 4.0]})}
            return pd.DataFrame({"X": [1.0, 2.0, 3.0], "Y": [2.0, 4.0, 6.0]})

        monkeypatch.setattr(AU.pd, "read_excel", _fake_read_excel)

        # .xls com xlrd disponível mas openpyxl ausente -> deve ler usando engine="xlrd"
        monkeypatch.setattr(
            AU.importlib.util,
            "find_spec",
            lambda name: object() if name == "xlrd" else None,
        )
        tab = AU.ler_tabela_flexivel(b"\xd0\xcf\x11\xe0fake_xls", nome_arquivo="dados.xls")
        assert len(tab.df) == 3
        assert chamadas_engine[-1] == (0, "xlrd")

        # sheet_name=None retornando dict -> ValueError descritivo em vez de AttributeError
        with pytest.raises(ValueError, match="múltiplas abas"):
            AU.ler_tabela_flexivel(
                b"\xd0\xcf\x11\xe0fake_xls",
                nome_arquivo="dados.xls",
                sheet_name=None,
            )

        # .xls sem xlrd -> ValueError orientativo citando xlrd
        monkeypatch.setattr(AU.importlib.util, "find_spec", lambda name: None)
        with pytest.raises(ValueError, match="xlrd"):
            AU.ler_tabela_flexivel(b"\xd0\xcf\x11\xe0fake_xls", nome_arquivo="dados.xls")

        # .xlsx sem openpyxl -> ValueError orientativo citando openpyxl
        monkeypatch.setattr(
            AU.importlib.util,
            "find_spec",
            lambda name: object() if name == "xlrd" else None,
        )
        with pytest.raises(ValueError, match="openpyxl"):
            AU.ler_tabela_flexivel(b"PK\x03\x04fake_xlsx", nome_arquivo="dados.xlsx")


class TestItem8SeletoresSanitizamSessionState:
    def test_limpa_opcoes_obsoletas_antes_do_widget(self, monkeypatch):
        estado_fake = {
            "sel_um": "Amostra_Removida",
            "sel_multi": ["Amostra_Removida", "A2"],
        }
        monkeypatch.setattr(UI.st, "session_state", estado_fake)
        monkeypatch.setattr(UI, "msg_sem_dados", lambda *a, **kw: None)
        monkeypatch.setattr(UI, "msg_aviso", lambda *a, **kw: None)

        def _fake_selectbox(label, options, index=0, key=None):
            assert key not in estado_fake or estado_fake[key] in options
            return options[index]

        def _fake_multiselect(label, options, default=None, key=None):
            if key in estado_fake:
                assert all(item in options for item in estado_fake[key])
                return list(estado_fake[key])
            return list(default or [])

        monkeypatch.setattr(UI.st, "selectbox", _fake_selectbox)
        monkeypatch.setattr(UI.st, "multiselect", _fake_multiselect)

        r1 = UI.seletor_amostra(["A1", "A2"], key="sel_um")
        assert r1 == "A1"
        assert "sel_um" not in estado_fake

        r2 = UI.seletor_amostras(["A1", "A2"], key="sel_multi")
        assert r2 == ["A2"]
        assert estado_fake["sel_multi"] == ["A2"]

        # Lista vazia limpa as chaves
        assert UI.seletor_amostra([], key="sel_um") is None
        assert UI.seletor_amostras([], key="sel_multi") == []
        assert "sel_multi" not in estado_fake


class TestItem9FonteECleanupFigurasOrigin:
    def test_aplica_font_family_correta_e_fecha_em_excecao(self, monkeypatch):
        plt.close("all")
        plt.rcParams["font.family"] = "serif"
        plt.rcParams["mathtext.fontset"] = "stix"

        # Default sem font_family em aplicar_estilo_origin
        fig0, ax0 = plt.subplots()
        try:
            CP.aplicar_estilo_origin(ax0, {})
            assert plt.rcParams["font.family"] == ["sans-serif"]
            assert plt.rcParams["mathtext.fontset"] == "dejavusans"
        finally:
            plt.close(fig0)

        # nova_figura_origin aplica sans-serif aos rótulos mesmo vindo de serif
        plt.rcParams["font.family"] = "serif"
        fig1, ax1 = UI.nova_figura_origin({"font_family": "sans-serif"}, xlabel="X", ylabel="Y")
        try:
            assert ax1.xaxis.label.get_fontfamily() == ["sans-serif"]
            assert ax1.yaxis.label.get_fontfamily() == ["sans-serif"]
        finally:
            plt.close(fig1)

        # aplicar_estilo_figura atualiza rótulos definidos com font_family do cfg
        plt.rcParams["font.family"] = "serif"
        fig2, ax2 = plt.subplots()
        try:
            ax2.plot([0, 1], [1, 2], label="S")
            AU.aplicar_estilo_figura(
                fig2,
                ax2,
                {"font_family": "sans-serif"},
                xlabel="V (V)",
                ylabel="I (A)",
                titulo="T",
            )
            assert ax2.xaxis.label.get_fontfamily() == ["sans-serif"]
            assert ax2.yaxis.label.get_fontfamily() == ["sans-serif"]
            assert ax2.title.get_fontfamily() == ["sans-serif"]
        finally:
            plt.close(fig2)

        # Se falhar dentro de nova_figura_origin após plt.subplots, figura é fechada
        monkeypatch.setattr(
            UI,
            "aplicar_estilo_origin",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("falha estilo")),
        )
        with pytest.raises(RuntimeError, match="falha estilo"):
            UI.nova_figura_origin({}, xlabel="X", ylabel="Y")
        assert plt.get_fignums() == []


class TestItem10HotReloadCore:
    def test_importar_addons_mantem_referencias_core_sincronizadas(self, tmp_path):
        pasta = tmp_path / "addons_reload"
        pasta.mkdir()
        (pasta / "addon_demo.py").write_text(
            "TITLE = 'Demo'\nICON = 'D'\nORDER = 100\ndef render(cfg_plot):\n    return None\n",
            encoding="utf-8",
        )
        mods, errs = app._importar_addons(pasta, limpar_core=True)
        assert errs == []
        assert len(mods) == 1
        assert app.core_plotting is sys.modules["core.plotting"]
        assert app.core_presets is sys.modules["core.presets_export"]
        assert app.ui_theme is sys.modules["core.ui_theme"]
        assert app.core_versao is sys.modules["core.versao"]


class TestItem11ValidacaoInstalacaoAddons:
    def test_bloqueia_st_sidebar_normaliza_hifen_captura_oserror_e_sanitiza_order(self, tmp_path, monkeypatch):
        ok_sb, msg_sb = app.validar_codigo_addon(
            b"import streamlit as st\ndef render(cfg_plot):\n    st.sidebar.write('x')\n",
            "sb.py",
        )
        assert ok_sb is False
        assert "st.sidebar" in msg_sb

        ok_from, msg_from = app.validar_codigo_addon(
            b"from streamlit import sidebar\ndef render(cfg_plot):\n    sidebar.write('x')\n",
            "sb2.py",
        )
        assert ok_from is False
        assert "st.sidebar" in msg_from

        # Normaliza '-' -> '_' em stem_limpo evitando colisao entre foo-bar e foo_bar
        pasta_dest = tmp_path / "dest_addons"
        estado = {
            "glb_addon_uploader": [
                SimpleNamespace(
                    name="foo-bar.py",
                    getvalue=lambda: b"TITLE='Foo Bar'\nICON='F'\nORDER=120\ndef render(cfg_plot):\n    pass\n",
                )
            ],
            "glb_addon_overwrite": True,
        }
        instalados, falhas = app._ao_instalar_addons(
            estado=estado, pasta_addons=pasta_dest, limpar_cache=False
        )
        assert instalados == ["foo_bar.py"]
        assert falhas == []
        assert (pasta_dest / "foo_bar.py").is_file()
        assert app._chave_visibilidade_addon("foo-bar") == app._chave_visibilidade_addon("foo_bar")

        # OSError ao gravar vai para `falhas` sem derrubar
        monkeypatch.setattr(
            Path,
            "write_text",
            lambda self, *a, **kw: (_ for _ in ()).throw(OSError("disco somente leitura")),
        )
        estado2 = {
            "glb_addon_uploader": [
                SimpleNamespace(
                    name="erro_disco.py",
                    getvalue=lambda: b"def render(cfg_plot):\n    pass\n",
                )
            ],
            "glb_addon_overwrite": True,
        }
        inst2, falhas2 = app._ao_instalar_addons(
            estado=estado2, pasta_addons=pasta_dest, limpar_cache=False
        )
        assert inst2 == []
        assert len(falhas2) == 1 and "disco somente leitura" in falhas2[0]

        # ORDER=True, NaN, inf caem em fallback finito em extrair_descritores e _importar_addons
        desc = app.extrair_descritores_modulos_ativos(
            [
                {"stem": "a", "order": True},
                {"stem": "b", "order": float("nan")},
                {"stem": "c", "order": float("inf")},
            ]
        )
        assert [d[2] for d in desc] == [500.0, 500.0, 500.0]


class TestItem12PodaPalSigEPresetSeries:
    def test_poda_cor_paleta_antiga_e_salva_preset_lendo_st_state(self, monkeypatch):
        tag = UI._tag_serie("S1")
        pal_1 = ("#000000", "#111111")
        pal_2 = ("#222222", "#333333")
        sig_1 = f"{UI.zlib.crc32('|'.join(pal_1).encode('utf-8')) & 0xFFFFFFFF:08x}"
        sig_2 = f"{UI.zlib.crc32('|'.join(pal_2).encode('utf-8')) & 0xFFFFFFFF:08x}"

        st_fake = {
            f"p12_ser_cor_{tag}_{sig_1}_0": "#000000",
            f"p12_ser_cor_{tag}_{sig_2}_0": "#222222",
        }
        removidas = UI._podar_chaves_orfas_series(st_fake, "p12", 0, {tag}, pal_sig=sig_2)
        assert removidas == 1
        assert f"p12_ser_cor_{tag}_{sig_1}_0" not in st_fake
        assert f"p12_ser_cor_{tag}_{sig_2}_0" in st_fake

        # Renderizando com preset ja existente e garantindo que _ao_salvar_preset le de st_state
        estado_ui = {
            "p12_series_rev": 0,
            "p12_presets_series": {"Antigo": {"rotulos": {"S1": "Old"}, "cores": {"S1": "#111111"}}},
            "p12_ser_preset_nome_0": "NovoPreset",
        }
        callbacks_save = []

        class _Col:
            def button(self, *a, **kw):
                if kw.get("on_click") and "save" in str(kw.get("key", "")):
                    callbacks_save.append((kw["on_click"], kw.get("args", ())))
                return False

            def text_input(self, *a, **kw):
                return ""

            def color_picker(self, *a, **kw):
                return "#000000"

            def selectbox(self, *a, **kw):
                return kw["options"][0]

        class _Exp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        monkeypatch.setattr(UI.st, "expander", lambda *a, **kw: _Exp())
        monkeypatch.setattr(UI.st, "caption", lambda *a, **kw: None)
        monkeypatch.setattr(UI.st, "button", lambda *a, **kw: False)
        monkeypatch.setattr(UI.st, "columns", lambda spec: [_Col() for _ in spec])

        UI.render_controle_series(["S1"], {"palette": pal_1}, "p12", estado=estado_ui)
        assert len(callbacks_save) == 1
        # Altera k_presets diretamente antes do clique para provar que nao usa closure obsoleta
        estado_ui["p12_presets_series"] = {"Externo": {"rotulos": {"S1": "Ext"}, "cores": {"S1": "#ABCDEF"}}}
        fn_save, args_save = callbacks_save[0]
        fn_save(*args_save)
        assert "Externo" in estado_ui["p12_presets_series"]
        assert "NovoPreset" in estado_ui["p12_presets_series"]


class TestItem13PodaChavesOpcoesColunas:
    def test_seletores_de_coluna_podam_chaves_crc32_antigas_sem_afetar_outro_nome(self, monkeypatch):
        estado_fake = {
            "tst_col_x_11111111": "OldX",
            "tst_col_y_22222222": "OldY",
            "tst_col_33333333": "OldSingle",
        }
        monkeypatch.setattr(UI.st, "session_state", estado_fake)

        class _Col:
            def selectbox(self, label, options, index=0, key=None):
                estado_fake[key] = options[index]
                return options[index]

        monkeypatch.setattr(UI.st, "columns", lambda n: [_Col() for _ in range(n)])
        monkeypatch.setattr(UI.st, "selectbox", lambda label, options, index=0, key=None: (estado_fake.__setitem__(key, options[index]) or options[index]))

        df = pd.DataFrame({"V": [0.0, 1.0, 2.0], "I": [0.0, 1e-3, 2e-3]})
        sel_xy = UI.selecionar_colunas_xy(df, ".", "tst")
        assert sel_xy is not None
        assert "tst_col_x_11111111" not in estado_fake
        assert "tst_col_y_22222222" not in estado_fake
        # `col` nao foi tocado por `col_x`/`col_y`
        assert "tst_col_33333333" in estado_fake

        ser = UI.selecionar_coluna_numerica(df, ".", "tst")
        assert ser is not None
        assert "tst_col_33333333" not in estado_fake
        assert len([k for k in estado_fake if k.startswith("tst_col_x_")]) == 1
        assert len([k for k in estado_fake if k.startswith("tst_col_y_")]) == 1
        assert len([k for k in estado_fake if k.startswith("tst_col_") and not k.startswith(("tst_col_x_", "tst_col_y_"))]) == 1


class TestItem14NormalizacaoPngSemAtalho:
    def test_rejeita_png_truncado_com_ihdr_e_compoe_rgba_sobre_branco(self):
        # PNG truncado com assinatura + chunk IHDR válido
        fake_png = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 100, 100) + b"\x00" * 10
        with pytest.raises(ValueError, match="decodificar"):
            CP._normalizar_para_png_bytes(fake_png)

        # PNG RGBA transparente deve ser composto sobre branco e convertido para RGB
        img_rgba = Image.new("RGBA", (12, 8), (0, 0, 0, 0))
        buf = io.BytesIO()
        img_rgba.save(buf, format="PNG")
        out_png, w, h = CP._normalizar_para_png_bytes(buf.getvalue())
        assert (w, h) == (12, 8)
        with Image.open(io.BytesIO(out_png)) as im_out:
            assert im_out.mode == "RGB"
            assert im_out.getpixel((0, 0)) == (255, 255, 255)


class TestItem15AddonUtilsNormalizacaoMetadadosPreset:
    def test_bool_e_object_com_muitos_nan_alem_de_metadados_e_preset_invalido(self, monkeypatch):
        # _normalizar_colunas_numericas: bool fora de cols_num; object >50% NaN reconhecido como numérico
        df_bruto = pd.DataFrame(
            {
                "flag": pd.Series([True, False, True, False, True], dtype=bool),
                "esparsa": pd.Series(["1.0", np.nan, np.nan, np.nan, "2.0"], dtype=object),
                "txt": pd.Series(["alpha", np.nan, "beta", np.nan, "gamma"], dtype=object),
            }
        )
        df_norm, cols_num = AU._normalizar_colunas_numericas(df_bruto, ".")
        assert "flag" not in cols_num
        assert pd.api.types.is_bool_dtype(df_norm["flag"])
        assert "esparsa" in cols_num
        assert pd.api.types.is_float_dtype(df_norm["esparsa"])
        assert "nan" not in set(df_norm["txt"].tolist())

        # editar_metadados_ui desabilita uniao das chaves de extra_colunas_leitura (inclusive idx > 0)
        desab_capturado = []

        class _Exp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class _ColCfg:
            def __getattr__(self, name):
                return lambda *a, **kw: (name, a, kw)

        monkeypatch.setattr(AU.st, "expander", lambda *a, **kw: _Exp())
        monkeypatch.setattr(AU.st, "column_config", _ColCfg(), raising=False)
        monkeypatch.setattr(
            AU.st,
            "data_editor",
            lambda df_in, **kw: desab_capturado.append(list(kw.get("disabled", []))) or df_in,
        )
        est_meta = AU.namespace_estado("tst_ed15", store={})
        metas = [AU.MetadadosArquivo(arquivo="a.dat", amostra="a"), AU.MetadadosArquivo(arquivo="b.dat", amostra="b")]
        AU.editar_metadados_ui(
            metas,
            est_meta,
            extra_colunas_leitura=[{"Unid": "A"}, {"Canal": "Gate"}],
        )
        assert desab_capturado[0] == ["Arquivo", "Unid", "Canal"]

        # seletor_preset_ui sanitiza preset_vis e preset_pal inválidos já presentes em estado
        store_p = {"tst_pre15_preset_vis": "preset_inexistente", "tst_pre15_preset_pal": "paleta_inexistente"}
        est_pre = AU.namespace_estado("tst_pre15", store=store_p)

        class _ColSel:
            def selectbox(self, label, **kw):
                assert kw.get("key") not in store_p
                opts = kw["options"]
                return opts[kw.get("index", 0)]

        monkeypatch.setattr(AU.st, "columns", lambda spec: [_ColSel() for _ in spec])
        cfg_eff = AU.seletor_preset_ui({"palette_id": "origin_classico"}, est_pre, mostrar_paleta=True)
        assert cfg_eff["preset_id"] == "sidebar_global"
        assert "tst_pre15_preset_vis" not in store_p
        assert "tst_pre15_preset_pal" not in store_p


class TestItem16VersaoGitRobusto:
    def test_formatar_versao_curta_e_executar_git_gcm_interactive(self, tmp_path, monkeypatch):
        for entrada in (None, "corrompido", 123, []):
            assert versao.formatar_versao_curta(entrada) == "local (sem Git)"  # type: ignore[arg-type]

        envs_capturados = []

        def _fake_run(cmd, **kw):
            envs_capturados.append(kw.get("env", {}))
            return SimpleNamespace(returncode=0, stdout="ok\n")

        monkeypatch.setattr(versao.subprocess, "run", _fake_run)
        ok, rc, out = versao._executar_git(["status"], tmp_path, timeout_s=2.0)
        assert (ok, rc, out) == (True, 0, "ok")
        assert envs_capturados[0]["GIT_TERMINAL_PROMPT"] == "0"
        assert envs_capturados[0]["GCM_INTERACTIVE"] == "never"

        # timeout_s=None gera TypeError que deve ser capturado retornando fallback seguro
        assert versao._executar_git(["status"], tmp_path, timeout_s=None) == (False, -1, "")  # type: ignore[arg-type]

