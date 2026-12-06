# -*- coding: utf-8 -*-
"""
tests/test_lote_plugins.py
Testes unitários e de integração para descoberta dinâmica de plug-ins no Processamento em Lote:
  - Normalização e validação de `TecnicaLote` / `ParametroLote` (dataclass e dict)
  - Fluxo completo com plug-in sintético (sugestões, lote, figura individual/grupo e ZIP extra)
  - Ativação vs. desativação de `community_addons/` refletida no catálogo do lote
  - Descritores estritamente primitivos publicados por `app.py`
  - Isolamento de falhas e precedência oficial (`addons/`) sobre comunidade (`community_addons/`)
  - Degradação segura quando um add-on é desativado após montar plano/resultados
  - Sobrevivência ao hot-reload de `core.lote` e ausência total de referências a EGT em `core/`
"""

from __future__ import annotations

import importlib
import io
import json
import sys
import types
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

import app  # noqa: E402
from addons import addon_lote_amostras as lote_ui  # noqa: E402
from community_addons import addon_egt_transferencia as egt  # noqa: E402
from core import lote as L  # noqa: E402
from core import lote_tecnicas as LT  # noqa: E402
from core import presets_export as PE  # noqa: E402
from core import resultados as R  # noqa: E402


def _cfg_padrao() -> Dict[str, Any]:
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
        "spine_lw": 1.0,
        "fig_w": 6.4,
        "fig_h": 4.5,
        "export_dpi": 120,
        "export_fmt": "PNG",
        "transparent_bg": False,
        "csv_br": False,
    }


def _criar_modulo_sintetico(nome: str, **attrs: Any) -> types.ModuleType:
    mod = types.ModuleType(nome)
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


def _parsear_dummy(conteudo: bytes, nome: str, opcoes: Any, params: Dict[str, Any]) -> pd.DataFrame:
    del nome, opcoes, params
    return pd.read_csv(io.BytesIO(conteudo))


def _calcular_dummy(grupo: List[L.ArquivoParseado], params: Dict[str, Any]) -> List[L.SubResultado]:
    fator = float(params.get("fator", 1.0))
    df_all = pd.concat([g.dados for g in grupo], ignore_index=True)
    pico = float(df_all["y"].max()) * fator
    return [
        L.SubResultado(
            sufixo="",
            metricas={"pico_uA": pico, "n_pontos": float(len(df_all))},
            unidades={"pico_uA": "µA"},
            meta={"n_arquivos": len(grupo)},
            dados={"df": df_all, "fator": fator},
        )
    ]


def _figura_dummy(sub: L.SubResultado, id_saida: str, cfg_plot: dict) -> Any:
    del id_saida, cfg_plot
    fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
    df = sub.dados["df"]
    ax.plot(df["x"], df["y"] * sub.dados["fator"], "-o")
    return fig


def _figura_grupo_dummy(
    series: Any,
    id_saida: str,
    cfg_plot: dict,
    *,
    rotulos_custom: Any = None,
    titulo_custom: Any = None,
) -> Any:
    del id_saida, cfg_plot
    fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
    for am, sub in series:
        rot = (rotulos_custom or {}).get(am, am)
        df = sub.dados["df"]
        ax.plot(df["x"], df["y"] * sub.dados["fator"], "-o", label=rot)
    if titulo_custom:
        ax.set_title(titulo_custom)
    ax.legend()
    return fig


def _zip_extra_dummy(pacote: Any, itens_subs: Any, cfg_plot: dict, params: Dict[str, Any]) -> None:
    del cfg_plot, params
    linhas = [{"Amostra": am, "Pico": subs[0].metricas["pico_uA"]} for am, subs in itens_subs if subs]
    pacote.adicionar_csv("tabelas/dummy_extra.csv", pd.DataFrame(linhas))


class TestNormalizacaoEDescobertaLote:
    def test_normalizar_spec_lote_aceita_dataclass_dict_e_rejeita_invalidos(self):
        spec_dc = L.TecnicaLote(
            id="demo_dc",
            rotulo="Demo Dataclass",
            tecnica_resultados="Demo-DC",
            extensoes=("dat", ".csv"),
            palavras_chave=("Demo", "K42"),
            saidas=(L.SaidaLote("curva", "Curva principal"),),
            saidas_padrao=("curva",),
            parametros_padrao={"fator": 2.0},
            parsear=_parsear_dummy,
            calcular=_calcular_dummy,
            gerar_saida=_figura_dummy,
            parametros_schema=(
                L.ParametroLote("fator", "Fator de escala", "float", 2.0, min_val=0.1, max_val=10.0, step=0.1),
            ),
        )
        norm_dc = L.normalizar_spec_lote(spec_dc, ordem_padrao=75.0, origem_modulo="addons.demo")
        assert norm_dc.extensoes == (".dat", ".csv")
        assert norm_dc.palavras_chave == ("demo", "k42")
        assert norm_dc.ordem == 500.0
        assert norm_dc.origem_modulo == "addons.demo"

        spec_dict = {
            "id": "demo_dict",
            "rotulo": "Demo Dict",
            "tecnica_resultados": "Demo-Dict",
            "extensoes": [".xyz"],
            "palavras_chave": ["XYZ"],
            "saidas": [{"id": "s1", "rotulo": "Saída 1"}],
            "saidas_padrao": ["s1"],
            "parametros_padrao": {"ativo": True},
            "parametros_schema": [{"chave": "ativo", "rotulo": "Ativo", "tipo": "bool", "padrao": True}],
            "parsear": _parsear_dummy,
            "calcular": _calcular_dummy,
        }
        norm_dict = L.normalizar_spec_lote(spec_dict, ordem_padrao=88.0, origem_modulo="community_addons.demo")
        assert norm_dict.id == "demo_dict"
        assert norm_dict.ordem == 88.0
        assert norm_dict.saidas[0] == L.SaidaLote("s1", "Saída 1")

        # Casos inválidos
        with pytest.raises(ValueError, match="ID"):
            L.normalizar_spec_lote({**spec_dict, "id": "ID Inválido!"})
        with pytest.raises(ValueError, match="parsear"):
            L.normalizar_spec_lote({**spec_dict, "parsear": "nao_chamavel"})
        with pytest.raises(ValueError, match="saída padrão"):
            L.normalizar_spec_lote({**spec_dict, "saidas_padrao": ["inexistente"]})
        with pytest.raises(ValueError, match="JSON"):
            L.normalizar_spec_lote({**spec_dict, "parametros_padrao": {"obj": object()}})
        with pytest.raises(ValueError, match="Tipo de parâmetro"):
            L.normalizar_spec_lote(
                {**spec_dict, "parametros_schema": [{"chave": "x", "rotulo": "X", "tipo": "desconhecido", "padrao": 1}]}
            )

    def test_fluxo_completo_plugin_sintetico_dinamico(self):
        R.limpar(tudo=True)
        try:
            mod_sint = _criar_modulo_sintetico(
                "community_addons.addon_foto_sintetico",
                ORDER=120,
                get_batch_spec=lambda: {
                    "id": "foto_sint",
                    "rotulo": "Fotocorrente Sintética",
                    "tecnica_resultados": "Foto-Sintética",
                    "extensoes": (".fcs",),
                    "palavras_chave": ("foto", "fcs"),
                    "saidas": (("curva", "Curva I×tempo"),),
                    "saidas_padrao": ("curva",),
                    "parametros_padrao": {"fator": 2.0},
                    "parametros_schema": (
                        L.ParametroLote("fator", "Fator", "float", 2.0, min_val=0.5, max_val=10.0),
                    ),
                    "parsear": _parsear_dummy,
                    "calcular": _calcular_dummy,
                    "gerar_saida": _figura_dummy,
                    "gerar_figura_grupo": _figura_grupo_dummy,
                    "exportar_zip_extra": _zip_extra_dummy,
                },
            )

            catalogo, avisos = L.descobrir_tecnicas_lote([mod_sint])
            assert avisos == []
            assert "foto_sint" in catalogo
            tec = catalogo["foto_sint"]

            # Sugestão automática de técnica e remoção dinâmica do token "foto" no nome da amostra
            assert L.sugerir_tecnica("Amostra1_foto.csv", catalogo) == "foto_sint"
            assert L.sugerir_tecnica("Amostra2.fcs", catalogo) == "foto_sint"
            assert L.sugerir_amostra("Amostra1_foto.csv", remover_tokens_tecnica=True, tecnicas=catalogo) == "Amostra1"

            csv_a = b"x,y\n0,1\n1,3\n"
            csv_b = b"x,y\n0,2\n1,5\n"
            arquivos = {"A1_foto.csv": csv_a, "A2_foto.csv": csv_b}
            linhas = [
                L.LinhaPlano(arquivo="A1_foto.csv", hash="ha1", grupo_grafico=1),
                L.LinhaPlano(arquivo="A2_foto.csv", hash="ha2", grupo_grafico=1),
            ]
            L.aplicar_sugestoes(linhas, catalogo)
            assert [(l.amostra, l.tecnica) for l in linhas] == [("A1", "foto_sint"), ("A2", "foto_sint")]
            assert L.validar_plano(linhas, catalogo) == []

            res = L.processar_lote(linhas, catalogo, lambda l: arquivos[l.arquivo], parametros={"foto_sint": {"fator": 3.0}})
            assert res.totais(linhas)["arquivos_ok"] == 2
            reg_a1 = R.obter("A1", "Foto-Sintética")
            assert reg_a1 is not None
            assert reg_a1.metricas["pico_uA"] == pytest.approx(9.0)

            cfg = _cfg_padrao()
            subs_a1 = L.calcular_grupo([linhas[0]], tec, lambda l: arquivos[l.arquivo], {"fator": 3.0})
            subs_a2 = L.calcular_grupo([linhas[1]], tec, lambda l: arquivos[l.arquivo], {"fator": 3.0})

            fig_ind = tec.gerar_saida(subs_a1[0], "curva", cfg)
            assert fig_ind is not None
            plt.close(fig_ind)

            fig_grp = L.gerar_figura_grupo_tecnica(
                tec,
                [("A1", subs_a1[0]), ("A2", subs_a2[0])],
                "curva",
                cfg,
                rotulos_custom={"A1": "Filme Puro"},
                titulo_custom="Comparativo Sintético",
            )
            assert fig_grp.axes[0].get_title() == "Comparativo Sintético"
            assert [t.get_text() for t in fig_grp.axes[0].get_legend().get_texts()] == ["Filme Puro", "A2"]
            plt.close(fig_grp)

            pacote = PE.PacoteExportacaoZip(cfg)
            tec.exportar_zip_extra(pacote, [("A1", subs_a1), ("A2", subs_a2)], cfg, {"fator": 3.0})
            zbytes = pacote.finalizar()
            with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
                assert "tabelas/dummy_extra.csv" in zf.namelist()
                df_ex = pd.read_csv(io.BytesIO(zf.read("tabelas/dummy_extra.csv")))
                assert list(df_ex["Amostra"]) == ["A1", "A2"]
        finally:
            R.limpar(tudo=True)

    def test_ativacao_e_desativacao_community_addon_no_catalogo_lote(self):
        addons_oficiais, _, community_disp, _ = app.carregar_addons_suite(
            RAIZ_PROJETO / "addons", RAIZ_PROJETO / "community_addons"
        )

        # Comunidade desligada (padrão)
        ativos_off = app.combinar_addons_ativos(addons_oficiais, [])
        desc_off = app.extrair_descritores_modulos_ativos(ativos_off)
        assert all(
            isinstance(d, tuple) and len(d) == 3 and isinstance(d[0], str) and isinstance(d[1], str) and isinstance(d[2], float)
            for d in desc_off
        )
        cat_off, avisos_off = L.descobrir_tecnicas_lote(desc_off, tecnicas_legado=LT.construir_tecnicas())
        assert avisos_off == []
        assert "egt" not in cat_off
        assert L.sugerir_tecnica("P3HT_VDS_transfer.xls", cat_off) == ""

        # Comunidade ligada para addon_egt_transferencia.py
        comm_egt = app.filtrar_community_addons_ativos(community_disp, ["addon_egt_transferencia.py"])
        assert len(comm_egt) == 1
        ativos_on = app.combinar_addons_ativos(addons_oficiais, comm_egt)
        desc_on = app.extrair_descritores_modulos_ativos(ativos_on)
        assert ("community_addons", "addon_egt_transferencia", float(egt.ORDER)) in desc_on

        cat_on, avisos_on = L.descobrir_tecnicas_lote(desc_on, tecnicas_legado=LT.construir_tecnicas())
        assert avisos_on == []
        assert "egt" in cat_on
        assert L.sugerir_tecnica("P3HT_VDS_transfer.xls", cat_on) == "egt"
        assert L.sugerir_amostra("AmostraA_egt_transfer.xls", tecnicas=cat_on) == "AmostraA"

    def test_isolamento_de_falhas_e_precedencia_oficial_vs_comunidade(self):
        mod_sem_lote = _criar_modulo_sintetico("addons.addon_sem_lote", ORDER=15)
        mod_quebrado = _criar_modulo_sintetico(
            "community_addons.addon_quebrado",
            ORDER=99,
            get_batch_spec=lambda: (_ for _ in ()).throw(RuntimeError("falha simulada")),
        )
        mod_oficial_col = _criar_modulo_sintetico(
            "addons.addon_oficial_col",
            ORDER=25,
            get_batch_spec=lambda: L.TecnicaLote(
                id="colisao",
                rotulo="Versão Oficial",
                tecnica_resultados="Oficial",
                extensoes=(".ofc",),
                palavras_chave=("ofc",),
                saidas=(L.SaidaLote("s", "S"),),
                saidas_padrao=("s",),
                parametros_padrao={},
                parsear=_parsear_dummy,
                calcular=_calcular_dummy,
            ),
        )
        mod_comm_col = _criar_modulo_sintetico(
            "community_addons.addon_comm_col",
            ORDER=5,
            get_batch_spec=lambda: L.TecnicaLote(
                id="colisao",
                rotulo="Versão Comunidade",
                tecnica_resultados="Comunidade",
                extensoes=(".cmc",),
                palavras_chave=("cmc",),
                saidas=(L.SaidaLote("s", "S"),),
                saidas_padrao=("s",),
                parametros_padrao={},
                parsear=_parsear_dummy,
                calcular=_calcular_dummy,
            ),
        )

        # Mesmo com o comunitário vindo antes na lista, o oficial tem precedência
        catalogo, avisos = L.descobrir_tecnicas_lote(
            [mod_sem_lote, mod_quebrado, mod_comm_col, mod_oficial_col]
        )
        assert list(catalogo.keys()) == ["colisao"]
        assert catalogo["colisao"].rotulo == "Versão Oficial"
        assert len(avisos) == 2
        assert any("addon_quebrado" in a for a in avisos)
        assert any("colisao" in a and "addon_comm_col" in a for a in avisos)

    def test_degradacao_segura_ao_desativar_tecnica_com_plano_ou_resultado_existente(self):
        catalogo_sem_egt = LT.construir_tecnicas()
        assert "egt" not in catalogo_sem_egt

        linhas = [
            L.LinhaPlano(arquivo="S1_egt.xls", hash="h1", amostra="S1", tecnica="egt", grupo_grafico=1, processar=True),
            L.LinhaPlano(arquivo="S2_egt.xls", hash="h2", amostra="S2", tecnica="egt", grupo_grafico=1, processar=True),
        ]
        # O editor mostra None na coluna "Técnica" inativa; a edição deve preservar o id salvo
        df_ed = L.linhas_para_editor(linhas, [False, False], catalogo_sem_egt)
        assert pd.isna(df_ed.loc[0, "Técnica"])
        df_ed.loc[0, "Amostra canônica"] = "S1_editada"
        _, alteradas = L.aplicar_edicao_editor(linhas, df_ed, catalogo_sem_egt)
        assert alteradas == 1
        assert linhas[0].tecnica == "egt"

        # A validação aponta erro claro sem levantar KeyError
        probs = L.validar_plano(linhas, catalogo_sem_egt)
        assert any(p.codigo == "tecnica_desconhecida" and "egt" in p.mensagem for p in probs)

        # Helpers da UI degradam sem KeyError
        itens_inativos = [
            L.ItemProcessado(amostra="S1", tecnica="egt", arquivos=["S1_egt.xls"], grupo_grafico=1, status=L.OK),
            L.ItemProcessado(amostra="S2", tecnica="egt", arquivos=["S2_egt.xls"], grupo_grafico=1, status=L.OK),
        ]
        assert lote_ui._saidas_do_item(itens_inativos[0], linhas, catalogo_sem_egt, {}) == []
        assert lote_ui._grupos_conjuntos_ok(itens_inativos, linhas, catalogo_sem_egt, {}) == {}
        with pytest.raises(ValueError, match="inativa"):
            lote_ui._calcular_subs_item(itens_inativos[0], linhas, catalogo_sem_egt, {}, {}, None)

    def test_plano_json_roundtrip_com_tecnica_dinamica_e_schema(self):
        plano = L.PlanoLote(
            linhas=[
                L.LinhaPlano(
                    arquivo="S1_egt.xls",
                    tamanho=1024,
                    hash="abc123",
                    amostra="S1",
                    tecnica="egt",
                    perfil_saidas=L.PERFIL_PADRAO,
                    grupo_grafico=2,
                )
            ],
            saidas_por_tecnica={"egt": ["transferencia_double_y", "auditoria_ajustes"]},
            parametros={"egt": {"tipo_canal": "p", "janela_ss": 8, "suavizar_gm": True}},
            opcoes={"prefixo": "L1_"},
        )
        restaurado = L.plano_de_json(L.plano_para_json(plano))
        assert restaurado.linhas[0].tecnica == "egt"
        assert restaurado.linhas[0].grupo_grafico == 2
        assert restaurado.saidas_por_tecnica["egt"] == ["transferencia_double_y", "auditoria_ajustes"]
        assert restaurado.parametros["egt"]["tipo_canal"] == "p"

    def test_hot_reload_core_lote_nao_quebra_get_batch_spec(self):
        spec_antes = egt.get_batch_spec()
        assert spec_antes.id == "egt"

        # Simula a limpeza de core.* feita pelo app.py durante recarga
        for nome_mod in list(sys.modules):
            if nome_mod == "core.lote" or nome_mod.startswith("core.lote."):
                sys.modules.pop(nome_mod, None)

        lote_novo = importlib.import_module("core.lote")
        try:
            spec_depois = egt.get_batch_spec()
            assert isinstance(spec_depois, lote_novo.TecnicaLote)
            norm = lote_novo.normalizar_spec_lote(spec_depois)
            assert isinstance(norm, lote_novo.TecnicaLote)
        finally:
            # Restaura referência global do módulo de lote para o restante da suíte
            globals()["L"] = lote_novo

    def test_core_nao_contem_referencias_especificas_a_egt(self):
        for arq in (RAIZ_PROJETO / "core" / "lote.py", RAIZ_PROJETO / "core" / "lote_tecnicas.py"):
            conteudo = arq.read_text(encoding="utf-8")
            assert "addon_egt_transferencia" not in conteudo
            assert "TEC_EGT" not in conteudo
            assert '"egt"' not in conteudo and "'egt'" not in conteudo

    def test_fase3_lote_tecnicas_enxuto_sem_widgets_hardcoded_e_hot_reload_oficiais(self):
        lt_src = (RAIZ_PROJETO / "core" / "lote_tecnicas.py").read_text(encoding="utf-8")
        assert "_simbolo_addon" not in lt_src
        assert "FIGURAS_GRUPO_POR_TECNICA" not in lt_src

        lote_src = (RAIZ_PROJETO / "addons" / "addon_lote_amostras.py").read_text(encoding="utf-8")
        assert "WIDGETS_TECNICA" not in lote_src
        assert "from core import eis_core" not in lote_src

        cat = LT.construir_tecnicas()
        assert set(cat.keys()) == {"iv", "it", "eis", "eis_eec", "zview", "uvvis", "impedancia_solartron"}
        assert "egt" not in cat
        for tid, tec in cat.items():
            assert tec.parametros_schema, f"Técnica oficial '{tid}' deve declarar parametros_schema"

        # Hot-reload de core.lote não quebra nenhum dos 7 add-ons oficiais
        for nome_mod in list(sys.modules):
            if nome_mod == "core.lote" or nome_mod.startswith("core.lote."):
                sys.modules.pop(nome_mod, None)
        lote_novo = importlib.import_module("core.lote")
        try:
            for tid, tec in cat.items():
                mod = importlib.import_module(f"addons.{getattr(LT, 'ADDON_IMPEDANCIA') if tid == 'impedancia_solartron' else tec.origem_modulo.split('.')[-1]}")
                spec = mod.get_batch_spec()
                assert isinstance(spec, lote_novo.TecnicaLote)
                assert isinstance(lote_novo.normalizar_spec_lote(spec), lote_novo.TecnicaLote)
        finally:
            globals()["L"] = lote_novo

    def test_uvvis_lote_retrocompatibilidade_espessura_nm_sem_usar_espessura(self):
        import numpy as np

        cat = LT.construir_tecnicas()
        tec_uv = cat["uvvis"]
        assert tec_uv.parametros_padrao["espessura_nm"] is None
        assert tec_uv.parametros_padrao["usar_espessura"] is None

        wl = np.linspace(380.0, 820.0, 90)
        ab = np.exp(-0.5 * ((wl - 555.0) / 45.0) ** 2)
        csv_uv = "\n".join(["wl,abs"] + [f"{w:.2f},{a:.6f}" for w, a in zip(wl, ab)]).encode("utf-8")
        linhas = [L.LinhaPlano(arquivo="S1_uv.csv", hash="huv1", amostra="S1", tecnica="uvvis")]

        subs_legado = L.calcular_grupo(
            linhas, tec_uv, lambda _: csv_uv, {"espessura_nm": 120.0}
        )
        assert subs_legado[0].meta["espessura_nm"] == pytest.approx(120.0)

        subs_desligado = L.calcular_grupo(
            linhas, tec_uv, lambda _: csv_uv, {"usar_espessura": False, "espessura_nm": 120.0}
        )
        assert subs_desligado[0].meta["espessura_nm"] is None
