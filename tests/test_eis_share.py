# -*- coding: utf-8 -*-
"""
tests/test_eis_share.py
Testes unitários do compartilhamento opcional de espectros entre os 4 add-ons de impedância
(`core/eis_share.py` + integração com Aba 3, ZView, EIS Quantitativo e Impedância Solartron).
"""

from __future__ import annotations

import ast
import importlib
import inspect
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from core import eis_share as ES  # noqa: E402


def _df_eis_exemplo(fator: float = 1.0) -> pd.DataFrame:
    freqs = np.logspace(5, 1, 10)
    return pd.DataFrame(
        {
            "Freq": freqs,
            "Z_real": np.full_like(freqs, 100.0 * fator),
            "Z_imag": np.full_like(freqs, -40.0 * fator),
            "minus_Z_imag": np.full_like(freqs, 40.0 * fator),
        }
    )


def _eh_nativo_cache_safe(obj: Any) -> bool:
    tipos = (type(None), bool, int, float, str, bytes, bytearray, np.number, np.ndarray, pd.DataFrame)
    if isinstance(obj, tipos):
        return True
    if isinstance(obj, dict):
        return all(_eh_nativo_cache_safe(k) and _eh_nativo_cache_safe(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return all(_eh_nativo_cache_safe(v) for v in obj)
    return False


class TestEisShareCamada1:
    def test_publicar_listar_obter_entre_4_addons_e_copia_defensiva(self):
        estado: Dict[str, Any] = {}

        itens_a3 = [
            ES.normalizar_item_compartilhado(
                "S1_seco.z",
                conteudo_bytes=b"Freq,Z',Z''\n100,10,-2\n10,20,-5\n",
                df=_df_eis_exemplo(1.0),
                nome_canonico="S1_seco",
                rotulo="S1 (Seco)",
                cor="#11aa22",
            ),
            ES.normalizar_item_compartilhado(
                "S1_umido.z",
                conteudo_bytes=b"Freq,Z',Z''\n100,12,-3\n10,25,-6\n",
                df=_df_eis_exemplo(1.5),
                nome_canonico="S1_umido",
                rotulo="S1_umido",
                cor="#ff0099",
            ),
        ]
        v1 = ES.publicar_espectros_eis("eis_solartron", "📈 Gráficos EIS", itens_a3, estado=estado)
        assert v1 == 1
        assert _eh_nativo_cache_safe(estado[ES.CHAVE_POOL_EIS])

        # Publicação idêntica não incrementa versão
        assert ES.publicar_espectros_eis("eis_solartron", "📈 Gráficos EIS", itens_a3, estado=estado) == 1

        # Publicação em outros add-ons (incluindo item sem bytes vindo de simulação)
        item_zview = ES.normalizar_item_compartilhado(
            "zv_amostra.z",
            df=_df_eis_exemplo(2.0),
            nome_canonico="zv_amostra",
        )
        ES.publicar_espectros_eis("zview_preditor", "🧠 Preditor ZView", [item_zview], estado=estado)

        # Auto-exclusão da própria origem (previne loop circular)
        disp_a3 = ES.listar_origens_eis_disponiveis("eis_solartron", estado=estado, exigir_bytes=False)
        assert [d["origem_id"] for d in disp_a3] == ["zview_preditor"]

        # exigir_bytes=True filtra origens sem payload de bytes para re-parse
        disp_imp_bytes = ES.listar_origens_eis_disponiveis("impedancia_solartron", estado=estado, exigir_bytes=True)
        assert [d["origem_id"] for d in disp_imp_bytes] == ["eis_solartron"]

        # Cópia defensiva de DataFrame + adaptadores efêmeros com .name e .getvalue()
        pac = ES.obter_espectros_compartilhados("eis_solartron", estado=estado)
        assert pac is not None and pac["versao"] == 1
        pac["itens"][0]["df"].iloc[0, 1] = -999.0
        pac_novo = ES.obter_espectros_compartilhados("eis_solartron", estado=estado)
        assert pac_novo["itens"][0]["df"].iloc[0, 1] > 0.0

        efemeros = ES.arquivos_efemeros_do_pacote(pac_novo)
        assert len(efemeros) == 2
        assert efemeros[0][0].name == "S1_seco.z"
        assert b"Freq,Z',Z''" in efemeros[0][0].getvalue()

    def test_publicacao_limpa_pool_ao_remover_ou_desativar_todos_os_itens(self):
        estado: Dict[str, Any] = {}
        item = ES.normalizar_item_compartilhado("a.csv", conteudo_bytes=b"f,z',z''\n1,2,3\n", df=_df_eis_exemplo())
        ES.publicar_espectros_eis("eis_quantitativo", "🔬 EIS Quantitativo", [item], estado=estado)
        assert ES.obter_espectros_compartilhados("eis_quantitativo", estado=estado) is not None

        # Desativou todas ou limpou arquivos -> pool remove entrada
        v_vazio = ES.publicar_espectros_eis("eis_quantitativo", "🔬 EIS Quantitativo", [], estado=estado)
        assert v_vazio == 2
        assert ES.obter_espectros_compartilhados("eis_quantitativo", estado=estado) is None
        assert ES.CHAVE_POOL_EIS not in estado

    def test_sincronia_preserva_nomes_canonicos_e_poda_revisoes_antigas(self):
        estado: Dict[str, Any] = {
            "imp_series_ser_lbl_deadbeef_0": "Lixo antigo",
        }
        itens_origem = [
            {"nome_arquivo": "b.z", "nome_canonico": "B_raw", "rotulo": "Filme Úmido", "cor": "#00AAFF"},
            {"nome_arquivo": "a.z", "nome_canonico": "A_raw", "rotulo": "A_raw", "cor": "#FF3300"},
        ]
        # Nomes canônicos no destino são distintos (ex.: A · Padrão, B · Padrão) e não devem ser mutados
        nomes_dest = ["A · Padrão", "B · Padrão"]
        ordem, rotulos, cores = ES.montar_sincronia_estilo_series(
            itens_origem,
            nomes_dest,
            ("#111111", "#222222"),
        )
        assert ordem == ["A · Padrão", "B · Padrão"]
        assert cores["A · Padrão"] == "#00AAFF"
        assert cores["B · Padrão"] == "#FF3300"

        # Com match canônico invertido, segue ordem da origem preservando nomes canônicos intactos
        itens_ord_invertida = [
            {"nome_arquivo": "b.z", "nome_canonico": "B · Padrão", "rotulo": "B Custom", "cor": "#00AAFF"},
            {"nome_arquivo": "a.z", "nome_canonico": "A · Padrão", "rotulo": "A · Padrão", "cor": "#FF3300"},
        ]
        aplicou_1 = ES.aplicar_sincronia_series_se_necessario(
            "imp_series",
            "imp_link",
            "eis_solartron",
            1,
            itens_ord_invertida,
            nomes_dest,
            {},
            forcar=False,
            estado=estado,
        )
        assert aplicou_1 is True
        assert estado["imp_series_series_ordem"] == ["B · Padrão", "A · Padrão"]
        assert estado["imp_series_series_rotulos"] == {"B · Padrão": "B Custom"}
        assert estado["imp_series_series_cores"] == {"B · Padrão": "#00AAFF", "A · Padrão": "#FF3300"}
        assert estado["imp_series_series_rev"] == 1
        assert "imp_series_ser_lbl_deadbeef_0" not in estado

        # Mesma versão sem forcar=True preserva ajuste manual local do destino
        estado["imp_series_series_rotulos"]["A · Padrão"] = "Editado Local"
        aplicou_2 = ES.aplicar_sincronia_series_se_necessario(
            "imp_series",
            "imp_link",
            "eis_solartron",
            1,
            itens_ord_invertida,
            nomes_dest,
            {},
            forcar=False,
            estado=estado,
        )
        assert aplicou_2 is False
        assert estado["imp_series_series_rotulos"]["A · Padrão"] == "Editado Local"

        # forcar=True reaplica exatamente o estilo da origem e incrementa rev
        aplicou_3 = ES.aplicar_sincronia_series_se_necessario(
            "imp_series",
            "imp_link",
            "eis_solartron",
            1,
            itens_ord_invertida,
            nomes_dest,
            {},
            forcar=True,
            estado=estado,
        )
        assert aplicou_3 is True
        assert estado["imp_series_series_rev"] == 2
        assert "A · Padrão" not in estado["imp_series_series_rotulos"]


class TestEisShareUISemRerun:
    def test_render_seletor_vinculo_vincular_sincronizar_desvincular_e_autolimpar(self, monkeypatch):
        estado: Dict[str, Any] = {}
        botoes: Dict[str, Any] = {}
        infos: List[str] = []

        class _Slot:
            def selectbox(self, label, options=(), index=0, key=None, **kw):
                if key not in estado and options:
                    estado[key] = options[index]
                return estado.get(key)

            def button(self, label, key=None, **kw):
                botoes[key] = (kw.get("on_click"), kw.get("args", ()))
                return bool(estado.get(f"_click_{key}", False))

        monkeypatch.setattr(ES.st, "expander", lambda *a, **kw: nullcontext())
        monkeypatch.setattr(ES.st, "columns", lambda spec: tuple(_Slot() for _ in spec))
        monkeypatch.setattr(ES.st, "info", lambda msg: infos.append(str(msg)))

        # Sem origens disponíveis -> retorna (None, False) sem abrir UI
        pac0, sync0 = ES.render_seletor_vinculo_eis(
            "impedancia_solartron",
            "imp_link",
            tem_upload_proprio=False,
            estado=estado,
        )
        assert pac0 is None and sync0 is False

        # Origem publica 1 espectro ativo
        ES.publicar_espectros_eis(
            "eis_solartron",
            "📈 Gráficos EIS",
            [ES.normalizar_item_compartilhado("a.z", conteudo_bytes=b"1,2,3\n", df=_df_eis_exemplo())],
            estado=estado,
        )
        pac1, sync1 = ES.render_seletor_vinculo_eis(
            "impedancia_solartron",
            "imp_link",
            tem_upload_proprio=False,
            estado=estado,
        )
        assert pac1 is None and sync1 is False
        cb_vinc, args_vinc = botoes["imp_link_share_btn_vinc"]
        cb_vinc(*args_vinc)
        assert estado["imp_link_share_origem"] == "eis_solartron"

        # Vinculado -> mostra indicador com origem/contagem e permite sincronizar
        infos.clear()
        estado["_click_imp_link_share_btn_sync"] = True
        pac2, sync2 = ES.render_seletor_vinculo_eis(
            "impedancia_solartron",
            "imp_link",
            tem_upload_proprio=False,
            estado=estado,
        )
        assert pac2 is not None and pac2["origem_id"] == "eis_solartron"
        assert sync2 is True
        assert any("Gráficos EIS" in m and "1" in m for m in infos)

        # Desvincular limpa chaves e chama callback de limpeza
        limpeza_chamada = []
        estado["_click_imp_link_share_btn_sync"] = False
        ES.render_seletor_vinculo_eis(
            "impedancia_solartron",
            "imp_link",
            tem_upload_proprio=True,
            on_desvincular=lambda: limpeza_chamada.append("limpou"),
            estado=estado,
        )
        cb_desv, args_desv = botoes["imp_link_share_btn_desv"]
        cb_desv(*args_desv)
        assert limpeza_chamada == ["limpou"]
        assert not any(k.startswith("imp_link_share_") for k in estado)

        # Se origem esvaziar enquanto vinculado -> auto-desvincula e limpa sem erro
        estado["imp_link_share_origem"] = "eis_solartron"
        ES.publicar_espectros_eis("eis_solartron", "📈 Gráficos EIS", [], estado=estado)
        limpeza_auto = []
        infos.clear()
        pac3, sync3 = ES.render_seletor_vinculo_eis(
            "impedancia_solartron",
            "imp_link",
            tem_upload_proprio=False,
            on_desvincular=lambda: limpeza_auto.append("auto"),
            estado=estado,
        )
        assert pac3 is None and sync3 is False
        assert limpeza_auto == ["auto"]
        assert not any(k.startswith("imp_link_share_") for k in estado)
        assert any("automaticamente" in m for m in infos)


class TestAstCamada1ESemRerun:
    def test_camada1_eis_share_e_batch_specs_livres_de_st_e_sem_st_rerun(self):
        camada1_share = (
            ES._digest_df_simples,
            ES.normalizar_item_compartilhado,
            ES.assinatura_itens_compartilhados,
            ES.publicar_espectros_eis,
            ES.listar_origens_eis_disponiveis,
            ES.obter_espectros_compartilhados,
            ES.montar_sincronia_estilo_series,
            ES.limpar_vinculo_eis,
            ES.aplicar_sincronia_series_se_necessario,
            ES.arquivos_efemeros_do_pacote,
        )
        for fn in camada1_share:
            tree = ast.parse(inspect.getsource(fn))
            hits = [
                n.attr
                for n in ast.walk(tree)
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st"
            ]
            assert hits == [], f"core.eis_share.{fn.__name__} referenciou st.*: {hits}"

        arquivos_sem_rerun = (
            RAIZ_PROJETO / "core" / "eis_share.py",
            RAIZ_PROJETO / "addons" / "addon_eis_solartron.py",
            RAIZ_PROJETO / "addons" / "addon_impedancia_solartron.py",
            RAIZ_PROJETO / "addons" / "addon_eis_quantitativo.py",
            RAIZ_PROJETO / "addons" / "addon_zview_preditor.py",
        )
        for caminho in arquivos_sem_rerun:
            tree = ast.parse(caminho.read_text(encoding="utf-8"), filename=str(caminho))
            for node in ast.walk(tree):
                assert not (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "st"
                    and node.attr == "rerun"
                ), f"{caminho.name} não deve chamar st.rerun()"

        for mod_nome in (
            "addons.addon_eis_solartron",
            "addons.addon_impedancia_solartron",
            "addons.addon_eis_quantitativo",
            "addons.addon_zview_preditor",
        ):
            mod = importlib.import_module(mod_nome)
            spec = mod.get_batch_spec()
            for fn in (
                mod.get_batch_spec,
                spec.parsear,
                spec.calcular,
                spec.gerar_saida,
                spec.gerar_figura_grupo,
                spec.preparar_subs_exibicao,
                spec.exportar_zip_extra,
            ):
                if not callable(fn):
                    continue
                tree = ast.parse(inspect.getsource(fn))
                hits = [
                    n.attr
                    for n in ast.walk(tree)
                    if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st"
                ]
                assert hits == [], f"{mod_nome}.{fn.__name__} referenciou st.*: {hits}"
