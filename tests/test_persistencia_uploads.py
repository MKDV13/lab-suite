# -*- coding: utf-8 -*-
"""
tests/test_persistencia_uploads.py
Testes determinísticos da Etapa 1 de persistência de arquivos e espelho de `modo_trabalho`:
  1. Importação e execução 100% headless de `core.upload_store` (`sys.modules["streamlit"] = None`).
  2. Armazenamento exclusivo de tipos primitivos (`dict`, `list`, `str`, `bytes`, `int`, `bool`) e
     compatibilidade de `ArquivoEmMemoria` com `.name`, `.getvalue()`, `.read()`, `.seek(0)`, `.size` e `.file_id`
     (inclusive `_ident_upload` do add-on de lote).
  3. Ciclo completo de troca de aba vs. remoção manual no `×` na mesma aba vs. botão "Limpar arquivos" (`rev` -> `_r1`).
  4. Teto de memória por slot e global da sessão (`excedeu_limite=True`).
  5. Integração ponta a ponta com `core.ui` (`uploader_arquivos` / `painel_entrada`) e preservação de `modo_trabalho`
     nos 3 add-ons bimodais (`addon_iv_dc`, `addon_it_transiente`, `addon_egt_transferencia`).
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from core import parsers as P  # noqa: E402
from core import ui as UI  # noqa: E402
from core import upload_store as US  # noqa: E402
from addons import addon_eis_solartron as A_EIS  # noqa: E402
from addons import addon_it_transiente as A_IT  # noqa: E402
from addons import addon_iv_dc as A_IV  # noqa: E402
from addons import addon_lote_amostras as A_LOTE  # noqa: E402
from community_addons import addon_egt_transferencia as A_EGT  # noqa: E402


def _somente_primitivos(obj: Any) -> bool:
    """Verifica recursivamente se `obj` contém apenas tipos primitivos permitidos pela Regra 4 de AGENTS.md."""
    if obj is None or isinstance(obj, (str, bytes, int, float, bool)):
        return True
    if isinstance(obj, list):
        return all(_somente_primitivos(x) for x in obj)
    if isinstance(obj, dict):
        return all(isinstance(k, str) and _somente_primitivos(v) for k, v in obj.items())
    return False


def _cfg_plot_minimo() -> Dict[str, Any]:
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
        "spine_lw": 1.1,
        "fig_w": 6.4,
        "fig_h": 4.6,
        "export_dpi": 150,
        "export_fmt": "PNG",
        "transparent_bg": False,
        "csv_br": False,
    }


def _instalar_mocks_ui_basicos(
    monkeypatch,
    store: Dict[str, Any],
    *,
    fila_uploads: List[Any],
    avisos: List[str],
    captions: List[str],
    botoes: List[Dict[str, Any]],
) -> None:
    """Configura mocks determinísticos de `st` para `core.ui`, `core.parsers` e módulos chamadores."""

    class _Col:
        def caption(self, txt: str, **kw) -> None:
            captions.append(str(txt))

        def button(self, label: str, **kw) -> bool:
            botoes.append({"label": label, "key": kw.get("key"), "on_click": kw.get("on_click")})
            return False

        def selectbox(self, *a, **kw):
            opts = list(kw.get("options", a[1] if len(a) > 1 else []))
            idx = int(kw.get("index", 0) or 0)
            k = kw.get("key")
            if k and k in store:
                return store[k]
            val = opts[idx] if opts else None
            if k:
                store[k] = val
            return val

        def text_input(self, *a, **kw):
            k = kw.get("key")
            if k and k in store:
                return store[k]
            val = kw.get("value", a[1] if len(a) > 1 else "")
            if k:
                store[k] = val
            return val

        def number_input(self, *a, **kw):
            k = kw.get("key")
            if k and k in store:
                return store[k]
            val = kw.get("value", a[3] if len(a) > 3 else 0)
            if k:
                store[k] = val
            return val

        def __getattr__(self, name):
            def _fn(*a, **kw):
                k = kw.get("key")
                if k and k in store:
                    return store[k]
                val = kw.get("value", False)
                if k:
                    store[k] = val
                return val

            return _fn

    def _fake_columns(spec):
        n = spec if isinstance(spec, int) else len(spec)
        return tuple(_Col() for _ in range(n))

    def _fake_file_uploader(*a, **kw):
        k = kw.get("key")
        res = fila_uploads.pop(0) if fila_uploads else ([] if kw.get("accept_multiple_files") else None)
        if k:
            store[k] = res
        return res

    def _fake_radio(*a, **kw):
        opts = list(kw.get("options", a[1] if len(a) > 1 else []))
        k = kw.get("key")
        if k and k in store and store[k] in opts:
            return store[k]
        idx = int(kw.get("index", 0) or 0)
        val = opts[idx] if opts else None
        if k:
            store[k] = val
        return val

    for st_obj in (UI.st, P._obter_streamlit(), A_EIS.st, A_IV.st, A_IT.st, A_EGT.st):
        if st_obj is None:
            continue
        monkeypatch.setattr(st_obj, "session_state", store, raising=False)
        monkeypatch.setattr(st_obj, "file_uploader", _fake_file_uploader, raising=False)
        monkeypatch.setattr(st_obj, "columns", _fake_columns, raising=False)
        monkeypatch.setattr(st_obj, "expander", lambda *a, **kw: nullcontext(), raising=False)
        monkeypatch.setattr(st_obj, "container", lambda *a, **kw: nullcontext(), raising=False)
        monkeypatch.setattr(st_obj, "warning", lambda msg, **kw: avisos.append(str(msg)), raising=False)
        monkeypatch.setattr(st_obj, "caption", lambda msg, **kw: captions.append(str(msg)), raising=False)
        monkeypatch.setattr(st_obj, "info", lambda *a, **kw: None, raising=False)
        monkeypatch.setattr(st_obj, "markdown", lambda *a, **kw: None, raising=False)
        monkeypatch.setattr(st_obj, "empty", lambda *a, **kw: _Col(), raising=False)
        monkeypatch.setattr(st_obj, "radio", _fake_radio, raising=False)
        monkeypatch.setattr(st_obj, "subheader", lambda *a, **kw: None, raising=False)


class TestUploadStorePuroHeadless:
    def test_import_e_uso_headless_sem_streamlit(self):
        codigo = r"""
import sys
sys.modules["streamlit"] = None

from core.upload_store import ArquivoEmMemoria, resolver_uploads_slot, CHAVE_STORE_UPLOADS

estado = {}
up = ArquivoEmMemoria(b"Freq,Z\n1,10\n", "teste.csv")
res1 = resolver_uploads_slot(estado, "uv_uploader", [up], estava_montado=False, multiplos=True)
assert len(res1.arquivos) == 1
assert res1.restaurados is False
assert CHAVE_STORE_UPLOADS in estado

estado.pop("uv_uploader", None)
res2 = resolver_uploads_slot(estado, "uv_uploader", [], estava_montado=False, multiplos=True)
assert res2.restaurados is True
assert len(res2.arquivos) == 1
assert isinstance(res2.arquivos[0], ArquivoEmMemoria)
assert res2.arquivos[0].getvalue() == b"Freq,Z\n1,10\n"
assert sys.modules.get("streamlit") is None
"""
        proc = subprocess.run(
            [sys.executable, "-c", codigo],
            cwd=str(RAIZ_PROJETO),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Falha headless em core.upload_store:\n{proc.stderr}"

    def test_ciclo_troca_aba_guarda_apenas_primitivos_e_compatibilidade_lote(self):
        estado: Dict[str, Any] = {}
        raw_a = b"V\tI\n0.0\t1e-6\n"
        raw_b = b"V\tI\n1.0\t2e-6\n"
        up_a = SimpleNamespace(name="Amostra_A.dat", getvalue=lambda: raw_a)
        up_b = SimpleNamespace(name="Amostra_B.dat", getvalue=lambda: raw_b)

        # 1) Upload inicial
        res1 = US.resolver_uploads_slot(
            estado,
            "lote_uploader",
            [up_a, up_b],
            estava_montado=True,
            multiplos=True,
        )
        assert res1.restaurados is False
        assert res1.excedeu_limite is False
        assert len(res1.arquivos) == 2

        # Store contém exclusivamente primitivos e zero instâncias de ArquivoEmMemoria
        store_raw = estado[US.CHAVE_STORE_UPLOADS]
        assert _somente_primitivos(store_raw) is True
        assert not isinstance(store_raw["lote_uploader"]["itens"][0], US.ArquivoEmMemoria)

        # 2) Simula GC do Streamlit ao trocar para outra aba e retornar com uploader vazio
        estado.pop("lote_uploader", None)
        res2 = US.resolver_uploads_slot(
            estado,
            "lote_uploader",
            [],
            estava_montado=False,
            multiplos=True,
        )
        assert res2.restaurados is True
        assert len(res2.arquivos) == 2

        arq0 = res2.arquivos[0]
        assert isinstance(arq0, US.ArquivoEmMemoria)
        assert arq0.name == "Amostra_A.dat"
        assert arq0.getvalue() == raw_a
        assert arq0.read() == raw_a
        arq0.seek(0)
        assert arq0.read() == raw_a
        assert arq0.size == len(raw_a)
        assert arq0.file_id == hashlib.sha1(raw_a).hexdigest()[:16]
        assert A_LOTE._ident_upload(arq0) == (
            f"Amostra_A.dat|{len(raw_a)}|{hashlib.sha1(raw_a).hexdigest()[:16]}"
        )

        # 3) Interação em outro widget na mesma aba mantém restaurados ativos
        res3 = US.resolver_uploads_slot(
            estado,
            "lote_uploader",
            [],
            estava_montado=True,
            multiplos=True,
        )
        assert res3.restaurados is True
        assert [a.name for a in res3.arquivos] == ["Amostra_A.dat", "Amostra_B.dat"]

        # 4) Novo upload substitui os arquivos restaurados
        up_c = SimpleNamespace(name="Amostra_C.dat", getvalue=lambda: b"V\tI\n2.0\t3e-6\n")
        res4 = US.resolver_uploads_slot(
            estado,
            "lote_uploader",
            [up_c],
            estava_montado=True,
            multiplos=True,
        )
        assert res4.restaurados is False
        assert [a.name for a in res4.arquivos] == ["Amostra_C.dat"]
        assert estado[US.CHAVE_STORE_UPLOADS]["lote_uploader"]["widget_preenchido"] is True

    def test_distingue_clique_no_x_mesma_aba_vs_retorno_de_outra_aba(self):
        estado: Dict[str, Any] = {}
        up = SimpleNamespace(name="curva.csv", getvalue=lambda: b"1,2\n")

        US.resolver_uploads_slot(estado, "uv_uploader", [up], estava_montado=True, multiplos=True)

        # Usuário permanece na aba (estava_montado=True) e clica no '×' do file_uploader -> enviado=[]
        res_x = US.resolver_uploads_slot(estado, "uv_uploader", [], estava_montado=True, multiplos=True)
        assert res_x.arquivos == []
        assert res_x.restaurados is False
        assert estado[US.CHAVE_STORE_UPLOADS]["uv_uploader"]["itens"] == []

        # Se sair e voltar depois de clicar no '×', não ressuscita arquivo removido
        res_ret = US.resolver_uploads_slot(estado, "uv_uploader", [], estava_montado=False, multiplos=True)
        assert res_ret.arquivos == []
        assert res_ret.restaurados is False

    def test_limpar_uploads_slot_incrementa_rev_e_gera_nova_key_widget(self):
        estado: Dict[str, Any] = {}
        up = SimpleNamespace(name="e1.z", getvalue=lambda: b"Freq,Z',Z''\n1,10,-2\n")
        US.resolver_uploads_slot(estado, "zv_uploader", up, estava_montado=True, multiplos=False)

        assert US.chave_widget_uploader("zv_uploader", 0) == "zv_uploader"
        nova_rev = US.limpar_uploads_slot(estado, "zv_uploader", incrementar_rev=True)
        assert nova_rev == 1
        assert US.chave_widget_uploader("zv_uploader", nova_rev) == "zv_uploader_r1"
        assert US.obter_uploads_slot(estado, "zv_uploader") == []

        res_apos = US.resolver_uploads_slot(estado, "zv_uploader", None, estava_montado=False, multiplos=False)
        assert res_apos.arquivos == []
        assert res_apos.rev == 1
        assert res_apos.key_widget == "zv_uploader_r1"

    def test_limites_de_memoria_por_slot_e_global(self):
        estado: Dict[str, Any] = {}
        pequeno = SimpleNamespace(name="ok.dat", getvalue=lambda: b"a" * 60)
        grande = SimpleNamespace(name="grande.dat", getvalue=lambda: b"b" * 120)

        # Salva primeiro um upload válido pequeno no slot1
        res_ok = US.resolver_uploads_slot(
            estado,
            "slot1",
            [pequeno],
            estava_montado=True,
            multiplos=True,
            limite_slot_bytes=100,
            limite_sessao_bytes=150,
        )
        assert res_ok.excedeu_limite is False
        assert US.total_bytes_sessao(estado) == 60

        # Novo upload no slot1 excede limite_slot_bytes=100 -> retorna arquivo agora, não persiste e limpa item antigo
        res_slot_full = US.resolver_uploads_slot(
            estado,
            "slot1",
            [grande],
            estava_montado=True,
            multiplos=True,
            limite_slot_bytes=100,
            limite_sessao_bytes=150,
        )
        assert res_slot_full.excedeu_limite is True
        assert [a.name for a in res_slot_full.arquivos] == ["grande.dat"]
        assert US.obter_uploads_slot(estado, "slot1") == []

        # Recarrega slot1 com 90 bytes válidos e depois tenta slot2 com 80 bytes -> excede limite global 150
        US.resolver_uploads_slot(
            estado,
            "slot1",
            [SimpleNamespace(name="s1.dat", getvalue=lambda: b"x" * 90)],
            estava_montado=True,
            multiplos=True,
            limite_slot_bytes=100,
            limite_sessao_bytes=150,
        )
        res_global_full = US.resolver_uploads_slot(
            estado,
            "slot2",
            [SimpleNamespace(name="s2.dat", getvalue=lambda: b"y" * 80)],
            estava_montado=True,
            multiplos=True,
            limite_slot_bytes=100,
            limite_sessao_bytes=150,
        )
        assert res_global_full.excedeu_limite is True
        assert [a.name for a in res_global_full.arquivos] == ["s2.dat"]
        assert len(US.obter_uploads_slot(estado, "slot1")) == 1
        assert US.obter_uploads_slot(estado, "slot2") == []


class TestIntegracaoCoreUIEAddons:
    def test_uploader_arquivos_e_painel_entrada_restauram_e_limpam_via_callback(self, monkeypatch):
        store: Dict[str, Any] = {}
        avisos: List[str] = []
        captions: List[str] = []
        botoes: List[Dict[str, Any]] = []
        arq_up = SimpleNamespace(name="eis_teste.z", getvalue=lambda: b"Freq,Z',Z''\n10,100,-20\n")
        # 1a execução: usuário envia arquivo; 2a: volta de outra aba ([] no uploader); 3a: após botão Limpar ([])
        fila_uploads = [[arq_up], [], []]
        _instalar_mocks_ui_basicos(
            monkeypatch,
            store,
            fila_uploads=fila_uploads,
            avisos=avisos,
            captions=captions,
            botoes=botoes,
        )

        # Execução 1: upload direto em uploader_arquivos (padrão migrado de addon_eis_solartron)
        l1 = UI.uploader_arquivos("eis", "EIS", multiplos=True, key_uploader="eis_uploader_multi")
        assert [a.name for a in l1] == ["eis_teste.z"]
        assert "eis_uploader_multi" in store

        # Simula troca de aba (Streamlit remove a key do widget) e retorno à aba
        store.pop("eis_uploader_multi", None)
        entrada2 = UI.painel_entrada(
            "eis",
            "EIS",
            multiplos=True,
            mostrar_override=False,
            key_uploader="eis_uploader_multi",
        )
        assert [a.name for a in entrada2.arquivos] == ["eis_teste.z"]
        assert any("arquivo(s) mantido(s) na sessão" in c and "eis_teste.z" in c for c in captions)
        assert len(botoes) == 1 and "Limpar arquivos" in botoes[0]["label"]

        # Dispara callback do botão Limpar
        botoes[0]["on_click"]()
        assert US.obter_revisao_slot(store, "eis_uploader_multi") == 1

        # Execução 3: key passa a ser _r1 e lista volta vazia
        l3 = UI.uploader_arquivos("eis", "EIS", multiplos=True, key_uploader="eis_uploader_multi")
        assert l3 == []
        assert "eis_uploader_multi_r1" in store
        assert avisos == []

    def test_aviso_excesso_limite_em_uploader_arquivos(self, monkeypatch):
        store: Dict[str, Any] = {}
        avisos: List[str] = []
        captions: List[str] = []
        botoes: List[Dict[str, Any]] = []
        arq_big = SimpleNamespace(name="gigante.csv", getvalue=lambda: b"0123456789" * 20)
        _instalar_mocks_ui_basicos(
            monkeypatch,
            store,
            fila_uploads=[[arq_big], []],
            avisos=avisos,
            captions=captions,
            botoes=botoes,
        )
        monkeypatch.setattr(UI, "LIMITE_BYTES_SLOT", 50)
        monkeypatch.setattr(
            UI,
            "resolver_uploads_slot",
            lambda estado, sid, env, **kw: US.resolver_uploads_slot(
                estado,
                sid,
                env,
                limite_slot_bytes=50,
                **kw,
            ),
        )

        arqs = UI.uploader_arquivos("uv", "UV", multiplos=True, key_uploader="uv_uploader")
        assert [a.name for a in arqs] == ["gigante.csv"]
        assert len(avisos) == 1 and "não serão mantidos ao trocar de aba" in avisos[0]

        # Saiu e voltou: arquivo grande não foi mantido
        store.pop("uv_uploader", None)
        arqs_ret = UI.uploader_arquivos("uv", "UV", multiplos=True, key_uploader="uv_uploader")
        assert arqs_ret == []

    def test_addon_eis_solartron_usa_uploader_arquivos_e_persiste_entre_abas(self, monkeypatch):
        store: Dict[str, Any] = {}
        avisos: List[str] = []
        captions: List[str] = []
        botoes: List[Dict[str, Any]] = []
        _instalar_mocks_ui_basicos(
            monkeypatch,
            store,
            fila_uploads=[[], []],
            avisos=avisos,
            captions=captions,
            botoes=botoes,
        )
        # Primeiro upload via store simulando execução anterior em addon_eis_solartron
        raw_eis = b"Freq(Hz)\tZ'(Ohm)\tZ''(Ohm)\n1000\t10\t-5\n100\t20\t-15\n"
        US.salvar_uploads_slot(
            store,
            "eis_uploader_multi",
            [SimpleNamespace(name="esp_persist.txt", getvalue=lambda: raw_eis)],
        )
        store.pop("eis_uploader_multi", None)

        capturado: Dict[str, Any] = {}
        orig_uploader = A_EIS.uploader_arquivos

        def _spy_uploader(*a, **kw):
            res = orig_uploader(*a, **kw)
            capturado["arquivos"] = [x.name for x in res]
            return []  # interrompe renderização logo após validação do upload restaurado

        monkeypatch.setattr(A_EIS, "uploader_arquivos", _spy_uploader)
        monkeypatch.setattr(A_EIS.st, "session_state", store, raising=False)
        monkeypatch.setattr(A_EIS.st, "subheader", lambda *a, **kw: None, raising=False)
        monkeypatch.setattr(A_EIS.st, "expander", lambda *a, **kw: nullcontext(), raising=False)
        monkeypatch.setattr(A_EIS, "render_seletor_vinculo_eis", lambda *a, **kw: (None, False))
        monkeypatch.setattr(A_EIS, "render_painel_override_parser", lambda *a, **kw: (P.OpcoesParser(), None))
        monkeypatch.setattr(A_EIS, "_podar_estado_curvas_eis", lambda *a, **kw: 0)
        monkeypatch.setattr(A_EIS, "_registrar_resultados_eis", lambda *a, **kw: None)
        monkeypatch.setattr(A_EIS, "_publicar_para_aba4", lambda *a, **kw: None)
        monkeypatch.setattr(A_EIS, "publicar_espectros_eis_ui", lambda *a, **kw: None)

        A_EIS.render(_cfg_plot_minimo())
        assert capturado["arquivos"] == ["esp_persist.txt"]

    def test_preservacao_modo_trabalho_nos_tres_addons_bimodais(self, monkeypatch):
        cfg = _cfg_plot_minimo()
        coletor = SimpleNamespace(adicionar=lambda *a, **kw: None)

        # --- 1) addon_iv_dc ---
        store_iv: Dict[str, Any] = {"iv_modo_trabalho": A_IV._MODO_OPV}
        avisos: List[str] = []
        captions: List[str] = []
        botoes: List[Dict[str, Any]] = []
        _instalar_mocks_ui_basicos(
            monkeypatch,
            store_iv,
            fila_uploads=[[SimpleNamespace(name="opv.dat", getvalue=lambda: b"V\tI\n0\t1e-4\n")], []],
            avisos=avisos,
            captions=captions,
            botoes=botoes,
        )
        monkeypatch.setattr(A_IV, "cabecalho_secao", lambda *a, **kw: None)
        monkeypatch.setattr(A_IV, "msg_sem_dados", lambda *a, **kw: None)
        monkeypatch.setattr(A_IV, "ler_arquivo_iv_universal", lambda *a, **kw: (_ for _ in ()).throw(ValueError("stop_after_upload")))
        monkeypatch.setattr(A_IV, "msg_erro_leitura", lambda *a, **kw: None)

        A_IV._render_corpo(cfg, coletor)
        assert store_iv["iv_modo_salvo"] == A_IV._MODO_OPV

        # Simula troca de aba (GC das chaves de widget) e retorno
        store_iv.pop("iv_modo_trabalho", None)
        store_iv.pop("iv_uploader", None)
        capt_iv: Dict[str, Any] = {}
        orig_painel_iv = A_IV.painel_entrada

        def _spy_iv(*a, **kw):
            ent = orig_painel_iv(*a, **kw)
            capt_iv["nomes"] = ent.nomes
            return SimpleNamespace(vazia=True, arquivos=[], opcoes=ent.opcoes, slot_diag=None)

        monkeypatch.setattr(A_IV, "painel_entrada", _spy_iv)
        A_IV._render_corpo(cfg, coletor)
        assert store_iv["iv_modo_trabalho"] == A_IV._MODO_OPV
        assert capt_iv["nomes"] == ["opv.dat"]

        # --- 2) addon_it_transiente ---
        store_it: Dict[str, Any] = {"it_modo_trabalho": A_IT._MODO_FOTORESPOSTA_IT}
        _instalar_mocks_ui_basicos(
            monkeypatch,
            store_it,
            fila_uploads=[[SimpleNamespace(name="foto.dat", getvalue=lambda: b"t\tI\n0\t1e-6\n")], []],
            avisos=avisos,
            captions=captions,
            botoes=botoes,
        )
        monkeypatch.setattr(A_IT, "cabecalho_secao", lambda *a, **kw: None)
        monkeypatch.setattr(A_IT, "_render_modo_fotoresposta_it", lambda **kw: store_it.__setitem__("_foto_chamado", kw["entrada"].nomes))

        A_IT._render_corpo(cfg, coletor)
        assert store_it["it_modo_salvo"] == A_IT._MODO_FOTORESPOSTA_IT
        assert store_it["_foto_chamado"] == ["foto.dat"]

        store_it.pop("it_modo_trabalho", None)
        store_it.pop(f"it_uploader_{A_IT._MODO_FOTORESPOSTA_IT}", None)
        store_it.pop("_foto_chamado", None)
        A_IT._render_corpo(cfg, coletor)
        assert store_it["it_modo_trabalho"] == A_IT._MODO_FOTORESPOSTA_IT
        assert store_it["_foto_chamado"] == ["foto.dat"]

        # --- 3) community_addons/addon_egt_transferencia ---
        modo2_egt = "Modo 2 — Variação de VDS (Dedicado)"
        store_egt: Dict[str, Any] = {
            "egt_modo": modo2_egt,
            "egt_grade_curvas_dummy": "deve_sobreviver",
        }
        _instalar_mocks_ui_basicos(
            monkeypatch,
            store_egt,
            fila_uploads=[SimpleNamespace(name="egt_vds.xls", getvalue=lambda: b"VGS\tIDS\n0\t1e-6\n"), None],
            avisos=avisos,
            captions=captions,
            botoes=botoes,
        )
        monkeypatch.setattr(A_EGT, "cabecalho_secao", lambda *a, **kw: None)
        monkeypatch.setattr(A_EGT, "msg_sem_dados", lambda *a, **kw: None)
        monkeypatch.setattr(A_EGT, "msg_erro_leitura", lambda *a, **kw: None)
        monkeypatch.setattr(A_EGT, "ler_arquivo_egt", lambda *a, **kw: (_ for _ in ()).throw(ValueError("stop_after_upload")))
        poda_calls: List[bool] = []
        orig_poda_egt = A_EGT._podar_estado_egt

        def _spy_poda_egt(est, **kw):
            poda_calls.append(True)
            return orig_poda_egt(est, **kw)

        monkeypatch.setattr(A_EGT, "_podar_estado_egt", _spy_poda_egt)

        A_EGT._render_corpo(cfg, coletor)
        assert store_egt["egt_modo_salvo"] == modo2_egt
        assert store_egt["egt_modo_prev"] == "variacao_vds"

        # Simula troca de aba e retorno (sem arquivo lido com sucesso no passo 1, restauramos um upload válido no store)
        US.salvar_uploads_slot(
            store_egt,
            "egt_uploader_variacao_vds",
            [SimpleNamespace(name="egt_vds.xls", getvalue=lambda: b"VGS\tIDS\n0\t1e-6\n")],
        )
        poda_calls.clear()
        store_egt.pop("egt_modo", None)
        store_egt.pop("egt_uploader_variacao_vds", None)
        store_egt["egt_grade_curvas_dummy"] = "deve_sobreviver"

        nomes_egt_rest: List[str] = []
        poda_antes_leitura: List[int] = []
        orig_ler_egt = A_EGT.ler_arquivo_egt

        def _capt_ler_egt(raw, nome_arquivo="", **kw):
            poda_antes_leitura.append(len(poda_calls))
            nomes_egt_rest.append(str(nome_arquivo))
            return orig_ler_egt(raw, nome_arquivo=nome_arquivo, **kw)

        monkeypatch.setattr(A_EGT, "ler_arquivo_egt", _capt_ler_egt)
        A_EGT._render_corpo(cfg, coletor)

        assert store_egt["egt_modo"] == modo2_egt
        assert store_egt["egt_modo_prev"] == "variacao_vds"
        assert nomes_egt_rest == ["egt_vds.xls"]
        # Modo 2 foi restaurado antes de checar `modo_prev != modo_trabalho`, logo não disparou poda por troca de modo
        assert poda_antes_leitura == [0]
