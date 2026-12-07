# -*- coding: utf-8 -*-
"""
tests/test_montador_paineis.py
Testes unitários da Onda 3B:
  - Galeria da sessão (`core/plotting.py`) e botão `➕ Painel` em `botao_download_figura`
  - Compositor puro de painéis (`addons/addon_montador_paineis.py`) em layouts e estilos de rótulo
  - Contrato do add-on (sem `st.sidebar`, sem `get_batch_spec`, `ORDER` válido, zero vazamento Matplotlib)
"""

from __future__ import annotations

import ast
import io
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from core import plotting as CP  # noqa: E402
from addons import addon_montador_paineis as mp  # noqa: E402


def _cfg_base(**extras: Any) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "font_family": "sans-serif",
        "font_labels": 12,
        "font_ticks": 10,
        "font_legend": 10,
        "spine_lw": 1.1,
        "fig_w": 7.8,
        "fig_h": 5.5,
        "export_dpi": 150,
        "export_fmt": "PNG",
        "transparent_bg": False,
        "legend_mode": "interna",
    }
    cfg.update(extras)
    return cfg


def _criar_figura_exemplo(titulo: str = "Teste", cor: str = "#1F618D"):
    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=100)
    ax.plot([0, 1, 2], [1, 3, 2], color=cor, label=titulo)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    return fig


def _criar_imagem_bytes(largura: int = 120, altura: int = 80, fmt: str = "PNG", modo: str = "RGB") -> bytes:
    cor = (30, 90, 160, 180) if modo == "RGBA" else (30, 90, 160)
    img = Image.new(modo, (largura, altura), color=cor)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class TestGaleriaFigurasSessao:
    def test_crud_reordenacao_renomeacao_e_limite_maximo(self):
        estado: Dict[str, Any] = {}
        fig = _criar_figura_exemplo("Curva IV")
        try:
            item_fig = CP.adicionar_figura_painel(fig, titulo="Curva IV", dpi=150, limite=3, estado=estado)
            assert item_fig["id"] == "fig_001"
            assert item_fig["titulo"] == "Curva IV"
            assert item_fig["png_bytes"].startswith(b"\x89PNG")
            assert item_fig["largura_px"] > 0 and item_fig["altura_px"] > 0
        finally:
            plt.close(fig)

        # Adiciona imagem JPG e valida normalização para PNG
        jpg_bytes = _criar_imagem_bytes(160, 100, fmt="JPEG", modo="RGB")
        item_jpg = CP.adicionar_figura_painel(jpg_bytes, titulo="Foto JPG", limite=3, estado=estado)
        assert item_jpg["png_bytes"].startswith(b"\x89PNG")
        assert (item_jpg["largura_px"], item_jpg["altura_px"]) == (160, 100)

        png_bytes = _criar_imagem_bytes(90, 90, fmt="PNG", modo="RGBA")
        item_3 = CP.adicionar_figura_painel(png_bytes, titulo="Legenda", limite=3, estado=estado)
        assert len(CP.listar_figuras_painel(estado=estado)) == 3

        # Exceder limite=3 descarta o item mais antigo (FIFO)
        item_4 = CP.adicionar_figura_painel(png_bytes, titulo="Quarta", limite=3, estado=estado)
        lista = CP.listar_figuras_painel(estado=estado)
        assert [it["id"] for it in lista] == [item_jpg["id"], item_3["id"], item_4["id"]]

        # Renomear, mover e reordenar
        assert CP.renomear_figura_painel(item_3["id"], "Legenda Isolada", estado=estado) is True
        assert CP.renomear_figura_painel(item_3["id"], "   ", estado=estado) is False
        assert CP.mover_figura_painel(item_4["id"], -1, estado=estado) is True
        assert [it["id"] for it in CP.listar_figuras_painel(estado=estado)] == [item_jpg["id"], item_4["id"], item_3["id"]]
        assert CP.mover_figura_painel(item_jpg["id"], -1, estado=estado) is False

        reord = CP.reordenar_figuras_painel([item_3["id"], "inexistente"], estado=estado)
        assert [it["id"] for it in reord] == [item_3["id"], item_jpg["id"], item_4["id"]]
        assert reord[0]["titulo"] == "Legenda Isolada"

        assert CP.remover_figura_painel(item_jpg["id"], estado=estado) is True
        assert CP.remover_figura_painel("nao_existe", estado=estado) is False
        assert len(CP.listar_figuras_painel(estado=estado)) == 2

        qtd_removidos = CP.limpar_galeria_painel(estado=estado)
        assert qtd_removidos == 2
        assert CP.listar_figuras_painel(estado=estado) == []
        assert plt.get_fignums() == []

    def test_bytes_invalidos_levantam_valueerror(self):
        estado: Dict[str, Any] = {}
        with pytest.raises(ValueError):
            CP.adicionar_figura_painel(b"", titulo="vazio", estado=estado)
        with pytest.raises(ValueError):
            CP.adicionar_figura_painel(b"nao_e_imagem", titulo="lixo", estado=estado)

    def test_botao_download_figura_expoe_e_aciona_painel_quando_habilitado(self, monkeypatch):
        estado_fake: Dict[str, Any] = {}
        downloads: List[Dict[str, Any]] = []
        botoes: List[Dict[str, Any]] = []
        toasts: List[str] = []

        monkeypatch.setattr(CP.st, "session_state", estado_fake)
        monkeypatch.setattr(CP.st, "columns", lambda spec: tuple(CP.st for _ in spec))
        monkeypatch.setattr(CP.st, "download_button", lambda **kw: downloads.append(kw))
        monkeypatch.setattr(CP.st, "toast", lambda msg, **kw: toasts.append(msg))

        clicar_painel = {"ativo": True}

        def fake_button(label, **kw):
            botoes.append({"label": label, **kw})
            return bool(clicar_painel["ativo"] and "Painel" in label)

        monkeypatch.setattr(CP.st, "button", fake_button)

        fig = _criar_figura_exemplo("Grafico_IV")
        try:
            cfg = _cfg_base()
            CP.botao_download_figura(fig, "Grafico_IV", cfg, "k1", permitir_painel=True)
            assert any("Painel" in b["label"] for b in botoes)
            galeria = CP.listar_figuras_painel(estado=estado_fake)
            assert len(galeria) == 1
            assert galeria[0]["titulo"] == "Grafico_IV"
            assert galeria[0]["png_bytes"].startswith(b"\x89PNG")
            assert len(toasts) == 1

            # Com permitir_painel=False, não renderiza botão de painel recursivo
            botoes.clear()
            clicar_painel["ativo"] = False
            CP.botao_download_figura(fig, "Painel_Composto", cfg, "k2", permitir_painel=False)
            assert botoes == []
        finally:
            plt.close(fig)

        assert plt.get_fignums() == []


class TestCompositorPaineis:
    @pytest.mark.parametrize(
        "layout,n_imgs,rows_esp,cols_esp",
        [
            ("1x2", 2, 1, 2),
            ("2x1", 2, 2, 1),
            ("2x2", 4, 2, 2),
            ("1x3", 3, 1, 3),
            ("3x1", 3, 3, 1),
            ("2x3", 6, 2, 3),
            ("2x2", 3, 2, 2),  # célula sobrando em branco
        ],
    )
    def test_layouts_e_celula_sobrando_em_branco(self, layout, n_imgs, rows_esp, cols_esp):
        imgs = [_criar_imagem_bytes(140, 100, fmt="PNG") for _ in range(n_imgs)]
        cfg = _cfg_base()
        cfg_snapshot = dict(cfg)

        fig = mp.compor_painel_subfiguras(imgs, cfg, layout=layout, estilo_rotulo="(a)")
        try:
            assert cfg == cfg_snapshot
            assert fig.patch.get_facecolor()[:3] == (1.0, 1.0, 1.0)
            assert len(fig.axes) == rows_esp * cols_esp

            for idx, ax in enumerate(fig.axes):
                assert ax.get_facecolor()[:3] == (1.0, 1.0, 1.0)
                assert ax.axison is False
                if idx < n_imgs:
                    assert len(ax.images) == 1
                    assert ax.images[0].axes.get_aspect() == 1.0 or ax.get_aspect() == 1.0
                    assert len(ax.texts) == 1
                else:
                    # Célula sobrando limpa: sem imagem e sem rótulo
                    assert len(ax.images) == 0
                    assert len(ax.texts) == 0
                    assert ax.get_title(loc="left") == ""
        finally:
            plt.close(fig)

        assert plt.get_fignums() == []

    def test_layout_personalizado(self):
        imgs = [np.full((40, 60, 4), 128, dtype=np.uint8) for _ in range(7)]
        fig = mp.compor_painel_subfiguras(
            imgs,
            _cfg_base(),
            layout="personalizado",
            n_linhas=2,
            n_colunas=4,
            estilo_rotulo="A",
        )
        try:
            assert len(fig.axes) == 8
            assert fig.axes[6].texts[0].get_text() == "G"
            assert len(fig.axes[7].images) == 0
            assert len(fig.axes[7].texts) == 0
        finally:
            plt.close(fig)

        assert plt.get_fignums() == []

    @pytest.mark.parametrize(
        "estilo,esperados",
        [
            ("(a)", ["(a)", "(b)", "(c)"]),
            ("a)", ["a)", "b)", "c)"]),
            ("A", ["A", "B", "C"]),
            ("nenhum", ["", "", ""]),
        ],
    )
    @pytest.mark.parametrize("posicao", ["interno_sup_esq", "acima_esq"])
    def test_estilos_e_posicoes_de_rotulo(self, estilo, esperados, posicao):
        imgs = [
            {"png_bytes": _criar_imagem_bytes(100, 80, fmt="PNG"), "largura_px": 100, "altura_px": 80}
            for _ in range(3)
        ]
        fig = mp.compor_painel_subfiguras(
            imgs,
            _cfg_base(font_family="serif"),
            layout="1x3",
            estilo_rotulo=estilo,
            posicao_rotulo=posicao,
            tamanho_rotulo=14,
            rotulo_negrito=True,
        )
        try:
            assert len(fig.axes) == 3
            for ax, rot_esp in zip(fig.axes, esperados):
                if not rot_esp:
                    assert len(ax.texts) == 0
                    assert ax.get_title(loc="left") == ""
                elif posicao == "interno_sup_esq":
                    assert [t.get_text() for t in ax.texts] == [rot_esp]
                    assert ax.texts[0].get_fontweight() in ("bold", 700)
                else:
                    assert ax.get_title(loc="left") == rot_esp
        finally:
            plt.close(fig)

        assert plt.get_fignums() == []

    def test_sugerir_dimensoes_preserva_proporcao_e_limites(self):
        imgs = [{"png_bytes": _criar_imagem_bytes(200, 100), "largura_px": 200, "altura_px": 100}] * 4
        w, h = mp.sugerir_dimensoes_painel(imgs, 2, 2, largura_pol=8.0)
        assert w == pytest.approx(8.0)
        assert 2.0 <= h <= 18.0
        # Para aspecto 1:2 em grade 2x2, altura sugerida é aproximadamente metade da largura + folga
        assert h < w

    def test_erros_entrada_invalida_nao_vazam_figuras(self):
        with pytest.raises(ValueError, match="Nenhuma imagem"):
            mp.compor_painel_subfiguras([], _cfg_base())
        with pytest.raises(ValueError, match="Layout"):
            mp.compor_painel_subfiguras([_criar_imagem_bytes()], _cfg_base(), layout="9x9")
        with pytest.raises(ValueError, match="Estilo"):
            mp.compor_painel_subfiguras([_criar_imagem_bytes()], _cfg_base(), estilo_rotulo="I)")
        with pytest.raises(ValueError):
            mp.compor_painel_subfiguras([b"bytes_invalidos"], _cfg_base())

        assert plt.get_fignums() == []


class TestContratoMontador:
    def test_contrato_addon_montador_sem_sidebar_nem_batch_spec(self):
        assert isinstance(mp.TITLE, str) and mp.TITLE.strip()
        assert isinstance(mp.ICON, str) and mp.ICON.strip()
        assert mp.ORDER == 995
        assert callable(mp.render)
        assert not hasattr(mp, "get_batch_spec")

        caminho = RAIZ_PROJETO / "addons" / "addon_montador_paineis.py"
        arvore = ast.parse(caminho.read_text(encoding="utf-8"), filename=str(caminho))
        for node in ast.walk(arvore):
            assert not (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "st"
                and node.attr == "sidebar"
            )

    def test_adicionar_figura_painel_gera_thumbnail_reduzido_e_preserva_png_original(self):
        estado: Dict[str, Any] = {}
        fig = _criar_figura_exemplo("AltaRes")
        try:
            item_fig = CP.adicionar_figura_painel(fig, titulo="AltaRes", dpi=300, estado=estado)
            assert item_fig["png_bytes"].startswith(b"\x89PNG")
            assert item_fig["thumb_bytes"].startswith(b"\x89PNG")
            assert item_fig["largura_px"] > CP.THUMB_LARGURA_MAX_PAINEL
            with Image.open(io.BytesIO(item_fig["thumb_bytes"])) as th:
                w_th, h_th = th.size
            assert 0 < w_th <= CP.THUMB_LARGURA_MAX_PAINEL
            assert h_th > 0
            assert len(item_fig["thumb_bytes"]) < len(item_fig["png_bytes"])
        finally:
            plt.close(fig)

        # Imagem larga (800x400) -> miniatura mantém proporção ~2:1 dentro do limite
        img_larga = _criar_imagem_bytes(800, 400, fmt="PNG", modo="RGBA")
        item_img = CP.adicionar_figura_painel(img_larga, titulo="Larga", estado=estado)
        assert (item_img["largura_px"], item_img["altura_px"]) == (800, 400)
        with Image.open(io.BytesIO(item_img["thumb_bytes"])) as th2:
            assert th2.size == (CP.THUMB_LARGURA_MAX_PAINEL, 100)
        assert plt.get_fignums() == []

    def test_decodificar_galeria_cacheada_evita_redecodificacao_repetida(self, monkeypatch):
        chamadas = []
        fn_orig = mp.carregar_imagem_para_array

        def _spy_decod(origem):
            chamadas.append(len(origem))
            return fn_orig(origem)

        mp._decodificar_png_cacheado.clear()
        try:
            monkeypatch.setattr(mp, "carregar_imagem_para_array", _spy_decod)
            img1 = _criar_imagem_bytes(160, 120, fmt="PNG", modo="RGB")
            img2 = _criar_imagem_bytes(120, 90, fmt="PNG", modo="RGBA")
            itens = [
                {"id": "fig_001", "png_bytes": img1},
                {"id": "fig_002", "png_bytes": img2},
            ]

            arrays_1 = mp._decodificar_galeria_cacheada(itens)
            assert len(arrays_1) == 2
            assert arrays_1[0].dtype == np.uint8 and arrays_1[0].shape == (120, 160, 3)
            assert arrays_1[1].dtype == np.uint8 and arrays_1[1].shape == (90, 120, 3)
            assert len(chamadas) == 2

            # Segunda chamada com os mesmos bytes (mesmo reordenados) usa cache sem re-decodificar
            arrays_2 = mp._decodificar_galeria_cacheada([itens[1], itens[0]])
            assert len(arrays_2) == 2
            assert len(chamadas) == 2

            fig_painel = mp.compor_painel_subfiguras(arrays_2, _cfg_base(), layout="1x2")
            try:
                assert len(fig_painel.axes) == 2
            finally:
                plt.close(fig_painel)
        finally:
            mp._decodificar_png_cacheado.clear()

        assert plt.get_fignums() == []
