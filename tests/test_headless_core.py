# -*- coding: utf-8 -*-
"""
tests/test_headless_core.py
Testes de pureza headless, higiene de imports internos e unificação dos helpers em `core/`:
  1. Todos os módulos científicos/estruturais de `core/` importam sem `streamlit` (`sys.modules["streamlit"] = None`).
  2. Fluxos científicos + plotagem `Agg` de `estilo`, `iv_core`, `it_core`, `uvvis_core` e `eis_core`
     executam integralmente em subprocesso sem `streamlit` e sem vazamento de figuras.
  3. Zero imports cruzados de símbolos privados (`from core.<mod> import _...`) em `app.py`,
     `core/`, `addons/`, `community_addons/` e `report_extensions/`.
  4. Helpers unificados (`core.estilo`, `core.parsers`, `core.eis_core`, `core.addon_utils`) e aliases
     de compatibilidade permanecem consistentes entre si.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))


MODULOS_HEADLESS = [
    "core.estilo",
    "core.upload_store",
    "core.parsers",
    "core.presets_export",
    "core.plotting",
    "core.addon_utils",
    "core.resultados",
    "core.eis_share",
    "core.eis_core",
    "core.iv_core",
    "core.it_core",
    "core.uvvis_core",
    "core.lote",
    "core.lote_tecnicas",
    "core.versao",
]


class TestImportHeadlessSemStreamlit:
    @pytest.mark.parametrize("modulo", MODULOS_HEADLESS)
    def test_importa_modulo_core_sem_streamlit(self, modulo: str):
        codigo = (
            "import sys; "
            "sys.modules['streamlit'] = None; "
            f"__import__('{modulo}'); "
            "assert 'streamlit' not in sys.modules or sys.modules['streamlit'] is None"
        )
        res = subprocess.run(
            [sys.executable, "-c", codigo],
            cwd=str(RAIZ_PROJETO),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Falha ao importar {modulo} sem streamlit:\n{res.stderr}"

    def test_execucao_cientifica_e_plotagem_headless_sem_streamlit(self):
        script = r"""
import sys
sys.modules["streamlit"] = None

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.estilo import aplicar_estilo_figura, fmt_num, legenda_origin, nova_figura_origin
from core.iv_core import ajustar_regime_ohmico
from core.it_core import analisar_estabilidade_it, plotar_estabilidade_it
from core.uvvis_core import analisar_beer_lambert, plotar_beer_lambert
from core.eis_core import ler_csv_eis, ajustar_circuito_equivalente

cfg = {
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

# 1) Estilo puro
fig, ax = nova_figura_origin(cfg, "X", "Y")
ax.plot([0, 1], [0, 2], label="Reta")
aplicar_estilo_figura(fig, ax, cfg, xlabel="X", ylabel="Y")
legenda_origin(ax, cfg)
assert fmt_num(1.25, 2, True) == "1,25"
plt.close(fig)

# 2) I-V puro
v = np.linspace(-1.0, 1.0, 21)
res_iv = ajustar_regime_ohmico(v, 2e-4 * v)
assert abs(res_iv["r_ohms"] - 5000.0) < 1e-6

# 3) I-t puro + figura
t = np.linspace(0.0, 10.0, 21)
i = np.full_like(t, 1e-6)
res_it = analisar_estabilidade_it(t, i)
assert res_it["n_pontos_brutos"] == 21
fig_it = plotar_estabilidade_it(res_it, cfg, xlabel="Tempo (s)")
plt.close(fig_it)

# 4) UV-Vis puro + figura
res_bl = analisar_beer_lambert([1.0, 2.0, 3.0], [0.2, 0.4, 0.6])
fig_bl = plotar_beer_lambert(res_bl, cfg)
plt.close(fig_bl)

# 5) EIS puro
freq = np.logspace(5, 0, 20)
z = 100.0 + 1000.0 / (1.0 + 1j * 2.0 * np.pi * freq * 1000.0 * 1e-6)
csv_eis = "\n".join(["Freq(Hz),Z'(Ohm),Z''(Ohm)"] + [f"{f},{val.real},{val.imag}" for f, val in zip(freq, z)]).encode("utf-8")
esp = ler_csv_eis(csv_eis, "randles.csv")
ajuste = ajustar_circuito_equivalente(
    esp.df["Freq"].to_numpy(),
    esp.df["Z_real"].to_numpy(),
    esp.df["Z_imag"].to_numpy(),
    modelo="randles_c",
)
assert ajuste.convergiu

assert plt.get_fignums() == []
assert sys.modules.get("streamlit") is None
"""
        res = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(RAIZ_PROJETO),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Falha na execução headless:\n{res.stderr}\n{res.stdout}"


class TestHigieneImportsPrivadosEUnificacao:
    def test_sem_imports_cruzados_de_simbolos_privados(self):
        arquivos = [RAIZ_PROJETO / "app.py"]
        for pasta in ("core", "addons", "community_addons", "report_extensions"):
            p = RAIZ_PROJETO / pasta
            if p.exists():
                arquivos.extend(sorted(p.glob("*.py")))

        violacoes = []
        for arq in arquivos:
            tree = ast.parse(arq.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and (
                    node.module.startswith("core")
                    or node.module.startswith("addons")
                    or node.module.startswith("community_addons")
                    or node.module.startswith("report_extensions")
                ):
                    privados = [a.name for a in node.names if a.name.startswith("_")]
                    if privados:
                        violacoes.append(f"{arq.relative_to(RAIZ_PROJETO)}:{node.lineno} <- {node.module}: {privados}")

        assert violacoes == [], "Imports privados encontrados:\n" + "\n".join(violacoes)

    def test_helpers_unificados_e_aliases_de_retrocompatibilidade(self):
        script = r"""
from addons import addon_uvvis as uv
from core import addon_utils as au
from core import eis_core as ec
from core import eis_share as es
from core import estilo as est
from core import parsers as p
from core import plotting as cp
from core import ui

# Unificação UV-Vis entre core/parsers.py e addons/addon_uvvis.py
assert uv._col_eh_wl is p.col_eh_wl_uvvis
assert uv._escala_wl_para_nm is p.escala_wl_uvvis_para_nm
assert uv._col_eh_transmitancia is p.col_eh_transmitancia_uvvis
assert uv.sanitizar_df_uvvis is p.sanitizar_df_uvvis

# Unificação de estilo e cores/séries em core/estilo.py
assert ui.legenda_origin is est.legenda_origin
assert cp.fmt_num is est.fmt_num
assert cp.fmt_cientifico is est.fmt_cientifico
assert cp.aplicar_estilo_origin is est.aplicar_estilo_origin
assert au.aplicar_estilo_figura is est.aplicar_estilo_figura
assert ui._normalizar_cor_hex_serie is est.normalizar_cor_hex_serie
assert es._normalizar_cor_hex_serie is est.normalizar_cor_hex_serie
assert ui._resolver_paleta_series is est.resolver_paleta_series
assert es._resolver_paleta_series is est.resolver_paleta_series
assert ui._podar_chaves_revisao_series is est.podar_chaves_revisao_series
assert es._podar_chaves_revisao_series is est.podar_chaves_revisao_series

# Aliases privados preservados onde testes legados podem acessar diretamente
assert p._split_linha_candidato is p.split_linha_candidato
assert p._fundir_unidades_cabecalho is p.fundir_unidades_cabecalho
assert p._eh_token_overflow is p.eh_token_overflow
assert p._normalizar_zeros_assinados is p.normalizar_zeros_assinados
assert au._extrair_stem_e_extensao is au.extrair_stem_e_extensao
assert au._tentar_leitura_mista is au.tentar_leitura_mista
assert au._normalizar_colunas_numericas is au.normalizar_colunas_numericas
assert ec._recuperar_colunas_brutas is ec.recuperar_colunas_brutas
assert ec._rotulo_unico_condicoes is ec.rotulo_unico_condicoes
"""
        res = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(RAIZ_PROJETO),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Falha na checagem de unificação:\n{res.stderr}\n{res.stdout}"
