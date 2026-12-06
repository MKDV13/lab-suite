# -*- coding: utf-8 -*-
"""
tests/test_egt_transferencia.py
Testes unitários para o add-on `community_community_addons/addon_egt_transferencia.py`:
  - Leitura nativa de `.xls` multi-aba do Keithley 4200 (em memória, com `Settings`, `Calc`, `Data`, `Append1`)
  - Tratamento gracioso quando `xlrd` está ausente e fallback `.csv`
  - Segmentação Ida/Volta (com e sem vértice duplicado, varredura simples e tipo-p)
  - Extração de Ion/Ioff, SS (estritamente após VGS(Ioff)), Vth, gm,max (bruto, Savitzky-Golay e bordas)
  - Análise de histerese (CW vs. CCW, ΔVth e ΔV_meia)
  - Geração de figuras Matplotlib (Double-Y, Auditoria 1×3 e Evolução VDS) respeitando `cfg_plot`
  - Empacotamento `.zip` em memória (figuras, resumo, curvas tratadas e MANIFEST.json)
"""

from __future__ import annotations

import builtins
import io
import json
import math
import struct
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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
from core import lote as L  # noqa: E402
from core import presets_export as PE  # noqa: E402
from core import resultados as R  # noqa: E402


def _cfg_plot_padrao(usar_virgula: bool = False) -> Dict[str, Any]:
    return {
        "font_family": "sans-serif",
        "usar_virgula": usar_virgula,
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


def _biff_rec(rec_id: int, payload: bytes) -> bytes:
    return struct.pack("<HH", rec_id, len(payload)) + payload


def _biff_bof(substream_type: int) -> bytes:
    # BIFF8 BOF: version=0x0600, type, build=0x1FAF, year=0x07CD, file_hist=0, req_ver=0x0006
    return _biff_rec(0x0809, struct.pack("<HHHHII", 0x0600, substream_type, 0x1FAF, 0x07CD, 0, 0x0006))


def _biff_unicode_str16(texto: str) -> bytes:
    encoded = texto.encode("utf-16-le")
    return struct.pack("<HB", len(texto), 0x01) + encoded


def _biff_sheet_stream(rows: Sequence[Sequence[Any]]) -> bytes:
    out = bytearray()
    out += _biff_bof(0x0010)
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            if val is None or val == "":
                continue
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                out += _biff_rec(0x0203, struct.pack("<HHHd", r_idx, c_idx, 0, float(val)))
            else:
                txt = str(val)
                out += _biff_rec(0x0204, struct.pack("<HH", r_idx, c_idx) + struct.pack("<H", 0) + _biff_unicode_str16(txt))
    out += _biff_rec(0x000A, b"")
    return bytes(out)


def _criar_xls_keithley_bytes(abas: Sequence[Tuple[str, Sequence[Sequence[Any]]]]) -> bytes:
    """Gera um arquivo `.xls` binário BIFF8/OLE2 válido em memória para testes sem arquivos externos."""
    globals_pre = bytearray()
    globals_pre += _biff_bof(0x0005)
    globals_pre += _biff_rec(0x0042, struct.pack("<H", 0x04B0))  # CODEPAGE UTF-16LE

    boundsheets_meta: List[Tuple[int, bytes]] = []
    pos_cursor = len(globals_pre)
    for nome, _ in abas:
        nome_bytes = nome.encode("utf-16-le")
        # cch (1 byte), flags=1 (1 byte, UTF-16LE)
        payload_bs = struct.pack("<IHH", 0, 0, 0)[:4] + struct.pack("<HBB", 0, len(nome), 0x01) + nome_bytes
        rec_bs = _biff_rec(0x0085, payload_bs)
        boundsheets_meta.append((pos_cursor, rec_bs))
        pos_cursor += len(rec_bs)

    globals_eof = _biff_rec(0x000A, b"")
    tamanho_globals = pos_cursor + len(globals_eof)

    sheet_streams: List[bytes] = [_biff_sheet_stream(rows) for _, rows in abas]
    offsets_sheets: List[int] = []
    off = tamanho_globals
    for st_bytes in sheet_streams:
        offsets_sheets.append(off)
        off += len(st_bytes)

    workbook = bytearray(globals_pre)
    for idx_s, (_, rec_bs) in enumerate(boundsheets_meta):
        rec_mut = bytearray(rec_bs)
        struct.pack_into("<I", rec_mut, 4, offsets_sheets[idx_s])
        workbook += rec_mut
    workbook += globals_eof
    for st_bytes in sheet_streams:
        workbook += st_bytes

    stream_size = len(workbook)
    # Garante tamanho >= 4096 para evitar mini-stream OLE2 e alinha a 512 bytes
    if stream_size < 4096:
        workbook += b"\x00" * (4096 - stream_size)
    if len(workbook) % 512 != 0:
        workbook += b"\x00" * (512 - (len(workbook) % 512))

    n_stream_secs = len(workbook) // 512
    # Setor 0 = FAT, Setor 1 = Directory, Setores 2..(2 + n_stream_secs - 1) = Workbook
    fat = [0xFFFFFFFF] * 128
    fat[0] = 0xFFFFFFFD  # FATSECT
    fat[1] = 0xFFFFFFFE  # Directory end of chain
    for k in range(n_stream_secs):
        sec_idx = 2 + k
        fat[sec_idx] = (sec_idx + 1) if (k < n_stream_secs - 1) else 0xFFFFFFFE
    fat_bytes = struct.pack("<128I", *fat)

    def _dir_entry(name: str, obj_type: int, child: int, start_sec: int, size: int) -> bytes:
        entry = bytearray(128)
        if name:
            name_u16 = (name + "\x00").encode("utf-16-le")
            entry[: len(name_u16)] = name_u16
            struct.pack_into("<H", entry, 64, len(name_u16))
        entry[66] = obj_type
        entry[67] = 1  # black node
        struct.pack_into("<iii", entry, 68, -1, -1, child)
        struct.pack_into("<Ii", entry, 116, start_sec & 0xFFFFFFFF, size)
        return bytes(entry)

    dir_bytes = (
        _dir_entry("Root Entry", 5, 1, -2, 0)
        + _dir_entry("Workbook", 2, -1, 2, stream_size)
        + _dir_entry("", 0, -1, 0, 0)
        + _dir_entry("", 0, -1, 0, 0)
    )

    header = bytearray(512)
    header[0:8] = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
    struct.pack_into("<HHHHHH", header, 24, 0x003E, 0x0003, 0xFFFE, 9, 6, 0)
    struct.pack_into("<II", header, 44, 1, 1)  # 1 FAT sector, first dir sector = 1
    struct.pack_into("<III", header, 56, 4096, 0xFFFFFFFE, 0)  # cutoff, first difat, num difat
    difat = [0] + [0xFFFFFFFF] * 108
    struct.pack_into("<109I", header, 76, *difat)

    return bytes(header) + fat_bytes + dir_bytes + bytes(workbook)


def _gerar_curva_egt_sintetica(
    *,
    vgs_min: float = -1.0,
    vgs_max: float = 3.0,
    step: float = 0.05,
    vth_ida: float = 0.80,
    vth_volta: float = 0.45,
    ss_mv_dec: float = 120.0,
    k_lin: float = 4.0e-5,
    i_vale_cap: float = 3.0e-7,
    i_off: float = 2.0e-9,
    v_ioff: float = 0.25,
    dupla: bool = True,
    duplicar_vertice: bool = True,
    tipo_canal: str = "n",
    vds: float = 1.5,
) -> pd.DataFrame:
    """Gera curva realista de EGT com vale capacitivo antes de `v_ioff`, região exponencial SS e ramo quadrático Vth."""
    n_ida = int(round((vgs_max - vgs_min) / step)) + 1
    v_ida = np.linspace(vgs_min, vgs_max, n_ida)
    if tipo_canal == "p":
        v_ida = v_ida[::-1].copy()

    def _ids_modelo(v_arr: np.ndarray, shift: float = 0.0) -> np.ndarray:
        slope_log = 1000.0 / ss_mv_dec
        v_eff = v_arr - shift
        out = np.empty_like(v_eff)
        for idx, vg in enumerate(v_eff):
            if tipo_canal == "n":
                if vg <= v_ioff:
                    # Decaimento capacitivo até o mínimo em v_ioff
                    frac = (v_ioff - vg) / max(0.2, v_ioff - vgs_min)
                    out[idx] = i_off + i_vale_cap * (frac ** 2)
                elif vg < vth_ida:
                    # Região sublimiar exponencial até cruzar com o regime quadrático
                    i_sub = i_off * (10.0 ** (slope_log * (vg - v_ioff)))
                    i_cap = k_lin * max(0.05, vth_ida - v_ioff) * 0.02
                    out[idx] = min(i_sub, k_lin * ((vg - v_ioff) ** 2) + i_cap)
                else:
                    # Regime acima de Vth: sqrt(IDS) = sqrt(k_lin) * (VGS - Vth) + offset
                    i_on_part = k_lin * ((vg - vth_ida + 0.1) ** 2)
                    out[idx] = max(i_on_part, i_off)
            else:
                if vg >= v_ioff:
                    frac = (vg - v_ioff) / max(0.2, vgs_max - v_ioff)
                    out[idx] = -(i_off + i_vale_cap * (frac ** 2))
                elif vg > vth_ida:
                    i_sub = i_off * (10.0 ** (slope_log * (v_ioff - vg)))
                    out[idx] = -min(i_sub, k_lin * ((v_ioff - vg) ** 2) + 1e-7)
                else:
                    out[idx] = -max(k_lin * ((vth_ida - vg + 0.1) ** 2), i_off)
        return out

    ids_ida = _ids_modelo(v_ida, shift=0.0)
    igs_ida = -2.0e-7 + 1.8e-7 * (v_ida - vgs_min)

    if not dupla:
        return pd.DataFrame({"VGS": v_ida, "IDS": ids_ida, "VDS": vds, "IGS": igs_ida})

    v_volta = v_ida[::-1].copy() if duplicar_vertice else v_ida[-2::-1].copy()
    ids_volta = _ids_modelo(v_volta, shift=(vth_volta - vth_ida))
    igs_volta = -2.0e-7 + 1.8e-7 * (v_volta - vgs_min) * 0.9

    return pd.DataFrame(
        {
            "VGS": np.concatenate([v_ida, v_volta]),
            "IDS": np.concatenate([ids_ida, ids_volta]),
            "VDS": np.full(len(v_ida) + len(v_volta), vds),
            "IGS": np.concatenate([igs_ida, igs_volta]),
        }
    )


class TestSegmentacaoVarredura:
    def test_segmenta_varredura_dupla_com_vertice_duplicado_162_pontos(self):
        df = _gerar_curva_egt_sintetica(dupla=True, duplicar_vertice=True)
        assert len(df) == 162
        seg = egt.segmentar_varredura(df)
        assert seg.dupla is True
        assert seg.vertice_duplicado is True
        assert seg.direcao_ida == 1.0
        assert len(seg.ida) == 81
        assert len(seg.volta) == 81
        assert seg.ida["VGS"].iloc[-1] == pytest.approx(3.0)
        assert seg.volta["VGS"].iloc[0] == pytest.approx(3.0)
        assert np.all(np.diff(seg.ida["VGS"].to_numpy()) > 0)
        assert np.all(np.diff(seg.volta["VGS"].to_numpy()) < 0)

    def test_segmenta_varredura_dupla_sem_vertice_duplicado_e_simples(self):
        df_161 = _gerar_curva_egt_sintetica(dupla=True, duplicar_vertice=False)
        assert len(df_161) == 161
        seg = egt.segmentar_varredura(df_161)
        assert seg.dupla is True
        assert seg.vertice_duplicado is False
        assert len(seg.ida) == 81
        assert len(seg.volta) == 81

        df_simples = _gerar_curva_egt_sintetica(dupla=False)
        seg_s = egt.segmentar_varredura(df_simples)
        assert seg_s.dupla is False
        assert seg_s.volta is None
        assert len(seg_s.ida) == 81

    def test_segmenta_varredura_tipo_p_decrescente(self):
        df_p = _gerar_curva_egt_sintetica(dupla=True, duplicar_vertice=True, tipo_canal="p")
        seg = egt.segmentar_varredura(df_p)
        assert seg.dupla is True
        assert seg.direcao_ida == -1.0
        assert seg.ida["VGS"].iloc[0] == pytest.approx(3.0)
        assert seg.ida["VGS"].iloc[-1] == pytest.approx(-1.0)


class TestExtracaoParametrosEHisterese:
    def test_ss_busca_estritamente_apos_vgs_ioff_ignorando_vale_capacitivo(self):
        # Constrói curva explícita com vale capacitivo forte de -1.0 a 0.2 V e subida exponencial limpa de 0.3 a 0.7 V
        v_vale = np.linspace(-1.0, 0.2, 13)
        i_vale = 5.0e-7 * np.exp(-3.5 * (v_vale + 1.0)) + 1.0e-9
        v_sub = np.linspace(0.25, 0.75, 11)
        # SS exato = 100 mV/dec -> log10(I) cresce 10 * (V - 0.25)
        i_sub = 1.0e-9 * (10.0 ** (10.0 * (v_sub - 0.25)))
        v_sat = np.linspace(0.80, 3.0, 45)
        i_sat = 2.0e-5 * ((v_sat - 0.60) ** 2) + 1.0e-4

        vgs = np.concatenate([v_vale, v_sub, v_sat])
        ids = np.concatenate([i_vale, i_sub, i_sat])
        # Injeta zero exato e NaN para testar filtragem em Ion/Ioff
        vgs = np.insert(vgs, 3, -0.5)
        ids = np.insert(ids, 3, 0.0)
        vgs = np.insert(vgs, 5, -0.4)
        ids = np.insert(ids, 5, np.nan)

        df = pd.DataFrame({"VGS": vgs, "IDS": ids})
        ramo = egt.extrair_parametros_ramo(df, trecho="ida", tipo_canal="n", janela_ss=6, r2_min_ss=0.98)

        assert ramo.ioff > 0.0
        assert ramo.vgs_ioff == pytest.approx(0.20, abs=0.06)
        assert ramo.ion_ioff == pytest.approx(ramo.ion / ramo.ioff)
        assert ramo.ss_ajuste is not None
        # Garante que a janela de SS ficou estritamente acima de VGS(Ioff) e recuperou ~100 mV/dec
        assert ramo.ss_ajuste.vgs_min > ramo.vgs_ioff
        assert ramo.ss_ajuste.valor_parametro == pytest.approx(100.0, rel=0.05)
        assert ramo.ss_ajuste.r2 >= 0.99

    def test_vth_automatico_e_override_manual_ss_vth(self):
        vgs = np.linspace(-1.0, 3.0, 81)
        vth_real = 1.10
        slope_sqrt = 3.0e-3
        ids = np.where(
            vgs <= 0.4,
            1.0e-9 * (10.0 ** (4.0 * np.maximum(0.0, vgs - 0.1))),
            np.where(
                vgs < vth_real,
                1.0e-9 * (10.0 ** (4.0 * (vgs - 0.1))),
                (slope_sqrt * (vgs - vth_real)) ** 2 + 1e-8,
            ),
        )
        # Garante parte quadrática exata acima de 1.3 V
        mask_lin = vgs >= 1.35
        ids[mask_lin] = (slope_sqrt * (vgs[mask_lin] - vth_real)) ** 2

        df = pd.DataFrame({"VGS": vgs, "IDS": ids})
        ramo = egt.extrair_parametros_ramo(df, janela_vth=10, r2_min_vth=0.99)
        assert ramo.vth_ajuste is not None
        assert ramo.vth_ajuste.valor_parametro == pytest.approx(vth_real, abs=0.03)
        assert ramo.vth_ajuste.r2 >= 0.999

        # Override manual
        ramo_man = egt.extrair_parametros_ramo(df, faixa_ss=(0.2, 0.6), faixa_vth=(1.5, 2.5))
        assert ramo_man.ss_ajuste is not None and ramo_man.ss_ajuste.manual is True
        assert ramo_man.vth_ajuste is not None and ramo_man.vth_ajuste.manual is True
        assert ramo_man.vth_ajuste.valor_parametro == pytest.approx(vth_real, abs=0.02)

    def test_gm_max_bruto_savgol_e_ignorar_bordas(self):
        vgs = np.linspace(0.0, 3.0, 61)
        # Sigmóide com derivada máxima exata em VGS = 1.5 V
        ids = 1.0e-4 / (1.0 + np.exp(-(vgs - 1.5) / 0.25))
        # Adiciona pico artificial na borda (ponto 0)
        ids_borda = ids.copy()
        ids_borda[0] = 5.0e-4

        ramo_bruto = egt.extrair_parametros_ramo(pd.DataFrame({"VGS": vgs, "IDS": ids}))
        assert ramo_bruto.vgs_gm_max == pytest.approx(1.5, abs=0.06)
        assert ramo_bruto.gm_max_uS == pytest.approx(100.0, rel=0.05)

        ramo_sg = egt.extrair_parametros_ramo(pd.DataFrame({"VGS": vgs, "IDS": ids}), suavizar_gm=True, savgol_window=7)
        assert ramo_sg.vgs_gm_max == pytest.approx(1.5, abs=0.06)

        ramo_sem_borda = egt.extrair_parametros_ramo(pd.DataFrame({"VGS": vgs, "IDS": ids_borda}), ignorar_bordas_gm=2)
        assert ramo_sem_borda.vgs_gm_max == pytest.approx(1.5, abs=0.06)

    def test_histerese_ccw_vs_cw_e_fallback_ss_ruidoso(self):
        # Caso CCW típico de EGTs: volta fica acima da ida (Vth_volta < Vth_ida => ΔVth < 0)
        df_ccw = _gerar_curva_egt_sintetica(vth_ida=1.20, vth_volta=0.70, dupla=True)
        curva_ccw = egt.CurvaEGTCarregada(arquivo="a.xls", amostra="Mel", aba="Data", vds=1.5, df=df_ccw)
        res_ccw = egt.analisar_curva_egt(curva_ccw)
        assert res_ccw.histerese is not None
        assert res_ccw.histerese.delta_vth_V < 0.0
        assert res_ccw.histerese.delta_v_meia_V < 0.0
        assert res_ccw.histerese.sentido == "Anti-horária (CCW)"

        # Caso CW: volta fica abaixo da ida (Vth_volta > Vth_ida => ΔVth > 0)
        df_cw = _gerar_curva_egt_sintetica(vth_ida=0.60, vth_volta=1.25, dupla=True)
        curva_cw = egt.CurvaEGTCarregada(arquivo="b.xls", amostra="Ref", aba="Data", vds=1.5, df=df_cw)
        res_cw = egt.analisar_curva_egt(curva_cw)
        assert res_cw.histerese is not None
        assert res_cw.histerese.delta_vth_V > 0.0
        assert res_cw.histerese.sentido == "Horária (CW)"

        # Fallback por melhor R² quando R² mínimo é impossível (curva ruidosa)
        rng = np.random.default_rng(42)
        df_noise = _gerar_curva_egt_sintetica(dupla=False)
        df_noise["IDS"] = df_noise["IDS"] * (1.0 + 0.15 * rng.normal(size=len(df_noise)))
        ramo_fb = egt.extrair_parametros_ramo(df_noise, r2_min_ss=0.99999)
        assert ramo_fb.ss_ajuste is not None
        assert ramo_fb.ss_ajuste.aviso is not None

    def test_dispositivo_tipo_p(self):
        df_p = _gerar_curva_egt_sintetica(vth_ida=0.60, vth_volta=0.95, dupla=True, tipo_canal="p")
        curva_p = egt.CurvaEGTCarregada(arquivo="p.xls", amostra="CanalP", aba="Data", vds=-1.5, df=df_p)
        res_p = egt.analisar_curva_egt(curva_p, tipo_canal="p")
        assert res_p.ida.ion > res_p.ida.ioff
        assert res_p.ida.ss_ajuste is not None
        assert res_p.ida.vth_ajuste is not None


class TestLeituraKeithleyXLS:
    def test_leitura_xls_multi_aba_keithley_4200_e_settings(self):
        df1 = _gerar_curva_egt_sintetica(vds=1.0, dupla=True)
        df2 = _gerar_curva_egt_sintetica(vds=2.0, dupla=True)

        rows_data = [["CollectorI", "CollectorV", "BaseI", "BaseV"]] + [
            [float(r.IDS), float(r.VDS), float(r.IGS), float(r.VGS)] for r in df1.itertuples()
        ]
        rows_append1 = [["CollectorI", "CollectorV", "BaseI", "BaseV"]] + [
            [float(r.IDS), float(r.VDS), float(r.IGS), float(r.VGS)] for r in df2.itertuples()
        ]
        rows_settings = [
            ["==================================", "", "", ""],
            ["Append 1", "Latest Run", "", ""],
            ["==================================", "", "", ""],
            ["Test Name", "Transfer#1@1", "", ""],
            ["Sweep Delay", "1", "", ""],
            ["Hold Time", "4", "", ""],
            ["Last Executed", "05/08/2026 11:15:43", "", ""],
            ["Forcing Function", "Common", "Voltage Bias", "Voltage Sweep"],
            ["Master/Slave", "N/A", "N/A", "Master"],
            ["Step", "N/A", "N/A", "0.05"],
            ["Dual Sweep Mode", "N/A", "N/A", "Enabled"],
            ["==================================", "", "", ""],
            ["Initial Run", "", "", ""],
            ["==================================", "", "", ""],
            ["Test Name", "Transfer#1@1", "", ""],
            ["Hold Time", "4", "", ""],
        ]

        xls_bytes = _criar_xls_keithley_bytes(
            [
                ("Data", rows_data),
                ("Calc", []),
                ("Settings", rows_settings),
                ("Append1", rows_append1),
            ]
        )

        lido = egt.ler_arquivo_egt(xls_bytes, nome_arquivo="Amostra_Mel.xls", usar_virgula_rotulo=True)
        assert lido.formato == "xls"
        assert "Calc" in lido.abas_ignoradas
        assert "Settings" in lido.abas_ignoradas
        assert len(lido.curvas) == 2

        c0, c1 = lido.curvas
        assert c0.aba == "Data" and c0.vds == pytest.approx(1.0)
        assert c1.aba == "Append1" and c1.vds == pytest.approx(2.0)
        assert c0.rotulo_padrao == "Amostra_Mel | VDS = 1,0 V"
        assert c1.rotulo_padrao == "Amostra_Mel | VDS = 2,0 V"
        assert c1.metadados_settings.get("Test Name") == "Transfer#1@1"
        assert c1.metadados_settings.get("Dual Sweep Mode") == "Enabled"
        assert c1.metadados_settings.get("Step") == "0.05"
        assert c1.metadados_settings.get("Hold Time") == "4"
        assert c1.metadados_settings.get("Sweep Delay") == "1"
        assert c1.metadados_settings.get("Last Executed") == "05/08/2026 11:15:43"

    def test_erro_gracioso_sem_xlrd_e_fallback_csv(self, monkeypatch):
        real_find_spec = egt.importlib.util.find_spec

        def _fake_find_spec(name, *args, **kwargs):
            if name == "xlrd":
                return None
            return real_find_spec(name, *args, **kwargs)

        monkeypatch.setattr(egt.importlib.util, "find_spec", _fake_find_spec)
        with pytest.raises(ValueError, match="xlrd"):
            egt.ler_arquivo_egt(b"dummy-xls", nome_arquivo="teste.xls")

        # Fallback CSV com aliases alternativos
        df_csv = _gerar_curva_egt_sintetica(vds=1.5, dupla=True)
        csv_txt = df_csv.rename(columns={"VGS": "Gate Voltage", "IDS": "Drain Current", "IGS": "Ig"}).to_csv(index=False)
        lido_csv = egt.ler_arquivo_egt(csv_txt.encode("utf-8"), nome_arquivo="Molasses_VDS1.5V.csv", usar_virgula_rotulo=False)
        assert len(lido_csv.curvas) == 1
        assert lido_csv.curvas[0].vds == pytest.approx(1.5)


class TestPlotagemEExportacaoZip:
    def test_figuras_origin_e_zip_em_memoria_sem_mutar_cfg_plot(self):
        cfg = _cfg_plot_padrao(usar_virgula=True)
        cfg_copia = dict(cfg)

        c1 = egt.CurvaEGTCarregada(
            arquivo="honey.xls",
            amostra="Honey",
            aba="Data",
            vds=1.0,
            df=_gerar_curva_egt_sintetica(vds=1.0, vth_ida=0.9, vth_volta=0.55),
            rotulo_padrao="Honey | VDS = 1,0 V",
        )
        c2 = egt.CurvaEGTCarregada(
            arquivo="honey.xls",
            amostra="Honey",
            aba="Append1",
            vds=2.0,
            df=_gerar_curva_egt_sintetica(vds=2.0, vth_ida=0.8, vth_volta=0.45, k_lin=6.0e-5),
            rotulo_padrao="Honey | VDS = 2,0 V",
        )

        res1 = egt.analisar_curva_egt(c1)
        res2 = egt.analisar_curva_egt(c2)

        fig_main = egt.plotar_transferencia_double_y(
            [res1, res2],
            cfg,
            mostrar_trechos="ida_volta",
            mostrar_igs=True,
            rotulo_interno="Kraft Paper",
            acoplar_eixos_y=True,
        )
        assert len(fig_main.axes) == 2
        assert fig_main.axes[0].get_ylim() == fig_main.axes[1].get_ylim()
        plt.close(fig_main)

        fig_uncoupled = egt.plotar_transferencia_double_y(
            [res1, res2],
            cfg,
            acoplar_eixos_y=False,
            ylim_ids=(1e-11, 1e-2),
            ylim_igs=(1e-10, 1e-5),
        )
        assert fig_uncoupled.axes[0].get_ylim() == pytest.approx((1e-11, 1e-2))
        assert fig_uncoupled.axes[1].get_ylim() == pytest.approx((1e-10, 1e-5))
        plt.close(fig_uncoupled)

        fig_aud = egt.plotar_auditoria_ajustes(res1, cfg, mostrar_volta=True)
        assert len(fig_aud.axes) == 3
        plt.close(fig_aud)

        fig_vds = egt.plotar_evolucao_vds([res1, res2], cfg)
        assert len(fig_vds.axes) >= 4
        plt.close(fig_vds)

        # Garante que cfg_plot não foi mutado
        assert cfg == cfg_copia

        df_resumo = egt.montar_tabela_resumo_egt([res1, res2], usar_virgula=True)
        zip_bytes = egt.construir_pacote_zip_egt(
            [res1, res2],
            df_resumo,
            cfg,
            opts_plot={"mostrar_trechos": "ida_volta", "mostrar_igs": True, "rotulo_interno": "Kraft Paper"},
            modo_trabalho="variacao_vds",
        )

        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            nomes = set(zf.namelist())
            assert "MANIFEST.json" in nomes
            assert "tabelas/resumo_parametros_egt.csv" in nomes
            assert "figuras/transferencia_double_y.png" in nomes
            assert "figuras/evolucao_parametros_vds.png" in nomes
            assert any(n.startswith("dados/") and n.endswith("_tratada.csv") for n in nomes)

            manifesto = json.loads(zf.read("MANIFEST.json").decode("utf-8"))
            assert manifesto["metadados"]["n_curvas"] == 2

            csv_tratado = next(n for n in nomes if n.endswith("_tratada.csv"))
            df_trat = pd.read_csv(io.BytesIO(zf.read(csv_tratado)))
            for col in ("VGS", "IDS", "|IDS|", "log10_|IDS|", "sqrt_|IDS|", "gm_uS", "|IGS|", "trecho"):
                assert col in df_trat.columns
            assert set(df_trat["trecho"].unique()) == {"ida", "volta"}


class TestIntegracaoLoteEGT:
    def test_lote_egt_csv_simples_registra_metricas_e_figuras(self):
        R.limpar(tudo=True)
        try:
            df_curva = _gerar_curva_egt_sintetica(dupla=True, vds=1.2)
            csv_bytes = df_curva.to_csv(index=False).encode("utf-8")

            tec = egt.get_batch_spec()
            catalogo = {"egt": tec}
            linhas = [
                L.LinhaPlano(
                    arquivo="AmostraA_egt.csv",
                    hash="h_csv",
                    amostra="AmostraA",
                    tecnica="egt",
                )
            ]
            res_lote = L.processar_lote(linhas, catalogo, lambda l: csv_bytes)
            assert res_lote.totais(linhas)["arquivos_ok"] == 1

            reg = R.obter("AmostraA", egt.TEC_EGT)
            assert reg is not None
            assert math.isfinite(reg.metricas["Ion_Ioff"])
            assert math.isfinite(reg.metricas["SS_ida_mV_dec"])
            assert math.isfinite(reg.metricas["Vth_ida_V"])
            assert math.isfinite(reg.metricas["gm_max_ida_uS"])
            assert math.isfinite(reg.metricas["Delta_Vth_V"])

            subs = L.calcular_grupo(linhas, tec, lambda l: csv_bytes, tec.parametros_padrao)
            assert len(subs) == 1
            cfg = _cfg_plot_padrao(usar_virgula=False)

            fig1 = tec.gerar_saida(subs[0], "transferencia_double_y", cfg)
            assert len(fig1.axes) == 2
            plt.close(fig1)

            fig2 = tec.gerar_saida(subs[0], "auditoria_ajustes", cfg)
            assert len(fig2.axes) == 3
            plt.close(fig2)
        finally:
            R.limpar(tudo=True)

    def test_lote_egt_xls_multi_aba_vds_grupo_e_zip_extra(self):
        pytest.importorskip("xlrd")
        R.limpar(tudo=True)
        try:
            df_v1 = _gerar_curva_egt_sintetica(vth_ida=0.70, vth_volta=0.45, vds=0.5)
            df_v2 = _gerar_curva_egt_sintetica(vth_ida=0.90, vth_volta=0.60, vds=1.5)

            def _tabela(df: pd.DataFrame) -> List[List[Any]]:
                return [["BaseV", "CollectorI", "CollectorV", "BaseI"]] + [
                    [float(r.VGS), float(r.IDS), float(r.VDS), float(r.IGS)] for r in df.itertuples()
                ]

            xls_bytes = _criar_xls_keithley_bytes(
                [
                    ("Settings", [["Test Name", "transfer-vds"]]),
                    ("Calc", [["Resumo", 123]]),
                    ("Data", _tabela(df_v1)),
                    ("Append1", _tabela(df_v2)),
                ]
            )
            tec = egt.get_batch_spec()
            catalogo = {"egt": tec}
            linhas = [
                L.LinhaPlano(arquivo="KraftA_vds.xls", hash="hx1", amostra="KraftA", tecnica="egt", grupo_grafico=1),
                L.LinhaPlano(arquivo="KraftB_vds.xls", hash="hx2", amostra="KraftB", tecnica="egt", grupo_grafico=1),
            ]
            arquivos = {"KraftA_vds.xls": xls_bytes, "KraftB_vds.xls": xls_bytes}

            res_lote = L.processar_lote(linhas, catalogo, lambda l: arquivos[l.arquivo])
            assert res_lote.totais(linhas)["arquivos_ok"] == 2
            assert res_lote.totais(linhas)["registros"] == 4

            reg_a_05 = R.obter("KraftA · VDS=0.5V", egt.TEC_EGT)
            reg_a_15 = R.obter("KraftA · VDS=1.5V", egt.TEC_EGT)
            assert reg_a_05 is not None and reg_a_15 is not None
            assert reg_a_05.metricas["VDS_V"] == pytest.approx(0.5)
            assert reg_a_15.metricas["VDS_V"] == pytest.approx(1.5)

            subs_a = L.calcular_grupo([linhas[0]], tec, lambda l: arquivos[l.arquivo], tec.parametros_padrao)
            subs_b = L.calcular_grupo([linhas[1]], tec, lambda l: arquivos[l.arquivo], tec.parametros_padrao)
            cfg = _cfg_plot_padrao(usar_virgula=True)

            fig_evol = tec.gerar_saida(subs_a[0], "evolucao_vds", cfg)
            assert len(fig_evol.axes) >= 4
            plt.close(fig_evol)

            fig_grp = L.gerar_figura_grupo_tecnica(
                tec,
                [("KraftA", subs_a[0]), ("KraftB", subs_b[1])],
                "transferencia_double_y",
                cfg,
                rotulos_custom={"KraftA": "Ref. Kraft"},
                titulo_custom="Comparativo EGT em Lote",
            )
            assert fig_grp.axes[0].get_title() == "Comparativo EGT em Lote"
            plt.close(fig_grp)

            pacote = PE.PacoteExportacaoZip(cfg)
            tec.exportar_zip_extra(pacote, [("KraftA", subs_a), ("KraftB", subs_b)], cfg, tec.parametros_padrao)
            zip_bytes = pacote.finalizar()
            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                nomes = set(zf.namelist())
                assert "tabelas/egt_resumo_lote.csv" in nomes
                tratados = [n for n in nomes if n.startswith("dados/egt/") and n.endswith("_tratada.csv")]
                assert len(tratados) == 4
        finally:
            R.limpar(tudo=True)


