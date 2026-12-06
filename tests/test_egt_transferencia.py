# -*- coding: utf-8 -*-
"""
tests/test_egt_transferencia.py
Testes unitários para o add-on `community_addons/addon_egt_transferencia.py`:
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
            assert "figuras/legenda_transferencia.png" in nomes
            assert "figuras/comparacao_figuras_merito.png" in nomes


class TestMobilidadePortadores:
    @pytest.mark.parametrize(
        "w,slope,const_esp,mu_esp",
        [
            (2.0, 8.0e-4, 100000.0, 0.064),
            (1.5, 0.0025, 400000.0 / 3.0, 0.8333333333333334),
            (1.25, 0.003, 160000.0, 1.44),
            (1.0, 0.002, 200000.0, 0.8),
        ],
    )
    def test_casos_referencia_planilha_origin(self, w, slope, const_esp, mu_esp):
        mob = egt.calcular_mobilidade_saturacao(
            slope,
            w=w,
            l=0.5,
            ci=5.0e-6,
            unidade_w="mm",
            unidade_l="mm",
            unidade_ci="F/cm²",
        )
        assert mob is not None
        assert mob.constante_cm2_F == pytest.approx(const_esp, rel=1e-12)
        assert mob.mu_sat_cm2_Vs == pytest.approx(mu_esp, rel=1e-12)
        assert mob.mu_ci_A_V2 == pytest.approx((2.0 * 0.5 / w) * (slope ** 2), rel=1e-12)

    def test_conversao_unidades_e_sem_ci_e_integracao_override(self):
        # Mesma razão física: W = 2000 µm (= 2 mm), L = 500 µm (= 0,5 mm), Ci = 5 µF/cm² (= 5e-6 F/cm²)
        mob_um = egt.calcular_mobilidade_saturacao(
            8.0e-4,
            w=2000.0,
            l=0.5,
            ci=5.0,
            unidade_w="µm",
            unidade_l="mm",
            unidade_ci="µF/cm²",
        )
        assert mob_um is not None
        assert mob_um.constante_cm2_F == pytest.approx(100000.0, rel=1e-12)
        assert mob_um.mu_sat_cm2_Vs == pytest.approx(0.064, rel=1e-12)

        # Sem Ci -> calcula apenas mu*Ci
        mob_sem_ci = egt.calcular_mobilidade_saturacao(8.0e-4, w=2.0, l=0.5, ci=None, unidade_w="mm")
        assert mob_sem_ci is not None
        assert mob_sem_ci.ci_F_cm2 is None
        assert math.isnan(mob_sem_ci.constante_cm2_F)
        assert math.isnan(mob_sem_ci.mu_sat_cm2_Vs)
        assert mob_sem_ci.mu_ci_A_V2 == pytest.approx(0.5 * (8.0e-4) ** 2, rel=1e-12)

        # Integração em analisar_curva_egt + reação a override manual de Vth + tabela resumo
        df = _gerar_curva_egt_sintetica(vth_ida=0.90, vth_volta=0.55, dupla=True, k_lin=4.0e-5)
        curva = egt.CurvaEGTCarregada(arquivo="m.xls", amostra="Mel", aba="Data", vds=1.5, df=df)
        res_auto = egt.analisar_curva_egt(curva, w=2.0, l=0.5, ci=5.0, unidade_w="mm", unidade_ci="µF/cm²")
        res_ovr = egt.analisar_curva_egt(
            curva,
            faixa_vth_ida=(1.6, 2.6),
            w=2.0,
            l=0.5,
            ci=5.0,
            unidade_w="mm",
            unidade_ci="µF/cm²",
        )
        assert res_auto.ida.mobilidade is not None
        assert res_auto.volta is not None and res_auto.volta.mobilidade is not None
        assert res_ovr.ida.mobilidade is not None
        assert res_ovr.ida.vth_ajuste is not None and res_ovr.ida.vth_ajuste.manual is True
        assert res_ovr.ida.mobilidade.mu_sat_cm2_Vs > 0.0

        df_tab = egt.montar_tabela_resumo_egt([res_auto], usar_virgula=False)
        for col in (
            "W",
            "Canais",
            "W_eff",
            "L",
            "W_eff/L",
            "Origem Geometria",
            "Ci (F/cm²)",
            "Slope sqrt(|IDS|) Ida (A^1/2/V)",
            "Constante 2L/(W*Ci) (cm²/F)",
            "mu*Ci Ida (A/V²)",
            "Mobilidade Ida (cm²/V.s)",
            "Mobilidade Volta (cm²/V.s)",
        ):
            assert col in df_tab.columns
        assert df_tab["Canais"].iloc[0] == 1
        assert df_tab["W_eff"].iloc[0] == pytest.approx(2.0)
        assert df_tab["W_eff/L"].iloc[0] == pytest.approx(4.0)
        assert df_tab["Ci (F/cm²)"].iloc[0] == pytest.approx(5.0e-6)
        assert df_tab["Mobilidade Ida (cm²/V.s)"].iloc[0] == pytest.approx(res_auto.ida.mobilidade.mu_sat_cm2_Vs)
        assert df_tab["Mobilidade Volta (cm²/V.s)"].iloc[0] == pytest.approx(res_auto.volta.mobilidade.mu_sat_cm2_Vs)

    def test_mobilidade_unidades_independentes_e_interdigitado_e_alerta_inversao(self):
        # 1) Preset Ossila ITO Interdigitado: W = 30 mm, L = 50 µm, n_canais = 1 -> W_eff/L = 600
        mob_ossila = egt.calcular_mobilidade_saturacao(
            8.0e-4,
            w=30.0,
            l=50.0,
            ci=5.0,
            unidade_w="mm",
            unidade_l="µm",
            unidade_ci="µF/cm²",
            n_canais=1,
        )
        assert mob_ossila is not None
        assert mob_ossila.n_canais == 1
        assert mob_ossila.w_eff == pytest.approx(30.0, rel=1e-12)
        assert mob_ossila.razao_w_l == pytest.approx(600.0, rel=1e-12)
        assert mob_ossila.raz_l_w == pytest.approx(1.0 / 600.0, rel=1e-12)
        assert mob_ossila.alerta_l_maior_w is False

        # 2) IDE customizado: W_dedo = 1 mm, L = 250 µm, 10 dedos -> 9 canais -> W_eff = 9 mm -> W_eff/L = 36
        assert egt.calcular_canais_ide(10) == 9
        mob_ide_dedos = egt.calcular_mobilidade_saturacao(
            1.2e-3,
            w=1.0,
            l=250.0,
            ci=5.0,
            unidade_w="mm",
            unidade_l="µm",
            unidade_ci="µF/cm²",
            n_dedos=10,
        )
        mob_ide_canais = egt.calcular_mobilidade_saturacao(
            1.2e-3,
            w=1.0,
            l=250.0,
            ci=5.0,
            unidade_w="mm",
            unidade_l="µm",
            unidade_ci="µF/cm²",
            n_canais=9,
        )
        assert mob_ide_dedos is not None and mob_ide_canais is not None
        assert mob_ide_dedos.n_canais == 9
        assert mob_ide_dedos.w_eff == pytest.approx(9.0, rel=1e-12)
        assert mob_ide_dedos.razao_w_l == pytest.approx(36.0, rel=1e-12)
        assert mob_ide_dedos.alerta_l_maior_w is False
        assert mob_ide_dedos.mu_sat_cm2_Vs == pytest.approx(mob_ide_canais.mu_sat_cm2_Vs, rel=1e-12)
        const_esp_ide = (2.0 / 36.0) / 5.0e-6
        assert mob_ide_canais.constante_cm2_F == pytest.approx(const_esp_ide, rel=1e-12)
        assert mob_ide_canais.mu_sat_cm2_Vs == pytest.approx(const_esp_ide * (1.2e-3) ** 2, rel=1e-12)

        # 3) Trava de inversão L > W_eff: W = 0,25 mm, L = 1 mm
        mob_inv = egt.calcular_mobilidade_saturacao(
            8.0e-4,
            w=0.25,
            l=1.0,
            ci=5.0,
            unidade_w="mm",
            unidade_l="mm",
            unidade_ci="µF/cm²",
        )
        assert mob_inv is not None
        assert mob_inv.alerta_l_maior_w is True
        assert mob_inv.razao_w_l == pytest.approx(0.25, rel=1e-12)
        assert mob_inv.aviso is not None and "L > W_eff" in mob_inv.aviso

        # 4) Propagação completa para ResultadoCurvaEGT e tabela resumo com origem medida
        df = _gerar_curva_egt_sintetica(vth_ida=0.85, vth_volta=0.50, dupla=True, k_lin=5.0e-5)
        curva = egt.CurvaEGTCarregada(arquivo="ide.xls", amostra="ZnO_IDE", aba="Data", vds=1.5, df=df)
        res_ide = egt.analisar_curva_egt(
            curva,
            w=1.0,
            l=250.0,
            ci=5.0,
            unidade_w="mm",
            unidade_l="µm",
            unidade_ci="µF/cm²",
            n_canais=9,
            origem_geometria="Medida (microscopia)",
        )
        assert res_ide.n_canais == 9
        assert res_ide.w_eff == pytest.approx(9.0)
        assert res_ide.origem_geometria == "Medida (microscopia)"
        df_res = egt.montar_tabela_resumo_egt([res_ide], usar_virgula=False)
        assert df_res["Canais"].iloc[0] == 9
        assert df_res["W_eff"].iloc[0] == pytest.approx(9.0)
        assert df_res["W_eff/L"].iloc[0] == pytest.approx(36.0)
        assert df_res["Origem Geometria"].iloc[0] == "Medida (microscopia)"


class TestComparacaoFigurasMeritoELegenda:
    def _resultados_amostras(self) -> List[egt.ResultadoCurvaEGT]:
        especs = [
            ("Honey", "Data", 1.0, 0.90, 0.55, 4.0e-5, 2.0),
            ("Honey", "Append1", 1.5, 0.85, 0.50, 5.0e-5, 2.0),
            ("Molasses", "Data", 1.0, 0.65, 0.35, 7.0e-5, 1.5),
            ("Molasses", "Append1", 1.5, 0.60, 0.30, 8.0e-5, 1.5),
        ]
        out: List[egt.ResultadoCurvaEGT] = []
        for am, aba, vds, vi, vv, k, w in especs:
            c = egt.CurvaEGTCarregada(
                arquivo=f"{am}.xls",
                amostra=am,
                aba=aba,
                vds=vds,
                df=_gerar_curva_egt_sintetica(vds=vds, vth_ida=vi, vth_volta=vv, k_lin=k, dupla=True),
                rotulo_padrao=f"{am} | VDS = {vds:.1f} V",
            )
            out.append(egt.analisar_curva_egt(c, w=w, l=0.5, ci=5.0, unidade_w="mm", unidade_ci="µF/cm²"))
        return out

    def _resultados_grade_amostras_vds(self) -> List[egt.ResultadoCurvaEGT]:
        especs = [
            ("T11", "Data", 1.0, 0.90, 0.55, 4.0e-5, 2.0),
            ("T11", "Rep", 1.0, 0.80, 0.45, 5.0e-5, 2.0),  # réplica no mesmo (T11, 1.0 V)
            ("T11", "Append1", 1.5, 0.85, 0.50, 5.5e-5, 2.0),
            ("T11", "Append2", 2.0, 0.78, 0.42, 6.2e-5, 2.0),
            ("T21", "Data", 1.0, 0.70, 0.40, 6.5e-5, 2.0),
            ("T21", "Append1", 1.5, 0.65, 0.35, 7.2e-5, 2.0),
            ("T21", "Append2", 2.0, 0.60, 0.30, 8.0e-5, 2.0),
            ("T31", "Data", 1.0, 0.95, 0.60, 3.8e-5, 2.0),
            ("T31", "Append1", 1.5, 0.88, 0.54, 4.6e-5, 2.0),
            ("T31", "Append2", 2.0, 0.82, 0.48, 5.3e-5, 2.0),
        ]
        out: List[egt.ResultadoCurvaEGT] = []
        for am, aba, vds, vi, vv, k, w in especs:
            c = egt.CurvaEGTCarregada(
                arquivo=f"{am}_{aba}.xls",
                amostra=am,
                aba=aba,
                vds=vds,
                df=_gerar_curva_egt_sintetica(vds=vds, vth_ida=vi, vth_volta=vv, k_lin=k, dupla=True),
                rotulo_padrao=f"{am} | VDS = {vds:.1f} V",
            )
            out.append(egt.analisar_curva_egt(c, w=w, l=0.5, ci=5.0, unidade_w="mm", unidade_l="mm", unidade_ci="µF/cm²"))
        return out

    def test_comparacao_nunca_mistura_vds_e_agrupa_mesmo_par_amostra_vds(self):
        cfg = _cfg_plot_padrao(usar_virgula=True)
        resultados = self._resultados_amostras()  # Honey@1.0, Honey@1.5, Molasses@1.0, Molasses@1.5

        # Mesmo com agrupar_por_amostra=True, VDS diferentes NUNCA são misturados
        fig_dist = egt.plotar_comparacao_figuras_merito(
            resultados,
            cfg,
            agrupar_por_amostra=True,
            incluir_volta=True,
        )
        axes_vis = [ax for ax in fig_dist.axes if ax.get_visible()]
        assert len(axes_vis) == 6  # grade 2x3
        # Linha superior (0..2) tem xticklabels suprimidos; linha inferior (3..5) exibe rótulos
        for ax_top in axes_vis[:3]:
            assert all(t.get_text() == "" for t in ax_top.get_xticklabels())
        labels_inf = [t.get_text() for t in axes_vis[3].get_xticklabels()]
        assert len(labels_inf) == 4
        assert all("(n=" not in lb for lb in labels_inf)
        plt.close(fig_dist)

        # Réplicas com o MESMO (Amostra, VDS) são agregadas em média ± DP
        c_rep1 = resultados[0]
        df_rep2 = _gerar_curva_egt_sintetica(vds=1.0, vth_ida=0.72, vth_volta=0.40, k_lin=6.0e-5, dupla=True)
        res_rep2 = egt.analisar_curva_egt(
            egt.CurvaEGTCarregada(
                arquivo="Honey_rep.xls",
                amostra="Honey",
                aba="Data",
                vds=1.0,
                df=df_rep2,
                rotulo_padrao="Honey | VDS = 1.0 V",
            ),
            w=2.0,
            l=0.5,
            ci=5.0,
            unidade_w="mm",
            unidade_l="mm",
            unidade_ci="µF/cm²",
        )
        fig_rep = egt.plotar_comparacao_figuras_merito(
            [c_rep1, res_rep2, resultados[1]],
            cfg,
            agrupar_por_amostra=True,
            incluir_volta=False,
        )
        axes_rep = [ax for ax in fig_rep.axes if ax.get_visible()]
        labels_rep = [t.get_text() for t in axes_rep[3].get_xticklabels()]
        assert len(labels_rep) == 2  # (Honey, 1.0 V) (n=2) e (Honey, 1.5 V)
        assert any("(n=2)" in lb for lb in labels_rep)
        # Barra média para Vth Ida em (Honey, 1.0 V) deve coincidir com a média exata das duas réplicas
        vth_esp = float(np.mean([c_rep1.ida.vth_ajuste.valor_parametro, res_rep2.ida.vth_ajuste.valor_parametro]))
        ax_vth = axes_rep[2]  # Vth está no índice 2 (ion_ioff=0, ss=1, vth=2)
        alturas_vth = [p.get_height() for p in ax_vth.patches]
        assert alturas_vth[0] == pytest.approx(vth_esp, rel=1e-6)
        plt.close(fig_rep)

    def test_comparacao_tres_modos_filtro_vds_e_supressao_linha_superior(self):
        cfg = _cfg_plot_padrao(usar_virgula=True)
        resultados = self._resultados_grade_amostras_vds()

        # 1) Modo por_curva: rótulos encurtados com '\n' e supressão de xticklabels na linha superior (grade 2x2)
        fig_curva = egt.plotar_comparacao_figuras_merito(
            resultados[:4],
            cfg,
            modo_comparacao="por_curva",
            incluir_volta=True,
            metricas=["ion_ioff", "ss", "vth", "gm_max"],
        )
        axes_2x2 = [ax for ax in fig_curva.axes if ax.get_visible()]
        assert len(axes_2x2) == 4
        for ax_top in axes_2x2[:2]:
            assert all(t.get_text() == "" for t in ax_top.get_xticklabels())
            assert len(ax_top.get_xticks()) == 4
        labels_2x2 = [t.get_text() for t in axes_2x2[2].get_xticklabels()]
        assert len(labels_2x2) == 4
        assert all("\n" in lb and "VDS =" not in lb for lb in labels_2x2)
        plt.close(fig_curva)

        # 2) Modo amostra_x_vds: apenas nomes de amostras no eixo X + legenda global única + sem mistura de VDS
        fig_axv = egt.plotar_comparacao_figuras_merito(
            resultados,
            cfg,
            modo_comparacao="amostra_x_vds",
            incluir_volta=True,
        )
        axes_axv = [ax for ax in fig_axv.axes if ax.get_visible()]
        assert len(axes_axv) == 6
        assert len(fig_axv.legends) == 1
        leg_texts = [t.get_text() for t in fig_axv.legends[0].get_texts()]
        assert any("1,0 V" in tx for tx in leg_texts)
        assert any("1,5 V" in tx for tx in leg_texts)
        assert any("2,0 V" in tx for tx in leg_texts)
        for ax in axes_axv:
            assert ax.get_legend() is None
        for ax_top in axes_axv[:3]:
            assert all(t.get_text() == "" for t in ax_top.get_xticklabels())
        labels_axv = [t.get_text() for t in axes_axv[3].get_xticklabels()]
        assert labels_axv == ["T11", "T21", "T31"]
        plt.close(fig_axv)

        # 3) Modo media_por_vds: agrega amostras por cada valor de VDS
        fig_vds = egt.plotar_comparacao_figuras_merito(
            resultados,
            cfg,
            modo_comparacao="media_por_vds",
            incluir_volta=False,
        )
        axes_vds = [ax for ax in fig_vds.axes if ax.get_visible()]
        assert len(axes_vds) == 6
        labels_vds = [t.get_text() for t in axes_vds[4].get_xticklabels()]
        assert len(labels_vds) == 3
        assert "1,0 V\n(n=4)" in labels_vds
        assert "1,5 V\n(n=3)" in labels_vds
        assert "2,0 V\n(n=3)" in labels_vds
        plt.close(fig_vds)

        # 4) Filtro de VDS + propagação no pacote ZIP
        fig_filt = egt.plotar_comparacao_figuras_merito(
            resultados,
            cfg,
            modo_comparacao="por_curva",
            vds_filtro=1.5,
            incluir_volta=False,
        )
        axes_f = [ax for ax in fig_filt.axes if ax.get_visible()]
        labels_f = [t.get_text() for t in axes_f[3].get_xticklabels()]
        assert len(labels_f) == 3
        assert all("1.5 V" in lb and "\n" in lb for lb in labels_f)
        plt.close(fig_filt)

        df_resumo = egt.montar_tabela_resumo_egt(resultados, usar_virgula=True)
        zip_bytes = egt.construir_pacote_zip_egt(
            resultados,
            df_resumo,
            cfg,
            opts_plot={
                "cmp_modo": "amostra_x_vds",
                "cmp_vds_filtro": 1.5,
                "cmp_incluir_volta": False,
                "preset_geometria": "ossila_ito_ide",
                "origem_geometria": "Nominal (desenho)",
                "unidade_w": "mm",
                "unidade_l": "µm",
                "unidade_ci": "µF/cm²",
            },
        )
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            nomes = set(zf.namelist())
            assert "figuras/comparacao_figuras_merito.png" in nomes
            manifesto = json.loads(zf.read("MANIFEST.json").decode("utf-8"))
            assert manifesto["metadados"]["geometria"]["preset"] == "ossila_ito_ide"
            assert manifesto["metadados"]["opcoes_grafico"]["cmp_modo"] == "amostra_x_vds"
            assert manifesto["metadados"]["opcoes_grafico"]["cmp_vds_filtro"] == 1.5

    def test_diferenciar_ida_volta_posicoes_legenda_e_legenda_isolada(self):
        cfg = _cfg_plot_padrao(usar_virgula=False)
        resultados = self._resultados_amostras()[:2]

        fig_diff = egt.plotar_transferencia_double_y(
            resultados,
            cfg,
            diferenciar_ida_volta=True,
            legenda_loc="fora_direita",
        )
        ax_left = fig_diff.axes[0]
        ax_right = fig_diff.axes[1]
        linestyles_left = [ln.get_linestyle() for ln in ax_left.get_lines()]
        assert "-" in linestyles_left and "--" in linestyles_left
        assert ax_right.get_legend() is not None
        plt.close(fig_diff)

        for pos in ("fora_acima", "fora_abaixo"):
            fig_ext = egt.plotar_transferencia_double_y(resultados, cfg, legenda_loc=pos)
            assert fig_ext.axes[1].get_legend() is not None
            plt.close(fig_ext)

        fig_oculto = egt.plotar_transferencia_double_y(resultados, cfg, legenda_loc="ocultar")
        assert fig_oculto.axes[0].get_legend() is None
        assert fig_oculto.axes[1].get_legend() is None
        plt.close(fig_oculto)

        fig_leg = egt.plotar_legenda_isolada(
            resultados,
            cfg,
            mostrar_igs=True,
            mostrar_marcadores=True,
            diferenciar_ida_volta=True,
            ncol=2,
        )
        leg = fig_leg.axes[0].get_legend()
        assert leg is not None
        assert len(leg.get_texts()) == 6  # 2x(Ida + Volta) + 2x IGS
        plt.close(fig_leg)


class TestRefinamentosTecnicos:
    def test_paridade_avisos_xlsx_e_fallback_metadados_nome(self, monkeypatch):
        df_ok = _gerar_curva_egt_sintetica(vds=1.5, dupla=True)
        rows_ok = [["CollectorI", "CollectorV", "BaseI", "BaseV"]] + [
            [float(r.IDS), float(r.VDS), float(r.IGS), float(r.VGS)] for r in df_ok.itertuples()
        ]
        rows_invalida = [["ColA", "ColB"], ["texto", "invalido"], ["x", "y"], ["z", "w"]]

        class _FakeWS:
            def __init__(self, rows):
                self._rows = rows

            def iter_rows(self, values_only=True):
                del values_only
                return iter(self._rows)

        class _FakeWB:
            def __init__(self):
                self.sheetnames = ["Data", "Auxiliar"]
                self._map = {"Data": _FakeWS(rows_ok), "Auxiliar": _FakeWS(rows_invalida)}

            def __getitem__(self, name):
                return self._map[name]

            def close(self):
                return None

        fake_openpyxl = type(sys)("openpyxl")
        fake_openpyxl.load_workbook = lambda *args, **kwargs: _FakeWB()
        monkeypatch.setitem(sys.modules, "openpyxl", fake_openpyxl)

        real_find_spec = egt.importlib.util.find_spec
        monkeypatch.setattr(
            egt.importlib.util,
            "find_spec",
            lambda name, *a, **kw: object() if name == "openpyxl" else real_find_spec(name, *a, **kw),
        )

        lido = egt.ler_arquivo_egt(b"fake-xlsx", nome_arquivo="Kraft_Mel_20260508.xlsx", usar_virgula_rotulo=True)
        assert lido.formato == "xlsx"
        assert "Auxiliar" in lido.abas_ignoradas
        assert any("Auxiliar" in av for av in lido.avisos)
        assert len(lido.curvas) == 1
        assert lido.curvas[0].metadados_settings.get("Origem Metadados") == "Nome do arquivo"
        assert lido.curvas[0].metadados_settings.get("Data") == "2026-05-08"

    def test_calcular_passo_slider_curtas_e_normais(self):
        v_curto_1 = np.linspace(0.0, 0.1, 21)
        step_1 = egt.calcular_passo_slider(0.0, 0.1, v_curto_1)
        assert 0.0 < step_1 < 0.01

        v_curto_2 = np.linspace(0.50, 0.52, 21)
        step_2 = egt.calcular_passo_slider(0.50, 0.52, v_curto_2)
        assert 0.0 < step_2 <= 0.001

        v_normal = np.linspace(-1.0, 3.0, 81)
        step_norm = egt.calcular_passo_slider(-1.0, 3.0, v_normal)
        assert step_norm == pytest.approx(0.05)

        step_sem_arr = egt.calcular_passo_slider(0.0, 0.02, None)
        assert 0.0 < step_sem_arr < 0.02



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

    def test_lote_egt_com_geometria_e_mobilidade_publica_metricas_pr2(self):
        R.limpar(tudo=True)
        try:
            df_curva = _gerar_curva_egt_sintetica(dupla=True, vds=1.0)
            csv_bytes = df_curva.to_csv(index=False).encode("utf-8")

            tec = egt.get_batch_spec()
            linhas = [
                L.LinhaPlano(
                    arquivo="Ossila_egt.csv",
                    hash="h_mob",
                    amostra="OssilaSample",
                    tecnica="egt",
                )
            ]
            res_lote = L.processar_lote(
                linhas,
                {"egt": tec},
                lambda l: csv_bytes,
                parametros={
                    "egt": {
                        "calcular_mobilidade": True,
                        "w": 30.0,
                        "unidade_w": "mm",
                        "l": 50.0,
                        "unidade_l": "µm",
                        "n_canais": 1,
                        "ci": 10.0,
                        "unidade_ci": "µF/cm²",
                    }
                },
            )
            assert res_lote.totais(linhas)["arquivos_ok"] == 1

            reg = R.obter("OssilaSample", egt.TEC_EGT)
            assert reg is not None
            assert reg.metricas["W_eff"] == pytest.approx(30.0)
            assert reg.metricas["Razao_Weff_L"] == pytest.approx(600.0)
            assert math.isfinite(reg.metricas["Slope_sqrt_IDS_ida"])
            assert math.isfinite(reg.metricas["mu_Ci_ida_A_V2"])
            assert math.isfinite(reg.metricas["mu_sat_ida_cm2_Vs"])
            assert reg.unidades["W_eff"] == "mm"
            assert reg.unidades["mu_sat_ida_cm2_Vs"] == "cm²/(V·s)"
        finally:
            R.limpar(tudo=True)

    def test_lote_egt_params_legados_none_e_curva_sem_vds(self):
        R.limpar(tudo=True)
        try:
            df_sem_vds = _gerar_curva_egt_sintetica(dupla=True).drop(columns=["VDS"])
            csv_bytes = df_sem_vds.to_csv(index=False).encode("utf-8")

            tec = egt.get_batch_spec()
            linhas = [
                L.LinhaPlano(
                    arquivo="SemVDS_egt.csv",
                    hash="h_sem_vds",
                    amostra="AmostraSemVDS",
                    tecnica="egt",
                )
            ]
            params_legado = {
                "tipo_canal": None,
                "janela_ss": None,
                "r2_min_ss": None,
                "janela_vth": None,
                "r2_min_vth": None,
                "savgol_window": None,
                "ignorar_bordas_gm": None,
                "unidade_w": None,
                "unidade_l": None,
                "unidade_ci": None,
                "n_canais": None,
            }
            res_lote = L.processar_lote(linhas, {"egt": tec}, lambda l: csv_bytes, parametros={"egt": params_legado})
            assert res_lote.totais(linhas)["arquivos_ok"] == 1

            reg = R.obter("AmostraSemVDS", egt.TEC_EGT)
            assert reg is not None
            assert "VDS_V" not in reg.metricas

            subs = L.calcular_grupo(linhas, tec, lambda l: csv_bytes, params_legado)
            cfg = _cfg_plot_padrao(usar_virgula=False)

            with pytest.raises(ValueError, match="VDS"):
                tec.gerar_saida(subs[0], "evolucao_vds", cfg)

            for sid in ("transferencia_double_y", "legenda_isolada"):
                fig = tec.gerar_saida(subs[0], sid, cfg)
                assert fig.patch.get_facecolor()[:3] == pytest.approx((1.0, 1.0, 1.0))
                plt.close(fig)
            assert plt.get_fignums() == []
        finally:
            R.limpar(tudo=True)

    def test_lote_egt_vds_iguais_rejeita_evolucao_e_suporta_comparacao_e_legenda_externa(self):
        R.limpar(tudo=True)
        try:
            df1 = _gerar_curva_egt_sintetica(vds=1.0, vth_ida=0.70)
            df2 = _gerar_curva_egt_sintetica(vds=1.0, vth_ida=0.90)
            b1 = df1.to_csv(index=False).encode("utf-8")
            b2 = df2.to_csv(index=False).encode("utf-8")

            c1 = egt.CurvaEGTCarregada(arquivo="a1.csv", amostra="A1", aba="Dados", vds=1.0, df=df1, rotulo_padrao="A1")
            c2 = egt.CurvaEGTCarregada(arquivo="a2.csv", amostra="A2", aba="Dados", vds=1.0, df=df2, rotulo_padrao="A2")
            cfg = _cfg_plot_padrao(usar_virgula=False)
            with pytest.raises(ValueError, match="distintos"):
                egt.plotar_evolucao_vds([egt.analisar_curva_egt(c1), egt.analisar_curva_egt(c2)], cfg)

            tec = egt.get_batch_spec()
            linhas = [
                L.LinhaPlano(arquivo="a1_egt.csv", hash="h1", amostra="A1", tecnica="egt", grupo_grafico=1),
                L.LinhaPlano(arquivo="a2_egt.csv", hash="h2", amostra="A2", tecnica="egt", grupo_grafico=1),
            ]
            arquivos = {"a1_egt.csv": b1, "a2_egt.csv": b2}
            params = {**tec.parametros_padrao, "legenda_loc": "fora_direita", "diferenciar_ida_volta": True}
            subs1 = L.calcular_grupo([linhas[0]], tec, lambda l: arquivos[l.arquivo], params)
            subs2 = L.calcular_grupo([linhas[1]], tec, lambda l: arquivos[l.arquivo], params)

            for sid in ("transferencia_double_y", "comparacao_merito", "legenda_isolada"):
                fig = L.gerar_figura_grupo_tecnica(
                    tec,
                    [("A1", subs1[0]), ("A2", subs2[0])],
                    sid,
                    cfg,
                    rotulos_custom={"A1": "Kraft A1"},
                    titulo_custom="Grupo Externo",
                )
                assert fig.patch.get_facecolor()[:3] == pytest.approx((1.0, 1.0, 1.0))
                plt.close(fig)
            assert plt.get_fignums() == []
        finally:
            R.limpar(tudo=True)

    def test_lote_egt_preparar_exibicao_deduplica_e_zip_extra_preserva_amostra_canonica(self):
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
                    ("Data", _tabela(df_v1)),
                    ("Append1", _tabela(df_v2)),
                ]
            )
            tec = egt.get_batch_spec()
            linha = L.LinhaPlano(
                arquivo="ArquivoBruto_k4200.xls",
                hash="hx_can",
                amostra="AmostraCanonica",
                tecnica="egt",
            )
            subs = L.calcular_grupo([linha], tec, lambda l: xls_bytes, tec.parametros_padrao)
            assert len(subs) == 2

            pares = tec.preparar_subs_exibicao(
                "AmostraCanonica",
                subs,
                ["transferencia_double_y", "evolucao_vds", "comparacao_merito"],
            )
            assert pares[0][1] == ["transferencia_double_y", "evolucao_vds", "comparacao_merito"]
            assert pares[1][1] == ["transferencia_double_y"]
            assert pares[0][0].dados["resultado"].curva.amostra == "AmostraCanonica"

            cfg = _cfg_plot_padrao(usar_virgula=False)
            pacote = PE.PacoteExportacaoZip(cfg)
            tec.exportar_zip_extra(pacote, [("AmostraCanonica", subs)], cfg, tec.parametros_padrao)
            zbytes = pacote.finalizar()

            with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
                nomes = set(zf.namelist())
                assert "tabelas/egt_resumo_lote.csv" in nomes
                assert "figuras/egt_legenda_transferencia.png" in nomes
                assert "figuras/egt_comparacao_figuras_merito.png" in nomes
                df_res = pd.read_csv(io.BytesIO(zf.read("tabelas/egt_resumo_lote.csv")))
                assert set(df_res["Amostra"].unique()) == {"AmostraCanonica"}
            assert plt.get_fignums() == []
        finally:
            R.limpar(tudo=True)


