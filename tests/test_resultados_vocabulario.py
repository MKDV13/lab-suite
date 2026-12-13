# -*- coding: utf-8 -*-
"""
tests/test_resultados_vocabulario.py
Testes cirúrgicos para constantes de técnica, equivalências aditivas e retrocompatibilidade
em `core/resultados.py`:
  - Novas constantes `TEC_IMPEDANCIA` e `TEC_EGT` alinhadas aos add-ons existentes
  - Preservação intacta das chaves nativas do ZView e de `report_extensions/`
  - Mapeamento aditivo de aliases/equivalências (incluindo isolamento de `R2` por técnica)
  - Compatibilidade com JSON legado (`SCHEMA = 1`) e consolidado genérico
  - Isolamento headless (`sys.modules["streamlit"] = None`) para importação e helpers puros
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from core import resultados as R  # noqa: E402
from addons import addon_impedancia_solartron as imp  # noqa: E402
from community_addons import addon_egt_transferencia as egt  # noqa: E402


class TestConstantesEExportacoesResultados:
    def test_constantes_tecnicas_completas_e_em_all(self):
        esperadas = {
            "TEC_IV": "I×V",
            "TEC_IT": "I×t",
            "TEC_EIS": "EIS",
            "TEC_EIS_EEC": "EIS-EEC",
            "TEC_ZVIEW": "ZView",
            "TEC_UVVIS": "UV-Vis",
            "TEC_IMPEDANCIA": imp.TEC_IMPEDANCIA,
            "TEC_EGT": egt.TEC_EGT,
        }
        for nome, valor in esperadas.items():
            assert getattr(R, nome) == valor
            assert nome in R.__all__

        for simbolo in (
            "EQUIVALENCIAS_METRICAS",
            "EQUIVALENCIAS_METRICAS_POR_TECNICA",
            "ALIASES_METRICAS",
            "nome_canonico_metrica",
            "aliases_metrica",
            "obter_metrica_equivalente",
        ):
            assert hasattr(R, simbolo)
            assert simbolo in R.__all__


class TestPreservacaoChavesZViewEExtensoes:
    def test_chaves_zview_e_extensoes_permanecem_intactas(self):
        R.limpar(tudo=True)
        try:
            zview_metricas = {
                "Rs": 12.5,
                "R1": 140.0,
                "CPE1-T": 2.3e-6,
                "CPE1-P": 0.88,
                "R2": 820.0,
                "CPE2-T": 5.1e-5,
                "CPE2-P": 0.79,
                "L1": 1.2e-7,
            }
            ext_it_metricas = {
                "t90": 3.4,
                "t_rec90": 5.1,
                "sensibilidade": 18.2,
                "foto_razao_on_off": 420.0,
            }
            ext_iv_metricas = {
                "R_s_pv": 14.0,
                "R_sh_pv": 4500.0,
                "R2": 0.9985,
            }

            R.registrar("Amostra_01", R.TEC_ZVIEW, zview_metricas, origem="addon_zview_preditor")
            R.registrar("Amostra_01", R.TEC_IT, ext_it_metricas, origem="addon_it_transiente")
            R.registrar("Amostra_01", R.TEC_IV, ext_iv_metricas, origem="addon_iv_dc")

            res_zv = R.obter("Amostra_01", R.TEC_ZVIEW)
            assert res_zv is not None
            assert set(res_zv.metricas.keys()) == set(zview_metricas.keys())
            assert res_zv.metricas == zview_metricas

            df_longo = R.para_dataframe("longo")
            metricas_longo_zv = set(df_longo[df_longo["Técnica"] == R.TEC_ZVIEW]["Métrica"])
            assert metricas_longo_zv == set(zview_metricas.keys())

            df_cons = R.para_dataframe("consolidado")
            assert len(df_cons) == 1
            for k in zview_metricas:
                assert f"{R.TEC_ZVIEW} · {k}" in df_cons.columns
            for k in ext_it_metricas:
                assert f"{R.TEC_IT} · {k}" in df_cons.columns
            for k in ext_iv_metricas:
                assert f"{R.TEC_IV} · {k}" in df_cons.columns

            payload = json.loads(R.exportar_json())
            por_tec = {rec["tecnica"]: rec["metricas"] for rec in payload["registros"]}
            assert por_tec[R.TEC_ZVIEW] == zview_metricas
            assert por_tec[R.TEC_IT] == ext_it_metricas
            assert por_tec[R.TEC_IV] == ext_iv_metricas
        finally:
            R.limpar(tudo=True)


class TestMapeamentoEquivalenciasAditivas:
    def test_aliases_canonicos_e_isolamento_de_r2(self):
        assert R.nome_canonico_metrica("Rs") == "R_s"
        assert R.nome_canonico_metrica("R_s") == "R_s"
        assert R.nome_canonico_metrica("CPE1-T") == "Q_1"
        assert R.nome_canonico_metrica("CPE1-P") == "n_1"
        assert R.nome_canonico_metrica("CPE2-T") == "Q_2"
        assert R.nome_canonico_metrica("CPE2-P") == "n_2"
        assert R.nome_canonico_metrica("L1") == "L_0"
        assert R.nome_canonico_metrica("Rct") == "R_ct"

        # R2 no ZView/EIS-EEC equivale ao resistor do 2º arco (R_2); em I×V/UV-Vis é R²
        assert R.nome_canonico_metrica("R2", tecnica=R.TEC_ZVIEW) == "R_2"
        assert R.nome_canonico_metrica("R2", tecnica=R.TEC_EIS_EEC) == "R_2"
        assert R.nome_canonico_metrica("R2", tecnica=R.TEC_IV) == "R2"
        assert R.nome_canonico_metrica("R2", tecnica=R.TEC_UVVIS) == "R2"
        assert R.nome_canonico_metrica("R2") == "R2"

        assert R.aliases_metrica("CPE1-T") == ("CPE1-T", "Q_1")
        assert R.aliases_metrica("Q_1") == ("Q_1", "CPE1-T")
        assert R.aliases_metrica("R2", tecnica=R.TEC_ZVIEW) == ("R2", "R_2")
        assert R.aliases_metrica("R2", tecnica=R.TEC_IV) == ("R2",)
        assert R.aliases_metrica("t90") == ("t90",)
        assert R.aliases_metrica("   ") == ()

    def test_obter_metrica_equivalente_em_resultado_e_mapping(self):
        R.limpar(tudo=True)
        try:
            R.registrar(
                "Amostra_Z",
                R.TEC_ZVIEW,
                {"Rs": 10.0, "CPE1-T": 1.5e-6, "R2": 500.0},
                origem="addon_zview_preditor",
            )
            R.registrar(
                "Amostra_Z",
                R.TEC_IV,
                {"R2": 0.999, "R_s_pv": 8.0},
                origem="addon_iv_dc",
            )

            res_zv = R.obter("Amostra_Z", R.TEC_ZVIEW)
            res_iv = R.obter("Amostra_Z", R.TEC_IV)
            assert res_zv is not None and res_iv is not None

            assert res_zv.valor_equivalente("R_s") == pytest.approx(10.0)
            assert res_zv.valor_equivalente("Q_1") == pytest.approx(1.5e-6)
            assert res_zv.valor_equivalente("R_2") == pytest.approx(500.0)
            # Nunca confunde R2 (R²) de I×V com R_2 de circuito
            assert res_iv.valor_equivalente("R_2") is None
            assert res_iv.valor_equivalente("R2") == pytest.approx(0.999)

            # Prioridade absoluta à chave exata quando ambas existem
            ambas = {"R_s": 11.1, "Rs": 22.2}
            assert R.obter_metrica_equivalente(ambas, "R_s") == pytest.approx(11.1)
            assert R.obter_metrica_equivalente(ambas, "Rs") == pytest.approx(22.2)
            assert R.obter_metrica_equivalente(ambas, "   ", padrao=-1) == -1

            with pytest.raises(TypeError):
                R.obter_metrica_equivalente(123, "Rs")  # type: ignore[arg-type]
        finally:
            R.limpar(tudo=True)


class TestCompatibilidadeJsonLegadoEConsolidado:
    def test_importar_json_legado_schema1_sem_perda_ou_mutacao(self):
        R.limpar(tudo=True)
        try:
            payload_legado = {
                "schema": 1,
                "exportado_em": "2026-05-01T12:00:00",
                "registros": [
                    {
                        "amostra": "Dev_01",
                        "tecnica": "ZView",
                        "metricas": {"Rs": 18.2, "CPE1-T": 3.4e-6, "CPE1-P": 0.91, "R2": 320.0},
                        "unidades": {"Rs": "Ω"},
                        "meta": {"arquivo": "zview_01.txt"},
                        "origem": "addon_zview_preditor",
                    },
                    {
                        "amostra": "Dev_01",
                        "tecnica": "Impedância-Solartron",
                        "metricas": {"C_1kHz_F": 4.2e-9, "tan_delta_1kHz": 0.03},
                        "unidades": {"C_1kHz_F": "F"},
                        "meta": {},
                        "origem": "addon_impedancia_solartron",
                    },
                    {
                        "amostra": "Dev_01",
                        "tecnica": "EGT-Transferência",
                        "metricas": {"Vth_V": 0.28, "gm_max_uS": 450.0},
                        "unidades": {"Vth_V": "V", "gm_max_uS": "µS"},
                        "meta": {},
                        "origem": "addon_egt_transferencia",
                    },
                    {
                        "amostra": "Dev_01",
                        "tecnica": "I×t",
                        "metricas": {"t90": 2.1, "t_rec90": 4.5, "sensibilidade": 12.0},
                        "unidades": {"t90": "s", "t_rec90": "s"},
                        "meta": {},
                        "origem": "addon_it_transiente",
                    },
                ],
            }

            cont = R.importar_json(json.dumps(payload_legado), substituir_tudo=True)
            assert cont == {R.NOVO: 4, R.ATUALIZADO: 0, R.INALTERADO: 0}
            assert set(R.tecnicas()) == {R.TEC_ZVIEW, R.TEC_IMPEDANCIA, R.TEC_EGT, R.TEC_IT}

            df_cons = R.para_dataframe("consolidado")
            assert len(df_cons) == 1
            assert df_cons.loc[0, f"{R.TEC_ZVIEW} · CPE1-T"] == pytest.approx(3.4e-6)
            assert df_cons.loc[0, f"{R.TEC_IMPEDANCIA} · C_1kHz_F (F)"] == pytest.approx(4.2e-9)
            assert df_cons.loc[0, f"{R.TEC_EGT} · Vth_V (V)"] == pytest.approx(0.28)
            assert df_cons.loc[0, f"{R.TEC_IT} · t90 (s)"] == pytest.approx(2.1)

            exportado = R.exportar_json()
            R.limpar(tudo=True)
            cont2 = R.importar_json(exportado, substituir_tudo=True)
            assert cont2[R.NOVO] == 4
            res_zv = R.obter("Dev_01", R.TEC_ZVIEW)
            assert res_zv is not None
            assert res_zv.valor("CPE1-T") == pytest.approx(3.4e-6)
            assert res_zv.valor_equivalente("Q_1") == pytest.approx(3.4e-6)
        finally:
            R.limpar(tudo=True)


class TestHeadlessResultados:
    def test_import_e_helpers_puros_sem_streamlit(self):
        codigo = """
import sys
sys.modules["streamlit"] = None
from core import resultados as R

assert R.TEC_IMPEDANCIA == "Impedância-Solartron"
assert R.TEC_EGT == "EGT-Transferência"
assert R.nome_canonico_metrica("CPE1-T") == "Q_1"
assert R.nome_canonico_metrica("R2", tecnica=R.TEC_ZVIEW) == "R_2"
assert R.nome_canonico_metrica("R2", tecnica=R.TEC_IV) == "R2"
assert R.aliases_metrica("Rs") == ("Rs", "R_s")
assert R.obter_metrica_equivalente({"CPE1-P": 0.85}, "n_1") == 0.85

res = R.Resultado(
    amostra="A",
    tecnica=R.TEC_ZVIEW,
    metricas={"Rs": 12.0, "R2": 300.0},
    unidades={},
    meta={},
    origem="teste",
    criado_em="2026-01-01T00:00:00",
    atualizado_em="2026-01-01T00:00:00",
    revisao=1,
    alteracoes={},
)
assert res.valor_equivalente("R_s") == 12.0
assert res.valor_equivalente("R_2") == 300.0
"""
        proc = subprocess.run(
            [sys.executable, "-c", codigo],
            cwd=str(RAIZ_PROJETO),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
