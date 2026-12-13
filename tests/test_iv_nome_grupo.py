# -*- coding: utf-8 -*-
"""
tests/test_iv_nome_grupo.py
Testes unitários para sugestão automática do Nome do Grupo (Curva Média) em `addon_iv_dc.py`:
  1. Preservação de arquivo único sem extensão.
  2. Extração de prefixo comum em 2+ réplicas com sufixos (`S1`/`S2`, `A1`/`A2`, `_1`/`_2`, `- rep1`/`- rep2`).
  3. Fallback seguro quando não há prefixo comum ou o prefixo tem < 3 caracteres úteis.
  4. Respeito a fronteiras de tokens (sem cortar palavras no meio e sem separadores soltos no final).
  5. Preservação de edição manual do usuário em `_resolver_label_auto`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from core import addon_utils as AU  # noqa: E402
from addons import addon_iv_dc as A_IV  # noqa: E402


class TestSugestaoNomeGrupoIV:
    def test_um_arquivo_preserva_nome_sem_extensao_e_decimais(self):
        assert A_IV.sugerir_nome_grupo_iv(["IxV_FilmeA.dat"]) == "IxV_FilmeA"
        assert A_IV.sugerir_nome_grupo_iv(["Medida_Sem_Extensao"]) == "Medida_Sem_Extensao"
        assert A_IV.sugerir_nome_grupo_iv(["Filme 0.5V.csv"]) == "Filme_0.5V"
        assert A_IV.sugerir_nome_grupo_iv([], fallback="GrupoPadrao") == "GrupoPadrao"

    def test_multiplas_replicas_com_sufixos_comuns(self):
        assert (
            A_IV.sugerir_nome_grupo_iv(
                ["IxV P3HT - Ar - S1.dat", "IxV P3HT - Ar - S2.dat"]
            )
            == "IxV_P3HT_Ar"
        )
        assert (
            A_IV.sugerir_nome_grupo_iv(["Dispositivo_A1.csv", "Dispositivo_A2.csv", "Dispositivo_A3.csv"])
            == "Dispositivo"
        )
        assert A_IV.sugerir_nome_grupo_iv(["Sensor_Gas_1.txt", "Sensor_Gas_2.txt"]) == "Sensor_Gas"
        assert A_IV.sugerir_nome_grupo_iv(["FilmeX - rep1.dat", "FilmeX - rep2.dat"]) == "FilmeX"
        assert A_IV.sugerir_nome_grupo_iv(["FilmeX - rep 1.dat", "FilmeX - rep 2.dat"]) == "FilmeX"
        assert A_IV.sugerir_nome_grupo_iv(["Sensor - Ar - 1.dat", "Sensor - Ar - 2.dat"]) == "Sensor_Ar"

    def test_sem_prefixo_comum_ou_prefixo_muito_curto_faz_fallback_seguro(self):
        assert (
            A_IV.sugerir_nome_grupo_iv(["Alpha_S1.dat", "Beta_S2.dat"], fallback="Alpha")
            == "Alpha"
        )
        assert (
            A_IV.sugerir_nome_grupo_iv(["A_1.dat", "A_2.dat"], fallback="A_fallback")
            == "A_fallback"
        )
        assert A_IV.sugerir_nome_grupo_iv(["X_1.dat", "Y_2.dat"]) == "X_1"

    def test_nao_corta_no_meio_de_palavra_nem_deixa_separador_solto(self):
        # Prefixo por caractere seria "Amostra" / "Sensor", mas não há fronteira de token
        assert (
            A_IV.sugerir_nome_grupo_iv(["AmostraA.dat", "AmostraB.dat"], fallback="AmostraA")
            == "AmostraA"
        )
        assert (
            A_IV.sugerir_nome_grupo_iv(["SensorAlfa.dat", "SensorBeta.dat"], fallback="SensorAlfa")
            == "SensorAlfa"
        )
        # Separadores soltos no final não vazam para o nome sugerido
        assert A_IV.sugerir_nome_grupo_iv(["Filme - Ar -.dat", "Filme - Ar _.dat"]) == "Filme_Ar"

    def test_resolver_label_auto_atualiza_default_e_preserva_edicao_manual(self):
        store: Dict[str, Any] = {}
        estado = AU.namespace_estado("iv", store=store)

        padrao_1 = A_IV.sugerir_nome_grupo_iv(
            ["Curva_LoteA - S1.dat", "Curva_LoteA - S2.dat"],
            fallback="Curva_LoteA",
        )
        A_IV._resolver_label_auto(estado, "leg", "leg_auto", padrao_1)
        assert estado.get("leg") == "Curva_LoteA"
        assert estado.get("leg_auto") == "Curva_LoteA"

        # Se o usuário não editou manualmente e troca o conjunto de arquivos, o default acompanha
        padrao_2 = A_IV.sugerir_nome_grupo_iv(
            ["Curva_LoteB - S1.dat", "Curva_LoteB - S2.dat"],
            fallback="Curva_LoteB",
        )
        A_IV._resolver_label_auto(estado, "leg", "leg_auto", padrao_2)
        assert estado.get("leg") == "Curva_LoteB"
        assert estado.get("leg_auto") == "Curva_LoteB"

        # Se o usuário editou manualmente, trocar de arquivos NÃO sobrescreve o texto editado
        estado.set("leg", "Meu Nome Customizado")
        padrao_3 = A_IV.sugerir_nome_grupo_iv(
            ["Curva_LoteC - S1.dat", "Curva_LoteC - S2.dat"],
            fallback="Curva_LoteC",
        )
        A_IV._resolver_label_auto(estado, "leg", "leg_auto", padrao_3)
        assert estado.get("leg") == "Meu Nome Customizado"
        assert estado.get("leg_auto") == "Curva_LoteC"
