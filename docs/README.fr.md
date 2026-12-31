<div align="center">

<h1>⚡ Suite Analytique Modulaire (<code>lab-suite</code>)</h1>

<p>
  <strong>Application web locale sous Streamlit pour la lecture multi-dialecte, l'analyse scientifique quantitative, le tracé au standard OriginPro et l'exportation de données expérimentales en science des matériaux.</strong>
</p>

<p>
  <a href="../Preparar_LabSuite.ps1"><img src="https://img.shields.io/badge/Python-3.10%2B%20(CI%203.12)-3776AB?logo=python&logoColor=white" alt="Python 3.10+ (CI 3.12)" /></a>
  <a href="../requirements.txt"><img src="https://img.shields.io/badge/Streamlit-%3E%3D1.37-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit >=1.37" /></a>
  <a href="../requirements.txt"><img src="https://img.shields.io/badge/Stack-NumPy%20%C2%B7%20Pandas%20%C2%B7%20SciPy%20%C2%B7%20Matplotlib%20%C2%B7%20xlrd-06B6D4" alt="Stack NumPy, Pandas, SciPy, Matplotlib, xlrd" /></a>
  <a href="https://github.com/MKDV13/lab-suite/actions/workflows/tests.yml"><img src="https://github.com/MKDV13/lab-suite/actions/workflows/tests.yml/badge.svg" alt="Tests automatisés (pytest)" /></a>
</p>

<p>
  <a href="../README.md">🇧🇷 Português</a> ·
  <a href="README.en.md">🇺🇸 English</a> ·
  <a href="README.es.md">🇪🇸 Español</a> ·
  🇫🇷 <strong>Français</strong> ·
  <a href="README.ru.md">🇷🇺 Русский</a>
</p>

<p>
  <a href="#vue-densemble">Vue d'ensemble</a> ·
  <a href="#carte-des-modules-et-fonctionnalités">Carte des modules</a> ·
  <a href="#installation-et-démarrage-rapide">Installation et démarrage rapide</a> ·
  <a href="#documentation-technique-et-développement">Documentation technique</a> ·
  <a href="#crédits-et-auteurs">Crédits</a>
</p>

</div>

---

## Vue d'ensemble

**`lab-suite`** centralise le traitement des courbes électriques ($I \times V$, $I \times t$), de la spectroscopie d'impédance électrochimique/diélectrique (EIS) et de l'absorption optique (UV-Vis) directement dans le navigateur (`http://localhost:8501`), sans nécessiter de scripts manuels pour chaque fichier expérimental.

**Flux de travail pratique :**

1. Lancez l'application localement puis choisissez le thème, la langue de l'interface et les préférences graphiques globales dans la barre latérale.
2. Chargez des fichiers exportés par des instruments tels que **Keithley**, **Solartron / SMaRT / ZPlot** ou **Cary 100 WinUV** (ainsi que des tableurs CSV/TXT/TSV/DAT/XLS/XLSX) directement dans l'onglet de la technique.
3. Analysez et ajustez les courbes dans des onglets isolés (`@st.fragment`) avec navigation *lazy*, en conservant les fichiers chargés, les paramètres fixes (géométrie, constantes physiques, `OpcoesParser`) et le mode de travail lors du changement d'onglet.
4. En impédance, partagez optionnellement les spectres entre les 4 modules EIS sans nouveau téléversement.
5. Consolidez les métriques entre techniques dans le **Rapport consolidé** (**Relatório Consolidado**), exécutez des analyses en masse dans le **Traitement par lots** (**Processamento em Lote**) ou combinez les figures capturées (`➕ Painel`) dans l'**Assembleur de panneaux** (**Montador de Painéis**).
6. Exportez des tableaux CSV (format International ou Excel BR), des figures (`PNG`, `PDF`, `SVG`, `TIFF`, y compris la légende isolée) et des archives `.zip` générées en mémoire.

> [!IMPORTANT]
> **Architecture en deux couches :** la **Couche 1** (`core/*_core.py`, `core/i18n.py`, `core/parsers.py`, `core/estilo.py`, `core/presets_export.py`, `core/lote.py`, `core/upload_store.py` et les fonctions `get_batch_spec()`) est 100% *headless* (aucun appel `st.*`, directement testable avec `pytest`). La **Couche 2** (`app.py`, `addons/`, `community_addons/`) gère uniquement l'interface, n'utilise jamais de chemins locaux codés en dur, interdit `st.sidebar` dans les extensions et ne stocke que des types primitifs, `bytes` ou `DataFrame` dans `st.session_state`.

---

## Carte des modules et fonctionnalités

### Onglets officiels (`addons/`)

Chargés dynamiquement par [`app.py`](../app.py), triés par `ORDER` et gérables dans la barre latérale sous **Instalar / Gerenciar Add-ons** (Installer / Gérer les extensions) :

| Module | Technique / Objectif | Lot (`get_batch_spec`) | `ORDER` |
| :--- | :--- | :---: | :---: |
| [`addons/addon_iv_dc.py`](../addons/addon_iv_dc.py) | **Courbes I × V DC (Universel / Keithley)** — bascule entre **Mode 1 — Capteurs** (régime ohmique, semilog/redressement, hystérésis, conductance différentielle $dI/dV$, résidu linéaire et $J \times V$) et **Mode 2 — Cellules photovoltaïques / OPV** ($J_{\text{sc}}$, $V_{\text{oc}}$, $FF$, $\eta$, MPP, $R_s$, $R_{\text{sh}}$, graphiques $J \times V$, $P \times V$ et $\log\lvert J\rvert \times V$, acceptant $I$ ou $J$). | Oui | 10 |
| [`addons/addon_it_transiente.py`](../addons/addon_it_transiente.py) | **Détection transitoire I × t (Cycles)** — bascule entre **Mode 1 — Capteurs** (dérive de ligne de base, sensibilité $\Delta I/I_0$, $t_{90}$, $t_{\text{rec}90}$, stabilité et dynamique temporelle) et **Mode 2 — Photoréponse / Lumière (AM 1,5G)** (cycles ON/OFF, rapport $I_{\text{ON}}/I_{\text{OFF}}$, photocourant $\Delta I$, temps de montée/descente et comparaison multi-échantillons). | Oui | 20 |
| [`addons/addon_eis_solartron.py`](../addons/addon_eis_solartron.py) | **Graphiques EIS (Bode & Nyquist)** — superposition de spectres Solartron, contrôle des séries/préréglages, partage optionnel des spectres EIS et intégration avec le prédicteur ZView. | Oui | 30 |
| [`addons/addon_zview_preditor.py`](../addons/addon_zview_preditor.py) | **Prédicteur de circuit ZView** — validation de Kramers–Kronig (Lin-KK), sélection AIC/BIC, suggestion de circuit équivalent, exportation `.z`, contrôle des séries/préréglages et partage EIS. | Oui | 40 |
| [`addons/addon_uvvis.py`](../addons/addon_uvvis.py) | **Spectroscopie UV-Vis & Tauc** — lecture Cary WinUV/CSV, normalisation spectrale, rapport vibronique et modèle de Spano ($W$), diagramme de Tauc ($E_g$, classique et Makuła), dérivée $dA/d\lambda$, Beer–Lambert et contrôle des séries/préréglages. | Oui | 50 |
| [`addons/addon_eis_quantitativo.py`](../addons/addon_eis_quantitativo.py) | **EIS quantitatif (EEC & KK)** — validation Lin-KK, ajustement CNLS (`randles_c`, `randles_cpe`, `two_arcs_cpe`), capacités effectives (Hsu–Mansfeld et Brug), partage EIS et exportation `.zip`. | Oui | 60 |
| [`addons/addon_impedancia_solartron.py`](../addons/addon_impedancia_solartron.py) | **Impédance & capacité (Solartron)** — $Z'$, $Z''$, $\lvert Z\rvert$, phase, admittance ($Y$, $\sigma_{\text{AC}}$), capacité complexe ($C'$, $C''$, $\tan\delta$), normalisation géométrique ($\varepsilon'$, $\varepsilon''$, $C'/A$, $Z \cdot A$), métriques de relaxation et partage EIS. | Oui | 80 |
| [`addons/addon_lote_amostras.py`](../addons/addon_lote_amostras.py) | **Traitement par lots (Processamento em Lote)** — découverte dynamique des techniques via `get_batch_spec()` dans les extensions actives (officielles et communautaires), regroupement par échantillon canonique, graphiques conjoints et exportation `.zip`. | — | 980 |
| [`addons/addon_relatorio_consolidado.py`](../addons/addon_relatorio_consolidado.py) | **Rapport consolidé (Relatório Consolidado)** — tableau unique croisant les métriques entre techniques, import/export de session JSON et exécution des extensions de [`report_extensions/`](../report_extensions/). | — | 990 |
| [`addons/addon_montador_paineis.py`](../addons/addon_montador_paineis.py) | **Assembleur de panneaux (Montador de Painéis)** — composition de figures capturées dans la session (`➕ Painel`) et d'images importées en grilles configurables avec étiquettes de sous-figures et exportation haute résolution/vectorielle. | — | 995 |

### Communauté, extensions de rapport et utilitaires

| Fichier / Ressource | Type | Objectif / Commande |
| :--- | :--- | :--- |
| [`community_addons/addon_egt_transferencia.py`](../community_addons/addon_egt_transferencia.py) | Extension communautaire (`ORDER = 70`, lot : Oui) | **Transfert (EGT)** — lecture native des classeurs `.xls` du Keithley 4200 (via `xlrd`), graphiques Double-Y avec légende isolée, segmentation aller/retour, hystérésis, $I_{\text{on}}/I_{\text{off}}$, $SS$, $V_{\text{th}}$, $\mu_{\text{sat}}$, $\mu C_i$ et $g_{m,\max}$. Activable depuis la barre latérale dans **🌐 Biblioteca da Comunidade** (Bibliothèque communautaire ; non chargé automatiquement). |
| [`report_extensions/metricas_opv_fotoresposta.py`](../report_extensions/metricas_opv_fotoresposta.py) | Extension de rapport (`ORDER = 20`) | Calcule des métriques dérivées et croisées entre OPV (`I × V` Mode 2) et Photoréponse (`I × t` Mode 2) dans le Rapport consolidé. |
| [`report_extensions/exemplo_extensao_pesquisa.py`](../report_extensions/exemplo_extensao_pesquisa.py) | Modèle d'extension (`ORDER = 10`) | Fichier de base prêt à dupliquer et adapter pour de nouveaux calculs dérivés sur `df_consolidado`. |
| [`app.py`](../app.py) | Point d'entrée CLI / Web | Chargeur dynamique et serveur Streamlit (`streamlit run app.py`). |
| [`Preparar_LabSuite.bat`](../Preparar_LabSuite.bat) + [`Preparar_LabSuite.ps1`](../Preparar_LabSuite.ps1) | Installateur Windows | Vérifie Git et Python 3.10+, clone/met à jour via Git (avec sauvegarde lors des migrations `.zip`), crée `.venv`, installe `requirements.txt` et crée les raccourcis avec les icônes de [`assets/icons/`](../assets/icons/). |
| [`Instalar_Suite.bat`](../Instalar_Suite.bat) | Installateur léger Windows | Crée `.venv` et installe [`requirements.txt`](../requirements.txt) sans créer de raccourcis sur le Bureau. |
| [`Iniciar_Suite.bat`](../Iniciar_Suite.bat) | Lanceur Windows | Vérifie `requirements.txt`, démarre Streamlit sur le port `8501` en écrivant `suite.log`/`suite.pid` et l'ouvre dans une fenêtre d'application (Chrome/Edge) ou le navigateur par défaut. |
| [`Parar_Suite.bat`](../Parar_Suite.bat) | Arrêt Windows | Arrête en toute sécurité uniquement le processus de la suite enregistré dans `suite.pid` (ou validé sur le port `8501`). |
| [`atualizar.bat`](../atualizar.bat) | Mise à jour Windows | Arrête toute instance active via `suite.pid`, exécute `git pull --ff-only` puis `pip install -r requirements.txt` en cas de modification. |

---

## Installation et démarrage rapide

### Windows (CMD)

```bat
git clone https://github.com/MKDV13/lab-suite.git
cd lab-suite
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Une fois démarrée, l'interface s'ouvre à l'adresse `http://localhost:8501`.

> [!TIP]
> **Raccourcis automatisés sous Windows :** double-cliquez sur [`Preparar_LabSuite.bat`](../Preparar_LabSuite.bat) (en conservant [`Preparar_LabSuite.ps1`](../Preparar_LabSuite.ps1) dans le même dossier) pour configurer Git/Python 3.10+, `.venv` et les dépendances, et créer les raccourcis **Lab Suite**, **Parar Lab Suite** et **Atualizar Lab Suite** sur le Bureau. Si vous préférez créer uniquement `.venv` sans raccourcis, utilisez [`Instalar_Suite.bat`](../Instalar_Suite.bat).

### Linux / macOS

Les scripts `.bat` et `.ps1` sont réservés à Windows. Sous Linux ou macOS :

```bash
git clone https://github.com/MKDV13/lab-suite.git
cd lab-suite
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

### Exemples pratiques d'utilisation

**1. Lancement de l'interface web en ligne de commande (Windows CMD) :**

```bat
.venv\Scripts\python.exe -m streamlit run app.py
```

**2. API Python *headless* — lecture et ajustement ohmique $I \times V$ ([`core/iv_core.py`](../core/iv_core.py)) :**

```python
from pathlib import Path
from core.iv_core import ajustar_regime_ohmico, ler_arquivo_iv_universal

conteudo = Path("amostra_iv.csv").read_bytes()
curva = ler_arquivo_iv_universal(conteudo, nome_arquivo="amostra_iv.csv")
res = ajustar_regime_ohmico(
    curva.df["Voltage"].to_numpy(),
    curva.df["Current"].to_numpy(),
    fator_geom=5.1,
)
print(f"R = {res['r_ohms']:.3e} Ohm | sigma = {res['sigma_sm']:.3e} S/m | R2 = {res['r2']:.4f}")
```

**3. API Python *headless* — validation Lin-KK et ajustement EEC ([`core/eis_core.py`](../core/eis_core.py)) :**

```python
from pathlib import Path
from core.eis_core import analisar_espectro_eis, ler_csv_eis

conteudo = Path("espectro_eis.csv").read_bytes()
espectro = ler_csv_eis(conteudo, nome_arquivo="espectro_eis.csv")
analise = analisar_espectro_eis(
    espectro,
    modelo="randles_cpe",
    tolerancia_kk_pct=2.0,
    modo_peso="modulus",
)
print("KK valido:", analise.kk.valido, "| RMS KK (%):", round(analise.kk.rms_total_pct, 3))
if analise.ajuste is not None:
    print("Parametros EEC:", analise.ajuste.parametros, "| chi2_red:", analise.ajuste.chi2_red)
```

---

## Documentation technique et développement

<details>
<summary><strong>Architecture et structure du dépôt</strong></summary>

```text
lab-suite/
├── app.py                          # Chargeur dynamique, navigation lazy (@st.fragment), barre latérale globale et thèmes
├── .streamlit/config.toml          # Thème de base Streamlit et télémétrie désactivée
├── assets/icons/                   # Icônes (.ico) de l'application et des raccourcis Windows
├── core/                           # Moteur partagé (Couche 1 headless + utilitaires UI) :
│   ├── addon_utils.py              #   État isolé (namespace_estado), lecture tabulaire flexible, métadonnées et ZIP
│   ├── eis_core.py                 #   Noyau pur EIS (Lin-KK, CNLS, capacité effective et figures)
│   ├── eis_share.py                #   Partage optionnel de spectres entre les 4 modules EIS
│   ├── estilo.py                   #   Moteur pur/headless de style OriginPro, formatage numérique et légendes
│   ├── i18n.py                     #   Catalogue de traduction headless de l'interface pour PT-BR, EN, ES, FR et RU
│   ├── it_core.py                  #   Noyau pur I × t (stabilité, dynamique temporelle et photoréponse ON/OFF)
│   ├── iv_core.py                  #   Noyau pur I × V DC (Capteurs et OPV)
│   ├── lote.py                     #   Noyau pur du Traitement par lots par échantillon canonique
│   ├── lote_tecnicas.py            #   Façade de découverte dynamique via get_batch_spec()
│   ├── parsers.py                  #   Détecteur multi-dialecte (Keithley, Solartron, Cary WinUV et tableaux)
│   ├── plotting.py                 #   Boutons de téléchargement CSV/figure, réexportation de style et galerie de Panneaux
│   ├── presets_export.py           #   Préréglages de revues, palettes accessibles et PacoteExportacaoZip
│   ├── resultados.py               #   Registre consolidé de métriques entre onglets
│   ├── ui.py                       #   Composants UI réutilisables et contrôle des séries avec préréglages
│   ├── ui_theme.py                 #   4 thèmes commutables et persistance locale (.lab_suite_prefs.json)
│   ├── upload_store.py             #   Persistance headless des fichiers chargés et paramètres fixes entre onglets
│   ├── uvvis_core.py               #   Noyau pur UV-Vis (normalisation, dérivée dA/dλ et Beer–Lambert)
│   └── versao.py                   #   Consultation en lecture seule de la version locale et des mises à jour Git
├── locales/                        # Catalogues JSON de traduction de l'interface (pt_br.json, en.json, es.json, fr.json et ru.json)
├── addons/                         # 10 onglets officiels actifs + _template_addon.py
├── community_addons/               # Bibliothèque communautaire optionnelle (activable depuis la barre latérale)
├── report_extensions/              # Scripts connectables au Rapport consolidé
├── docs/                           # Guides (CRIANDO_ADDONS.md, CRIAR_ADDON_COM_IA.md) et README traduits (README.en/es/fr/ru.md)
├── tests/                          # Suite pytest (contrats, headless, persistance, i18n, noyaux, parsers et scripts)
├── .github/                        # Workflow tests.yml et PULL_REQUEST_TEMPLATE.md
├── Preparar_LabSuite.bat / .ps1    # Installateur complet pour Windows
├── Instalar_Suite.bat              # Installateur léger du .venv sous Windows
├── Iniciar_Suite.bat               # Lanceur en arrière-plan (port 8501, suite.log, suite.pid)
├── Parar_Suite.bat                 # Arrêt sécurisé du serveur local
├── atualizar.bat                   # Mise à jour via git pull --ff-only avec pip conditionnel
├── requirements.txt                # Dépendances d'exécution
├── requirements-dev.txt            # Dépendances de développement (requirements.txt + pytest>=7.0)
└── AGENTS.md                       # Règles d'architecture et contrat pour agents et contributeurs
```

**Points forts transversaux de l'architecture :**

- **Persistance en session (`core/upload_store.py`) :** conserve les fichiers chargés (plafonds de **50 Mo/emplacement** et **150 Mo au total**, types primitifs uniquement dans `session_state`) et les paramètres fixes entre les changements d'onglet.
- **Partage EIS (`core/eis_share.py`) :** permet de publier et de consommer des spectres entre `addon_eis_solartron.py`, `addon_zview_preditor.py`, `addon_eis_quantitativo.py` et `addon_impedancia_solartron.py`.
- **Thèmes, langues et préférences (`core/ui_theme.py`, `core/i18n.py`, `core/versao.py`) :** l'interface complète — shell, 10 extensions officielles, composants UI partagés et extension communautaire — prend en charge 5 langues (`Português (BR)`, `English`, `Español`, `Français`, `Русский`), sélectionnables dans la barre latérale et enregistrées localement dans `.lab_suite_prefs.json` ; elle comprend aussi 4 thèmes (`Lab Dark`, `Preto Clássico`, `Lab Light` et `🇧🇷 Brasil`), les préférences graphiques, les extensions communautaires actives et la vérification en lecture seule des mises à jour Git.
- **Intégration par lots (`core/lote.py`, `core/lote_tecnicas.py`) :** toute extension officielle ou communautaire active participe au **Traitement par lots** (**Processamento em Lote**) en exposant `get_batch_spec() -> TecnicaLote` sans modifier `core/`.

</details>

<details>
<summary><strong>Fondements techniques et méthodes implémentées</strong></summary>

- **Parseur scientifique multi-dialecte (`core/parsers.py`) :** décodage sûr (`UTF-8`, `UTF-8-BOM`, `UTF-16 LE/BE`, `CP1252`/`Latin-1`), résolution virgule décimale vs séparateur sur plusieurs lignes, notation scientifique (`1,23E-05` / `1.23E-05`), filtrage des jetons non finis (`OFLO`, `OVLD`, `NaN`, `Inf`) et normalisation de `-0.0` vers `+0.0`.
- **Courbes $I \times V$ DC — Capteurs et OPV (`core/iv_core.py`) :**
  - Ajustement linéaire en régime ohmique $I = G \cdot V + b$, fournissant $R = 1/G$, $R^2$, RMSE et (avec géométrie) la conductivité $\sigma = k_{\text{eff}} \cdot G$ et la résistivité $\rho = 1/\sigma$, avec prise en charge des fichiers `LabWorks Log Data File` et détection de saturation/compliance.
  - Conductance différentielle $dI/dV$ (avec lissage de Savitzky–Golay optionnel), rapport de redressement $|I(+V_0)/I(-V_0)|$ et aire/ouverture d'hystérésis aller/retour par intégration trapézoïdale.
  - Extraction des paramètres photovoltaïques (OPV sous éclairement standard AM 1,5G de $100\ \text{mW/cm}^2$) : $J_{\text{sc}}$, $V_{\text{oc}}$, MPP ($J_{\max}$, $V_{\max}$, $P_{\max}$), $FF$, $\eta$, $R_s$ et $R_{\text{sh}}$.
- **Transitoire $I \times t$ et Photoréponse (`core/it_core.py`, `addons/addon_it_transiente.py`) :**
  - Détection du plateau actif à l'aide de $V(t)$ optionnel pour protéger les calculs contre la chute finale à $0\ \text{V}$ sans supprimer les données brutes.
  - Stabilité temporelle $I(t)/I(t_0)$, variation cumulée, sensibilité $\Delta I/I_0$, temps $t_{90}$ et $t_{\text{rec}90}$, dérive linéaire (`A/s` et `%/min`), détection de pics/creux (`scipy.signal.find_peaks`) et analyse de cycles ON/OFF ($I_{\text{ON}}/I_{\text{OFF}}$, $\Delta I$, rétention/décroissance et CoV).
- **EIS, Lin-KK, CNLS et Diélectrique (`core/eis_core.py`, `addons/addon_zview_preditor.py`, `addons/addon_impedancia_solartron.py`) :**
  - Validation de causalité linéaire de Kramers–Kronig (circuit de Voigt linéarisé avec sélection selon le critère $\mu$ de Schönleber).
  - Ajustement non linéaire CNLS (`scipy.optimize.least_squares`) avec pondérations `modulus` ($1/\lvert Z\rvert$), `unitario` et `escala_max` ($1/\lvert Z\rvert_{\max}$), écart-type via la matrice jacobienne (SVD) et $\chi^2$ réduit pour `randles_c` ($R_s + R_1 \parallel C_1$), `randles_cpe` ($R_s + R_1 \parallel \text{CPE}_1$) et `two_arcs_cpe` ($R_s + R_1 \parallel \text{CPE}_1 + R_2 \parallel \text{CPE}_2$).
  - Capacité effective de Hsu–Mansfeld $C_{\text{HM}} = Q^{1/n} R^{(1-n)/n}$, de Brug $C_{\text{Brug}} = Q^{1/n} (R_s^{-1} + R^{-1})^{(n-1)/n}$ et fréquence caractéristique de relaxation :

$$f_c = \frac{1}{2\pi (RQ)^{1/n}}$$

  - Sélection AIC/BIC et exportation `.z` dans `addon_zview_preditor.py`, ainsi qu'admittance $Y = G + jB$, capacité complexe ($C'$, $C''$, $\tan\delta$), permittivité ($\varepsilon'$, $\varepsilon''$) et $\sigma_{\text{AC}}$ dans `addon_impedancia_solartron.py`.
- **UV-Vis, Modèle de Spano et Diagramme de Tauc (`core/uvvis_core.py`, `addons/addon_uvvis.py`) :**
  - Normalisation spectrale (`pico` et `minmax`), dérivée $dA/d\lambda$ avec Savitzky–Golay optionnel et passages par zéro, détection de saturation et régression de Beer–Lambert ($A = \varepsilon \ell c + b$ ou forcée à l'origine).
  - Diagramme de Tauc $(\alpha h\nu)^{1/n}$ vs. $h\nu$ ($hc = 1239{,}841984\ \text{eV}\cdot\text{nm}$) avec ajustement linéaire automatique/manuel et option d'intersection avec la ligne de base sub-gap de Makuła.
  - Largeur de bande des excitons libres $W$ (meV) selon le modèle d'agrégats H de Spano (facteur de Huang–Rhys $S = 1{,}0$) :

$$\frac{A_{0\text{-}0}}{A_{0\text{-}1}} = \left(\frac{1 - 0{,}24\,W/E_p}{1 + 0{,}073\,W/E_p}\right)^2$$

- **Transistors EGT (`community_addons/addon_egt_transferencia.py`) :** lecture native `.xls` multi-feuilles du Keithley 4200 via `xlrd`, segmentation aller/retour, $I_{\text{on}}/I_{\text{off}}$, pente sous-seuil $SS$, $V_{\text{th}}$ par extrapolation linéaire de $\sqrt{|I_{DS}|}$, mobilité en saturation ($\mu_{\text{sat}}$ et $\mu C_i$), $g_{m,\max}$ (avec Savitzky–Golay optionnel) et hystérésis ($\Delta V_{\text{th}}$, sens CW/CCW).
- **Tracé OriginPro et exportation (`core/estilo.py`, `core/presets_export.py`) :** préréglages de dimensions (`Padrão Lab Suite`, `Artigo — Coluna Simples (8,5 cm)`, `Artigo — Coluna Dupla (17,8 cm)`, `Slide 16:9`), palettes accessibles (`origin_classico`, `okabe_ito`, `tol_bright`, `tol_muted`, `grayscale_pub`), légende isolée, exportation `PNG`/`PDF`/`SVG`/`TIFF`, CSV International / Excel BR (`;` et `,`, `utf-8-sig`) et `.zip` en mémoire (`PacoteExportacaoZip`).

</details>

<details>
<summary><strong>Développement, tests et contribution</strong></summary>

Installez les dépendances de développement ([`requirements-dev.txt`](../requirements-dev.txt)) et exécutez la suite de tests :

```bat
:: Windows (CMD)
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest tests -q

:: Tests ciblés
.venv\Scripts\python.exe -m pytest tests/test_addon_contract.py -q
.venv\Scripts\python.exe -m pytest tests/test_headless_core.py -q
```

Sous Linux / macOS :

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest tests -q
```

Le workflow CI [`.github/workflows/tests.yml`](../.github/workflows/tests.yml) exécute `pytest tests -v` sous Python 3.12 (`MPLBACKEND=Agg`) à chaque `push` et `pull_request` vers la branche `main`.

> **Note — Vérifications automatiques de contrat :** [`tests/test_addon_contract.py`](../tests/test_addon_contract.py) valide par AST la présence de `TITLE`, `ICON`, `ORDER` et `render(cfg_plot)` et bloque `st.sidebar` dans `addons/` et `community_addons/`. De son côté, [`tests/test_headless_core.py`](../tests/test_headless_core.py) garantit que les modules purs de `core/` s'importent sans `streamlit` et sans imports privés croisés.

**Comment contribuer :**

- **Nouvelle extension (add-on) :** copiez [`addons/_template_addon.py`](../addons/_template_addon.py) et consultez [`docs/CRIANDO_ADDONS.md`](CRIANDO_ADDONS.md), [`docs/CRIAR_ADDON_COM_IA.md`](CRIAR_ADDON_COM_IA.md) et [`AGENTS.md`](../AGENTS.md).
- **Flux Git :** ne faites pas de commits directs sur `main`. Les nouvelles extensions publiques doivent passer par une branche dédiée et une Pull Request dans `community_addons/` (en mettant à jour [`community_addons/README.md`](../community_addons/README.md) et la liste de contrôle dans [`.github/PULL_REQUEST_TEMPLATE.md`](../.github/PULL_REQUEST_TEMPLATE.md)).
- **Nouvelle extension de rapport :** dupliquez et adaptez [`report_extensions/exemplo_extensao_pesquisa.py`](../report_extensions/exemplo_extensao_pesquisa.py).

</details>

---

## Crédits et auteurs

- **Auteur principal :** [MKDV13](https://github.com/MKDV13) (`matheus.kennedy@unesp.br`) — dépôt [`MKDV13/lab-suite`](https://github.com/MKDV13/lab-suite).
- **Contribution communautaire :** [@oOmoringa](https://github.com/oOmoringa) — module optionnel [`community_addons/addon_egt_transferencia.py`](../community_addons/addon_egt_transferencia.py).
