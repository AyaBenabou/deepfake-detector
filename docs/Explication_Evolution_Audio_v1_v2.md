# SynthScan (ENSMR Mines Rabat) — Évolution de la détection audio : de la Baseline v1 (ResNet-18) au Modèle v2 (Wav2Vec2 XLS-R 300M)

> **Document compagnon** de la présentation [SynthScan_Audio_v1_vs_v2_Evolution.pptx](./SynthScan_Audio_v1_vs_v2_Evolution.pptx)  
> **Projet fédérateur :** SynthScan — Détection multimodale de contenus synthétiques par IA  
> **Établissement :** École Nationale Supérieure des Mines de Rabat (ENSMR)  
> **Responsable modalité Audio :** Hajji Amine

---

## Partie 1 — Texte rédigé prêt pour le rapport final

### 1. Diagnostic critique de la Baseline v1 (ResNet-18 Log-Mel)

Dans une première phase de prototypage destinée à valider l'ensemble de la chaîne de traitement bout en bout (décodage audio, découpage temporel, inférence FastAPI et restitution mobile), nous avons conçu une **baseline audio v1** reposant sur une architecture `ResNet-18` pré-entraînée sur ImageNet. La première couche convolutionnelle a été adaptée pour traiter un tenseur monocanal correspondant au spectrogramme Log-Mel HTK normalisé ($1 \times 128 \times 126$, calculé sur des fenêtres de 4 secondes à 16 kHz, avec $n_{\text{fft}} = 1024$ et $\text{hop\_length} = 512$). Ce modèle a été entraîné pendant 5 époques sur le jeu de données public `garystafford/deepfake-audio-detection` (1 866 clips au format FLAC).

Bien que cette baseline ait permis d'obtenir rapidement un pipeline opérationnel et rapide sur CPU (~70 ms par fenêtre), les tests menés en conditions réelles d'utilisation ont mis en évidence une **défaillance critique de généralisation** : des notes vocales authentiques enregistrées depuis un smartphone ainsi que des extraits d'interviews réelles en français (notamment des déclarations publiques de Kylian Mbappé) étaient régulièrement classés *Incertain* voire *Probablement généré par IA* (faux positifs).

Une analyse méthodique du pipeline v1 a permis d'isoler **quatre causes scientifiques racines** :

1. **Exiguïté du corpus et fuite de locuteurs (*data leakage*)** : le corpus `garystafford` ne comporte que 1 866 clips, dont les échantillons authentiques proviennent de seulement 14 vidéos YouTube. Le découpage aléatoire par clip place inévitablement des extraits d'une même voix à la fois dans l'ensemble d'entraînement et dans l'ensemble de validation. Le modèle mémorise ainsi le timbre de ces 14 locuteurs plutôt que les artefacts intrinsèques de la synthèse vocale.
2. **Décalage de domaine (*Domain Shift* studio vs mobile)** : la baseline n'a été exposée qu'à des enregistrements FLAC sans perte de qualité studio, alors que les messages vocaux réels subissent des compressions agressives avec pertes (MP3, Opus, M4A), la bande passante réduite d'un microphone de téléphone, la réverbération de pièce et le bruit ambiant.
3. **Biais linguistique exclusivement anglophone** : entraînée à 100 % sur de l'anglais, la baseline perçoit la phonétique, la prosodie et le rythme du français comme des signaux hors distribution (*out-of-distribution*), ce qui biaise mécaniquement les probabilités vers la classe synthétique.
4. **Inadéquation d'un backbone vision (ImageNet)** : bien qu'efficace comme preuve de concept, un réseau convolutionnel 2D pré-entraîné sur des photographies naturelles ne dispose pas des représentations acoustiques fines nécessaires pour capturer les micro-artefacts temporels et de phase produits par les vocodeurs neuronaux modernes.

---

### 2. Refonte du jeu de données et protocole anti-fuite

Pour remédier de manière structurelle à ces quatre limites, la stratégie de données a été entièrement repensée autour de trois principes d'ingénierie : diversité réaliste, séparation stricte des locuteurs et équilibrage linguistique.

* **Changement de corpus principal** : le dataset `garystafford` a été remplacé par **`SpeechAntiSpoofingBenchmarks/InTheWild`**, dont nous avons retenu **8 000 clips** couvrant **54 personnalités réelles** issues d'interviews, de podcasts et d'émissions publiques, accompagnées de leurs équivalents clonés par IA. Ce corpus reflète fidèlement les conditions variées rencontrées sur Internet et les réseaux sociaux.
* **Protocole de validation strict sans fuite de voix** : au lieu d'un découpage aléatoire par fichier, nous extrayons systématiquement l'identifiant du locuteur (`speaker`) depuis les métadonnées afin d'appliquer un **`GroupShuffleSplit`**. La séparation finale aboutit à :
  * **Entraînement (`Train`)** : **6 856 clips** couvrant **346 locuteurs** ;
  * **Validation (`Val`)** : **1 944 clips** couvrant **87 locuteurs jamais vus** en entraînement ($\text{Locuteurs}_{\text{Train}} \cap \text{Locuteurs}_{\text{Val}} = \emptyset$).
  Ce protocole garantit que toute amélioration des métriques reflète une véritable généralisation sur des voix inconnues.
* **Équilibrage multilingue en français (prévention du *shortcut learning*)** : pour couvrir l'usage francophone visé par SynthScan sans introduire de nouveau biais, nous avons intégré **800 clips français parfaitement équilibrés** : **+400 voix réelles** issues de `google/fleurs` (`fr_fr`) et **+400 voix synthétiques** générées via `edge-tts` sur **8 voix neuronales distinctes** (accents français, canadien et belge). Cet équilibre 50 % / 50 % est fondamental : ajouter uniquement des voix réelles francophones conduirait le classifieur à apprendre le raccourci trivial « langue française = voix réelle ».

| Axe de comparaison | Baseline v1 (conservée en référence) | Modèle v2 (production SynthScan) |
| :--- | :--- | :--- |
| **Backbone** | `ResNet-18` (ImageNet) sur Log-Mel `1×128×126` | `facebook/wav2vec2-xls-r-300m` sur forme d'onde 16 kHz (4 s) |
| **Paramètres entraînables** | ~11,2 M (100 % du réseau) | 50,9 M / 316 M (16,1 % — 4 dernières couches + tête, FP16) |
| **Corpus principal** | `garystafford` (1 866 clips FLAC, 14 vidéos) | `InTheWild` (8 000 clips, 54 personnalités) + FR (+800 clips) |
| **Protocole de split** | Aléatoire par clip (fuite de locuteurs) | `GroupShuffleSplit` par `speaker` (346 train / 87 val inconnus) |
| **Support du français** | Aucun (100 % anglais) | Équilibré 50/50 (`FLEURS fr_fr` + `edge-tts`, 8 voix FR/CA/BE) |
| **Robustesse mobile** | Bruit blanc léger uniquement | Augmentations symétriques (MP3 32–96 kbps, passe-bas, réverb, bruit, gain) |
| **Métriques & seuillage** | Accuracy / AUC biaisées, seuil fixe `0,50` | **EER** & **AUC-ROC** sur locuteurs inconnus + calibration EER → `0,50` |

---

### 3. Architecture v2 (`Wav2Vec2 XLS-R 300M`) et augmentations mobiles symétriques

#### 3.1 Encodeur auto-supervisé multilingue et fine-tuning maîtrisé

Le modèle v2 s'appuie sur **`facebook/wav2vec2-xls-r-300m`**, un encodeur de parole auto-supervisé pré-entraîné sur **436 000 heures** d'enregistrements couvrant **128 langues, dont le français**. Contrairement à la baseline v1, XLS-R traite directement la **forme d'onde brute à 16 kHz** (fenêtres de 4 secondes, soit 64 000 échantillons normalisés Z-score), ce qui lui permet d'exploiter les caractéristiques acoustiques fines et les continuités de phase dégradées par les synthétiseurs vocaux.

Pour concilier performance, stabilité numérique et contraintes matérielles (GPU Colab T4 en précision mixte **FP16**), nous avons adopté une stratégie de **fine-tuning léger maîtrisé** :
* L'extracteur convolutionnel et les 20 premières couches Transformer demeurent **gelés** afin de préserver les représentations phonétiques multilingues acquises lors du pré-entraînement.
* Seules les **4 dernières couches Transformer** sont dégelées, couplées à un **pooling statistique temporel** concaténant la moyenne et l'écart-type des états cachés ($\mathbf{h} = [\mu(\mathbf{H}) \,\|\, \sigma(\mathbf{H})] \in \mathbb{R}^{2048}$).
* Une **tête de classification binaire** (`LayerNorm(2048) → Dropout(0.3) → Linear(2048, 256) → GELU → Dropout(0.2) → Linear(256, 1)`) projette cette représentation vers un logit de probabilité de synthèse.

Au total, seuls **50,9 millions de paramètres sur 316 millions (16,1 %)** sont mis à jour durant l'entraînement. Ce choix limite le sur-apprentissage sur les locuteurs d'entraînement tout en réduisant considérablement la taille du checkpoint sauvegardé (`trainable_state_dict`).

#### 3.2 Data Augmentation symétrique (Real & Fake)

Afin de combler le *Domain Shift* entre audio propre et notes vocales smartphone, un pipeline d'augmentations acoustiques est appliqué à la volée **de façon strictement symétrique aux échantillons réels et synthétiques** (empêchant le réseau d'associer un artefact de compression à une seule classe) :
* **Compression MP3 destructive (`32–96 kbps` via `ffmpeg`)** : simule le ré-encodage appliqué par les messageries mobiles (WhatsApp, Telegram, réseaux sociaux).
* **Filtre passe-bas téléphonique (`3,4–7,5 kHz`)** : reproduit l'atténuation des hautes fréquences caractéristique des microphones grand public et des réseaux cellulaires.
* **Réverbération de pièce** : modélise l'acoustique d'espaces clos ordinaires.
* **Bruit ambiant (bruit blanc et bruit rose, `SNR 10–30 dB`)** : renforce la robustesse aux environnements bruyants.
* **Variation de gain (`-12 à +6 dB`)** : assure l'invariance à la distance entre le locuteur et le smartphone.

---

### 4. Premiers résultats expérimentaux et calibration du seuil

L'entraînement initial a été conduit sur GPU NVIDIA T4 (Google Colab, FP16) et évalué à chaque époque sur les **1 944 clips des 87 locuteurs inconnus** :

| Époque | Train Loss | Validation AUC-ROC | Validation EER (%) |
| :---: | :---: | :---: | :---: |
| 1 | 0,6851 | 0,7795 | 29,22 % |
| 2 | 0,5666 | 0,8655 | 21,70 % |
| 3 | 0,4664 | 0,8828 | 20,78 % |
| 4 | 0,4020 | 0,9065 | 17,50 % |
| **5** | **0,3674** | **0,9149** | **16,51 %** |

**Analyse des métriques :** La progression est régulière et monotone sur les 5 premières époques : la perte d'entraînement décroît de `0,6851` à `0,3674`, l'**AUC-ROC** gagne `+13,54 points` pour atteindre **`0,9149`**, et l'**EER** (*Equal Error Rate*) recule de `-12,71 points` jusqu'à **`16,51 %`** sur des voix totalement inédites.

Dans le domaine de l'anti-spoofing vocal (benchmarks internationaux ASVspoof), l'**EER** — seuil opérationnel où le taux de fausses acceptations égale le taux de faux rejets ($\text{FAR} = \text{FRR}$) — et l'**AUC-ROC** constituent des indicateurs nettement plus honnêtes que l'*Accuracy* brute, qui dépend d'un seuil arbitraire (`0,50`) et peut masquer un taux inacceptable de faux positifs sur des classes déséquilibrées ou mal calibrées.

**Calibration vers les 3 bandes SynthScan :** Le cahier des charges de SynthScan définit trois zones de restitution autour de `0,50` : *Probablement réel* (`< 0,35`), *Incertain* (`[0,35 ; 0,65[`) et *Probablement généré* (`≥ 0,65`). Or le seuil optimal $\tau_{\text{EER}}$ issu de la validation ne coïncide pas nécessairement avec `0,50`. Nous sauvegardons donc $\tau_{\text{EER}}$ dans le checkpoint et recentrons les logits en inférence par soustraction de son logit équivalent :

$$\text{logit}_{\text{calibré}} = \text{logit}_{\text{brut}} - \ln\!\left(\frac{\tau_{\text{EER}}}{1 - \tau_{\text{EER}}}\right)$$

Ainsi, le point d'équilibre $\tau_{\text{EER}}$ est projeté exactement sur la probabilité `0,50` après sigmoïde, assurant une symétrie optimale autour de la bande d'incertitude `[0,35 ; 0,65]`. Par ailleurs, la diminution encore active de l'EER entre l'époque 4 (`17,50 %`) et l'époque 5 (`16,51 %`) montre que la convergence n'est pas saturée ; l'entraînement est donc poursuivi jusqu'à **10 époques** avec *early stopping* sur l'EER et sauvegarde automatique du meilleur checkpoint sur Google Drive.

---

### 5. Intégration dans l'architecture fédérée SynthScan

Le modèle v2 est pleinement intégré dans la branche `main` fédérée du projet au sein du module `backend/models/audio_model.py` du serveur **FastAPI stateless** :

* **Chargement prioritaire et repli transparent** : au démarrage, le service recherche `best_audio_xlsr.pt` dans `backend/weights/` (ou `backend/models/`). S'il est présent, il instancie `XLSRDeepfakeDetector`, charge les poids entraînables (`trainable_state_dict`) et applique automatiquement la calibration sur `recommended_threshold`. En l'absence du checkpoint v2, l'API bascule sans interruption de service sur la baseline v1 (`best_audio_model.pth`, ResNet-18 Log-Mel).
* **Localisation temporelle (`segments_suspects`)** : tout fichier audio de plus de 4 secondes est automatiquement découpé en fenêtres consécutives de 4 secondes (`64 000` échantillons à 16 kHz, avec zéro-padding si nécessaire). Chaque fenêtre est évaluée individuellement afin de produire un score global (moyenne) et d'isoler les créneaux temporels dépassant `0,50` (`debut`, `fin`, `score`), ce qui alimente l'explicabilité temporelle de l'interface.
* **Contrat JSON unifié** : la réponse retournée par `POST /api/analyze` respecte exactement le schéma commun aux modalités Image, Vidéo et Audio (`modalite`, `score`, `verdict`, `label`, `fiabilite`, `segments`, `explication`, `models`), permettant une consommation immédiate et transparente par l'application mobile React Native (Expo / EAS Build).

---

## Partie 2 — Discours oral slide par slide (~3 min 45)

### Slide 1 — Titre *(~25 secondes)*
> « Bonjour à toutes et à tous. Dans le cadre du projet SynthScan à l'ENSMR Mines Rabat, je vais vous présenter l'évolution de notre modalité audio : comment nous sommes passés de notre première baseline, un ResNet-18 sur spectrogrammes, à un modèle v2 robuste fondé sur Wav2Vec2 XLS-R 300M. L'objectif de cette refonte était très concret : passer d'un prototype qui brillait sur ses données de test à un détecteur fiable sur de vrais vocaux smartphone en français. »

### Slide 2 — Diagnostic critique de la Baseline v1 *(~40 secondes)*
> « Commençons par le diagnostic honnête de notre baseline v1. Il s'agissait d'un ResNet-18 pré-entraîné sur ImageNet, appliqué à des spectrogrammes Log-Mel et entraîné sur les 1 866 clips FLAC du dataset `garystafford`. En apparence, le pipeline fonctionnait. Mais dès que nous l'avons confronté au terrain — des notes vocales enregistrées sur nos propres téléphones ou des interviews réelles en français, comme celle de Kylian Mbappé — le modèle s'est mis à générer des faux positifs, en les classant *Incertain* ou *IA*.  
> En analysant ce comportement, nous avons identifié quatre causes scientifiques précises : premièrement, une **fuite de locuteurs**, car ces 1 866 clips provenaient de seulement 14 vidéos YouTube découpées aléatoirement — le réseau mémorisait donc les 14 voix. Deuxièmement, un fort **domain shift** entre du FLAC studio sans perte et l'audio compressé d'un smartphone. Troisièmement, un **biais 100 % anglais**, qui rendait le français hors distribution. Et quatrièmement, les limites d'un **backbone de vision ImageNet** face aux subtilités de la parole. »

### Slide 3 — Refonte des données & protocole anti-fuite *(~40 secondes)*
> « Pour corriger chaque cause à la racine, nous avons d'abord refondu complètement les données. Nous sommes passés de `garystafford` à **8 000 clips** du benchmark `InTheWild`, couvrant **54 personnalités réelles** en conditions d'interviews et de podcasts.  
> Surtout, comme illustré en bas à gauche, nous avons imposé un **`GroupShuffleSplit` strict sur le champ `speaker`** : les 6 856 clips d'entraînement couvrent 346 locuteurs, et les 1 944 clips de validation évaluent **87 locuteurs totalement jamais vus** — zéro fuite de voix possible.  
> Enfin, en bas à droite, pour intégrer le français proprement, nous avons ajouté **400 voix réelles** de `google/fleurs` et exactement **400 voix synthétiques** générées avec `edge-tts` sur 8 voix neuronales francophones. Cette symétrie 50/50 est cruciale pour éviter que le modèle n'apprenne le raccourci « français égale réel ». »

### Slide 4 — Nouvelle architecture (XLS-R 300M) & Augmentations mobiles *(~45 secondes)*
> « Sur le plan de l'architecture, nous avons remplacé ResNet-18 par **`Wav2Vec2 XLS-R 300M`**, un modèle auto-supervisé pré-entraîné sur **436 000 heures** de parole dans **128 langues dont le français**, qui travaille directement sur la forme d'onde brute à 16 kHz par fenêtres de 4 secondes.  
> Pour maîtriser le sur-apprentissage et tenir en FP16 sur un GPU Colab T4, nous avons gelé les 20 premières couches et dégelé uniquement les **4 dernières couches Transformer**, suivies d'un pooling statistique moyenne et écart-type en 2 048 dimensions et d'une tête binaire. Cela représente seulement **16,1 % des paramètres**, soit 50,9 millions sur 316 millions.  
> En parallèle, pour vaincre le domain shift mobile, nous appliquons **symétriquement aux vrais et aux faux** cinq augmentations réalistes à la volée : compression MP3 entre 32 et 96 kbps via `ffmpeg`, filtre passe-bas téléphonique, réverbération de pièce, bruit ambiant et variation de gain. »

### Slide 5 — Premiers résultats expérimentaux *(~45 secondes)*
> « Voici nos premiers résultats réels obtenus sur Colab T4 et mesurés strictement sur nos **87 locuteurs inconnus**. Entre l'époque 1 et l'époque 5, la progression est très nette et régulière : la perte d'entraînement passe de 0,6851 à 0,3674, l'**AUC-ROC** grimpe de **0,7795 à 0,9149**, et l'**EER** chute de **29,22 % à 16,51 %**.  
> Nous évaluons volontairement avec l'AUC et l'EER — le standard international ASVspoof — car l'accuracy brute peut être trompeuse lorsque le seuil n'est pas calibré. Justement, nous recalibrons mathématiquement le seuil EER vers **0,50** afin qu'il s'aligne parfaitement avec les 3 bandes de décision de SynthScan (`0,35` et `0,65`). Comme la courbe progresse encore nettement à l'époque 5, nous poursuivons l'entraînement jusqu'à 10 époques avec *early stopping* et sauvegarde sur Google Drive. »

### Slide 6 — Intégration dans l'architecture fédérée SynthScan *(~35 secondes)*
> « Pour conclure, ce modèle v2 n'est pas un notebook isolé : il est déjà intégré dans la branche `main` fédérée du backend FastAPI, dans `backend/models/audio_model.py`. Le serveur détecte et charge prioritairement `best_audio_xlsr.pt` avec sa calibration EER automatique, tout en conservant un repli transparent vers la baseline `ResNet-18` si le fichier v2 est absent.  
> Les messages vocaux de plus de 4 secondes sont découpés en fenêtres consécutives pour localiser les segments suspects, et le tout renvoie exactement le contrat JSON commun aux modalités Image et Vidéo de SynthScan. Je vous remercie pour votre attention et je suis prêt à répondre à vos questions. »

---

## Partie 3 — Questions probables du jury & réponses prêtes

### Q1. Pourquoi avoir choisi `Wav2Vec2 XLS-R 300M` et pas `WavLM` (ou `HuBERT`) ?
**Réponse prête :**  
> « `WavLM` est effectivement un excellent encodeur acoustique, notamment pour la séparation de parole et la robustesse au bruit, mais ses checkpoints standards (`WavLM-Base+`, `WavLM-Large`) sont quasi exclusivement pré-entraînés sur de l'**anglais** (Libri-Light, GigaSpeech, VoxPopuli EN). Or l'un de nos principaux verrous identifiés sur la baseline v1 était justement le **biais anglophone** causant des faux positifs sur le français. `Wav2Vec2 XLS-R 300M` a été pré-entraîné sur **436 000 heures dans 128 langues dont le français**, et constitue de plus le backbone de référence le plus validé dans la littérature récente en détection de deepfakes audio (ASVspoof 2021 DF / In-The-Wild). C'était donc le meilleur compromis entre multilinguisme natif et état de l'art anti-spoofing. »

---

### Q2. Pourquoi conserver la baseline `ResNet-18` dans le rapport et en repli dans le code ?
**Réponse prête :**  
> « Pour deux raisons complémentaires : une raison **scientifique** et une raison d'**ingénierie logicielle**. Scientifiquement, conserver la baseline v1 fournit un point de référence honnête qui documente concrètement notre démarche expérimentale — pourquoi une architecture vision simple échoue en conditions réelles et quel gain apporte la refonte données + XLS-R. D'un point de vue ingénierie, le mécanisme de repli dans `audio_model.py` assure la **continuité de service** : sur une machine de test sans accès au checkpoint v2 ou avec des ressources CPU/RAM très contraintes, l'API FastAPI reste immédiatement démarrable et fonctionnelle sans casser l'application mobile. »

---

### Q3. Pourquoi ajouter exactement autant de voix synthétiques (+400 `edge-tts`) que de voix réelles (+400 `FLEURS`) en français ?
**Réponse prête :**  
> « Pour éviter le phénomène bien connu de ***shortcut learning*** (apprentissage par raccourci). Le corpus principal `InTheWild` étant majoritairement anglophone, si nous avions ajouté uniquement 400 voix françaises réelles (`google/fleurs`), le modèle aurait rapidement corrélé la langue française avec la classe « authentique ». Dès lors, n'importe quel deepfake vocal généré en français aurait été classé comme réel ! En ajoutant exactement 400 voix synthétiques francophones variées (`edge-tts`, 8 voix neuronales FR, CA et BE), nous forçons le classifieur à rester **invariant à la langue** et à s'appuyer exclusivement sur les artefacts acoustiques de synthèse. »

---

### Q4. Pourquoi évaluer avec l'`EER` et l'`AUC-ROC` plutôt que l'`Accuracy` seule ?
**Réponse prête :**  
> « L'*Accuracy* présente deux biais majeurs en détection de fraude vocale. Premièrement, elle dépend d'un seuil arbitraire (`0,50`) : un modèle qui sépare très bien les deux classes mais dont les probabilités sont décalées vers `0,7` peut afficher une mauvaise accuracy alors qu'il suffit de recalibrer son seuil. Deuxièmement, l'accuracy ne distingue pas un faux positif (accuser à tort un vocal authentique) d'un faux négatif (laisser passer un deepfake). L'**AUC-ROC** mesure la capacité de discrimination intrinsèque sur l'ensemble des seuils, et l'**EER** (*Equal Error Rate*, point où $\text{FAR} = \text{FRR}$) est la métrique de référence internationale des compétitions **ASVspoof**, car elle résume de façon symétrique et objective l'erreur opérationnelle du détecteur. »

---

### Q5. Pourquoi `XLS-R 300M` tourne-t-il sur le serveur FastAPI plutôt qu'en Edge AI (ONNX sur smartphone) comme le modèle Image ?
**Réponse prête :**  
> « C'est précisément ce qui justifie l'**architecture hybride** de SynthScan. Pour l'image, `EfficientNet-B0` compte environ 5 millions de paramètres (~20 Mo en ONNX), ce qui s'exécute aisément en local sur un smartphone Android. À l'inverse, `Wav2Vec2 XLS-R 300M` compte **316 millions de paramètres** (~1,2 Go en FP32, ~600 Mo en FP16) avec 24 couches Transformer d'auto-attention : l'embarquer directement dans un APK mobile rendrait l'application trop lourde et l'inférence CPU mobile trop lente. Le déporter sur notre serveur **FastAPI stateless** (sans stockage ni base de données) garantit une précision de niveau état de l'art, tout en laissant la porte ouverte en perspective à une distillation de connaissances vers un modèle étudiant compact quantifié `int8` pour un futur mode hors-ligne. »

---

### Q6. Pourquoi présenter les résultats à l'époque 5 alors que l'entraînement cible 10 époques, et comment éviter le sur-apprentissage ?
**Réponse prête :**  
> « Les résultats à l'époque 5 correspondent au premier jalon validé de bout en bout sur Colab T4, démontrant déjà une baisse de plus de 12 points d'EER (`29,22 % → 16,51 %`) et une AUC à `0,9149` sur 87 locuteurs jamais vus. Comme l'EER baisse encore d'un point entier entre l'époque 4 et l'époque 5, la convergence n'est pas encore atteinte. Pour poursuivre sereinement jusqu'à 10 époques sans sur-apprentissage, nous combinons quatre garde-fous : le gel de 84 % du backbone (seules 4 couches Transformer dégelées), du *Dropout* (`0.3` et `0.2`) dans la tête de classification, des augmentations mobiles stochastiques à chaque époque, et un ***early stopping*** sauvegardant uniquement le checkpoint minimisant l'EER sur les 87 locuteurs de validation. »

---

### Q7. Comment la calibration du seuil EER s'articule-t-elle avec les 3 bandes de décision de SynthScan (`0,35` / `0,65`) ?
**Réponse prête :**  
> « Les trois bandes de l'interface mobile (*Probablement réel* `< 0,35`, *Incertain* `0,35–0,65`, *Probablement généré* `≥ 0,65`) supposent que la frontière neutre entre réel et généré se situe à `0,50`. Or, après entraînement, le seuil optimal $\tau_{\text{EER}}$ d'un réseau neuronal peut valoir par exemple `0,38` ou `0,62`. Plutôt que de modifier les seuils côté application mobile, nous stockons $\tau_{\text{EER}}$ directement dans le checkpoint `best_audio_xlsr.pt` et soustrayons $\ln(\tau_{\text{EER}} / (1 - \tau_{\text{EER}}))$ aux logits avant la sigmoïde. Cette transformation strictement monotone projette exactement $\tau_{\text{EER}}$ sur `0,50`, rendant les 3 bandes cohérentes sans changer une seule ligne du contrat d'interface. »

---

### Q8. Que se passe-t-il si un message vocal de 15 secondes contient un montage partiel (par exemple 11 s réelles et 4 s clonées) ?
**Réponse prête :**  
> « Dans `backend/models/audio_model.py`, tout audio dépassant 4 secondes est découpé en fenêtres consécutives de 4 secondes, chacune scorée indépendamment par le modèle. Même si la moyenne globale sur les 15 secondes ramène le score global dans la zone *Incertain*, le tableau `segments` (nos `segments_suspects`) remonte précisément l'intervalle temporel ayant franchi le seuil (par exemple `8.0s – 12.0s` avec son score), et le texte d'explication cite explicitement ce pic temporel pour guider la vérification humaine. »
