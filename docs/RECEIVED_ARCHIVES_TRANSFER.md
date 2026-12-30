# Transfert des archives et projets reçus

## Inventaire réel des pièces jointes

`data/received_archives_manifest.json` recense les **22 ZIP** présents dans la conversation. Parmi eux, 18 ont été matérialisés et vérifiés par `ZipFile.testzip()` ; les SHA-256, nombres d'entrées et tailles décompressées sont enregistrés pour ces archives. Les quatre fichiers au-delà de la limite de récupération en une seule pièce sont explicitement indiqués sans SHA inventé.

L'archive mère `cerveau D ai.zip` (267 044 695 octets) est intègre et contient 12 ZIP internes : les 11 dépôts open source épinglés et `QwenDownloads.zip`, qui contient deux entrées vides.

## Import des dossiers sources dans le dépôt

Le workflow `.github/workflows/import_reference_sources.yml` récupère des archives Codeload épinglées sur les SHA exacts des 11 dépôts et du dépôt public `PMUSKET2/RC_Conversational_Model`. Il copie les arbres de fichiers dans :

`third_party/model-sources/<project_id>/`

Les dossiers `.git` upstream ne sont pas copiés ; les fichiers de licence, README, code, tests, corpus et ressources versionnées le sont. Le marqueur `.source-import.json` enregistre l'origine et le commit vérifié. Les objets Git LFS ne sont pas matérialisés par Codeload : les grands poids stockés en LFS ne sont pas téléchargés.

Une limite de 90 Mio par fichier évite de créer des commits refusés par GitHub pour un fichier de plus de 100 Mio. Aucun dossier existant n'est écrasé : une collision d'origine/commit non vérifiée arrête l'import.

## Archives reconstruites

Le workflow crée des archives ZIP à partir de chaque commit exact et reconstruit une archive mère de 12 entrées, dont le ZIP Qwen vide. Ces ZIP sont publiés dans l'artefact Actions :

`Cerveau-source-projects-and-reconstructed-ZIPs`

Les artefacts Actions sont téléchargeables dans l'onglet **Actions** de GitHub, sur l'exécution du workflow, pendant 90 jours. Les arbres extraits sont, eux, commités dans le dépôt.

Il s'agit de reconstructions à partir des commits source publics, pas d'une affirmation que les octets de chaque ZIP généré sont identiques aux ZIP téléversés.

## Limites qui restent explicites

Les ZIP personnalisés `CerveauGeant_0.3.0_Unique.zip` (deux pièces jointes), `CerveauGeant_Sources_1.zip`, `CerveauGeant_Noyau.zip`, `CerveauGeant_Sources_2.zip`, `CerveauGeant_Sources_3.zip`, `CerveauGeant_Offline_Core.zip` et `CERVEAU_IA_PYTHON_V3_1_CODE.zip` sont recensés dans le manifeste. Leur binaire original n'est pas remplacé par un faux fichier ni par une reconstruction supposée identique. Leurs archives privées n'apparaissent pas dans l'artefact reconstruit, à moins qu'une source publique correspondante existe et soit explicitement épinglée.

Le workflow ne charge aucun modèle, n'entraîne rien et n'active pas les fichiers `.pkl` de l'archive Reservoir Computing. Il transfère les arbres de source et publie les ZIP de source reconstruits.
