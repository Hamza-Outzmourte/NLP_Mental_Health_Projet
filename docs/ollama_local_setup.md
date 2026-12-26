# P5.1 — Installation locale d’Ollama

## Environnement

| Élément | Relevé avant installation |
| --- | --- |
| Système | Ubuntu 24.04.5 LTS, Linux x86_64 |
| Processeur | Intel Core i7‑1165G7, 4 cœurs et 8 threads, AVX2 |
| Graphismes | Intel Iris Xe intégrée, aucun GPU NVIDIA détecté |
| Mémoire | 15 Gio visibles, 5,8 Gio disponibles au relevé, 1,4 Gio de swap utilisés sur 4 Gio |
| Espace disque | 128 Gio disponibles sur le volume du répertoire utilisateur |
| Prérequis | `curl`, GNU `tar`, `zstd`, `sha256sum`, `python3` et `ss` présents |

## Version et provenance

Version installée **v0.40.25**, publiée comme version stable le 19 décembre 2026. L’archive officielle `ollama-linux-amd64.tar.zst` contient le moteur Linux x86_64. Le téléchargement a retourné HTTP 200 et transféré 1 756 992 961 octets. `sha256sum --check` a confirmé le SHA‑256 publié avant l’extraction. L’installation occupe 2,6 Gio selon `du -sh`. [Publication v0.40.25](https://github.com/ollama/ollama/releases/tag/v0.40.25) · [Sommes des fichiers de la publication](https://github.com/ollama/ollama/releases/expanded_assets/v0.40.25)

```text
48dae470e2cf4a5d42d36dcf8a9364facef4bd277bf2a7a5e7518a9991d4ef99
```

## Installation reproductible

Depuis un terminal utilisateur, vérifier que le port est libre et que les deux destinations sont nouvelles. Une sortie non vide de `ss` indique que le port est déjà utilisé. L’installation s’effectue dans le répertoire personnel, hors du dépôt Git, sans sudo, service systemd ou démarrage automatique.

```bash
df -hP "$HOME" /tmp
ss -H -ltn 'sport = :11434'
```

Exécuter le bloc suivant dans Bash. Les instructions s’arrêtent en cas d’échec de vérification ou si une destination est déjà présente.

```bash
(
  set -euo pipefail
  umask 077

  ollama_stage="$(mktemp -d /tmp/wta-p51.XXXXXXXX)"
  ollama_archive="$ollama_stage/ollama-linux-amd64.tar.zst"
  ollama_version_dir="$HOME/.local/opt/ollama-v0.40.25"
  ollama_project_dir="$HOME/.local/share/wellbeing-text-analytics/ollama"

  test ! -e "$ollama_version_dir" && test ! -L "$ollama_version_dir" || exit 1
  test ! -e "$ollama_project_dir" && test ! -L "$ollama_project_dir" || exit 1

  curl --proto '=https' --proto-redir '=https' --fail --location \
    --connect-timeout 15 --max-time 1200 --retry 2 \
    --output "$ollama_archive" \
    https://github.com/ollama/ollama/releases/download/v0.40.25/ollama-linux-amd64.tar.zst
  printf '%s  %s\n' \
    '48dae470e2cf4a5d42d36dcf8a9364facef4bd277bf2a7a5e7518a9991d4ef99' \
    "$ollama_archive" | sha256sum --check

  ss -H -ltn 'sport = :11434' > "$ollama_stage/listen-before.txt"
  test ! -s "$ollama_stage/listen-before.txt"
  mkdir -p -- "$(dirname "$ollama_version_dir")" "$(dirname "$ollama_project_dir")"
  mkdir -- "$ollama_version_dir" "$ollama_project_dir"
  tar --zstd --extract --file "$ollama_archive" --directory "$ollama_version_dir" \
    --no-same-owner --no-same-permissions
  test -x "$ollama_version_dir/bin/ollama"
  mkdir -- "$ollama_project_dir/models"

  cat > "$ollama_project_dir/serve" <<'LAUNCHER'
#!/bin/sh
set -eu
umask 077

export OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_NO_CLOUD=1
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_MODELS="$HOME/.local/share/wellbeing-text-analytics/ollama/models"
export OLLAMA_VULKAN=0
export OLLAMA_IGPU_ENABLE=0
export OLLAMA_DEBUG=0
export OLLAMA_DEBUG_LOG_REQUESTS=0

exec "$HOME/.local/opt/ollama-v0.40.25/bin/ollama" serve
LAUNCHER
  chmod 700 -- "$ollama_project_dir/serve"
)
```

Le lanceur fixe l’écoute à la boucle locale, désactive le cloud et limite l’exécution à un modèle chargé et une requête en parallèle. Il désactive la découverte Vulkan et l’utilisation de l’iGPU pour la configuration CPU de la machine. Les poids seront stockés dans le répertoire utilisateur `models`. La journalisation des corps de requête en mode débogage est désactivée. Les variables sont déclarées dans le code de la version installée. [Configuration de la version v0.40.25](https://github.com/ollama/ollama/blob/v0.40.25/envconfig/config.go)

## Démarrage et arrêt

Dans un premier terminal, lancer le serveur au premier plan. Pour l’arrêter, presser **Ctrl+C** dans ce terminal.

```bash
"$HOME/.local/share/wellbeing-text-analytics/ollama/serve"
```

Dans un second terminal, vérifier le binaire et l’API. `--noproxy '*'` force les vérifications HTTP à joindre la boucle locale directement.

```bash
file "$HOME/.local/opt/ollama-v0.40.25/bin/ollama"
NO_PROXY=127.0.0.1 OLLAMA_HOST=127.0.0.1:11434 \
  "$HOME/.local/opt/ollama-v0.40.25/bin/ollama" --version
ss -H -ltnp 'sport = :11434'
for endpoint in version tags status ps; do
  curl --noproxy '*' --fail --silent --show-error --max-time 5 \
    --write-out '\nHTTP %{http_code}\n' "http://127.0.0.1:11434/api/$endpoint"
done
find "$HOME/.local/share/wellbeing-text-analytics/ollama/models" -type f -print
```

Pour relever la mémoire, reprendre le PID d’Ollama affiché par `ss`, puis exécuter les commandes ci-dessous une fois le serveur prêt. RSS mesure la mémoire résidente et PSS répartit la mémoire partagée au prorata.

```bash
read -r -p 'PID du serveur Ollama ' ollama_pid
awk '/^(VmRSS|VmHWM|VmSwap):/ {print}' "/proc/$ollama_pid/status"
awk '/^Pss:/ {print}' "/proc/$ollama_pid/smaps_rollup"
```

Après arrêt, `ss` doit donner une sortie vide et `curl` doit retourner le code **7**, qui indique ici un refus de connexion à la boucle locale.

```bash
ss -H -ltn 'sport = :11434'
curl --noproxy '*' --silent --show-error --max-time 3 http://127.0.0.1:11434/api/version
printf 'Code curl %s\n' "$?"
```

## Résultats de P5.1

| Vérification | Résultat observé |
| --- | --- |
| Prérequis et port | Outils présents, destinations utilisateur libres et port 11434 libre avant démarrage. Ouverture du port confirmée par un `bind` TCP local. |
| Intégrité et binaire | `sha256sum --check` a rendu `OK`. `file` a identifié un exécutable ELF 64 bits x86-64. `ollama --version` a affiché `0.40.25`. |
| Démarrage et écoute | Serveur lancé avec le lanceur utilisateur. `ss -H -ltnp 'sport = :11434'` a affiché une seule écoute, `127.0.0.1:11434`, détenue par Ollama. |
| Version | `GET /api/version` → HTTP 200, `{"version":"0.40.25"}`. |
| Modèles installés et chargés | `GET /api/tags` et `GET /api/ps` → HTTP 200, `{"models":[]}` dans les deux cas. `find` a confirmé l’absence de fichier de poids dans le répertoire configuré. |
| Désactivation du cloud | `GET /api/status` → HTTP 200, `{"cloud":{"disabled":true,"source":"env"}}`. Le journal a confirmé `Ollama cloud disabled: true`. |
| Configuration effective | Les variables du lanceur ont été relues dans `/proc/<PID>/environ`. Les deux limites valent `1`, le chemin des modèles pointe hors du dépôt et les options Vulkan, iGPU et débogage valent `0`. |
| Mémoire au repos | Trois relevés à une seconde d’intervalle, après cinq secondes d’attente, sans modèle installé ou chargé. À chaque relevé, RSS **37 224 kio** (36,4 Mio), PSS **33 972 kio** (33,2 Mio) et swap du processus **0 kio**. |
| Arrêt | `SIGTERM` envoyé au seul processus lancé pour le test. `wait` a confirmé l’arrêt, `ss` l’absence d’écoute et `curl` a retourné le code 7. |

## Limitations et périmètre

- Le bac à sable initial bloquait la résolution DNS et les sockets locaux. Les approbations d’exécution ont permis le téléchargement, l’écriture sous `~/.local` et les tests du serveur. Toutes les opérations ont été effectuées avec le compte utilisateur courant, sans sudo.
- Au premier démarrage, Ollama a créé son identité locale sous `~/.ollama`. Les permissions relevées sont `0700` pour le répertoire et `0600` pour les fichiers de clés. Aucun secret n’est reporté ici.
- Les appels HTTP de validation étaient des GET sur la boucle locale. Le corpus, les textes utilisateur et les données sensibles sont restés hors du test. Les plafonds de chargement et de parallélisme ainsi que le choix du CPU sont configurés. Leur comportement en inférence sera vérifié avec un modèle en P5.2.
- Le pipeline NLP, le notebook et l’article scientifique sont hors du périmètre de cette installation. Le serveur est arrêté à l’issue de P5.1. [Politique de gouvernance du projet](ethics_and_data_governance.md)
