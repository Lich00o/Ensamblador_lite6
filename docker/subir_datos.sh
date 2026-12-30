#!/bin/bash
# Copia las sesiones de la app de armado desde lab4-0 y las sube al repositorio de datos (un .tar.zst por sesión). Solo lee del robot.
#   docker/subir_datos.sh lista            # qué sesiones hay y cuánto pesan
#   docker/subir_datos.sh [SESION ...]     # sube las indicadas, o todas las que falten
# Se corre desde un equipo con gh iniciado y ssh a lab4-0. La sesión abierta se salta: cerrar antes la app (start_app_zed.sh stop).
# Variables: ORIGEN_SSH=lab4-0, LOGS=Projects/lite6_politica/docker/data_app_zed/logs, REPO=Lich00o/lite6-datos
set -eo pipefail
H=${ORIGEN_SSH:-lab4-0}; L=${LOGS:-Projects/lite6_politica/docker/data_app_zed/logs}; R=${REPO:-Lich00o/lite6-datos}; TAG=sesiones
OUT="$(cd "$(dirname "$0")/.." && pwd)/docker/data_app_zed/sesiones"; mkdir -p "$OUT"
s() { ssh -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 "$H" "$@" </dev/null; }
[ "$1" = lista ] && { s "cd '$L' && du -sh 2*/"; exit; }
ABIERTA=$(s "docker ps -q --filter name='^lite6_app\$' | grep -q . && basename \"\$(readlink -f '$L/ultimo')\" || true")
YA=$(gh release view $TAG -R "$R" --json assets --jq '.assets[].name')
[ $# -gt 0 ] || set -- $(s "cd '$L' && ls -d 2*/ | tr -d /")
for D in "$@"; do
  [[ $D =~ ^[0-9]{8}_[0-9]{6}$ ]] || { echo "$D: no es una sesión"; exit 1; }
  [ "$D" != "$ABIERTA" ] || { echo "$D: abierta, se salta"; continue; }
  ! grep -qE "^$D\.tar\.zst(\.part00)?$" <<<"$YA" || { echo "$D: ya está"; continue; }
  # sin los registros de red; comprimido, el bag ocupa unas 10 veces menos
  s "set -o pipefail; tar -C '$L' --exclude='red_*.log' -cf - '$D' | zstd -q -T8 -3" > "$OUT/$D.tmp"
  zstd -dc "$OUT/$D.tmp" | tar -tf - >/dev/null; mv "$OUT/$D.tmp" "$OUT/$D.tar.zst"
  F=("$OUT/$D.tar.zst")
  if [ "$(stat -c %s "${F[0]}")" -gt 2000000000 ]; then                     # GitHub admite hasta 2 GiB por archivo
    split -b 1900M -d "${F[0]}" "${F[0]}.part"; F=("${F[0]}".part*)
  fi
  gh release upload $TAG "${F[@]}" -R "$R" --clobber; echo "$D: subida"
done
