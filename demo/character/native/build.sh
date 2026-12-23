#!/usr/bin/env bash
# Builds ../robin.mjs + ../robin.wasm: Robin in C (fetched at the commit below, not modified) + the files here, which
# #include its sources and add the outside-character drive. Needs the Emscripten SDK (emcc) on the PATH; built with 7.0.5.
set -euo pipefail
cd "$(dirname "$0")"
REPO=https://github.com/maracchi-konoenmuda/12-11-2026-Robin-in-C
COMMIT=ffa63c413c6c53d56f2559aac39dcfff75694a85
U=${UPSTREAM:-upstream}
if [ ! -d "$U" ]; then
  git init -q "$U"
  git -C "$U" fetch -q --depth 1 "$REPO" "$COMMIT"
  git -C "$U" checkout -q FETCH_HEAD
fi
W='"_robin_web_init","_robin_web_tex_count","_robin_web_tex_file","_robin_web_tex_is_srgb","_robin_web_upload_tex_img","_robin_web_resize","_robin_web_max_dpr","_robin_web_orbit","_robin_web_pan","_robin_web_zoom","_robin_web_fps"'
X='"_robin_ext_bind","_robin_ext_tick","_robin_ext_alpha","_robin_ext_preset","_robin_ext_far","_robin_ext_azimuth","_robin_ext_bone","_robin_ext_low"'
emcc -std=gnu11 -O3 -I"$U/core" -I"$U/renderer" -I"$U/web" -I. \
  ext_motion.c ext_live.c ext_draw.c ext_main.c \
  "$U"/core/{body,geom,motion_ik,motion_layers,motion_spring,pupil,skirt_touch}.c -lm \
  -s USE_WEBGL2=1 -s FULL_ES3=1 -s ALLOW_MEMORY_GROWTH=1 -s INITIAL_MEMORY=100663296 -s MAXIMUM_MEMORY=536870912 \
  -s EXPORTED_FUNCTIONS="[\"_malloc\",\"_free\",$W,$X]" -s EXPORTED_RUNTIME_METHODS='["ccall","UTF8ToString","HEAPU8","HEAPF32"]' \
  -s MODULARIZE=1 -s EXPORT_ES6=1 -s ENVIRONMENT=web -s EXPORT_NAME=createRobinModule -o ../robin.mjs
