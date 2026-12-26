#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Host test of the internet path (../tower_host.h): the hook, the host link and the larger packets, built as the lab
# firmware has them, plain and under ASan/UBSan. Exit nonzero on any failure.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
ue=$repo/components/modem/lte_ue
sec=$repo/components/common/lte_sec
uicc=$repo/third_party/onomondo-uicc
ss=$uicc/src/softsim
out=$here/build
mkdir -p "$out"
set -- -O2 -g -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare -Wno-pointer-sign -Wno-unused-function \
 -fno-strict-aliasing -DCONFIG_USE_SYSTEM_HEAP -DTOWER_HOST=1 -DS3_LTE_RLC_SDU_BYTES=1022 -DS3_LTE_RLC_HOLD_BYTES=192 \
 '-DS3_LTE_NAS_APN="phone"' "-I$here" "-I$here/.." "-I$ue" "-I$sec/include" "-I$uicc/include" "-I$ss" \
 "$here/inet_test.c" "$here/../tower_host.c" "$here/../tower_attach.c" "$here/../tower_core.c" "$here/../tower_dl.c" "$here/../tower_conn.c" \
 "$sec/s3_lte_sec.c" "$ue/s3_lte_attach.c" "$ue/s3_lte_dl.c" "$ue/s3_lte_nas.c" "$ue/s3_lte_up.c" "$ue/s3_softsim.c" \
 "$uicc/utils/ss_profile.c" "$ss/milenage/milenage.c" "$ss/milenage/milenage_usim.c" "$ss/crypto/aes-internal.c" \
 "$ss/crypto/aes-internal-enc.c"
${CC:-cc} "$@" -o "$out/inet_test"
${CC:-cc} "$@" -fsanitize=address,undefined -fno-sanitize-recover=all -o "$out/inet_test_asan"
cd "$out"
echo; echo "=== inet_test (internet through the PC: hook and host link) ==="
rc=0
./inet_test || rc=1
if ./inet_test_asan > inet_asan.log 2>&1; then echo "ASan/UBSan clean"; else tail -20 inet_asan.log; rc=1; fi
exit $rc
