/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * ARMv7 Android leaf GLAPI dispatch stubs reading Bionic's unused
 * TLS_SLOT_OPENGL (slot 4, offset 16 from TPIDRURO), where shared-glapi
 * stores struct _mesa_glapi_android_tls { dispatch, context }.
 *
 * Hot path: 0 stack pushes/pops (5 instructions for slots < 1024, 6 for
 * slots >= 1024 up to 2047).
 */

#define STUB_ASM_ENTRY(func)                             \
   ".text\n"                                             \
   ".syntax unified\n"                                   \
   ".arm\n"                                              \
   ".globl " func "\n"                                   \
   ".type " func ", %function\n"                         \
   ".balign 4\n"                                         \
   func ":"

#define STUB_ASM_CODE(slot)                              \
   "mrc p15, 0, ip, c13, c0, 3\n\t"                      \
   "ldr ip, [ip, #16]\n\t"                               \
   "cmp ip, #0\n\t"                                      \
   "ldrne ip, [ip]\n\t"                                  \
   ".if (4 * (" slot ")) < 4096\n\t"                     \
   "ldrne pc, [ip, #(4 * (" slot "))]\n\t"               \
   ".else\n\t"                                           \
   "addne ip, ip, #4096\n\t"                             \
   "ldrne pc, [ip, #(4 * (" slot ") - 4096)]\n\t"        \
   ".endif\n\t"                                          \
   "push {r0-r3, r12, lr}\n\t"                           \
   "bl _mesa_glapi_get_dispatch(PLT)\n\t"                \
   "mov ip, r0\n\t"                                      \
   "pop {r0-r3, r12, lr}\n\t"                            \
   ".if (4 * (" slot ")) < 4096\n\t"                     \
   "ldr pc, [ip, #(4 * (" slot "))]\n\t"                 \
   ".else\n\t"                                           \
   "add ip, ip, #4096\n\t"                               \
   "ldr pc, [ip, #(4 * (" slot ") - 4096)]\n\t"          \
   ".endif"
