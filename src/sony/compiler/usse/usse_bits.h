/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Bit counts for the USSE backend (the platform's C++ library has no <bit>).
 */
#ifndef USSE_BITS_H
#define USSE_BITS_H

#include <cstdint>

/* Trailing zeros; the operand's width when it is 0, as std::countr_zero */
static inline int usse_ctz(uint64_t v) { return v ? __builtin_ctzll(v) : 64; }
static inline int usse_ctz(uint32_t v) { return v ? __builtin_ctz(v) : 32; }
static inline int usse_ctz(uint16_t v) { return v ? __builtin_ctz(v) : 16; }
static inline int usse_ctz(uint8_t v) { return v ? __builtin_ctz(v) : 8; }
/* Leading zeros of a 32-bit value, 32 for 0 */
static inline int usse_clz(uint32_t v) { return v ? __builtin_clz(v) : 32; }

#endif
