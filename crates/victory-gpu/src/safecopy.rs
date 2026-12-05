//! Copies between our memory and the title's that fail instead of faulting.
//!
//! Title memory may be unmapped, remapped or made read-only by the title's
//! other threads while we copy it, so copies went through the kernel
//! (`ReadProcessMemory`, `NtWriteVirtualMemory`), which reports a missing
//! page instead of faulting: some 35,000 calls a frame, each of which locks
//! the pages it copies, 39 ms of kernel time on the submitting thread alone.
//!
//! [`copy`] is one `rep movsb` (SSE2 moves under [`small_copy`]'s limit,
//! `VICTORY_SMALL_COPY`, off by default). A fault in it is taken by the handler of
//! [`crate::watch`] (`on_write`, the first in the process), which opens a
//! block we guard ourselves and lets the copy go on, and otherwise sends it
//! to its failing exit. `VICTORY_SAFE_COPY=0`: through the kernel, as before.

use std::sync::OnceLock;

std::arch::global_asm!(
    ".globl victory_safe_copy",
    ".globl victory_safe_copy_at",
    ".globl victory_safe_copy_after",
    ".globl victory_safe_copy_failed",
    // rcx destination, rdx source, r8 bytes, r9 the small-copy limit
    // ([`small_copy`]; 0: all by `rep movsb`); eax: whether all were copied.
    // A leaf that leaves the stack alone (the two registers it must give
    // back are kept in volatile ones), so a stack walk through it works.
    "victory_safe_copy:",
    "mov r10, rsi",
    "mov r11, rdi",
    "mov rdi, rcx",
    "mov rsi, rdx",
    "mov rcx, r8",
    "victory_safe_copy_at:",
    // Under the limit (`VICTORY_SMALL_COPY`, off by default: the limit is 0
    // and every copy takes the `rep movsb` below): 32 bytes at a time by
    // SSE2 moves, then 8-byte moves and single bytes, all inside the fault
    // range, so a fault leaves through the failing exit as one in
    // `rep movsb` does. xmm0, xmm1 and rax are volatile. `rep movsb` starts
    // slowly on Zen 2: upstream's copy_costs on a Ryzen 7 3700X, 256-byte
    // pieces 3.9-6.0 GB/s against memcpy's 15-16 GB/s; from 4 KiB it is as
    // fast as anything (memory bound).
    "cmp rcx, r9",
    "jae 17f",
    "cmp rcx, 32",
    "jb 13f",
    "12:",
    "movdqu xmm0, xmmword ptr [rsi]",
    "movdqu xmm1, xmmword ptr [rsi + 16]",
    "movdqu xmmword ptr [rdi], xmm0",
    "movdqu xmmword ptr [rdi + 16], xmm1",
    "add rsi, 32",
    "add rdi, 32",
    "sub rcx, 32",
    "cmp rcx, 32",
    "jae 12b",
    "13:",
    "cmp rcx, 8",
    "jb 15f",
    "14:",
    "mov rax, qword ptr [rsi]",
    "mov qword ptr [rdi], rax",
    "add rsi, 8",
    "add rdi, 8",
    "sub rcx, 8",
    "cmp rcx, 8",
    "jae 14b",
    "15:",
    "test rcx, rcx",
    "jz victory_safe_copy_after",
    "16:",
    "mov al, byte ptr [rsi]",
    "mov byte ptr [rdi], al",
    "inc rsi",
    "inc rdi",
    "dec rcx",
    "jnz 16b",
    "jmp victory_safe_copy_after",
    "17:",
    "rep movsb",
    "victory_safe_copy_after:",
    "mov eax, 1",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
    "victory_safe_copy_failed:",
    "xor eax, eax",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
    ".globl victory_safe_put",
    ".globl victory_safe_put_at",
    ".globl victory_safe_put_after",
    ".globl victory_safe_put_failed",
    // rcx destination, rdx what was there, r8 what is to be there, r9 blocks
    // of eight dwords: stores the dwords in which the two differ, and no
    // other byte. eax: whether all could be stored.
    "victory_safe_put:",
    "test r9, r9",
    "jz 4f",
    "vpcmpeqd ymm3, ymm3, ymm3",
    "2:",
    "vmovdqu ymm1, ymmword ptr [r8]",
    "vpcmpeqd ymm2, ymm1, ymmword ptr [rdx]",
    "vmovmskps eax, ymm2",
    "cmp eax, 255",
    "je 3f",
    "vpxor ymm2, ymm2, ymm3",
    "victory_safe_put_at:",
    "vpmaskmovd ymmword ptr [rcx], ymm2, ymm1",
    "victory_safe_put_after:",
    "nop",
    "3:",
    "add rcx, 32",
    "add rdx, 32",
    "add r8, 32",
    "dec r9",
    "jnz 2b",
    "vzeroupper",
    "4:",
    "mov eax, 1",
    "ret",
    "victory_safe_put_failed:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl victory_safe_merge",
    ".globl victory_safe_merge_at",
    ".globl victory_safe_merge_after",
    ".globl victory_safe_merge_failed",
    // rcx title memory, rdx what the card holds, r8 what it held when last
    // looked at, r9 blocks of 32 bytes, fifth where the two counts go. Where
    // a byte of the second differs from the third, it goes into title memory
    // (as whole dwords, and only dwords that then differ from what is there)
    // and into the third; each block of title memory is read just before it
    // is written. rax: the blocks left when a page of title memory could not
    // be read or written (0: all done). The counts: blocks in which the
    // second and third differed, dwords stored in title memory, and (mode
    // 2) blocks in which the third kept a title byte. Sixth, the mode: 0 as
    // before; 1 title wins (`VICTORY_LAND_TITLE_WINS`): a byte the card and
    // the title both changed (title memory not what the third held) keeps
    // the title's value, the third takes the card's byte all the same; 2 as
    // 1, and the third takes the title's byte there too (it is what goes up
    // to the card). (The compare reads the block of title memory already
    // read for the blend.)
    "victory_safe_merge:",
    "xor r10d, r10d",
    "xor r11d, r11d",
    "test r9, r9",
    "jz 6f",
    "vpcmpeqd ymm5, ymm5, ymm5",
    "2:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vpcmpeqb ymm1, ymm0, ymmword ptr [r8]",
    "vpmovmskb eax, ymm1",
    "cmp eax, -1",
    "je 5f",
    "victory_safe_merge_at:",
    "vmovdqu ymm2, ymmword ptr [rcx]",
    "cmp qword ptr [rsp + 48], 0",
    "je 8f",
    // ymm4: the clash bytes (title not as held, card not as held).
    "vpcmpeqb ymm4, ymm2, ymmword ptr [r8]",
    "vpandn ymm4, ymm4, ymm5",
    "vpandn ymm4, ymm1, ymm4",
    "vpor ymm1, ymm1, ymm4",
    "8:",
    "vpblendvb ymm3, ymm0, ymm2, ymm1",
    // ymm1: what the third takes (the card's bytes; mode 2: the title's
    // where they genuinely clash, i.e. title != now as well as both != held).
    "vmovdqa ymm1, ymm0",
    "cmp qword ptr [rsp + 48], 2",
    "jne 9f",
    "vpcmpeqb ymm1, ymm0, ymm2",
    "vpandn ymm4, ymm1, ymm4",
    "vmovdqa ymm1, ymm0",
    "vptest ymm4, ymm4",
    "jz 9f",
    "vpblendvb ymm1, ymm0, ymm2, ymm4",
    "mov rax, qword ptr [rsp + 40]",
    "inc qword ptr [rax + 16]",
    "9:",
    "vpcmpeqd ymm4, ymm3, ymm2",
    "vmovmskps eax, ymm4",
    "xor eax, 255",
    "jz 4f",
    "cmp eax, 255",
    "je 3f",
    "vpxor ymm4, ymm4, ymm5",
    "vpmaskmovd ymmword ptr [rcx], ymm4, ymm3",
    "jmp 7f",
    "3:",
    "vmovdqu ymmword ptr [rcx], ymm3",
    "victory_safe_merge_after:",
    "7:",
    "popcnt eax, eax",
    "add r11, rax",
    "4:",
    "inc r10",
    "vmovdqu ymmword ptr [r8], ymm1",
    "5:",
    "add rcx, 32",
    "add rdx, 32",
    "add r8, 32",
    "dec r9",
    "jnz 2b",
    "6:",
    "victory_safe_merge_failed:",
    "vzeroupper",
    "mov rax, qword ptr [rsp + 40]",
    "mov qword ptr [rax], r10",
    "mov qword ptr [rax + 8], r11",
    "mov rax, r9",
    "ret",
    ".globl victory_safe_changed",
    ".globl victory_safe_changed_at",
    ".globl victory_safe_changed_after",
    ".globl victory_safe_changed_failed",
    // rcx title memory, rdx what was last seen there, r8 records of 32
    // bytes, r9 a bit per record (zeroed by the caller): each record of
    // title memory is read once; where it differs from the one last seen it
    // goes over that one, and then its bit is set. eax: whether all could
    // be read (where one could not, those before it are done).
    "victory_safe_changed:",
    "xor r10d, r10d",
    "test r8, r8",
    "jz 3f",
    "2:",
    "victory_safe_changed_at:",
    "vmovdqu ymm0, ymmword ptr [rcx]",
    "victory_safe_changed_after:",
    "vpcmpeqb ymm1, ymm0, ymmword ptr [rdx]",
    "vpmovmskb eax, ymm1",
    "cmp eax, -1",
    "je 4f",
    "vmovdqu ymmword ptr [rdx], ymm0",
    "bts qword ptr [r9], r10",
    "4:",
    "add rcx, 32",
    "add rdx, 32",
    "inc r10",
    "cmp r10, r8",
    "jb 2b",
    "3:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    "victory_safe_changed_failed:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl victory_safe_changed_fast",
    ".globl victory_safe_changed_fast_at1",
    ".globl victory_safe_changed_fast_after1",
    ".globl victory_safe_changed_fast_at4",
    ".globl victory_safe_changed_fast_after4",
    ".globl victory_safe_changed_fast_at_tail",
    ".globl victory_safe_changed_fast_after_tail",
    ".globl victory_safe_changed_fast_failed",
    // As `victory_safe_changed`, aligning `rcx` to 128 bytes and comparing 4
    // records (128 bytes) per iteration with Win64 volatile ymm0..ymm5.
    // Every 4-record block stays inside a single 128-byte aligned span, so it
    // never crosses a 4 KiB page boundary; each title record is read at most once.
    "victory_safe_changed_fast:",
    "xor r10d, r10d",
    "test r8, r8",
    "jz 29f",
    "20:",
    "cmp r10, r8",
    "jae 29f",
    "test cl, 127",
    "jz 22f",
    "victory_safe_changed_fast_at1:",
    "vmovdqu ymm0, ymmword ptr [rcx]",
    "victory_safe_changed_fast_after1:",
    "vpcmpeqb ymm1, ymm0, ymmword ptr [rdx]",
    "vpmovmskb eax, ymm1",
    "cmp eax, -1",
    "je 21f",
    "vmovdqu ymmword ptr [rdx], ymm0",
    "bts qword ptr [r9], r10",
    "21:",
    "add rcx, 32",
    "add rdx, 32",
    "inc r10",
    "jmp 20b",
    "22:",
    "mov r11, r8",
    "sub r11, r10",
    "cmp r11, 4",
    "jb 26f",
    "mov r11, r8",
    "sub r11, 4",
    "23:",
    "victory_safe_changed_fast_at4:",
    "vmovdqu ymm0, ymmword ptr [rcx]",
    "vmovdqu ymm1, ymmword ptr [rcx + 32]",
    "vmovdqu ymm2, ymmword ptr [rcx + 64]",
    "vmovdqu ymm3, ymmword ptr [rcx + 96]",
    "victory_safe_changed_fast_after4:",
    "vpcmpeqb ymm4, ymm0, ymmword ptr [rdx]",
    "vpcmpeqb ymm5, ymm1, ymmword ptr [rdx + 32]",
    "vpand ymm4, ymm4, ymm5",
    "vpcmpeqb ymm5, ymm2, ymmword ptr [rdx + 64]",
    "vpand ymm4, ymm4, ymm5",
    "vpcmpeqb ymm5, ymm3, ymmword ptr [rdx + 96]",
    "vpand ymm4, ymm4, ymm5",
    "vpmovmskb eax, ymm4",
    "cmp eax, -1",
    "je 24f",
    "vpcmpeqb ymm4, ymm0, ymmword ptr [rdx]",
    "vpmovmskb eax, ymm4",
    "cmp eax, -1",
    "je 31f",
    "vmovdqu ymmword ptr [rdx], ymm0",
    "bts qword ptr [r9], r10",
    "31:",
    "vpcmpeqb ymm4, ymm1, ymmword ptr [rdx + 32]",
    "vpmovmskb eax, ymm4",
    "cmp eax, -1",
    "je 32f",
    "vmovdqu ymmword ptr [rdx + 32], ymm1",
    "lea rax, [r10 + 1]",
    "bts qword ptr [r9], rax",
    "32:",
    "vpcmpeqb ymm4, ymm2, ymmword ptr [rdx + 64]",
    "vpmovmskb eax, ymm4",
    "cmp eax, -1",
    "je 33f",
    "vmovdqu ymmword ptr [rdx + 64], ymm2",
    "lea rax, [r10 + 2]",
    "bts qword ptr [r9], rax",
    "33:",
    "vpcmpeqb ymm4, ymm3, ymmword ptr [rdx + 96]",
    "vpmovmskb eax, ymm4",
    "cmp eax, -1",
    "je 24f",
    "vmovdqu ymmword ptr [rdx + 96], ymm3",
    "lea rax, [r10 + 3]",
    "bts qword ptr [r9], rax",
    "24:",
    "add rcx, 128",
    "add rdx, 128",
    "add r10, 4",
    "cmp r10, r11",
    "jbe 23b",
    "26:",
    "cmp r10, r8",
    "jae 29f",
    "27:",
    "victory_safe_changed_fast_at_tail:",
    "vmovdqu ymm0, ymmword ptr [rcx]",
    "victory_safe_changed_fast_after_tail:",
    "vpcmpeqb ymm1, ymm0, ymmword ptr [rdx]",
    "vpmovmskb eax, ymm1",
    "cmp eax, -1",
    "je 28f",
    "vmovdqu ymmword ptr [rdx], ymm0",
    "bts qword ptr [r9], r10",
    "28:",
    "add rcx, 32",
    "add rdx, 32",
    "inc r10",
    "cmp r10, r8",
    "jb 27b",
    "29:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    "victory_safe_changed_fast_failed:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl victory_safe_copy_fast",
    ".globl victory_safe_copy_fast_at",
    ".globl victory_safe_copy_fast_after",
    ".globl victory_safe_copy_fast_failed",
    // rcx destination, rdx source, r8 bytes, r9 the AVX2 small-copy limit;
    // eax: whether all were copied. Leaf function; uses only volatile regs.
    "victory_safe_copy_fast:",
    "mov r10, rsi",
    "mov r11, rdi",
    "mov rdi, rcx",
    "mov rsi, rdx",
    "mov rcx, r8",
    "victory_safe_copy_fast_at:",
    "cmp rcx, r9",
    "jae 77f",
    "cmp rcx, 64",
    "jb 71f",
    "70:",
    "vmovdqu ymm0, ymmword ptr [rsi]",
    "vmovdqu ymm1, ymmword ptr [rsi + 32]",
    "vmovdqu ymmword ptr [rdi], ymm0",
    "vmovdqu ymmword ptr [rdi + 32], ymm1",
    "add rsi, 64",
    "add rdi, 64",
    "sub rcx, 64",
    "cmp rcx, 64",
    "jae 70b",
    "71:",
    "cmp rcx, 32",
    "jb 72f",
    "vmovdqu ymm0, ymmword ptr [rsi]",
    "vmovdqu ymmword ptr [rdi], ymm0",
    "add rsi, 32",
    "add rdi, 32",
    "sub rcx, 32",
    "72:",
    "cmp rcx, 16",
    "jb 73f",
    "vmovdqu xmm0, xmmword ptr [rsi]",
    "vmovdqu xmmword ptr [rdi], xmm0",
    "add rsi, 16",
    "add rdi, 16",
    "sub rcx, 16",
    "73:",
    "cmp rcx, 8",
    "jb 74f",
    "mov rax, qword ptr [rsi]",
    "mov qword ptr [rdi], rax",
    "add rsi, 8",
    "add rdi, 8",
    "sub rcx, 8",
    "74:",
    "cmp rcx, 4",
    "jb 75f",
    "mov eax, dword ptr [rsi]",
    "mov dword ptr [rdi], eax",
    "add rsi, 4",
    "add rdi, 4",
    "sub rcx, 4",
    "75:",
    "test rcx, rcx",
    "jz 78f",
    "76:",
    "mov al, byte ptr [rsi]",
    "mov byte ptr [rdi], al",
    "inc rsi",
    "inc rdi",
    "dec rcx",
    "jnz 76b",
    "78:",
    "vzeroupper",
    "jmp victory_safe_copy_fast_after",
    "77:",
    "rep movsb",
    "victory_safe_copy_fast_after:",
    "mov eax, 1",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
    "victory_safe_copy_fast_failed:",
    "vzeroupper",
    "xor eax, eax",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
    ".globl victory_safe_merge_fast",
    ".globl victory_safe_merge_fast_at",
    ".globl victory_safe_merge_fast_after",
    ".globl victory_safe_merge_fast_failed",
    // rcx title memory, rdx now (card), r8 held (CPU side), r9 blocks of 32B,
    // [rsp + 40] scratch (*mut MergeScratch: counts[3] at +0, dwords[8] at +32,
    // saved_rdx at +64, saved_mask at +72). Mode 0 only (AVX2 + BMI1 + POPCNT).
    // 128-byte (4x32B) unchanged fast-skip + scalar dword stores (no vpmaskmovd).
    // Returns rax = remaining blocks (0 on complete success).
    "victory_safe_merge_fast:",
    "mov r10, qword ptr [rsp + 40]",
    "test r9, r9",
    "jz 99f",
    "10:",
    "cmp r9, 4",
    "jb 20f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vpxor ymm0, ymm0, ymmword ptr [r8]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vpxor ymm1, ymm1, ymmword ptr [r8 + 32]",
    "vpor ymm0, ymm0, ymm1",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vpxor ymm2, ymm2, ymmword ptr [r8 + 64]",
    "vpor ymm0, ymm0, ymm2",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vpxor ymm3, ymm3, ymmword ptr [r8 + 96]",
    "vpor ymm0, ymm0, ymm3",
    "vptest ymm0, ymm0",
    "jnz 20f",
    "add rcx, 128",
    "add rdx, 128",
    "add r8, 128",
    "sub r9, 4",
    "jnz 10b",
    "jmp 99f",
    "20:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vpcmpeqb ymm1, ymm0, ymmword ptr [r8]",
    "vpmovmskb eax, ymm1",
    "cmp eax, -1",
    "je 50f",
    "victory_safe_merge_fast_at:",
    "vmovdqu ymm2, ymmword ptr [rcx]",
    "vpblendvb ymm3, ymm0, ymm2, ymm1",
    "vpcmpeqd ymm4, ymm3, ymm2",
    "vmovmskps eax, ymm4",
    "xor eax, 255",
    "jz 40f",
    "cmp eax, 255",
    "je 30f",
    "vmovdqa ymmword ptr [r10 + 32], ymm3",
    "mov qword ptr [r10 + 64], rdx",
    "mov dword ptr [r10 + 72], eax",
    "25:",
    "tzcnt r11d, eax",
    "mov edx, dword ptr [r10 + 32 + r11 * 4]",
    "mov dword ptr [rcx + r11 * 4], edx",
    "blsr eax, eax",
    "jnz 25b",
    "mov rdx, qword ptr [r10 + 64]",
    "mov eax, dword ptr [r10 + 72]",
    "jmp 35f",
    "30:",
    "vmovdqu ymmword ptr [rcx], ymm3",
    "victory_safe_merge_fast_after:",
    "35:",
    "popcnt eax, eax",
    "add qword ptr [r10 + 8], rax",
    "40:",
    "inc qword ptr [r10]",
    "vmovdqu ymmword ptr [r8], ymm0",
    "add rcx, 32",
    "add rdx, 32",
    "add r8, 32",
    "dec r9",
    "jnz 10b",
    "jmp 99f",
    "50:",
    "add rcx, 32",
    "add rdx, 32",
    "add r8, 32",
    "dec r9",
    "jnz 20b",
    "99:",
    "victory_safe_merge_fast_failed:",
    "vzeroupper",
    "mov rax, r9",
    "ret",
);

// `VICTORY_WC_STREAM_FAST=1` fault-safe AVX2 kernels (leaf functions, Win64
// volatile regs only; every faulting PC range is registered in `failing_exit`).
std::arch::global_asm!(
    ".globl victory_safe_copy_wc",
    ".globl victory_safe_copy_wc_at",
    ".globl victory_safe_copy_wc_after",
    ".globl victory_safe_copy_wc_failed",
    // rcx = dst (WC upload), rdx = src (title/WB), r8 = len, r9 = nt_threshold (>= 128).
    // Returns eax = 0 on fault (with sfence + vzeroupper), 1 on temporal copy,
    // 2 when at least one `vmovntdq` streaming store ran (caller issues ONE
    // `_mm_sfence()` at batch end).
    "victory_safe_copy_wc:",
    "test r8, r8",
    "jz 190f",
    "victory_safe_copy_wc_at:",
    "cmp r8, r9",
    "jae 150f",
    "cmp r8, 32",
    "jb 120f",
    "cmp r8, 128",
    "jb 110f",
    "102:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + 32], ymm1",
    "vmovdqu ymmword ptr [rcx + 64], ymm2",
    "vmovdqu ymmword ptr [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "sub r8, 128",
    "cmp r8, 128",
    "jae 102b",
    "110:",
    "cmp r8, 64",
    "jb 111f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + 32], ymm1",
    "add rdx, 64",
    "add rcx, 64",
    "sub r8, 64",
    "111:",
    "cmp r8, 32",
    "jb 112f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "112:",
    "cmp r8, 16",
    "jb 113f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqu xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "sub r8, 16",
    "113:",
    "cmp r8, 8",
    "jb 114f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "sub r8, 8",
    "114:",
    "cmp r8, 4",
    "jb 115f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "sub r8, 4",
    "115:",
    "cmp r8, 2",
    "jb 116f",
    "mov ax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "sub r8, 2",
    "116:",
    "test r8, r8",
    "jz 117f",
    "mov al, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "117:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    // Tiny copy (1..31 bytes): exact non-overlapping, no YMM touched.
    "120:",
    "cmp r8, 16",
    "jb 121f",
    "movdqu xmm0, xmmword ptr [rdx]",
    "movdqu xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "sub r8, 16",
    "121:",
    "cmp r8, 8",
    "jb 122f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "sub r8, 8",
    "122:",
    "cmp r8, 4",
    "jb 123f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "sub r8, 4",
    "123:",
    "cmp r8, 2",
    "jb 124f",
    "mov ax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "sub r8, 2",
    "124:",
    "test r8, r8",
    "jz 190f",
    "mov al, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "jmp 190f",
    // Non-temporal WC streaming path (len >= nt_threshold >= 128):
    // 1. Align dst to 64 bytes (full WC write-combining cache line).
    "150:",
    "mov r10, rcx",
    "neg r10",
    "and r10, 63",
    "jz 156f",
    "sub r8, r10",
    "cmp r10, 32",
    "jb 151f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r10, 32",
    "151:",
    "cmp r10, 16",
    "jb 152f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqu xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "sub r10, 16",
    "152:",
    "cmp r10, 8",
    "jb 153f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "sub r10, 8",
    "153:",
    "cmp r10, 4",
    "jb 154f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "sub r10, 4",
    "154:",
    "cmp r10, 2",
    "jb 155f",
    "mov ax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "sub r10, 2",
    "155:",
    "test r10, r10",
    "jz 156f",
    "mov al, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "inc rdx",
    "inc rcx",
    // 2. 256B/iter vmovntdq with bounded NTA source prefetch (stays inside [src, src+len)).
    "156:",
    "cmp r8, 1024",
    "jb 158f",
    "157:",
    "prefetchnta [rdx + 512]",
    "prefetchnta [rdx + 576]",
    "prefetchnta [rdx + 640]",
    "prefetchnta [rdx + 704]",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "vmovntdq ymmword ptr [rcx + 32], ymm1",
    "vmovntdq ymmword ptr [rcx + 64], ymm2",
    "vmovntdq ymmword ptr [rcx + 96], ymm3",
    "vmovdqu ymm0, ymmword ptr [rdx + 128]",
    "vmovdqu ymm1, ymmword ptr [rdx + 160]",
    "vmovdqu ymm2, ymmword ptr [rdx + 192]",
    "vmovdqu ymm3, ymmword ptr [rdx + 224]",
    "vmovntdq ymmword ptr [rcx + 128], ymm0",
    "vmovntdq ymmword ptr [rcx + 160], ymm1",
    "vmovntdq ymmword ptr [rcx + 192], ymm2",
    "vmovntdq ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "cmp r8, 1024",
    "jae 157b",
    // 3. Remaining 256B chunks without prefetch past buffer end.
    "158:",
    "cmp r8, 256",
    "jb 160f",
    "159:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "vmovntdq ymmword ptr [rcx + 32], ymm1",
    "vmovntdq ymmword ptr [rcx + 64], ymm2",
    "vmovntdq ymmword ptr [rcx + 96], ymm3",
    "vmovdqu ymm0, ymmword ptr [rdx + 128]",
    "vmovdqu ymm1, ymmword ptr [rdx + 160]",
    "vmovdqu ymm2, ymmword ptr [rdx + 192]",
    "vmovdqu ymm3, ymmword ptr [rdx + 224]",
    "vmovntdq ymmword ptr [rcx + 128], ymm0",
    "vmovntdq ymmword ptr [rcx + 160], ymm1",
    "vmovntdq ymmword ptr [rcx + 192], ymm2",
    "vmovntdq ymmword ptr [rcx + 224], ymm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub r8, 256",
    "cmp r8, 256",
    "jae 159b",
    // 4. Remaining 32B aligned vmovntdq chunks.
    "160:",
    "cmp r8, 32",
    "jb 162f",
    "161:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "cmp r8, 32",
    "jae 161b",
    // 5. Epilogue (< 32 bytes): exact non-overlapping.
    "162:",
    "cmp r8, 16",
    "jb 163f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqu xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "sub r8, 16",
    "163:",
    "cmp r8, 8",
    "jb 164f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "sub r8, 8",
    "164:",
    "cmp r8, 4",
    "jb 165f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "sub r8, 4",
    "165:",
    "cmp r8, 2",
    "jb 166f",
    "mov ax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "sub r8, 2",
    "166:",
    "test r8, r8",
    "jz 167f",
    "mov al, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "167:",
    "vzeroupper",
    "mov eax, 2",
    "ret",
    "victory_safe_copy_wc_after:",
    "190:",
    "mov eax, 1",
    "ret",
    "victory_safe_copy_wc_failed:",
    "sfence",
    "vzeroupper",
    "xor eax, eax",
    "ret",

    ".globl victory_safe_copy_avx2",
    ".globl victory_safe_copy_avx2_at",
    ".globl victory_safe_copy_avx2_after",
    ".globl victory_safe_copy_avx2_failed",
    ".globl victory_safe_copy_avx2_rep_at",
    ".globl victory_safe_copy_avx2_rep_after",
    ".globl victory_safe_copy_avx2_rep_failed",
    // rcx = dst, rdx = src, r8 = len, r9 = AVX2 threshold; returns eax = 1 ok / 0 fault.
    // Avoids rsi/rdi saves on the AVX2/small path and avoids vzeroupper for < 32B.
    "victory_safe_copy_avx2:",
    "test r8, r8",
    "jz 290f",
    "cmp r8, r9",
    "jae 270f",
    "victory_safe_copy_avx2_at:",
    "cmp r8, 32",
    "jb 220f",
    "cmp r8, 128",
    "jb 210f",
    "202:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + 32], ymm1",
    "vmovdqu ymmword ptr [rcx + 64], ymm2",
    "vmovdqu ymmword ptr [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "sub r8, 128",
    "cmp r8, 128",
    "jae 202b",
    "210:",
    "cmp r8, 64",
    "jb 211f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + 32], ymm1",
    "add rdx, 64",
    "add rcx, 64",
    "sub r8, 64",
    "211:",
    "cmp r8, 32",
    "jb 212f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "212:",
    "cmp r8, 16",
    "jb 213f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqu xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "sub r8, 16",
    "213:",
    "cmp r8, 8",
    "jb 214f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "sub r8, 8",
    "214:",
    "cmp r8, 4",
    "jb 215f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "sub r8, 4",
    "215:",
    "cmp r8, 2",
    "jb 216f",
    "mov ax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "sub r8, 2",
    "216:",
    "test r8, r8",
    "jz 217f",
    "mov al, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "217:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    "220:",
    "cmp r8, 16",
    "jb 221f",
    "movdqu xmm0, xmmword ptr [rdx]",
    "movdqu xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "sub r8, 16",
    "221:",
    "cmp r8, 8",
    "jb 222f",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    "sub r8, 8",
    "222:",
    "cmp r8, 4",
    "jb 223f",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    "sub r8, 4",
    "223:",
    "cmp r8, 2",
    "jb 224f",
    "mov ax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    "sub r8, 2",
    "224:",
    "test r8, r8",
    "jz 290f",
    "mov al, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    "victory_safe_copy_avx2_after:",
    "290:",
    "mov eax, 1",
    "ret",
    "victory_safe_copy_avx2_failed:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    "270:",
    "mov r10, rsi",
    "mov r11, rdi",
    "mov rdi, rcx",
    "mov rsi, rdx",
    "mov rcx, r8",
    "victory_safe_copy_avx2_rep_at:",
    "rep movsb",
    "victory_safe_copy_avx2_rep_after:",
    "mov eax, 1",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
    "victory_safe_copy_avx2_rep_failed:",
    "xor eax, eax",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",

    ".globl victory_safe_merge_stream",
    ".globl victory_safe_merge_stream_at",
    ".globl victory_safe_merge_stream_after",
    ".globl victory_safe_merge_stream_failed",
    // Mode-0 merge with tree-reduced 128B unchanged fast-skip + bounded NTA
    // readback prefetch + fast vpmaskmovd partial stores (no stack scratch).
    // rcx = title, rdx = now (readback), r8 = held, r9 = blocks, [rsp+40] = counts.
    "victory_safe_merge_stream:",
    "xor r10d, r10d",
    "xor r11d, r11d",
    "test r9, r9",
    "jz 360f",
    "vpcmpeqd ymm5, ymm5, ymm5",
    "test r9b, 3",
    "jnz 320f",
    "310:",
    "cmp r9, 20",
    "jb 312f",
    "prefetchnta [rdx + 512]",
    "prefetchnta [rdx + 576]",
    "312:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vpxor ymm0, ymm0, ymmword ptr [r8]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vpxor ymm1, ymm1, ymmword ptr [r8 + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vpxor ymm2, ymm2, ymmword ptr [r8 + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vpxor ymm3, ymm3, ymmword ptr [r8 + 96]",
    "vpor ymm0, ymm0, ymm1",
    "vpor ymm2, ymm2, ymm3",
    "vpor ymm0, ymm0, ymm2",
    "vptest ymm0, ymm0",
    "jnz 320f",
    "add rcx, 128",
    "add rdx, 128",
    "add r8, 128",
    "sub r9, 4",
    "jnz 310b",
    "jmp 360f",
    "320:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vpcmpeqb ymm1, ymm0, ymmword ptr [r8]",
    "vpmovmskb eax, ymm1",
    "cmp eax, -1",
    "je 350f",
    "victory_safe_merge_stream_at:",
    "vmovdqu ymm2, ymmword ptr [rcx]",
    "vpblendvb ymm3, ymm0, ymm2, ymm1",
    "vpcmpeqd ymm4, ymm3, ymm2",
    "vmovmskps eax, ymm4",
    "xor eax, 255",
    "jz 340f",
    "cmp eax, 255",
    "je 330f",
    "vpxor ymm4, ymm4, ymm5",
    "vpmaskmovd ymmword ptr [rcx], ymm4, ymm3",
    "jmp 335f",
    "330:",
    "vmovdqu ymmword ptr [rcx], ymm3",
    "victory_safe_merge_stream_after:",
    "335:",
    "popcnt eax, eax",
    "add r11, rax",
    "340:",
    "inc r10",
    "vmovdqu ymmword ptr [r8], ymm0",
    "350:",
    "add rcx, 32",
    "add rdx, 32",
    "add r8, 32",
    "dec r9",
    "jz 360f",
    "test r9b, 3",
    "jnz 320b",
    "jmp 310b",
    "360:",
    "victory_safe_merge_stream_failed:",
    "vzeroupper",
    "mov rax, qword ptr [rsp + 40]",
    "mov qword ptr [rax], r10",
    "mov qword ptr [rax + 8], r11",
    "mov rax, r9",
    "ret",
);

#[repr(C, align(32))]
#[derive(Default)]
struct MergeScratch {
    counts: [u64; 3],
    _pad: u64,
    dwords: [u32; 8],
    saved_rdx: u64,
    saved_mask: u32,
    _pad2: u32,
}

const _: () = {
    assert!(std::mem::offset_of!(MergeScratch, counts) == 0);
    assert!(std::mem::offset_of!(MergeScratch, dwords) == 32);
    assert!(std::mem::offset_of!(MergeScratch, saved_rdx) == 64);
    assert!(std::mem::offset_of!(MergeScratch, saved_mask) == 72);
};

unsafe extern "system" {
    fn victory_safe_copy(dst: *mut u8, src: *const u8, len: usize, small: usize) -> u32;
    fn victory_safe_copy_at();
    fn victory_safe_copy_after();
    fn victory_safe_copy_failed();
    fn victory_safe_copy_fast(dst: *mut u8, src: *const u8, len: usize, small: usize) -> u32;
    fn victory_safe_copy_fast_at();
    fn victory_safe_copy_fast_after();
    fn victory_safe_copy_fast_failed();
    fn victory_safe_put(dst: *mut u8, was: *const u8, now: *const u8, blocks: usize) -> u32;
    fn victory_safe_put_at();
    fn victory_safe_put_after();
    fn victory_safe_put_failed();
    fn victory_safe_merge(title: *mut u8, now: *const u8, held: *mut u8, blocks: usize, counts: *mut [u64; 3], mode: usize) -> usize;
    fn victory_safe_merge_at();
    fn victory_safe_merge_after();
    fn victory_safe_merge_failed();
    fn victory_safe_merge_fast(title: *mut u8, now: *const u8, held: *mut u8, blocks: usize, scratch: *mut MergeScratch) -> usize;
    fn victory_safe_merge_fast_at();
    fn victory_safe_merge_fast_after();
    fn victory_safe_merge_fast_failed();
    fn victory_safe_changed(title: *const u8, seen: *mut u8, records: usize, bits: *mut u64) -> u32;
    fn victory_safe_changed_at();
    fn victory_safe_changed_after();
    fn victory_safe_changed_failed();
    fn victory_safe_changed_fast(title: *const u8, seen: *mut u8, records: usize, bits: *mut u64) -> u32;
    fn victory_safe_changed_fast_at1();
    fn victory_safe_changed_fast_after1();
    fn victory_safe_changed_fast_at4();
    fn victory_safe_changed_fast_after4();
    fn victory_safe_changed_fast_at_tail();
    fn victory_safe_changed_fast_after_tail();
    fn victory_safe_changed_fast_failed();
    fn victory_safe_copy_wc(dst: *mut u8, src: *const u8, len: usize, nt_threshold: usize) -> u32;
    fn victory_safe_copy_wc_at();
    fn victory_safe_copy_wc_after();
    fn victory_safe_copy_wc_failed();
    fn victory_safe_copy_avx2(dst: *mut u8, src: *const u8, len: usize, small: usize) -> u32;
    fn victory_safe_copy_avx2_at();
    fn victory_safe_copy_avx2_after();
    fn victory_safe_copy_avx2_failed();
    fn victory_safe_copy_avx2_rep_at();
    fn victory_safe_copy_avx2_rep_after();
    fn victory_safe_copy_avx2_rep_failed();
    fn victory_safe_merge_stream(title: *mut u8, now: *const u8, held: *mut u8, blocks: usize, counts: *mut [u64; 3]) -> usize;
    fn victory_safe_merge_stream_at();
    fn victory_safe_merge_stream_after();
    fn victory_safe_merge_stream_failed();
}

/// The records of 32 bytes at `title` (`records` of them) that differ from
/// those in `seen`: each is read once, goes over the one in `seen`, and gets
/// its bit in `bits` (record n: bit n % 64 of word n / 64). False if a page
/// of title memory could not be read: then the records before it are done,
/// and the others are as they were.
///
/// # Safety
/// `seen` holds `records * 32` bytes of ours that nothing else reads or
/// writes meanwhile, and `bits` at least `records.div_ceil(64)` words, all
/// 0; `title` is as [`copy`]'s source. [`on`] must have been asked.
pub(crate) unsafe fn changed(title: *const u8, seen: *mut u8, records: usize, bits: &mut [u64]) -> bool {
    assert!(bits.len() >= records.div_ceil(64));
    // SAFETY: a fault reading title memory leaves through the failing exit
    // ([`failing_exit`]); the rest is the caller's.
    unsafe { victory_safe_changed(title, seen, records, bits.as_mut_ptr()) != 0 }
}

/// As [`changed`], comparing 4 records (128 bytes) at a time on 128-byte
/// aligned spans (`VICTORY_HEAP_SYNC_TRIM=1`).
///
/// # Safety
/// Same as [`changed`].
pub(crate) unsafe fn changed_fast(title: *const u8, seen: *mut u8, records: usize, bits: &mut [u64]) -> bool {
    assert!(bits.len() >= records.div_ceil(64));
    // SAFETY: a fault reading title memory leaves through the failing exit
    // ([`failing_exit`]); the rest is the caller's.
    unsafe { victory_safe_changed_fast(title, seen, records, bits.as_mut_ptr()) != 0 }
}

/// What [`merge`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Merged {
    /// Blocks of 32 bytes in which the card's bytes were new.
    pub(crate) new: u64,
    /// Dwords stored in title memory.
    pub(crate) dwords: u64,
    /// Whether title memory could be read and written wherever it had to be.
    pub(crate) there: bool,
    /// With `keep` and title wins: blocks of 32 bytes (or bytes, at ends that
    /// are no dword's) in which `held` took a title byte that was kept.
    pub(crate) kept: u64,
}

/// What shaders wrote goes into title memory: every byte of `now` that
/// differs from the one in `held` goes to `title` and into `held`, every
/// other byte of both stays as it is. Title memory is read 32 bytes at a
/// time, each just before what changes of them is stored, and only the
/// dwords that change are stored (at ends that are no dword's, bytes): the
/// title's own threads may be writing those beside them.
///
/// Where title memory cannot be read or written, the rest of `held` takes
/// `now` if `take` says so (the caller has the card's bytes nowhere else),
/// else it stays.
///
/// With `VICTORY_LAND_TITLE_WINS=1` ([`crate::land_clash::title_wins`]) a
/// byte the title changed during the flight too (title memory is not what
/// `held` holds) keeps the title's value, as `copy_back` does; `held` takes
/// the card's byte all the same, unless `keep` says so (the caller's `held`
/// is what goes up to the card): then it takes the title's byte there too,
/// counted in `kept`, and the caller sends it up. The title's bytes are
/// those read for the merge: nothing more is read.
///
/// # Safety
/// `now` and `held` are `len` bytes of ours, not overlapping, that nothing
/// else writes (but for `now` the card: it is read once); `title` is as
/// [`copy`]'s. The stretch lies in one page of 4 KiB of title memory. [`on`]
/// must have been asked.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) unsafe fn merge(title: *mut u8, now: *const u8, held: *mut u8, len: usize, take: bool, keep: bool) -> Merged {
    // SAFETY: forwarded to `merge_with_wins` with the caller's invariants.
    unsafe { merge_with_wins(title, now, held, len, take, keep, crate::land_clash::title_wins()) }
}

/// [`merge`] with an explicit per-buffer/per-range `title_wins` override
/// (`VICTORY_CARD_OWNER=1`: card wins on GPU-written buffers with no post-GPU
/// CPU writes; title wins on truly CPU-owned or CPU+GPU shared ranges).
///
/// # Safety
/// Same as [`merge`].
pub(crate) unsafe fn merge_with_wins(
    title: *mut u8,
    now: *const u8,
    held: *mut u8,
    len: usize,
    take: bool,
    keep: bool,
    title_wins: bool,
) -> Merged {
    let wins = usize::from(title_wins);
    // (0 as before, 1 title wins, 2 title wins and `held` keeps.)
    let mode = wins * (1 + usize::from(keep));
    let mut out = Merged { there: true, ..Merged::default() };
    let mut at = 0;
    while at < len {
        let address = title.addr() + at;
        let left = len - at;
        if !address.is_multiple_of(4) || left < 4 {
            // A dword only partly in the stretch: its bytes one by one.
            // SAFETY: inside the stretch.
            unsafe {
                let byte = now.add(at).read_volatile();
                let mut there = 0u8;
                let was = held.add(at).read();
                if byte != was {
                    out.new += 1;
                    let mut ok = copy(&mut there, title.add(at), 1);
                    // (Title wins: a byte the title changed too stays.)
                    if ok && there != byte && (wins == 0 || there == was) {
                        ok = copy(title.add(at), &byte, 1);
                        out.dwords += u64::from(ok);
                    }
                    out.there &= ok;
                    if ok && mode == 2 && there != byte && there != was {
                        // Kept: `held` takes the title's byte too.
                        held.add(at).write(there);
                        out.kept += 1;
                    } else if ok || take {
                        held.add(at).write(byte);
                    }
                }
            }
            at += 1;
            continue;
        }
        let into = address % 32;
        let mut counts = [0u64; 3];
        let use_stream_merge = mode == 0 && wc_stream_fast() && avx2_bmi1();
        let use_fast = !use_stream_merge && mode == 0 && fast_copies() && avx2_bmi1();
        if into != 0 || left < 32 {
            // Part of a block: in a block of its own, equal beside the part.
            let n = (32 - into).min(left) & !3;
            let (mut new, mut old) = ([0u8; 32], [0u8; 32]);
            // SAFETY: inside the stretch; the block of title memory around
            // it lies in the same page, and nothing of it outside the part
            // is stored (the two arrays are equal there).
            unsafe {
                std::ptr::copy_nonoverlapping(now.add(at), new.as_mut_ptr().add(into), n);
                std::ptr::copy_nonoverlapping(held.add(at), old.as_mut_ptr().add(into), n);
                let stuck = if use_stream_merge {
                    victory_safe_merge_stream(title.wrapping_add(at).wrapping_sub(into), new.as_ptr(), old.as_mut_ptr(), 1, &mut counts)
                } else if use_fast {
                    let mut scratch = MergeScratch::default();
                    let s = victory_safe_merge_fast(title.wrapping_add(at).wrapping_sub(into), new.as_ptr(), old.as_mut_ptr(), 1, &mut scratch);
                    counts = scratch.counts;
                    s
                } else {
                    victory_safe_merge(title.wrapping_add(at).wrapping_sub(into), new.as_ptr(), old.as_mut_ptr(), 1, &mut counts, mode)
                };
                out.there &= stuck == 0;
                let from = if stuck != 0 && take { new.as_ptr() } else { old.as_ptr() };
                std::ptr::copy_nonoverlapping(from.add(into), held.add(at), n);
            }
            at += n;
        } else {
            let blocks = left / 32;
            // SAFETY: whole blocks of the stretch.
            let stuck = unsafe {
                if use_stream_merge {
                    victory_safe_merge_stream(title.add(at), now.add(at), held.add(at), blocks, &mut counts)
                } else if use_fast {
                    let mut scratch = MergeScratch::default();
                    let s = victory_safe_merge_fast(title.add(at), now.add(at), held.add(at), blocks, &mut scratch);
                    counts = scratch.counts;
                    s
                } else {
                    victory_safe_merge(title.add(at), now.add(at), held.add(at), blocks, &mut counts, mode)
                }
            };
            if stuck != 0 {
                out.there = false;
                if take {
                    let from = at + (blocks - stuck) * 32;
                    // SAFETY: the blocks that were not done.
                    unsafe { std::ptr::copy_nonoverlapping(now.add(from), held.add(from), stuck * 32) };
                }
            }
            at += blocks * 32;
        }
        out.new += counts[0];
        out.dwords += counts[1];
        out.kept += counts[2];
    }
    out
}

/// Whether the `len` bytes at `a` and `b` differ.
///
/// # Safety
/// Both are `len` bytes that can be read; the card may be writing them.
pub(crate) unsafe fn differ(a: *const u8, b: *const u8, len: usize) -> bool {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_setzero_si256, _mm256_testz_si256, _mm256_xor_si256};
    /// # Safety
    /// [`differ`]'s; the processor has AVX2 (as the code above assumes).
    #[target_feature(enable = "avx2")]
    unsafe fn blocks(a: *const u8, b: *const u8, n: usize) -> bool {
        let mut at = 0;
        while at < n {
            let mut any = _mm256_setzero_si256();
            for k in at..n.min(at + 4) {
                // SAFETY: block `k`, inside both.
                let (x, y) = unsafe {
                    (_mm256_loadu_si256(a.add(k * 32).cast::<__m256i>()), _mm256_loadu_si256(b.add(k * 32).cast::<__m256i>()))
                };
                any = _mm256_or_si256(any, _mm256_xor_si256(x, y));
            }
            if _mm256_testz_si256(any, any) == 0 {
                return true;
            }
            at += 4;
        }
        false
    }
    // SAFETY: the caller's.
    if unsafe { blocks(a, b, len / 32) } {
        return true;
    }
    // SAFETY: the bytes behind the blocks.
    (len / 32 * 32..len).any(|i| unsafe { a.add(i).read_volatile() != b.add(i).read_volatile() })
}

/// Returns the first 32-byte-aligned offset (`<= first differing byte`) where
/// `a` and `b` differ within `len` bytes, or `None` if all `len` bytes are
/// equal. Used by `crate::land` under `VICTORY_FAST_COPIES=1` so `merge` skips
/// the unchanged prefix of a differing page instead of scanning it twice.
///
/// # Safety
/// Both are `len` bytes that can be read; the card may be writing them.
pub(crate) unsafe fn differ_first(a: *const u8, b: *const u8, len: usize) -> Option<usize> {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_setzero_si256, _mm256_testz_si256, _mm256_xor_si256};
    #[target_feature(enable = "avx2")]
    unsafe fn blocks(a: *const u8, b: *const u8, n: usize) -> Option<usize> {
        let mut at = 0;
        while at < n {
            let mut any = _mm256_setzero_si256();
            let end = n.min(at + 4);
            for k in at..end {
                // SAFETY: block `k`, inside both.
                let (x, y) = unsafe {
                    (_mm256_loadu_si256(a.add(k * 32).cast::<__m256i>()), _mm256_loadu_si256(b.add(k * 32).cast::<__m256i>()))
                };
                any = _mm256_or_si256(any, _mm256_xor_si256(x, y));
            }
            if _mm256_testz_si256(any, any) == 0 {
                // Narrow down to the exact first differing 32-byte block in [at, end).
                for k in at..end {
                    let (x, y) = unsafe {
                        (_mm256_loadu_si256(a.add(k * 32).cast::<__m256i>()), _mm256_loadu_si256(b.add(k * 32).cast::<__m256i>()))
                    };
                    let d = _mm256_xor_si256(x, y);
                    if _mm256_testz_si256(d, d) == 0 {
                        return Some(k * 32);
                    }
                }
                return Some(at * 32);
            }
            at += 4;
        }
        None
    }
    // SAFETY: the caller's.
    if let Some(off) = unsafe { blocks(a, b, len / 32) } {
        return Some(off);
    }
    let tail = len / 32 * 32;
    // SAFETY: the bytes behind the blocks.
    if (tail..len).any(|i| unsafe { a.add(i).read_volatile() != b.add(i).read_volatile() }) {
        return Some(tail);
    }
    None
}

/// Exact index of the first differing byte between `a` and `b` over `len`
/// bytes, or `None` if all `len` bytes match. Uses tree-reduced 128B/iter
/// AVX2 (`vpcmpeqb`/`vpxor`/`vpor` + bounded NTA prefetch on `a` for readback
/// streams, zero reloads on mismatch) when AVX2 is available.
///
/// # Safety
/// Both `a` and `b` are valid readable ranges of `len` bytes.
pub(crate) unsafe fn first_diff_byte(a: *const u8, b: *const u8, len: usize) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: AVX2 checked at runtime; caller guarantees valid ranges.
        return unsafe { first_diff_byte_avx2(a, b, len) };
    }
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        let (x, y) = unsafe { (a.add(i).cast::<u64>().read_unaligned(), b.add(i).cast::<u64>().read_unaligned()) };
        let diff = x ^ y;
        if diff != 0 {
            return Some(i + (diff.trailing_zeros() as usize >> 3));
        }
        i += 8;
    }
    while i < len {
        // SAFETY: `i < len`.
        if unsafe { a.add(i).read_volatile() != b.add(i).read_volatile() } {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn first_diff_byte_avx2(a: *const u8, b: *const u8, len: usize) -> Option<usize> {
    use std::arch::x86_64::{
        __m256i, _MM_HINT_NTA, _mm_prefetch, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
        _mm256_or_si256, _mm256_setzero_si256, _mm256_testz_si256, _mm256_xor_si256,
    };
    let zero = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 128 <= len {
        // SAFETY: `i + 128 <= len`; NTA prefetch stays strictly inside `[a, a + len)`.
        unsafe {
            if i + 640 <= len {
                _mm_prefetch(a.add(i + 512).cast(), _MM_HINT_NTA);
                _mm_prefetch(a.add(i + 576).cast(), _MM_HINT_NTA);
            }
            let d0 = _mm256_xor_si256(
                _mm256_loadu_si256(a.add(i).cast::<__m256i>()),
                _mm256_loadu_si256(b.add(i).cast::<__m256i>()),
            );
            let d1 = _mm256_xor_si256(
                _mm256_loadu_si256(a.add(i + 32).cast::<__m256i>()),
                _mm256_loadu_si256(b.add(i + 32).cast::<__m256i>()),
            );
            let d2 = _mm256_xor_si256(
                _mm256_loadu_si256(a.add(i + 64).cast::<__m256i>()),
                _mm256_loadu_si256(b.add(i + 64).cast::<__m256i>()),
            );
            let d3 = _mm256_xor_si256(
                _mm256_loadu_si256(a.add(i + 96).cast::<__m256i>()),
                _mm256_loadu_si256(b.add(i + 96).cast::<__m256i>()),
            );
            let any = _mm256_or_si256(_mm256_or_si256(d0, d1), _mm256_or_si256(d2, d3));
            if _mm256_testz_si256(any, any) == 0 {
                let m0 = (!_mm256_movemask_epi8(_mm256_cmpeq_epi8(d0, zero))) as u32;
                if m0 != 0 {
                    return Some(i + m0.trailing_zeros() as usize);
                }
                let m1 = (!_mm256_movemask_epi8(_mm256_cmpeq_epi8(d1, zero))) as u32;
                if m1 != 0 {
                    return Some(i + 32 + m1.trailing_zeros() as usize);
                }
                let m2 = (!_mm256_movemask_epi8(_mm256_cmpeq_epi8(d2, zero))) as u32;
                if m2 != 0 {
                    return Some(i + 64 + m2.trailing_zeros() as usize);
                }
                let m3 = (!_mm256_movemask_epi8(_mm256_cmpeq_epi8(d3, zero))) as u32;
                return Some(i + 96 + m3.trailing_zeros() as usize);
            }
        }
        i += 128;
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len`.
        unsafe {
            let d = _mm256_xor_si256(
                _mm256_loadu_si256(a.add(i).cast::<__m256i>()),
                _mm256_loadu_si256(b.add(i).cast::<__m256i>()),
            );
            let m = (!_mm256_movemask_epi8(_mm256_cmpeq_epi8(d, zero))) as u32;
            if m != 0 {
                return Some(i + m.trailing_zeros() as usize);
            }
        }
        i += 32;
    }
    while i < len {
        // SAFETY: `i < len`.
        if unsafe { a.add(i).read_volatile() != b.add(i).read_volatile() } {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// First 32-byte-aligned offset (`<= first differing byte`) using
/// [`first_diff_byte`] (`VICTORY_WC_STREAM_FAST=1`). Bit-identical to
/// [`differ_first`] with runtime AVX2 guard, tree-reduced ILP, NTA readback
/// prefetch, and zero reloads on mismatch.
///
/// # Safety
/// Same as [`differ_first`].
pub(crate) unsafe fn differ_first_fast(a: *const u8, b: *const u8, len: usize) -> Option<usize> {
    // SAFETY: caller's contract matches `first_diff_byte`.
    unsafe { first_diff_byte(a, b, len) }.map(|idx| idx & !31)
}

/// Whether `VICTORY_FAST_COPIES=1` is active (off when unset; unset = today's
/// code path untouched). Supports live `VICTORY_AB` toggling.
pub(crate) fn fast_copies() -> bool {
    #[cfg(test)]
    if let Some(forced) = TEST_FAST_COPIES.get() {
        return forced;
    }
    crate::asked_for!("VICTORY_FAST_COPIES")
}

#[cfg(test)]
thread_local! {
    static TEST_FAST_COPIES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) struct TestFastCopies(Option<bool>);

#[cfg(test)]
impl TestFastCopies {
    pub(crate) fn set(on: bool) -> Self {
        let prev = TEST_FAST_COPIES.replace(Some(on));
        Self(prev)
    }
}

#[cfg(test)]
impl Drop for TestFastCopies {
    fn drop(&mut self) {
        TEST_FAST_COPIES.set(self.0);
    }
}

/// Whether `VICTORY_COPIES_MT=1` is active (off when unset; unset = v2.1 exact).
/// Enables multicore parallelization of host copies, upload fills, card-copy
/// dirty-range/layout/piece-run building, big refresh splitting, and
/// core-scaled fine-grained lock-free landing pools.
pub(crate) fn copies_mt() -> bool {
    #[cfg(test)]
    if let Some(forced) = TEST_COPIES_MT.get() {
        return forced;
    }
    crate::asked_for!("VICTORY_COPIES_MT")
}

#[cfg(test)]
thread_local! {
    static TEST_COPIES_MT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) struct TestCopiesMt(Option<bool>);

#[cfg(test)]
impl TestCopiesMt {
    pub(crate) fn set(on: bool) -> Self {
        let prev = TEST_COPIES_MT.replace(Some(on));
        Self(prev)
    }

    pub(crate) fn on() -> Self {
        Self::set(true)
    }

    pub(crate) fn off() -> Self {
        Self::set(false)
    }
}

#[cfg(test)]
impl Drop for TestCopiesMt {
    fn drop(&mut self) {
        TEST_COPIES_MT.set(self.0);
    }
}

/// Whether `VICTORY_WC_STREAM_FAST=1` is active (strictly OFF when unset;
/// unset = 100% bit-identical to `rel/v2.2-tester`). Enables AVX2 non-temporal
/// Write-Combined streaming uploads (`vmovntdq` `>= 4 KiB` + single batch
/// `_mm_sfence()`), batched fault-safe WC fill copies, AVX2 WC scatter pair
/// packing, AVX2 `vmovntdqa` WC streaming readback, and tree-reduced AVX2
/// `differ_first_fast` + 128B-skip `victory_safe_merge_stream`.
pub(crate) fn wc_stream_fast() -> bool {
    #[cfg(test)]
    if let Some(forced) = TEST_WC_STREAM_FAST.get() {
        return forced;
    }
    crate::asked_for!("VICTORY_WC_STREAM_FAST")
}

#[cfg(test)]
thread_local! {
    static TEST_WC_STREAM_FAST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) struct TestWcStreamFast(Option<bool>);

#[cfg(test)]
impl TestWcStreamFast {
    pub(crate) fn set(on: bool) -> Self {
        let prev = TEST_WC_STREAM_FAST.replace(Some(on));
        Self(prev)
    }

    pub(crate) fn on() -> Self {
        Self::set(true)
    }

    pub(crate) fn off() -> Self {
        Self::set(false)
    }
}

#[cfg(test)]
impl Drop for TestWcStreamFast {
    fn drop(&mut self) {
        TEST_WC_STREAM_FAST.set(self.0);
    }
}

/// Minimum byte length for non-temporal `vmovntdq` Write-Combined streaming
/// stores under `VICTORY_WC_STREAM_FAST=1`. Below this threshold, inline AVX2
/// `vmovdqu` writes combine cleanly into WC fill buffers without alignment
/// prologue overhead.
pub(crate) const WC_STREAM_THRESHOLD: usize = 4096;

/// Upper byte limit for the inline AVX2 path inside [`victory_safe_copy_avx2`]
/// (general fault-safe WB/unknown-dst copies); above this limit, hardware
/// `rep movsb` (ERMS/FSRM) takes over.
pub(crate) const AVX2_COPY_LIMIT: usize = 4096;

/// Whether the host CPU supports AVX2 (cached once via `OnceLock`).
pub(crate) fn avx2() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// Whether the host CPU supports AVX2 + BMI1 + POPCNT (cached once).
pub(crate) fn avx2_bmi1() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("bmi1")
                && std::arch::is_x86_feature_detected!("popcnt")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// Streaming (non-temporal) copy into write-combined (WC) upload memory using
/// aligned AVX2 `vmovntdq` stores (128 bytes/iter). Caller MUST issue
/// [`stream_fence`] once after all streaming stores in a task complete.
///
/// # Safety
/// `src` and `dst` are valid, non-overlapping ranges of `len` bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn copy_to_wc_stream(dst: *mut u8, src: *const u8, len: usize) {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_stream_si256};
    if len < 256 {
        // SAFETY: caller guarantees valid non-overlapping ranges.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let align_off = dst.addr().wrapping_neg() & 31;
    let mut i = 0;
    if align_off > 0 {
        // SAFETY: align_off < 32 <= len.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, align_off) };
        i = align_off;
    }
    while i + 128 <= len {
        // SAFETY: dst + i is 32-byte aligned and i + 128 <= len.
        unsafe {
            let v0 = _mm256_loadu_si256(src.add(i).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(src.add(i + 32).cast::<__m256i>());
            let v2 = _mm256_loadu_si256(src.add(i + 64).cast::<__m256i>());
            let v3 = _mm256_loadu_si256(src.add(i + 96).cast::<__m256i>());
            _mm256_stream_si256(dst.add(i).cast::<__m256i>(), v0);
            _mm256_stream_si256(dst.add(i + 32).cast::<__m256i>(), v1);
            _mm256_stream_si256(dst.add(i + 64).cast::<__m256i>(), v2);
            _mm256_stream_si256(dst.add(i + 96).cast::<__m256i>(), v3);
        }
        i += 128;
    }
    while i + 32 <= len {
        // SAFETY: dst + i is 32-byte aligned and i + 32 <= len.
        unsafe {
            let v = _mm256_loadu_si256(src.add(i).cast::<__m256i>());
            _mm256_stream_si256(dst.add(i).cast::<__m256i>(), v);
        }
        i += 32;
    }
    if i < len {
        // SAFETY: remainder < 32 bytes.
        unsafe { std::ptr::copy_nonoverlapping(src.add(i), dst.add(i), len - i) };
    }
}

/// Store fence to pair with [`copy_to_wc_stream`] and [`copy_to_wc_stream_v2`].
#[inline]
pub(crate) fn stream_fence() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is guaranteed on x86_64.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
}

/// High-throughput Write-Combined upload copy (`VICTORY_WC_STREAM_FAST=1`):
/// - `< 4 KiB` (`WC_STREAM_THRESHOLD`): inline AVX2 `vmovdqu` (128B/iter) or
///   exact `< 32B` SSE/scalar (no CRT `memcpy`, no `vzeroupper` under 32B).
/// - `>= 4 KiB`: 64-byte cache-line alignment prologue + 256B/iter `vmovntdq`
///   non-temporal stores with bounded `prefetchnta` on `src` + exact epilogue.
///
/// Returns `true` when at least one `vmovntdq` streaming store ran; the caller
/// MUST issue ONE [`stream_fence`] after all streaming copies in its batch
/// complete (never per-copy!). Runtime-guarded by [`avx2`].
///
/// # Safety
/// `src` and `dst` are valid, non-overlapping ranges of `len` bytes.
#[inline]
pub(crate) unsafe fn copy_to_wc_stream_v2(dst: *mut u8, src: *const u8, len: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: AVX2 verified; valid non-overlapping ranges; threshold >= 128.
        return unsafe { victory_safe_copy_wc(dst, src, len, WC_STREAM_THRESHOLD) == 2 };
    }
    // SAFETY: valid non-overlapping ranges.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    false
}

/// Fault-safe Write-Combined upload copy (`VICTORY_WC_STREAM_FAST=1`): copies
/// `len` bytes from potentially-unmapped title memory `src` into WC upload
/// buffer `dst`. Returns:
/// - `None` if a page fault occurred (caught cleanly via `failing_exit`, with
///   `sfence` already drained in the cold fault handler),
/// - `Some(false)` if copied cleanly with temporal AVX2/scalar stores,
/// - `Some(true)` if copied cleanly with `vmovntdq` stores (caller must call
///   [`stream_fence`] once at batch end).
///
/// # Safety
/// `dst` is valid writable memory of `len` bytes not overlapping `src`, and
/// [`on`] must have been called.
#[allow(dead_code)]
#[inline]
pub(crate) unsafe fn copy_wc(dst: *mut u8, src: *const u8, len: usize) -> Option<bool> {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: `on()` installed VEH; faults exit via `victory_safe_copy_wc_failed`.
        return match unsafe { victory_safe_copy_wc(dst, src, len, WC_STREAM_THRESHOLD) } {
            0 => None,
            1 => Some(false),
            _ => Some(true),
        };
    }
    // SAFETY: fallback to fault-safe `copy`.
    unsafe { copy(dst, src, len) }.then_some(false)
}

/// Batched fault-safe Write-Combined upload copy (`VICTORY_WC_STREAM_FAST=1`):
/// copies every `(dst, src, len)` range in `ranges` with ZERO per-range
/// `OnceLock`/switch checks, ZERO per-range SEH setup, and at most ONE
/// [`stream_fence`] at batch end. Any range that faults invokes `on_fault`.
///
/// # Safety
/// Every `dst` in `ranges` is valid writable memory of `len` bytes not
/// overlapping `src`, and [`on`] must have been called.
pub(crate) unsafe fn copy_batch_wc(
    ranges: &[(usize, usize, usize)],
    mut on_fault: impl FnMut(*mut u8, *const u8, usize),
) {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        let mut used_nt = false;
        for &(dst, src, len) in ranges {
            if len == 0 {
                continue;
            }
            // SAFETY: caller guarantees valid `dst` and installed VEH (`on()`).
            match unsafe { victory_safe_copy_wc(dst as *mut u8, src as *const u8, len, WC_STREAM_THRESHOLD) } {
                0 => on_fault(dst as *mut u8, src as *const u8, len),
                1 => {}
                _ => used_nt = true,
            }
        }
        if used_nt {
            stream_fence();
        }
        return;
    }
    for &(dst, src, len) in ranges {
        if len == 0 {
            continue;
        }
        // SAFETY: fallback to fault-safe `copy`.
        if !unsafe { copy(dst as *mut u8, src as *const u8, len) } {
            on_fault(dst as *mut u8, src as *const u8, len);
        }
    }
}

/// Direct AVX2 Write-Combined `[offset, word]` scatter packing
/// (`VICTORY_WC_STREAM_FAST=1`) for short dirty ranges (`<= 256` bytes, 4-byte
/// aligned) in `host/send.rs`: packs 8 dwords -> 64 bytes (one full WC cache
/// line) or 4 dwords -> 32 bytes directly into WC upload memory without an
/// intermediate stack copy.
///
/// # Safety
/// AVX2 supported; `from` covers every `(a, b)` in `ranges`; `to` has room for
/// every emitted `[u32; 2]` pair.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn scatter_pairs_wc_avx2(
    from: usize,
    ranges: &[(usize, usize)],
    all_short: bool,
    to: usize,
) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_add_epi32, _mm_loadu_si128, _mm_set1_epi32, _mm_setr_epi32,
        _mm_unpackhi_epi32, _mm_unpacklo_epi32, _mm256_castsi128_si256, _mm256_inserti128_si256,
        _mm256_storeu_si256,
    };
    let step4 = _mm_setr_epi32(0, 4, 8, 12);
    let mut dst = to as *mut u8;
    for &(a, b) in ranges {
        let len = b - a;
        if !all_short && !(len <= 256 && a.is_multiple_of(4) && len.is_multiple_of(4)) {
            continue;
        }
        let mut off = a;
        while off + 32 <= b {
            // SAFETY: `[off, off + 32)` inside `from`; `dst` has room for 64 bytes.
            unsafe {
                let p = (from + off) as *const __m128i;
                let w_lo = _mm_loadu_si128(p);
                let w_hi = _mm_loadu_si128(p.add(1));
                let o_lo = _mm_add_epi32(_mm_set1_epi32(off as i32), step4);
                let o_hi = _mm_add_epi32(_mm_set1_epi32((off + 16) as i32), step4);
                let p0 = _mm_unpacklo_epi32(o_lo, w_lo);
                let p1 = _mm_unpackhi_epi32(o_lo, w_lo);
                let p2 = _mm_unpacklo_epi32(o_hi, w_hi);
                let p3 = _mm_unpackhi_epi32(o_hi, w_hi);
                let y0 = _mm256_inserti128_si256(_mm256_castsi128_si256(p0), p1, 1);
                let y1 = _mm256_inserti128_si256(_mm256_castsi128_si256(p2), p3, 1);
                _mm256_storeu_si256(dst.cast::<__m256i>(), y0);
                _mm256_storeu_si256(dst.add(32).cast::<__m256i>(), y1);
                dst = dst.add(64);
            }
            off += 32;
        }
        if off + 16 <= b {
            // SAFETY: `[off, off + 16)` inside `from`; `dst` has room for 32 bytes.
            unsafe {
                let w = _mm_loadu_si128((from + off) as *const __m128i);
                let o = _mm_add_epi32(_mm_set1_epi32(off as i32), step4);
                let p0 = _mm_unpacklo_epi32(o, w);
                let p1 = _mm_unpackhi_epi32(o, w);
                let y = _mm256_inserti128_si256(_mm256_castsi128_si256(p0), p1, 1);
                _mm256_storeu_si256(dst.cast::<__m256i>(), y);
                dst = dst.add(32);
            }
            off += 16;
        }
        if off + 8 <= b {
            // SAFETY: `[off, off + 8)` inside `from`; `dst` has room for 16 bytes.
            unsafe {
                let p = (from + off) as *const u32;
                let w0 = p.read_unaligned();
                let w1 = p.add(1).read_unaligned();
                dst.cast::<u64>().write_unaligned(u64::from(off as u32) | (u64::from(w0) << 32));
                dst.add(8).cast::<u64>().write_unaligned(u64::from((off + 4) as u32) | (u64::from(w1) << 32));
                dst = dst.add(16);
            }
            off += 8;
        }
        if off < b {
            // SAFETY: `[off, off + 4)` inside `from`; `dst` has room for 8 bytes.
            unsafe {
                let w = ((from + off) as *const u32).read_unaligned();
                dst.cast::<u64>().write_unaligned(u64::from(off as u32) | (u64::from(w) << 32));
                dst = dst.add(8);
            }
        }
    }
}

/// Streaming non-temporal readback copy from Write-Combined (`USWC` / BAR)
/// memory into CPU Write-Back memory using 32-byte-aligned AVX2 `vmovntdqa`
/// (`_mm256_stream_load_si256`, 128 bytes/iter). Handles arbitrary source and
/// destination alignments (`0..31`) and arbitrary lengths bit-exactly.
///
/// # Safety
/// `src` and `dst` are valid, non-overlapping ranges of `len` bytes.
#[allow(dead_code)]
pub(crate) unsafe fn copy_from_wc_stream(dst: *mut u8, src: *const u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    if avx2() && len >= 64 {
        // SAFETY: AVX2 verified; `len >= 64` guarantees alignment prologue fits.
        unsafe { copy_from_wc_stream_avx2(dst, src, len) };
        return;
    }
    // SAFETY: valid non-overlapping ranges.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_from_wc_stream_avx2(dst: *mut u8, src: *const u8, len: usize) {
    use std::arch::x86_64::{__m256i, _mm256_storeu_si256, _mm256_stream_load_si256};
    let align_off = src.addr().wrapping_neg() & 31;
    let mut i = 0usize;
    if align_off > 0 {
        // SAFETY: `align_off < 32 <= 64 <= len`.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, align_off) };
        i = align_off;
    }
    while i + 128 <= len {
        // SAFETY: `src.add(i)` is 32-byte aligned and `i + 128 <= len`.
        unsafe {
            let v0 = _mm256_stream_load_si256(src.add(i).cast::<__m256i>());
            let v1 = _mm256_stream_load_si256(src.add(i + 32).cast::<__m256i>());
            let v2 = _mm256_stream_load_si256(src.add(i + 64).cast::<__m256i>());
            let v3 = _mm256_stream_load_si256(src.add(i + 96).cast::<__m256i>());
            _mm256_storeu_si256(dst.add(i).cast::<__m256i>(), v0);
            _mm256_storeu_si256(dst.add(i + 32).cast::<__m256i>(), v1);
            _mm256_storeu_si256(dst.add(i + 64).cast::<__m256i>(), v2);
            _mm256_storeu_si256(dst.add(i + 96).cast::<__m256i>(), v3);
        }
        i += 128;
    }
    while i + 32 <= len {
        // SAFETY: `src.add(i)` is 32-byte aligned and `i + 32 <= len`.
        unsafe {
            let v = _mm256_stream_load_si256(src.add(i).cast::<__m256i>());
            _mm256_storeu_si256(dst.add(i).cast::<__m256i>(), v);
        }
        i += 32;
    }
    if i < len {
        // SAFETY: remainder `< 32` bytes.
        unsafe { std::ptr::copy_nonoverlapping(src.add(i), dst.add(i), len - i) };
    }
}

/// Reads 32 bytes (8 dwords) from a 32-byte-aligned Write-Combined address
/// using AVX2 `vmovntdqa` (`_mm256_stream_load_si256`).
///
/// # Safety
/// AVX2 supported; `src` is 32-byte aligned with 32 readable bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn stream_load_wc_32(src: *const u32, out: &mut [u32; 8]) {
    use std::arch::x86_64::{__m256i, _mm256_storeu_si256, _mm256_stream_load_si256};
    // SAFETY: caller guarantees 32-byte alignment and 32 readable bytes.
    unsafe {
        _mm256_storeu_si256(out.as_mut_ptr().cast::<__m256i>(), _mm256_stream_load_si256(src.cast::<__m256i>()));
    }
}

/// Puts `now` at `dst` where it differs from `was`, whole dwords (as `dst`
/// is aligned) and not a byte beside them: other threads may be writing
/// those. At the ends, single bytes of a dword only partly in the stretch.
/// False if a page could not be written; then some may have been.
///
/// # Safety
/// As [`copy`]'s.
pub(crate) unsafe fn put_changed(dst: *mut u8, was: &[u8], now: &[u8]) -> bool {
    assert_eq!(was.len(), now.len());
    let n = now.len();
    let head = dst.addr().wrapping_neg() & 3;
    let head = head.min(n);
    let blocks = (n - head) / 32;
    let tail = head + blocks * 32;
    let mut all = true;
    if blocks > 0 {
        // SAFETY: the two slices hold the blocks; the destination's faults
        // leave through the failing exit.
        all &= unsafe { victory_safe_put(dst.add(head), was[head..].as_ptr(), now[head..].as_ptr(), blocks) != 0 };
    }
    let single = |from: usize, to: usize| {
        let mut all = true;
        let mut i = from;
        while i < to {
            // A whole aligned dword, or the bytes there are of one.
            let len = (4 - (dst.addr() + i) % 4).min(to - i);
            if was[i..i + len] != now[i..i + len] {
                // SAFETY: inside the stretch.
                all &= unsafe { copy(dst.add(i), now[i..].as_ptr(), len) };
            }
            i += len;
        }
        all
    };
    all &= single(0, head);
    all &= single(tail, n);
    all
}

/// Whether copies are made here and not by the kernel.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_SAFE_COPY").is_none_or(|v| v != "0");
        if on {
            crate::watch::install();
        }
        on
    })
}

/// Copies `len` bytes. False if a page of the source cannot be read or one
/// of the destination cannot be written; then some of the bytes may have
/// been copied.
///
/// # Safety
/// Of the two ranges, what is not title memory must be valid, and no Rust
/// reference may cover the destination. [`on`] must have been asked.
pub(crate) unsafe fn copy(dst: *mut u8, src: *const u8, len: usize) -> bool {
    if wc_stream_fast() && avx2() {
        let limit = small_copy();
        let limit = if limit == 0 { AVX2_COPY_LIMIT } else { limit };
        // SAFETY: a fault on either side leaves through `victory_safe_copy_avx2*_failed`.
        return unsafe { victory_safe_copy_avx2(dst, src, len, limit) != 0 };
    }
    if (fast_copies() || copies_mt()) && avx2_bmi1() {
        let limit = small_copy();
        let limit = if limit == 0 { SMALL_COPY_ON } else { limit };
        // SAFETY: a fault on either side leaves through `victory_safe_copy_fast_failed`.
        return unsafe { victory_safe_copy_fast(dst, src, len, limit) != 0 };
    }
    // SAFETY: a fault on either side leaves through the failing exit
    // ([`failing_exit`]); the rest is the caller's.
    unsafe { copy_under(dst, src, len, small_copy()) }
}

/// [`copy`], with copies under `small` bytes by SSE2 moves (0: all by
/// `rep movsb`).
///
/// # Safety
/// As [`copy`].
unsafe fn copy_under(dst: *mut u8, src: *const u8, len: usize, small: usize) -> bool {
    // SAFETY: as in [`copy`].
    unsafe { victory_safe_copy(dst, src, len, small) != 0 }
}

/// Fault-safe copy optimized for short mirrorless scatter runs (`<= 1 KiB`,
/// used only by `VICTORY_NO_MIRROR=1`): uses AVX2/SSE2 moves instead of
/// `rep movsb`, avoiding per-range `rep movsb` startup latency across tens of
/// thousands of short runs/frame while leaving default paths untouched.
///
/// # Safety
/// As [`copy`].
#[inline]
pub(crate) unsafe fn copy_short_safe(dst: *mut u8, src: *const u8, len: usize) -> bool {
    if avx2_bmi1() {
        // SAFETY: a fault on either side leaves through `victory_safe_copy_fast_failed`.
        unsafe { victory_safe_copy_fast(dst, src, len, SMALL_COPY_ON) != 0 }
    } else {
        // SAFETY: a fault on either side leaves through `victory_safe_copy_failed`.
        unsafe { victory_safe_copy(dst, src, len, SMALL_COPY_ON) != 0 }
    }
}

/// Copies under this many bytes go by SSE2 moves, the rest by `rep movsb`
/// (upstream `36c23d49`). Off by default: unset, `0` or not a number, all
/// by `rep movsb` as in the stable build; `VICTORY_SMALL_COPY=1`: the
/// upstream limit, 1024; another number: that many bytes. Upstream made it
/// 1024 by default; its copy_costs on a Ryzen 7 3700X (Zen 2), into plain
/// memory, 64 B 1.4 -> 4.8 GB/s and 256 B 3.1 -> 12.4 GB/s; into a buffer
/// the card reads 64 B 2.7 -> 5.1 GB/s, 256 B 9.4 -> 11.4 GB/s; 4 KiB and up
/// unchanged. Zen 5 has fast short `rep movsb`, so the gain may be less here.
/// Each copy stands alone, so the switch may flip while the title runs:
/// `VICTORY_AB` naming it flips between 1024 and the number given (else 0).
fn small_copy() -> usize {
    if crate::asked_for!("VICTORY_SMALL_COPY") {
        return SMALL_COPY_ON;
    }
    static BYTES: OnceLock<usize> = OnceLock::new();
    *BYTES.get_or_init(|| small_copy_bytes(std::env::var("VICTORY_SMALL_COPY").ok().as_deref()))
}

/// The limit with `VICTORY_SMALL_COPY=1`: upstream's default.
const SMALL_COPY_ON: usize = 1024;

/// The limit a `VICTORY_SMALL_COPY` value other than `1` asks for: its
/// bytes, 0 when unset or not a number (`1` itself is [`SMALL_COPY_ON`],
/// taken by [`small_copy`] ahead of this; here it is 0, so that under
/// `VICTORY_AB` its off half is the stable `rep movsb`).
fn small_copy_bytes(value: Option<&str>) -> usize {
    match value.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(1) | None => 0,
        Some(bytes) => bytes,
    }
}

/// For the fault handler: where a fault at instruction `at` is to go on, if
/// it is [`copy`]'s.
pub(crate) fn failing_exit(at: usize) -> Option<usize> {
    let (from, to) = (victory_safe_copy_at as *const () as usize, victory_safe_copy_after as *const () as usize);
    if (from..to).contains(&at) {
        return Some(victory_safe_copy_failed as *const () as usize);
    }
    let (from, to) = (victory_safe_copy_fast_at as *const () as usize, victory_safe_copy_fast_after as *const () as usize);
    if (from..to).contains(&at) {
        return Some(victory_safe_copy_fast_failed as *const () as usize);
    }
    let (from, to) = (victory_safe_copy_wc_at as *const () as usize, victory_safe_copy_wc_after as *const () as usize);
    if (from..to).contains(&at) {
        return Some(victory_safe_copy_wc_failed as *const () as usize);
    }
    let (from, to) = (victory_safe_copy_avx2_at as *const () as usize, victory_safe_copy_avx2_after as *const () as usize);
    if (from..to).contains(&at) {
        return Some(victory_safe_copy_avx2_failed as *const () as usize);
    }
    let (from, to) = (victory_safe_copy_avx2_rep_at as *const () as usize, victory_safe_copy_avx2_rep_after as *const () as usize);
    if (from..to).contains(&at) {
        return Some(victory_safe_copy_avx2_rep_failed as *const () as usize);
    }
    let (from, to) = (victory_safe_put_at as *const () as usize, victory_safe_put_after as *const () as usize);
    if (from..to).contains(&at) {
        return Some(victory_safe_put_failed as *const () as usize);
    }
    let (from, to) = (victory_safe_changed_at as *const () as usize, victory_safe_changed_after as *const () as usize);
    if (from..to).contains(&at) {
        return Some(victory_safe_changed_failed as *const () as usize);
    }
    for (from, to) in [
        (victory_safe_changed_fast_at1 as *const () as usize, victory_safe_changed_fast_after1 as *const () as usize),
        (victory_safe_changed_fast_at4 as *const () as usize, victory_safe_changed_fast_after4 as *const () as usize),
        (victory_safe_changed_fast_at_tail as *const () as usize, victory_safe_changed_fast_after_tail as *const () as usize),
    ] {
        if (from..to).contains(&at) {
            return Some(victory_safe_changed_fast_failed as *const () as usize);
        }
    }
    let (from, to) = (victory_safe_merge_at as *const () as usize, victory_safe_merge_after as *const () as usize);
    if (from..to).contains(&at) {
        return Some(victory_safe_merge_failed as *const () as usize);
    }
    let (from, to) = (victory_safe_merge_fast_at as *const () as usize, victory_safe_merge_fast_after as *const () as usize);
    if (from..to).contains(&at) {
        return Some(victory_safe_merge_fast_failed as *const () as usize);
    }
    let (from, to) = (victory_safe_merge_stream_at as *const () as usize, victory_safe_merge_stream_after as *const () as usize);
    (from..to).contains(&at).then_some(victory_safe_merge_stream_failed as *const () as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect,
    };

    struct Pages(*mut u8, usize);

    impl Pages {
        fn new(len: usize) -> Pages {
            // SAFETY: plain allocation.
            let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            assert!(!at.is_null());
            Pages(at.cast(), len)
        }
        fn fill(&self) {
            for i in 0..self.1 {
                // SAFETY: inside the allocation.
                unsafe { self.0.add(i).write((i * 31 + 7) as u8) };
            }
        }
    }

    impl Drop for Pages {
        fn drop(&mut self) {
            // SAFETY: our allocation.
            unsafe { VirtualFree(self.0.cast(), 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn copies_every_length_and_alignment() {
        assert!(on());
        let (a, b) = (Pages::new(1 << 16), Pages::new(1 << 16));
        a.fill();
        // Under the small-copy limit (SSE2 moves) and at 0 (all `rep movsb`).
        for small in [0, SMALL_COPY_ON] {
            for len in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 255, 513, 1023, 1024, 1025, 4095, 4096, 4097, 60_000] {
                for (da, sa) in [(0usize, 0usize), (1, 0), (0, 3), (5, 2)] {
                    // SAFETY: inside the two allocations.
                    unsafe {
                        std::ptr::write_bytes(b.0, 0xEE, b.1);
                        assert!(copy_under(b.0.add(da), a.0.add(sa), len, small));
                        let (to, from) = (std::slice::from_raw_parts(b.0, b.1), std::slice::from_raw_parts(a.0, a.1));
                        assert_eq!(to[da..da + len], from[sa..sa + len]);
                        assert!(to[..da].iter().chain(&to[da + len..]).all(|&x| x == 0xEE));
                    }
                }
            }
        }
    }

    /// `VICTORY_SMALL_COPY`: unset, 0, `1` (taken ahead as 1024) or not a
    /// number leave every copy to `rep movsb`.
    #[test]
    fn small_copy_values() {
        assert_eq!(small_copy_bytes(None), 0);
        assert_eq!(small_copy_bytes(Some("0")), 0);
        assert_eq!(small_copy_bytes(Some("1")), 0);
        assert_eq!(small_copy_bytes(Some("yes")), 0);
        assert_eq!(small_copy_bytes(Some(" 512 ")), 512);
        assert_eq!(small_copy_bytes(Some("1024")), 1024);
    }

    /// The records that differ get their bits and go over those last seen;
    /// a page that is not there fails, with the records before it done.
    #[test]
    fn changed_records_are_found_and_taken() {
        assert!(on());
        let pages = Pages::new(3 << 12);
        pages.fill();
        let records: usize = (3 << 12) / 32;
        // SAFETY: inside the allocation.
        let title = unsafe { std::slice::from_raw_parts(pages.0, pages.1) }.to_vec();
        let mut seen = title.clone();
        let mut differ = Vec::new();
        for n in [0usize, 1, 63, 64, 65, 200, 383] {
            seen[n * 32 + n % 32] ^= 0x11;
            differ.push(n);
        }
        let mut bits = vec![0u64; records.div_ceil(64)];
        // SAFETY: inside the allocation; `seen` and `bits` are ours.
        assert!(unsafe { changed(pages.0, seen.as_mut_ptr(), records, &mut bits) });
        let found: Vec<usize> = (0..records).filter(|n| bits[n / 64] >> (n % 64) & 1 != 0).collect();
        assert_eq!(found, differ);
        assert_eq!(seen, title);
        bits.fill(0);
        // SAFETY: as above.
        assert!(unsafe { changed(pages.0, seen.as_mut_ptr(), records, &mut bits) });
        assert!(bits.iter().all(|&b| b == 0));
        // The second page is not there: records 0 and 200 (on the third) differ.
        for n in [0usize, 200] {
            seen[n * 32] ^= 0x22;
        }
        // SAFETY: a page of our allocation.
        unsafe { VirtualFree(pages.0.add(4096).cast(), 4096, MEM_DECOMMIT) };
        let mut bits = vec![0u64; records.div_ceil(64)];
        // SAFETY: as above; the page that is not there fails the call.
        assert!(!unsafe { changed(pages.0, seen.as_mut_ptr(), records, &mut bits) });
        let found: Vec<usize> = (0..records).filter(|n| bits[n / 64] >> (n % 64) & 1 != 0).collect();
        assert_eq!(found, [0]);
        assert_eq!(seen[..32], title[..32]);
        assert_ne!(seen[200 * 32..201 * 32], title[200 * 32..201 * 32]);
    }

    /// The dwords that changed are stored, and no byte of any other, at
    /// every alignment and length; a page that is not there fails.
    #[test]
    fn only_changed_dwords_are_put() {
        assert!(on());
        let pages = Pages::new(3 << 12);
        for at in [0usize, 1, 2, 3, 4, 13, 4090] {
            for len in [0usize, 1, 3, 4, 5, 31, 32, 33, 64, 100, 1000, 4096] {
                let was: Vec<u8> = (0..len).map(|i| (i * 13 + 1) as u8).collect();
                for step in [1usize, 5, 17, 64, 10_000] {
                    let mut now = was.clone();
                    for i in (0..len).step_by(step) {
                        now[i] ^= 0x5A;
                    }
                    // Other threads changed everything meanwhile.
                    // SAFETY: inside the allocation.
                    unsafe {
                        std::ptr::write_bytes(pages.0, 0xC3, pages.1);
                        assert!(put_changed(pages.0.add(at), &was, &now));
                        let there = std::slice::from_raw_parts(pages.0, pages.1);
                        let base = pages.0.addr();
                        for (k, &byte) in there.iter().enumerate() {
                            let expect = if (at..at + len).contains(&k) {
                                let dword = (base + k) / 4;
                                let changed = (0..len).any(|i| now[i] != was[i] && (base + at + i) / 4 == dword);
                                if changed { now[k - at] } else { 0xC3 }
                            } else {
                                0xC3
                            };
                            if byte != expect {
                                panic!("at {at} len {len} step {step} byte {k}: {byte:#x}, not {expect:#x}");
                            }
                            if k > at + len + 64 {
                                break;
                            }
                        }
                    }
                }
            }
        }
        // SAFETY: pages of our allocation.
        unsafe {
            VirtualFree(pages.0.add(4096).cast(), 4096, MEM_DECOMMIT);
            let (was, now) = (vec![0u8; 8192], vec![1u8; 8192]);
            assert!(!put_changed(pages.0, &was, &now));
            // Nothing differs on the page that is not there: nothing fails.
            let mut now = was.clone();
            now[0] = 1;
            assert!(put_changed(pages.0, &was, &now));
        }
    }

    /// [`merge`] against what it is to do, byte by byte, for every kind of
    /// start, end and change: the bytes the card changed arrive in title
    /// memory and in what it held, no dword without one is stored.
    #[test]
    fn a_merge_puts_what_the_card_changed_and_nothing_else() {
        assert!(on());
        let pages = Pages::new(1 << 12);
        let mut seed = 1u32;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for round in 0..4000u32 {
            let at = random() as usize % 100;
            let len = random() as usize % 300;
            let (from, to) = (at, (at + len).min(400));
            let n = to - from;
            let base: Vec<u8> = (0..512).map(|_| random() as u8).collect();
            let was: Vec<u8> = base[from..to].to_vec();
            let mut held = was.clone();
            let mut now = was.clone();
            let mut title = base.clone();
            // The card's writes: dwords and single bytes; the title's: some
            // in the same dwords, some the same values.
            for _ in 0..random() % 12 {
                if n > 0 {
                    let i = random() as usize % n;
                    now[i] = random() as u8;
                }
                let i = random() as usize % 512;
                title[i] = if (from..to).contains(&i) && round % 3 == 0 { now[i - from] } else { random() as u8 };
            }
            if round % 7 == 0 {
                now.iter_mut().for_each(|b| *b = b.wrapping_add(1));
            }
            // SAFETY: inside the allocation and the vectors.
            let done = unsafe {
                std::ptr::copy_nonoverlapping(title.as_ptr(), pages.0, 512);
                merge(pages.0.add(from), now.as_ptr(), held.as_mut_ptr(), n, round % 2 == 0, false)
            };
            assert!(done.there);
            // SAFETY: inside the allocation.
            let there = unsafe { std::slice::from_raw_parts(pages.0, 512) };
            for i in 0..512 {
                let wrote = (from..to).contains(&i) && now[i - from] != was[i - from];
                let expect = if wrote { now[i - from] } else { title[i] };
                assert_eq!(there[i], expect, "round {round} byte {i} of {from}..{to}");
            }
            assert_eq!(held, now, "round {round}");
            assert_eq!(done.new == 0, was == now);
            // Found merged already.
            // SAFETY: as above.
            let again = unsafe { merge(pages.0.add(from), now.as_ptr(), held.as_mut_ptr(), n, false, false) };
            assert_eq!(again, Merged { new: 0, dwords: 0, there: true, kept: 0 });
        }
    }

    /// `VICTORY_LAND_TITLE_WINS`: [`merge`] over stretches of every kind
    /// (bytes one by one, part blocks, whole blocks), each byte of a class
    /// by its offset: 0 untouched, 1 card only, 2 clash (card and title both
    /// changed it), 3 agreed, 4 the title's own change. `check` gets, per
    /// byte of the stretch, its class, title memory after, `held` after,
    /// and the card's, the title's and the held byte before.
    fn merged_by_class(wins: bool, check: impl Fn(usize, u8, u8, (u8, u8, u8))) {
        merged_by_class_keep(wins, false, |_, _| {}, check);
    }

    /// [`merged_by_class`], with `keep` as given; `whole` gets what each
    /// merge returned.
    fn merged_by_class_keep(wins: bool, keep: bool, whole: impl Fn(Merged, bool), check: impl Fn(usize, u8, u8, (u8, u8, u8))) {
        assert!(on());
        let _wins = wins.then(crate::land_clash::TestWins::new);
        let pages = Pages::new(1 << 12);
        for (from, n) in [(0usize, 512usize), (1, 300), (3, 97), (4, 64), (7, 5), (32, 256), (5, 3), (36, 40)] {
            let was: Vec<u8> = (0..n).map(|i| (i * 7 + 3) as u8).collect();
            let class = |i: usize| (i * 3 + from) % 5;
            let now: Vec<u8> = (0..n).map(|i| if matches!(class(i), 1..=3) { was[i].wrapping_add(1) } else { was[i] }).collect();
            let title: Vec<u8> = (0..n)
                .map(|i| match class(i) {
                    2 => was[i].wrapping_add(2),
                    3 => now[i],
                    4 => was[i].wrapping_add(3),
                    _ => was[i],
                })
                .collect();
            let mut held = was.clone();
            // SAFETY: inside the allocation and the vectors.
            let done = unsafe {
                std::ptr::write_bytes(pages.0, 0x5a, 1024);
                std::ptr::copy_nonoverlapping(title.as_ptr(), pages.0.add(from), n);
                merge(pages.0.add(from), now.as_ptr(), held.as_mut_ptr(), n, false, keep)
            };
            assert!(done.there);
            // (Whether the stretch holds a clash byte at all: 5+3 does not.)
            whole(done, (0..n).any(|i| class(i) == 2));
            // SAFETY: inside the allocation.
            let there = unsafe { std::slice::from_raw_parts(pages.0, 1024) };
            assert!(there[..from].iter().chain(&there[from + n..]).all(|&b| b == 0x5a), "{from}+{n}: outside");
            for i in 0..n {
                check(class(i), there[from + i], held[i], (now[i], title[i], was[i]));
            }
            if keep {
                // (`held` holds title bytes the card does not: they go up
                // before the next merge, by the caller.)
                continue;
            }
            // Merged: nothing new the second time.
            // SAFETY: as above.
            let again = unsafe { merge(pages.0.add(from), now.as_ptr(), held.as_mut_ptr(), n, false, false) };
            assert_eq!(again, Merged { new: 0, dwords: 0, there: true, kept: 0 }, "{from}+{n}");
        }
    }

    #[test]
    fn agreed_bytes_alone_never_count_as_kept() {
        assert!(on());
        let _wins = crate::land_clash::TestWins::new();
        let pages = Pages::new(1 << 12);
        // Pure agreed blocks (`title == now != held`) across aligned 32B AVX2 blocks
        // and unaligned tails: `mode = 2` (`keep = true`) must report `kept == 0`
        // so `land_card` does not re-upload stale 4 KiB pages back to VRAM.
        for (from, n) in [(0usize, 512usize), (0, 32), (32, 128), (1, 97), (4, 64), (7, 5)] {
            let was: Vec<u8> = (0..n).map(|i| (i * 11 + 5) as u8).collect();
            let now: Vec<u8> = was.iter().map(|&b| b.wrapping_add(1)).collect();
            let title = now.clone();
            let mut held = was.clone();
            // SAFETY: inside the allocation and slices.
            let done = unsafe {
                std::ptr::write_bytes(pages.0, 0x5a, 1024);
                std::ptr::copy_nonoverlapping(title.as_ptr(), pages.0.add(from), n);
                merge(pages.0.add(from), now.as_ptr(), held.as_mut_ptr(), n, false, true)
            };
            assert!(done.there, "{from}+{n}");
            assert_eq!(done.kept, 0, "{from}+{n}: pure agreed bytes must never set kept > 0");
            assert_eq!(done.dwords, 0, "{from}+{n}: title already equals now");
            assert_eq!(held, now, "{from}+{n}: held must match now");
        }
    }

    #[test]
    fn clash_byte_keeps_title_value() {
        merged_by_class(true, |class, there, held, (now, title, _)| {
            if class == 2 {
                assert_eq!((there, held), (title, now), "title wins: the title's byte stays, held takes the card's");
            }
        });
        // Off (as shipped): the card's byte goes over the title's.
        merged_by_class(false, |class, there, _, (now, _, _)| {
            if class == 2 {
                assert_eq!(there, now);
            }
        });
    }

    #[test]
    fn card_only_byte_lands() {
        for wins in [true, false] {
            merged_by_class(wins, |class, there, held, (now, _, _)| {
                if class == 1 {
                    assert_eq!((there, held), (now, now), "title wins {wins}");
                }
            });
        }
    }

    #[test]
    fn agreed_byte_unchanged() {
        for wins in [true, false] {
            merged_by_class(wins, |class, there, held, (now, title, was)| match class {
                3 => assert_eq!((there, held), (title, now), "agreed, title wins {wins}"),
                0 | 4 => assert_eq!((there, held), (title, was), "untouched by the card, title wins {wins}"),
                _ => {}
            });
        }
    }

    /// Title wins with `keep` (`held` goes up to the card): `held` takes the
    /// title's byte where it was kept, and `kept` counts it; every other
    /// byte as without `keep`. Without title wins `keep` changes nothing.
    #[test]
    fn clash_byte_kept_in_held_with_keep() {
        merged_by_class_keep(true, true, |done, clash| assert_eq!(done.kept > 0, clash), |class, there, held, (now, title, was)| match class {
            2 => assert_eq!((there, held), (title, title), "kept: title memory and held hold the title's byte"),
            1 => assert_eq!((there, held), (now, now)),
            3 => assert_eq!((there, held), (title, now)),
            _ => assert_eq!((there, held), (title, was)),
        });
        merged_by_class_keep(false, true, |done, _| assert_eq!(done.kept, 0), |class, there, held, (now, _, _)| {
            if class == 2 {
                assert_eq!((there, held), (now, now), "off: as shipped");
            }
        });
        merged_by_class_keep(true, false, |done, _| assert_eq!(done.kept, 0), |class, _, held, (now, _, _)| {
            if class == 2 {
                assert_eq!(held, now);
            }
        });
    }

    /// Title memory that is not there: what the card wrote stays to be
    /// looked at again, or is taken, as asked; a page that only cannot be
    /// written counts the same.
    #[test]
    fn a_merge_into_missing_memory_fails() {
        assert!(on());
        let pages = Pages::new(1 << 13);
        let mut old = 0;
        for (missing, take) in [(true, false), (true, true), (false, false), (false, true)] {
            for (at, len) in [(0usize, 4096usize), (4, 64), (7, 1), (40, 100)] {
                let was = vec![1u8; len];
                let mut now = was.clone();
                now[len - 1] = 9;
                let mut held = was.clone();
                // SAFETY: our allocation.
                let done = unsafe {
                    if missing {
                        VirtualFree(pages.0.cast(), 4096, MEM_DECOMMIT);
                    } else {
                        VirtualProtect(pages.0.cast(), 4096, PAGE_READONLY, &mut old);
                    }
                    let done = merge(pages.0.add(at), now.as_ptr(), held.as_mut_ptr(), len, take, false);
                    VirtualAlloc(pages.0.cast(), 4096, MEM_COMMIT, PAGE_READWRITE);
                    VirtualProtect(pages.0.cast(), 4096, PAGE_READWRITE, &mut old);
                    done
                };
                assert!(!done.there);
                assert_eq!(held, if take { now.clone() } else { was.clone() }, "{missing} {take} {at} {len}");
                // Nothing to put: nothing fails.
                let mut held = now.clone();
                // SAFETY: as above; the addresses are no one's.
                let done = unsafe { merge(std::ptr::without_provenance_mut(0x1000 + at), now.as_ptr(), held.as_mut_ptr(), len, take, false) };
                assert!(done.there && done.new == 0);
            }
        }
    }

    /// [`merge`] beside threads that write other dwords of the same memory:
    /// none of their writes is lost or undone.
    #[test]
    fn merges_undo_no_write_of_other_threads() {
        use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
        assert!(on());
        let pages = Pages::new(1 << 12);
        let base = pages.0 as usize;
        // SAFETY: committed, aligned memory, only touched as atomics or by
        // the merge's stores of whole dwords.
        let dword = |i: usize| unsafe { &*((base + i * 4) as *const AtomicU32) };
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let writers: Vec<_> = (0..2usize)
                .map(|w| {
                    let stop = &stop;
                    s.spawn(move || {
                        let mut value = 1u32;
                        while !stop.load(Ordering::Relaxed) {
                            for i in (w..1024).step_by(4) {
                                // This thread's own dword: nobody else's value.
                                assert_eq!(dword(i).load(Ordering::Relaxed), value - 1, "dword {i}");
                                dword(i).store(value, Ordering::Relaxed);
                            }
                            value += 1;
                        }
                    })
                })
                .collect();
            // The card's dwords: every fourth, from the third on.
            let mut held = vec![0u8; 4096];
            for round in 1..3000u32 {
                let mut now = held.clone();
                for i in (2..1024).step_by(4) {
                    if i * 7 % 5 != round as usize % 5 {
                        now[i * 4..i * 4 + 4].copy_from_slice(&(round + i as u32).to_le_bytes());
                    }
                }
                // SAFETY: the allocation, whole.
                let done = unsafe { merge(base as *mut u8, now.as_ptr(), held.as_mut_ptr(), 4096, false, false) };
                assert!(done.there);
                for i in (2..1024).step_by(4) {
                    let expect = u32::from_le_bytes(now[i * 4..i * 4 + 4].try_into().unwrap());
                    assert_eq!(dword(i).load(Ordering::Relaxed), expect);
                }
                for i in (3..1024).step_by(4) {
                    assert_eq!(dword(i).load(Ordering::Relaxed), 0);
                }
            }
            stop.store(true, Ordering::Relaxed);
            for w in writers {
                w.join().expect("no write was undone");
            }
        });
    }

    #[test]
    fn differences_are_seen_wherever_they_are() {
        for len in [0usize, 1, 31, 32, 33, 127, 128, 129, 200] {
            let a = vec![7u8; len];
            // SAFETY: the vectors' bytes.
            assert!(!unsafe { differ(a.as_ptr(), a.clone().as_ptr(), len) });
            for at in 0..len {
                let mut b = a.clone();
                b[at] = 8;
                // SAFETY: as above.
                assert!(unsafe { differ(a.as_ptr(), b.as_ptr(), len) }, "{len} {at}");
            }
        }
    }

    /// What the copies cost (ignored: a measurement): 64 KiB pieces of
    /// scattered memory into a buffer the card reads, by the kernel and here.
    #[test]
    #[ignore]
    fn copy_costs() {
        use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        assert!(on());
        let Some(host) = crate::host::host() else { return };
        const N: usize = 128 << 20;
        let from = Pages::new(N);
        from.fill();
        let (_buffer, shared) = host.shared_buffer(N as u64).expect("a shared buffer");
        let plain = Pages::new(N);
        plain.fill();
        for (what, to) in [("a buffer the card reads", shared), ("plain memory", plain.0)] {
            for piece in [64usize, 256, 1 << 10, 4 << 10, 64 << 10] {
                let count = (N / piece).min(4096);
                // A different, scattered piece each time.
                let at = |i: usize| (i * 7919 % (N / piece)) * piece;
                let time = |f: &dyn Fn(usize) -> bool| {
                    let mut best = f64::MAX;
                    for _ in 0..5 {
                        let t = std::time::Instant::now();
                        for i in 0..count {
                            assert!(f(at(i)));
                        }
                        best = best.min(t.elapsed().as_secs_f64());
                    }
                    (best * 1e6 / count as f64, count as f64 * piece as f64 / best / 1e9)
                };
                // SAFETY: inside the buffers.
                let kernel = time(&|o| unsafe {
                    let mut done = 0;
                    ReadProcessMemory(GetCurrentProcess(), from.0.add(o).cast(), to.add(o).cast(), piece, &mut done) != 0
                });
                // SAFETY: as above.
                let here = time(&|o| unsafe { copy_under(to.add(o), from.0.add(o), piece, 0) });
                // SAFETY: as above.
                let small = time(&|o| unsafe { copy_under(to.add(o), from.0.add(o), piece, SMALL_COPY_ON) });
                // SAFETY: as above.
                let std_copy = time(&|o| unsafe {
                    std::ptr::copy_nonoverlapping(from.0.add(o), to.add(o), piece);
                    true
                });
                println!(
                    "{piece:>6} bytes into {what}: kernel {:.2} us ({:.1} GB/s), rep movsb {:.2} us ({:.1} GB/s), small copy {:.2} us ({:.1} GB/s), memcpy {:.2} us ({:.1} GB/s)",
                    kernel.0, kernel.1, here.0, here.1, small.0, small.1, std_copy.0, std_copy.1
                );
            }
        }
    }

    /// Missing, forbidden and read-only pages: the copy fails, at any byte,
    /// and the process goes on.
    #[test]
    fn faults_are_failures() {
        assert!(on());
        let (a, b) = (Pages::new(3 << 12), Pages::new(3 << 12));
        a.fill();
        let mut old = 0;
        // SAFETY: pages of our allocations.
        unsafe {
            assert!(copy(b.0, a.0, b.1));
            VirtualProtect(a.0.add(4096).cast(), 4096, PAGE_NOACCESS, &mut old);
            assert!(!copy(b.0, a.0, b.1));
            assert!(copy(b.0, a.0, 4096));
            assert!(!copy(b.0, a.0.add(8191), 1));
            // Small copies (SSE2 moves) that run into the forbidden page fail too.
            assert!(!copy_under(b.0, a.0.add(4096 - 20), 40, SMALL_COPY_ON));
            assert!(!copy_under(b.0, a.0.add(4096 - 3), 8, SMALL_COPY_ON));
            assert!(!copy_under(b.0, a.0.add(8191), 1, SMALL_COPY_ON));
            assert!(copy_under(b.0, a.0.add(4096 - 40), 40, SMALL_COPY_ON));
            assert!(copy(b.0, a.0.add(8192), 4096));
            VirtualProtect(a.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old);
            VirtualFree(a.0.add(8192).cast(), 4096, MEM_DECOMMIT);
            assert!(!copy(b.0, a.0, b.1));
            VirtualProtect(b.0.add(4096).cast(), 4096, PAGE_READONLY, &mut old);
            assert!(!copy(b.0, a.0, 8192));
            assert!(!copy(std::ptr::without_provenance_mut(0x10), a.0, 4));
            assert!(!copy(b.0, std::ptr::without_provenance(usize::MAX - 7), 4));
            VirtualProtect(b.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old);
        }
        // Many faults, on several threads at once.
        let at = a.0 as usize;
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(move || {
                    let mut to = [0u8; 64];
                    for _ in 0..500 {
                        // SAFETY: a decommitted page and our own buffer.
                        assert!(!unsafe { copy(to.as_mut_ptr(), (at + 8192) as *const u8, 64) });
                        // SAFETY: as above.
                        assert!(!unsafe { copy_under(to.as_mut_ptr(), (at + 8192) as *const u8, 64, SMALL_COPY_ON) });
                    }
                });
            }
        });
    }

    #[test]
    fn changed_fast_matches_changed_across_alignments_and_densities() {
        assert!(on());
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as usize
        };
        let mut title_buf = vec![0u8; 4096 * 32 + 256];
        let mut base_seen = vec![0u8; 4096 * 32 + 256];
        for b in &mut base_seen {
            *b = next() as u8;
        }
        // Test empty, small, exact multiples of 4, non-multiples, and full 64 KiB page (2048 records),
        // across 32-byte offsets 0/32/64/96 and unaligned offsets 1/16.
        for &offset in &[0usize, 32, 64, 96, 1, 16] {
            for &count in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 127, 128, 129, 255, 2048] {
                for &density in &[0usize, 1, 5, 50, 100] {
                    let bytes = count * 32;
                    title_buf[offset..offset + bytes].copy_from_slice(&base_seen[offset..offset + bytes]);
                    for r in 0..count {
                        if density == 100 || (density > 0 && next() % 100 < density) {
                            let byte = next() % 32;
                            title_buf[offset + r * 32 + byte] ^= 1 + (next() % 255) as u8;
                        }
                    }
                    let mut seen_old = base_seen[offset..offset + bytes].to_vec();
                    let mut seen_new = seen_old.clone();
                    let words = count.div_ceil(64).max(1);
                    let mut bits_old = vec![0u64; words];
                    let mut bits_new = vec![0u64; words];
                    // SAFETY: buffers cover `count * 32` bytes and `bits` covers `count.div_ceil(64)` words.
                    let ok_old = unsafe { changed(title_buf.as_ptr().add(offset), seen_old.as_mut_ptr(), count, &mut bits_old) };
                    let ok_new = unsafe { changed_fast(title_buf.as_ptr().add(offset), seen_new.as_mut_ptr(), count, &mut bits_new) };
                    assert!(ok_old && ok_new);
                    assert_eq!(bits_new, bits_old, "bits mismatch at offset={offset} count={count} density={density}");
                    assert_eq!(seen_new, seen_old, "seen mismatch at offset={offset} count={count} density={density}");
                }
            }
        }
    }

    #[test]
    fn fast_copies_unset_is_off() {
        // Without VICTORY_FAST_COPIES set in env, fast_copies() must be false.
        assert!(!fast_copies(), "VICTORY_FAST_COPIES must default to off");
        let _on = TestFastCopies::set(true);
        assert!(fast_copies());
        let _off = TestFastCopies::set(false);
        assert!(!fast_copies());
    }

    #[test]
    fn fast_copies_merge_matches_default_on_random_inputs() {
        assert!(on());
        let pages_off = Pages::new(1 << 12);
        let pages_on = Pages::new(1 << 12);
        let mut seed = 0x5EED_1234u32;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for round in 0..4000u32 {
            let at = random() as usize % 96;
            let len = random() as usize % 512;
            let (from, to) = (at, (at + len).min(4096));
            let n = to - from;
            let base: Vec<u8> = (0..4096).map(|_| random() as u8).collect();
            let was: Vec<u8> = base[from..to].to_vec();
            let mut held_off = was.clone();
            let mut held_on = was.clone();
            let mut now = was.clone();
            let mut title_init = base.clone();
            // Mix sparse, partial-block, full-block, and unchanged cases.
            let mode_pat = round % 5;
            if mode_pat != 0 {
                let stride = match mode_pat {
                    1 => 1,
                    2 => 7,
                    3 => 37,
                    _ => 113,
                };
                for i in (0..n).step_by(stride) {
                    if random() % 3 != 0 {
                        now[i] ^= (random() as u8) | 1;
                    }
                }
            }
            // Concurrent title writes on some bytes.
            for i in (0..n).step_by(19) {
                if random() % 2 == 0 {
                    title_init[from + i] ^= 0x3C;
                }
            }
            // SAFETY: inside our allocations.
            unsafe {
                std::ptr::copy_nonoverlapping(title_init.as_ptr(), pages_off.0, 4096);
                std::ptr::copy_nonoverlapping(title_init.as_ptr(), pages_on.0, 4096);
                let res_off = {
                    let _g = TestFastCopies::set(false);
                    merge(pages_off.0.add(from), now.as_ptr(), held_off.as_mut_ptr(), n, false, false)
                };
                let res_on = {
                    let _g = TestFastCopies::set(true);
                    merge(pages_on.0.add(from), now.as_ptr(), held_on.as_mut_ptr(), n, false, false)
                };
                let t_off = std::slice::from_raw_parts(pages_off.0, 4096);
                let t_on = std::slice::from_raw_parts(pages_on.0, 4096);
                assert_eq!(res_on, res_off, "round {round} at {from} n {n}");
                assert_eq!(held_on, held_off, "round {round} held at {from} n {n}");
                assert_eq!(t_on, t_off, "round {round} title at {from} n {n}");
            }
        }
    }

    #[test]
    fn fast_copies_merge_faults_match_default() {
        assert!(on());
        let pages = Pages::new(2 << 12);
        let mut old = 0;
        for (missing, take) in [(true, false), (true, true), (false, false), (false, true)] {
            for (at, len) in [(0usize, 4096usize), (32, 256), (4, 64), (7, 1), (40, 100)] {
                let was = vec![1u8; len];
                let mut now = was.clone();
                now[len - 1] = 9;
                let (mut held_off, mut held_on) = (was.clone(), was.clone());
                // SAFETY: our allocation.
                let (done_off, done_on) = unsafe {
                    if missing {
                        VirtualFree(pages.0.cast(), 4096, MEM_DECOMMIT);
                    } else {
                        VirtualProtect(pages.0.cast(), 4096, PAGE_READONLY, &mut old);
                    }
                    let done_off = {
                        let _g = TestFastCopies::set(false);
                        merge(pages.0.add(at), now.as_ptr(), held_off.as_mut_ptr(), len, take, false)
                    };
                    let done_on = {
                        let _g = TestFastCopies::set(true);
                        merge(pages.0.add(at), now.as_ptr(), held_on.as_mut_ptr(), len, take, false)
                    };
                    VirtualAlloc(pages.0.cast(), 4096, MEM_COMMIT, PAGE_READWRITE);
                    VirtualProtect(pages.0.cast(), 4096, PAGE_READWRITE, &mut old);
                    (done_off, done_on)
                };
                assert_eq!(done_on, done_off, "{missing} {take} {at} {len}");
                assert_eq!(held_on, held_off, "{missing} {take} {at} {len}");
                assert!(!done_on.there);
            }
        }
    }

    #[test]
    fn fast_copies_merge_concurrent_writers() {
        use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
        assert!(on());
        let _g = TestFastCopies::set(true);
        let pages = Pages::new(1 << 12);
        let base = pages.0 as usize;
        // SAFETY: committed, aligned memory.
        let dword = |i: usize| unsafe { &*((base + i * 4) as *const AtomicU32) };
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let writers: Vec<_> = (0..2usize)
                .map(|w| {
                    let stop = &stop;
                    s.spawn(move || {
                        let mut value = 1u32;
                        while !stop.load(Ordering::Relaxed) {
                            for i in (w..1024).step_by(4) {
                                assert_eq!(dword(i).load(Ordering::Relaxed), value - 1, "dword {i}");
                                dword(i).store(value, Ordering::Relaxed);
                            }
                            value += 1;
                        }
                    })
                })
                .collect();
            let mut held = vec![0u8; 4096];
            for round in 1..3000u32 {
                let mut now = held.clone();
                for i in (2..1024).step_by(4) {
                    if i * 7 % 5 != round as usize % 5 {
                        now[i * 4..i * 4 + 4].copy_from_slice(&(round + i as u32).to_le_bytes());
                    }
                }
                // SAFETY: the allocation, whole.
                let done = unsafe { merge(base as *mut u8, now.as_ptr(), held.as_mut_ptr(), 4096, false, false) };
                assert!(done.there);
                for i in (2..1024).step_by(4) {
                    let expect = u32::from_le_bytes(now[i * 4..i * 4 + 4].try_into().unwrap());
                    assert_eq!(dword(i).load(Ordering::Relaxed), expect);
                }
                for i in (3..1024).step_by(4) {
                    assert_eq!(dword(i).load(Ordering::Relaxed), 0);
                }
            }
            stop.store(true, Ordering::Relaxed);
            for w in writers {
                w.join().expect("no write was undone");
            }
        });
    }

    #[test]
    fn fast_copies_copy_and_faults() {
        assert!(on());
        let _g = TestFastCopies::set(true);
        let (a, b) = (Pages::new(1 << 16), Pages::new(1 << 16));
        a.fill();
        for len in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 255, 513, 1023, 1024, 1025, 4096, 60_000] {
            for (da, sa) in [(0usize, 0usize), (1, 0), (0, 3), (5, 2)] {
                // SAFETY: inside our allocations.
                unsafe {
                    std::ptr::write_bytes(b.0, 0xEE, b.1);
                    assert!(copy(b.0.add(da), a.0.add(sa), len));
                    let (to, from) = (std::slice::from_raw_parts(b.0, b.1), std::slice::from_raw_parts(a.0, a.1));
                    assert_eq!(to[da..da + len], from[sa..sa + len]);
                    assert!(to[..da].iter().chain(&to[da + len..]).all(|&x| x == 0xEE));
                }
            }
        }
        // Fault checks across the AVX2 small-copy and rep-movsb paths.
        let (p, q) = (Pages::new(3 << 12), Pages::new(3 << 12));
        p.fill();
        let mut old = 0;
        // SAFETY: our allocations.
        unsafe {
            VirtualProtect(p.0.add(4096).cast(), 4096, PAGE_NOACCESS, &mut old);
            assert!(!copy(q.0, p.0.add(4096 - 48), 96));
            assert!(!copy(q.0, p.0.add(4096 - 12), 24));
            assert!(!copy(q.0, p.0.add(4096 - 1), 2));
            assert!(!copy(q.0, p.0, 8192));
            assert!(copy(q.0, p.0.add(4096 - 64), 64));
            VirtualProtect(p.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old);
            VirtualProtect(q.0.add(4096).cast(), 4096, PAGE_READONLY, &mut old);
            assert!(!copy(q.0.add(4096 - 32), p.0, 64));
            assert!(!copy(q.0, p.0, 8192));
            VirtualProtect(q.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old);
        }
    }

    #[test]
    fn changed_fast_faults_cleanly_at_page_boundary() {
        assert!(on());
        let pages = Pages::new(3 << 12);
        pages.fill();
        let mut old_prot = 0;
        // Make the middle 4 KiB page unreadable.
        // SAFETY: page 1 of our 3-page allocation.
        unsafe { VirtualProtect(pages.0.add(4096).cast(), 4096, PAGE_NOACCESS, &mut old_prot) };
        // Start at 32-byte offsets 0, 32, 64, 96 inside page 0 and scan across into page 1.
        for &slot_off in &[0usize, 1, 2, 3] {
            let start_off = slot_off * 32;
            let readable = (4096 - start_off) / 32;
            let total = readable + 128; // crosses into forbidden page 1
            let mut seen_old = vec![0u8; total * 32];
            let mut seen_new = vec![0u8; total * 32];
            let mut bits_old = vec![0u64; total.div_ceil(64)];
            let mut bits_new = vec![0u64; total.div_ceil(64)];
            // SAFETY: page 0 is readable, page 1 is PAGE_NOACCESS (caught by failing_exit).
            let ok_old = unsafe { changed(pages.0.add(start_off), seen_old.as_mut_ptr(), total, &mut bits_old) };
            let ok_new = unsafe { changed_fast(pages.0.add(start_off), seen_new.as_mut_ptr(), total, &mut bits_new) };
            assert!(!ok_old && !ok_new, "expected fault at slot_off={slot_off}");
            assert_eq!(bits_new, bits_old, "fault bits mismatch at slot_off={slot_off}");
            assert_eq!(seen_new, seen_old, "fault seen mismatch at slot_off={slot_off}");
            // Every readable record before the fault must have been copied and marked changed.
            for r in 0..readable {
                assert_ne!(bits_new[r / 64] & (1u64 << (r % 64)), 0, "record {r} missed at slot_off={slot_off}");
            }
            for r in readable..total {
                assert_eq!(bits_new[r / 64] & (1u64 << (r % 64)), 0, "record {r} past fault set at slot_off={slot_off}");
            }
        }
        // SAFETY: restore protection before Drop frees the pages.
        unsafe { VirtualProtect(pages.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old_prot) };
    }

    /// CPU microbenchmark (ignored): compare `changed` vs `changed_fast` on a
    /// realistic frame of 256 dirty 64 KiB pages (524,288 x 32-byte slots = 16 MiB)
    /// at 0%, 5% (measured game rate), and 20% changed density.
    #[test]
    #[ignore]
    fn changed_fast_timing() {
        assert!(on());
        const PAGES: usize = 256;
        const PER_PAGE: usize = 2048;
        const TOTAL_BYTES: usize = PAGES * PER_PAGE * 32; // 16 MiB
        let title = Pages::new(TOTAL_BYTES);
        title.fill();
        let mut base_seen = vec![0u8; TOTAL_BYTES];
        // SAFETY: `title` holds `TOTAL_BYTES`.
        unsafe { std::ptr::copy_nonoverlapping(title.0, base_seen.as_mut_ptr(), TOTAL_BYTES) };
        let mut seen = vec![0u8; TOTAL_BYTES];
        let mut bits = vec![0u64; PER_PAGE.div_ceil(64)];
        for &pct in &[0usize, 5, 20] {
            // Prepare title with `pct`% records changed.
            let mut mut_title = base_seen.clone();
            if pct > 0 {
                let stride = (100 / pct).max(1);
                for r in (0..PAGES * PER_PAGE).step_by(stride) {
                    mut_title[r * 32] ^= 0x5A;
                }
            }
            let title_ptr = mut_title.as_ptr();
            let mut measure = |fast: bool, iters: usize| -> f64 {
                let mut best = f64::MAX;
                for _ in 0..iters {
                    seen.copy_from_slice(&base_seen);
                    let t0 = std::time::Instant::now();
                    for p in 0..PAGES {
                        bits.fill(0);
                        let off = p * PER_PAGE * 32;
                        // SAFETY: within `mut_title` and `seen`.
                        let ok = unsafe {
                            if fast {
                                changed_fast(title_ptr.add(off), seen.as_mut_ptr().add(off), PER_PAGE, &mut bits)
                            } else {
                                changed(title_ptr.add(off), seen.as_mut_ptr().add(off), PER_PAGE, &mut bits)
                            }
                        };
                        assert!(ok);
                    }
                    best = best.min(t0.elapsed().as_secs_f64() * 1000.0);
                }
                best
            };
            let old_ms = measure(false, 8);
            let new_ms = measure(true, 8);
            println!(
                "changed_fast_timing ({PAGES} pages / 16 MiB, {pct:>2}% changed): old={old_ms:.3} ms, fast={new_ms:.3} ms, speedup={:.2}x ({:.1}% less)",
                old_ms / new_ms,
                (1.0 - new_ms / old_ms) * 100.0
            );
        }
    }

    #[test]
    fn fast_copies_differ_first_matches_differ() {
        for len in [0usize, 1, 31, 32, 33, 127, 128, 129, 256, 4096] {
            let a = vec![7u8; len];
            // SAFETY: valid slices.
            assert_eq!(unsafe { differ_first(a.as_ptr(), a.as_ptr(), len) }, None);
            for at in (0..len).step_by(if len > 256 { 13 } else { 1 }) {
                let mut b = a.clone();
                b[at] = 8;
                // SAFETY: valid slices.
                let first = unsafe { differ_first(a.as_ptr(), b.as_ptr(), len) };
                assert_eq!(first, Some((at / 32) * 32), "len={len} at={at}");
            }
        }
    }

    #[test]
    fn fast_copies_wc_stream_byte_identical() {
        let src: Vec<u8> = (0usize..131_072 + 128).map(|i| (i.wrapping_mul(37).wrapping_add(11)) as u8).collect();
        let mut dst = vec![0xA5u8; src.len() + 128];
        for len in [0usize, 1, 7, 31, 32, 63, 64, 127, 128, 255, 256, 257, 300, 512, 1023, 4096, 65_536, 131_072] {
            for (da, sa) in [(0usize, 0usize), (1, 0), (16, 3), (31, 7), (32, 19)] {
                dst.fill(0xA5);
                // SAFETY: valid non-overlapping buffers.
                unsafe {
                    copy_to_wc_stream(dst.as_mut_ptr().add(da), src.as_ptr().add(sa), len);
                    stream_fence();
                }
                assert_eq!(&dst[da..da + len], &src[sa..sa + len], "len={len} da={da} sa={sa}");
                assert!(dst[..da].iter().all(|&x| x == 0xA5));
                assert!(dst[da + len..da + len + 64].iter().all(|&x| x == 0xA5));
            }
        }
    }

    /// Lightweight (~300 ms in release) timing report covering merge (14 MB),
    /// WB->WC copies (22 MB + 470k scatter words in real PAGE_WRITECOMBINE RAM),
    /// and small safecopy::copy so every test run captures real hardware numbers.
    #[test]
    fn fast_copies_timing_report() {
        use windows_sys::Win32::System::Memory::PAGE_WRITECOMBINE;
        assert!(on());
        // 1. Merge 14.0 MB (3,556 x 4 KiB pages, 41% changed, sparse/partial/full dwords)
        const PAGES_TOTAL: usize = 3556;
        const BYTES: usize = PAGES_TOTAL * 4096;
        let title_buf = Pages::new(BYTES);
        let now_buf = Pages::new(BYTES);
        let held_init = Pages::new(BYTES);
        let held_buf = Pages::new(BYTES);
        title_buf.fill();
        // SAFETY: valid allocations.
        unsafe {
            std::ptr::copy_nonoverlapping(title_buf.0, held_init.0, BYTES);
            std::ptr::copy_nonoverlapping(title_buf.0, now_buf.0, BYTES);
            let mut seed = 0x1234_5678u32;
            for p in 0..PAGES_TOTAL {
                if p * 100 % 243 >= 100 {
                    continue;
                }
                let base = p * 4096;
                for b in (0..128).step_by(4) {
                    let mask = match b % 16 {
                        0 => 0x01u8,
                        4 => 0x03u8,
                        8 => 0x0Fu8,
                        _ => 0xFFu8,
                    };
                    for d in 0..8 {
                        if (mask >> d) & 1 != 0 {
                            seed ^= seed << 13;
                            seed ^= seed >> 17;
                            seed ^= seed << 5;
                            std::ptr::copy_nonoverlapping(seed.to_le_bytes().as_ptr(), now_buf.0.add(base + b * 32 + d * 4), 4);
                        }
                    }
                }
            }
        }
        let run_merge = |fast: bool, threads: usize| -> (f64, u64, u64) {
            let mut best_ms = f64::MAX;
            let (mut tb, mut td) = (0, 0);
            for _ in 0..3 {
                // SAFETY: reset buffers.
                unsafe {
                    std::ptr::copy_nonoverlapping(held_init.0, held_buf.0, BYTES);
                    std::ptr::copy_nonoverlapping(held_init.0, title_buf.0, BYTES);
                }
                let t0 = std::time::Instant::now();
                let blk = std::sync::atomic::AtomicU64::new(0);
                let dw = std::sync::atomic::AtomicU64::new(0);
                let (t_a, n_a, h_a) = (title_buf.0 as usize, now_buf.0 as usize, held_buf.0 as usize);
                let per = PAGES_TOTAL.div_ceil(threads);
                std::thread::scope(|s| {
                    for tid in 0..threads {
                        let (lo, hi) = (tid * per, ((tid + 1) * per).min(PAGES_TOTAL));
                        let (blk, dw) = (&blk, &dw);
                        s.spawn(move || {
                            let _g = TestFastCopies::set(fast);
                            let (mut lb, mut ld) = (0u64, 0u64);
                            for p in lo..hi {
                                let off = p * 4096;
                                // SAFETY: disjoint pages.
                                let m = unsafe { merge((t_a + off) as *mut u8, (n_a + off) as *const u8, (h_a + off) as *mut u8, 4096, false, false) };
                                lb += m.new;
                                ld += m.dwords;
                            }
                            blk.fetch_add(lb, std::sync::atomic::Ordering::Relaxed);
                            dw.fetch_add(ld, std::sync::atomic::Ordering::Relaxed);
                        });
                    }
                });
                best_ms = best_ms.min(t0.elapsed().as_secs_f64() * 1e3);
                tb = blk.into_inner();
                td = dw.into_inner();
            }
            (best_ms, tb, td)
        };
        let (m1_off, b_off, d_off) = run_merge(false, 1);
        let (m1_on, b_on, d_on) = run_merge(true, 1);
        assert_eq!((b_off, d_off), (b_on, d_on));
        let (m6_off, _, _) = run_merge(false, 6);
        let (m6_on, _, _) = run_merge(true, 6);
        println!("TIMING merge_14MB (blk={b_off} dw={d_off}): 1T {m1_off:.3}->{m1_on:.3}ms ({:.2}x), 6T {m6_off:.3}->{m6_on:.3}ms ({:.2}x)", m1_off / m1_on, m6_off / m6_on);

        // 2. Real PAGE_WRITECOMBINE destination (24 MB moves + 470k scatter words + 256B small copy)
        const WC_LEN: usize = 32 << 20;
        // SAFETY: plain VirtualAlloc with PAGE_WRITECOMBINE.
        let wc_ptr = unsafe { VirtualAlloc(std::ptr::null(), WC_LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE | PAGE_WRITECOMBINE) } as *mut u8;
        if !wc_ptr.is_null() {
            let wb_src = Pages::new(WC_LEN);
            wb_src.fill();
            // 22 MB in 999 runs WB -> WC (6T)
            let mut moves = Vec::with_capacity(999);
            let mut d_off = 0usize;
            for i in 0..999usize {
                let len = if i % 10 == 0 { 128 << 10 } else { 10 << 10 };
                let s_off = (i * 29_696) % (WC_LEN - len);
                moves.push((wb_src.0 as usize + s_off, wc_ptr as usize + d_off, len));
                d_off = (d_off + len).next_multiple_of(16);
            }
            let mb = moves.iter().map(|m| m.2).sum::<usize>() as f64 / 1e6;
            let time_mv = |stream: bool| -> f64 {
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let t0 = std::time::Instant::now();
                    let per = moves.len().div_ceil(6);
                    std::thread::scope(|s| {
                        for tid in 0..6usize {
                            let sl = &moves[tid * per..((tid + 1) * per).min(moves.len())];
                            s.spawn(move || {
                                for &(f, t, l) in sl {
                                    unsafe {
                                        if stream { copy_to_wc_stream(t as *mut u8, f as *const u8, l); }
                                        else { std::ptr::copy_nonoverlapping(f as *const u8, t as *mut u8, l); }
                                    }
                                }
                                if stream { stream_fence(); }
                            });
                        }
                    });
                    best = best.min(t0.elapsed().as_secs_f64() * 1e3);
                }
                best
            };
            let mv_std = time_mv(false);
            let mv_nt = time_mv(true);
            println!("TIMING send_moves_{mb:.1}MB_WC_6T: memcpy {mv_std:.3}ms ({:.1}GB/s) vs vmovntdq {mv_nt:.3}ms ({:.1}GB/s)", mb / mv_std, mb / mv_nt);

            // 108k short ranges (~475k words) direct vs buffered(nt) WB -> WC (1T)
            let mut ranges = Vec::with_capacity(108_000);
            let mut off = 0usize;
            for i in 0..108_000usize {
                let len = ([1, 2, 4, 8, 7][i % 5]) * 4;
                if off + len > WC_LEN { off = (i * 16) % (WC_LEN - 256); }
                ranges.push((off, off + len));
                off += len + 16;
            }
            let mut best_dir = f64::MAX;
            let mut best_buf = f64::MAX;
            for _ in 0..3 {
                let t0 = std::time::Instant::now();
                let mut to = wc_ptr as *mut [u32; 2];
                for &(a, b) in &ranges {
                    for o in (a..b).step_by(4) {
                        unsafe {
                            let w = ((wb_src.0 as usize + o) as *const u32).read_unaligned();
                            to.write([o as u32, w]);
                            to = to.add(1);
                        }
                    }
                }
                best_dir = best_dir.min(t0.elapsed().as_secs_f64() * 1e3);

                let t0 = std::time::Instant::now();
                #[repr(C, align(32))]
                struct St([u64; 64]);
                let mut st = St([0u64; 64]);
                let mut c = 0usize;
                let mut dst = wc_ptr;
                for &(a, b) in &ranges {
                    let mut o = a;
                    while o < b {
                        if c == 64 {
                            unsafe { copy_to_wc_stream(dst, st.0.as_ptr().cast(), 512); dst = dst.add(512); }
                            c = 0;
                        }
                        unsafe {
                            let w = ((wb_src.0 as usize + o) as *const u32).read_unaligned();
                            *st.0.get_unchecked_mut(c) = u64::from(o as u32) | (u64::from(w) << 32);
                        }
                        c += 1;
                        o += 4;
                    }
                }
                if c > 0 {
                    unsafe { std::ptr::copy_nonoverlapping(st.0.as_ptr().cast::<u8>(), dst, c * 8); }
                }
                stream_fence();
                best_buf = best_buf.min(t0.elapsed().as_secs_f64() * 1e3);
            }
            println!("TIMING scatter_475k_WC_1T: direct {best_dir:.3}ms vs buffered_nt {best_buf:.3}ms ({:.2}x)", best_dir / best_buf);

            // 8,192 x 256B small safecopy into WC
            let time_sc = |fast: bool| -> f64 {
                let _g = TestFastCopies::set(fast);
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let t0 = std::time::Instant::now();
                    for i in 0..8192usize {
                        let o = (i * 7919 % (WC_LEN / 256)) * 256;
                        assert!(unsafe { copy(wc_ptr.add(o), wb_src.0.add(o), 256) });
                    }
                    best = best.min(t0.elapsed().as_secs_f64() * 1e3);
                }
                best
            };
            let sc_off = time_sc(false);
            let sc_on = time_sc(true);
            println!("TIMING safecopy_8192x256B_WC: rep_movsb {sc_off:.3}ms vs avx2 {sc_on:.3}ms ({:.2}x)", sc_off / sc_on);
            // SAFETY: our VirtualAlloc.
            unsafe { VirtualFree(wc_ptr.cast(), 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn copies_mt_unset_is_off() {
        assert!(on());
        assert!(!copies_mt(), "VICTORY_COPIES_MT must be off when unset");
        {
            let _g = TestCopiesMt::on();
            assert!(copies_mt());
            let src = Pages::new(4096);
            src.fill();
            let dst_off = Pages::new(4096);
            let dst_on = Pages::new(4096);
            for len in [0usize, 1, 7, 16, 32, 64, 128, 256, 512, 1023, 1024, 4096] {
                {
                    let _off = TestCopiesMt::off();
                    // SAFETY: valid page allocations.
                    assert!(unsafe { copy(dst_off.0, src.0, len) });
                }
                // SAFETY: valid page allocations.
                assert!(unsafe { copy(dst_on.0, src.0, len) });
                // SAFETY: valid slices.
                unsafe {
                    assert_eq!(
                        std::slice::from_raw_parts(dst_on.0, len),
                        std::slice::from_raw_parts(dst_off.0, len),
                        "safecopy::copy mismatch under VICTORY_COPIES_MT at len={len}"
                    );
                }
            }
        }
        assert!(!copies_mt(), "TestCopiesMt drop must restore off state");
    }

    /// Scaling microbenchmark across 1, 2, 4, and 8 workers for all parallelized
    /// `VICTORY_COPIES_MT=1` paths (land merge, big-copy refresh split, WB->WC
    /// send moves + scatter, upload fills, and range join/card_runs).
    #[test]
    fn copies_mt_scaling_1_2_4_8() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use windows_sys::Win32::System::Memory::PAGE_WRITECOMBINE;
        assert!(on());
        let _mt = TestCopiesMt::on();
        let workers_list = [1usize, 2, 4, 8];
        let fmt_row = |label: &str, ms: &[f64; 4]| {
            println!(
                "MT_SCALE {label}: 1W={:.3}ms (1.00x) | 2W={:.3}ms ({:.2}x) | 4W={:.3}ms ({:.2}x) | 8W={:.3}ms ({:.2}x)",
                ms[0],
                ms[1],
                ms[0] / ms[1],
                ms[2],
                ms[0] / ms[2],
                ms[3],
                ms[0] / ms[3],
            );
        };

        // 1. Land merge (14.0 MB across 224 x 64 KiB blocks, 41% changed pages, jobs_mt + atomic Pool)
        {
            const BLOCKS: usize = 224;
            const BYTES: usize = BLOCKS * (64 << 10);
            let title_buf = Pages::new(BYTES);
            let now_buf = Pages::new(BYTES);
            let held_init = Pages::new(BYTES);
            let held_buf = Pages::new(BYTES);
            title_buf.fill();
            // SAFETY: valid page allocations.
            unsafe {
                std::ptr::copy_nonoverlapping(title_buf.0, held_init.0, BYTES);
                std::ptr::copy_nonoverlapping(title_buf.0, now_buf.0, BYTES);
                let mut seed = 0x1234_5678u32;
                for p in 0..(BYTES / 4096) {
                    if p * 100 % 243 >= 100 {
                        continue;
                    }
                    let base = p * 4096;
                    for b in (0..128).step_by(4) {
                        let mask = match b % 16 {
                            0 => 0x01u8,
                            4 => 0x03u8,
                            8 => 0x0Fu8,
                            _ => 0xFFu8,
                        };
                        for d in 0..8 {
                            if (mask >> d) & 1 != 0 {
                                seed ^= seed << 13;
                                seed ^= seed >> 17;
                                seed ^= seed << 5;
                                std::ptr::copy_nonoverlapping(
                                    seed.to_le_bytes().as_ptr(),
                                    now_buf.0.add(base + b * 32 + d * 4),
                                    4,
                                );
                            }
                        }
                    }
                }
            }
            let pieces: Vec<(usize, usize)> = (0..BLOCKS).map(|b| (b * (64 << 10), 64 << 10)).collect();
            let mut times = [0.0f64; 4];
            let mut ref_dw = None;
            for (wi, &w) in workers_list.iter().enumerate() {
                let jobs = crate::land::jobs_mt(&pieces, w);
                let mut best = f64::MAX;
                for _ in 0..4 {
                    // SAFETY: reset working buffers.
                    unsafe {
                        std::ptr::copy_nonoverlapping(held_init.0, held_buf.0, BYTES);
                        std::ptr::copy_nonoverlapping(held_init.0, title_buf.0, BYTES);
                    }
                    let dw = AtomicU64::new(0);
                    let (t_a, n_a, h_a) = (title_buf.0 as usize, now_buf.0 as usize, held_buf.0 as usize);
                    let t0 = std::time::Instant::now();
                    crate::land::test_pool_each(w, jobs.len(), &|j| {
                        let mut local_dw = 0u64;
                        for &(off, len) in &pieces[jobs[j].clone()] {
                            let mut p = 0;
                            while p < len {
                                // SAFETY: disjoint 64 KiB blocks per job.
                                let m = unsafe {
                                    merge(
                                        (t_a + off + p) as *mut u8,
                                        (n_a + off + p) as *const u8,
                                        (h_a + off + p) as *mut u8,
                                        4096,
                                        false,
                                        false,
                                    )
                                };
                                local_dw += m.dwords;
                                p += 4096;
                            }
                        }
                        dw.fetch_add(local_dw, Ordering::Relaxed);
                    });
                    best = best.min(t0.elapsed().as_secs_f64() * 1e3);
                    let got = dw.into_inner();
                    if let Some(expect) = ref_dw {
                        assert_eq!(got, expect, "land merge dwords mismatch at {w} workers");
                    } else {
                        ref_dw = Some(got);
                    }
                }
                times[wi] = best;
            }
            fmt_row("land_merge_14MB", &times);
        }

        // 2. Big-copy refresh split (8.0 MB title -> shadow in 64 KiB parts)
        {
            const BYTES: usize = 8 << 20;
            const PART: usize = 64 << 10;
            const PARTS: usize = BYTES / PART;
            let src = Pages::new(BYTES);
            let dst = Pages::new(BYTES);
            src.fill();
            let mut times = [0.0f64; 4];
            for (wi, &w) in workers_list.iter().enumerate() {
                let mut best = f64::MAX;
                let (s_a, d_a) = (src.0 as usize, dst.0 as usize);
                for _ in 0..5 {
                    let t0 = std::time::Instant::now();
                    crate::land::test_pool_each(w, PARTS, &|i| {
                        let _g = TestCopiesMt::on();
                        let off = i * PART;
                        // SAFETY: disjoint 64 KiB parts.
                        assert!(unsafe { copy((d_a + off) as *mut u8, (s_a + off) as *const u8, PART) });
                    });
                    best = best.min(t0.elapsed().as_secs_f64() * 1e3);
                }
                times[wi] = best;
            }
            fmt_row("refresh_split_8MB", &times);
        }

        // 3 & 4. Real PAGE_WRITECOMBINE: send WB->WC (22.3 MB moves + 475k scatter words) and upload fills
        const WC_LEN: usize = 32 << 20;
        // SAFETY: VirtualAlloc with PAGE_WRITECOMBINE.
        let wc_ptr = unsafe { VirtualAlloc(std::ptr::null(), WC_LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE | PAGE_WRITECOMBINE) } as *mut u8;
        if !wc_ptr.is_null() {
            let wb_src = Pages::new(WC_LEN);
            wb_src.fill();

            // 3. Send WB -> WC: 22.3 MB moves (64 KiB tasks, vmovntdq) + 108k short ranges (475k words, 1024-run chunks)
            let mut moves = Vec::with_capacity(999);
            let mut d_off = 0usize;
            for i in 0..999usize {
                let len = if i % 10 == 0 { 128 << 10 } else { 10 << 10 };
                let s_off = (i * 29_696) % (WC_LEN - len);
                moves.push((wb_src.0 as usize + s_off, wc_ptr as usize + d_off, len));
                d_off = (d_off + len).next_multiple_of(16);
            }
            let scatter_base = d_off.next_multiple_of(64);
            let mut ranges = Vec::with_capacity(108_000);
            let mut r_off = 0usize;
            for i in 0..108_000usize {
                let len = ([1, 2, 4, 8, 7][i % 5]) * 4;
                if r_off + len > WC_LEN {
                    r_off = (i * 16) % (WC_LEN - 256);
                }
                ranges.push((r_off, r_off + len));
                r_off += len + 16;
            }
            // Precompute 1024-run scatter chunks + 64 KiB move tasks
            let mut scatter_tasks: Vec<(&[(usize, usize)], usize)> = Vec::new();
            let mut s_dst = wc_ptr as usize + scatter_base;
            for part in ranges.chunks(1024) {
                let words: usize = part.iter().map(|&(a, b)| (b - a) / 4).sum();
                scatter_tasks.push((part, s_dst));
                s_dst += words * 8;
            }
            let mut move_pieces: Vec<(usize, usize, usize)> = Vec::new();
            let mut move_tasks: Vec<(usize, usize)> = Vec::new();
            let (mut ts, mut tb) = (0usize, 0usize);
            for &(mut f, mut t, mut l) in &moves {
                while l > (64 << 10) {
                    if tb > 0 {
                        move_tasks.push((ts, move_pieces.len()));
                        ts = move_pieces.len();
                        tb = 0;
                    }
                    move_pieces.push((f, t, 64 << 10));
                    move_tasks.push((ts, move_pieces.len()));
                    ts = move_pieces.len();
                    f += 64 << 10;
                    t += 64 << 10;
                    l -= 64 << 10;
                }
                if l > 0 {
                    if tb > 0 && tb + l > (64 << 10) {
                        move_tasks.push((ts, move_pieces.len()));
                        ts = move_pieces.len();
                        tb = 0;
                    }
                    move_pieces.push((f, t, l));
                    tb += l;
                }
            }
            if ts < move_pieces.len() {
                move_tasks.push((ts, move_pieces.len()));
            }
            let n_sc = scatter_tasks.len();
            let total_send_tasks = n_sc + move_tasks.len();
            let src_base = wb_src.0 as usize;
            let mut times = [0.0f64; 4];
            for (wi, &w) in workers_list.iter().enumerate() {
                let mut best = f64::MAX;
                for _ in 0..4 {
                    let t0 = std::time::Instant::now();
                    crate::land::test_pool_each(w, total_send_tasks, &|idx| {
                        if idx < n_sc {
                            let (part, to) = scatter_tasks[idx];
                            let mut dst = to as *mut u64;
                            for &(a, b) in part {
                                let mut o = a;
                                while o < b {
                                    // SAFETY: valid WB source and WC destination.
                                    unsafe {
                                        let word = ((src_base + o) as *const u32).read_unaligned();
                                        dst.write(u64::from(o as u32) | (u64::from(word) << 32));
                                        dst = dst.add(1);
                                    }
                                    o += 4;
                                }
                            }
                        } else {
                            let (lo, hi) = move_tasks[idx - n_sc];
                            for &(f, t, l) in &move_pieces[lo..hi] {
                                // SAFETY: disjoint WC destination slices.
                                unsafe { copy_to_wc_stream(t as *mut u8, f as *const u8, l) };
                            }
                            stream_fence();
                        }
                    });
                    best = best.min(t0.elapsed().as_secs_f64() * 1e3);
                }
                times[wi] = best;
            }
            fmt_row("send_22MB_plus_475k_WC", &times);

            // 4. Upload fills (2,048 x 256 B + 8 x 256 KiB = 2.5 MB -> WC via safecopy::copy)
            let mut fill_pieces: Vec<(usize, usize, usize)> = Vec::new();
            let mut dst_cur = 0usize;
            for i in 0..2048usize {
                let s = (i * 512) % (WC_LEN - 256);
                fill_pieces.push((wc_ptr as usize + dst_cur, wb_src.0 as usize + s, 256));
                dst_cur += 256;
            }
            for i in 0..32usize {
                // 8 x 256 KiB split into 32 x 64 KiB pieces
                let s = (i * (64 << 10)) % (WC_LEN - (64 << 10));
                fill_pieces.push((wc_ptr as usize + dst_cur, wb_src.0 as usize + s, 64 << 10));
                dst_cur += 64 << 10;
            }
            let mut fill_tasks: Vec<(usize, usize)> = Vec::new();
            let mut i = 0;
            while i < 2048 {
                fill_tasks.push((i, (i + 32).min(2048)));
                i += 32;
            }
            for k in 2048..fill_pieces.len() {
                fill_tasks.push((k, k + 1));
            }
            let mut times = [0.0f64; 4];
            for (wi, &w) in workers_list.iter().enumerate() {
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let t0 = std::time::Instant::now();
                    crate::land::test_pool_each(w, fill_tasks.len(), &|t| {
                        let _g = TestCopiesMt::on();
                        let (lo, hi) = fill_tasks[t];
                        for &(d, s, l) in &fill_pieces[lo..hi] {
                            // SAFETY: disjoint WC slices.
                            assert!(unsafe { copy(d as *mut u8, s as *const u8, l) });
                        }
                    });
                    best = best.min(t0.elapsed().as_secs_f64() * 1e3);
                }
                times[wi] = best;
            }
            fmt_row("upload_fills_2.5MB_WC", &times);

            // SAFETY: our VirtualAlloc.
            unsafe { VirtualFree(wc_ptr.cast(), 0, MEM_RELEASE) };
        }

        // 5. Range pipeline: joined_mt_on (108,475 ranges across 6 unsorted stretches) + card_runs_sorted_mt_raw
        {
            let mut raw = Vec::with_capacity(108_475);
            for stretch in (0..6usize).rev() {
                let base = stretch * 4_000_000;
                let mut at = base;
                for i in 0..18_080usize {
                    let len = ([1, 2, 4, 8, 7][i % 5]) * 4;
                    raw.push((at, at + len));
                    at += len + 16;
                }
            }
            let mut times_join = [0.0f64; 4];
            let mut times_runs = [0.0f64; 4];
            let mut joined_ref = Vec::new();
            for (wi, &w) in workers_list.iter().enumerate() {
                let mut best_j = f64::MAX;
                for _ in 0..4 {
                    let input = raw.clone();
                    let t0 = std::time::Instant::now();
                    let res = crate::shadow::joined_mt_on(input, w, |n, f| crate::land::test_pool_each(w, n, f));
                    best_j = best_j.min(t0.elapsed().as_secs_f64() * 1e3);
                    if wi == 0 {
                        joined_ref = res;
                    } else {
                        assert_eq!(res.len(), joined_ref.len());
                    }
                }
                times_join[wi] = best_j;

                let mut best_r = f64::MAX;
                let mut runs_ref_len = None;
                for _ in 0..6 {
                    let t0 = std::time::Instant::now();
                    let runs = crate::shadow::card_runs_sorted_mt_raw(
                        0x1000,
                        64 << 20,
                        &joined_ref,
                        w,
                        |n, f| crate::land::test_pool_each(w, n, f),
                    );
                    best_r = best_r.min(t0.elapsed().as_secs_f64() * 1e3);
                    if let Some(exp) = runs_ref_len {
                        assert_eq!(runs.len(), exp);
                    } else {
                        runs_ref_len = Some(runs.len());
                    }
                }
                times_runs[wi] = best_r;
            }
            fmt_row("joined_mt_108k_ranges", &times_join);
            fmt_row("card_runs_mt_108k_ranges", &times_runs);
        }
    }

    /// CPU microbenchmark for `VICTORY_FAST_COPIES=1` on this hardware
    /// (run with `--release -- --ignored --nocapture cpu_copies_bench`).
    #[test]
    #[ignore]
    fn cpu_copies_bench() {
        assert!(on());
        let host = crate::host::host();
        println!("=== cpu-copies microbenchmark (AVX2+BMI1={}) ===", avx2_bmi1());

        // 1. Copy-back merge (realistic HEAVY frame: 346 pieces = 3,556 x 4 KiB pages = 14.0 MB;
        //    59% unchanged pages, 41% changed pages with ~1.4 MB in 32B blocks, ~1.14 MB in dwords).
        {
            const PAGES_TOTAL: usize = 3556;
            const BYTES: usize = PAGES_TOTAL * 4096;
            let title_buf = Pages::new(BYTES);
            let now_buf = Pages::new(BYTES);
            let held_init = Pages::new(BYTES);
            title_buf.fill();
            // SAFETY: valid allocations.
            unsafe {
                std::ptr::copy_nonoverlapping(title_buf.0, held_init.0, BYTES);
                std::ptr::copy_nonoverlapping(title_buf.0, now_buf.0, BYTES);
                // Mutate 41% of pages (1461 pages): ~30% of 32B blocks per changed page,
                // with mixed 1..8 dwords changed per block (matches 1.4 MB blocks / 1.14 MB dwords).
                let mut seed = 0x1234_5678u32;
                let mut next = || {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    seed
                };
                for p in 0..PAGES_TOTAL {
                    if p * 100 % 243 >= 100 {
                        continue; // ~59% unchanged pages
                    }
                    let base = p * 4096;
                    // ~30 blocks per changed page (1461 * 30 * 32B ~= 1.40 MB)
                    for b in (0..128).step_by(4) {
                        let mask = match b % 16 {
                            0 => 0x01u8, // 1 dword
                            4 => 0x03u8, // 2 dwords
                            8 => 0x0Fu8, // 4 dwords
                            _ => 0xFFu8, // all 8 dwords
                        };
                        for d in 0..8 {
                            if (mask >> d) & 1 != 0 {
                                let off = base + b * 32 + d * 4;
                                let v = next();
                                std::ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(), now_buf.0.add(off), 4);
                            }
                        }
                    }
                }
            }
            let held_buf = Pages::new(BYTES);
            let run_merge = |fast: bool, threads: usize| -> (f64, u64, u64) {
                let mut best_ms = f64::MAX;
                let mut total_blocks = 0u64;
                let mut total_dwords = 0u64;
                for _ in 0..7 {
                    // SAFETY: reset held and title before each iteration.
                    unsafe {
                        std::ptr::copy_nonoverlapping(held_init.0, held_buf.0, BYTES);
                        std::ptr::copy_nonoverlapping(held_init.0, title_buf.0, BYTES);
                    }
                    let t0 = std::time::Instant::now();
                    let blk = std::sync::atomic::AtomicU64::new(0);
                    let dw = std::sync::atomic::AtomicU64::new(0);
                    let t_addr = title_buf.0 as usize;
                    let n_addr = now_buf.0 as usize;
                    let h_addr = held_buf.0 as usize;
                    let per = PAGES_TOTAL.div_ceil(threads);
                    std::thread::scope(|s| {
                        for tid in 0..threads {
                            let lo_p = tid * per;
                            let hi_p = (lo_p + per).min(PAGES_TOTAL);
                            let blk = &blk;
                            let dw = &dw;
                            s.spawn(move || {
                                let _g = TestFastCopies::set(fast);
                                let (mut lb, mut ld) = (0u64, 0u64);
                                for p in lo_p..hi_p {
                                    let off = p * 4096;
                                    // SAFETY: disjoint pages per thread.
                                    let m = unsafe {
                                        merge(
                                            (t_addr + off) as *mut u8,
                                            (n_addr + off) as *const u8,
                                            (h_addr + off) as *mut u8,
                                            4096,
                                            false,
                                            false,
                                        )
                                    };
                                    lb += m.new;
                                    ld += m.dwords;
                                }
                                blk.fetch_add(lb, std::sync::atomic::Ordering::Relaxed);
                                dw.fetch_add(ld, std::sync::atomic::Ordering::Relaxed);
                            });
                        }
                    });
                    best_ms = best_ms.min(t0.elapsed().as_secs_f64() * 1e3);
                    total_blocks = blk.into_inner();
                    total_dwords = dw.into_inner();
                }
                (best_ms, total_blocks, total_dwords)
            };
            let (m1_off, b_off, d_off) = run_merge(false, 1);
            let (m1_on, b_on, d_on) = run_merge(true, 1);
            assert_eq!((b_off, d_off), (b_on, d_on));
            let (m6_off, _, _) = run_merge(false, 6);
            let (m6_on, _, _) = run_merge(true, 6);
            println!(
                "[merge 14.0 MB (blocks={b_off}, dwords={d_off})] 1T: OFF {m1_off:.3} ms -> ON {m1_on:.3} ms ({:.2}x); 6T: OFF {m6_off:.3} ms -> ON {m6_on:.3} ms ({:.2}x)",
                m1_off / m1_on,
                m6_off / m6_on,
            );
        }

        // 2. Real D3D12 upload_buffer (WC) vs shared_buffer (WB) copies:
        //    (a) 22 MB in 999 runs: copy_nonoverlapping vs copy_to_wc_stream (1T & 6T)
        //    (b) 470k scatter words across 108k ranges: direct WC writes vs buffered scatter
        //    (c) small safecopy::copy (rep movsb vs AVX2 fast) into WC and WB
        if let Some(host) = host {
            const SRC_LEN: usize = 64 << 20;
            const DST_LEN: usize = 32 << 20;
            let (_sb, wb_src) = host.shared_buffer(SRC_LEN as u64).expect("shared src");
            let (_ub, wc_dst) = host.upload_buffer(DST_LEN as u64).expect("upload wc dst");
            // SAFETY: fill source.
            unsafe { std::ptr::write_bytes(wb_src, 0x5A, SRC_LEN) };

            // (a) 22 MB in 999 runs WB -> WC
            let mut moves = Vec::with_capacity(999);
            let mut dst_off = 0usize;
            for i in 0..999usize {
                let len = if i % 10 == 0 { 128 << 10 } else { 10 << 10 };
                let src_off = (i * 53_248) % (SRC_LEN - len);
                moves.push((wb_src as usize + src_off, wc_dst as usize + dst_off, len));
                dst_off = (dst_off + len).next_multiple_of(16);
            }
            let total_mb = moves.iter().map(|m| m.2).sum::<usize>() as f64 / 1e6;
            for threads in [1usize, 6] {
                let time_moves = |stream: bool| -> f64 {
                    let mut best = f64::MAX;
                    for _ in 0..7 {
                        let t0 = std::time::Instant::now();
                        let per = moves.len().div_ceil(threads);
                        std::thread::scope(|s| {
                            for tid in 0..threads {
                                let slice = &moves[tid * per..((tid + 1) * per).min(moves.len())];
                                s.spawn(move || {
                                    for &(from, to, len) in slice {
                                        // SAFETY: disjoint valid ranges.
                                        unsafe {
                                            if stream {
                                                copy_to_wc_stream(to as *mut u8, from as *const u8, len);
                                            } else {
                                                std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len);
                                            }
                                        }
                                    }
                                    if stream {
                                        stream_fence();
                                    }
                                });
                            }
                        });
                        best = best.min(t0.elapsed().as_secs_f64() * 1e3);
                    }
                    best
                };
                let t_std = time_moves(false);
                let t_nt = time_moves(true);
                println!(
                    "[send moves {total_mb:.1} MB (999 runs) WB->WC {threads}T] copy_nonoverlapping {t_std:.3} ms ({:.1} GB/s) vs vmovntdq {t_nt:.3} ms ({:.1} GB/s)",
                    total_mb / t_std,
                    total_mb / t_nt,
                );
            }

            // (b) 108,000 short ranges (~470,000 scatter words) WB -> WC
            let mut ranges = Vec::with_capacity(108_000);
            let mut off = 0usize;
            for i in 0..108_000usize {
                let words = match i % 5 {
                    0 => 1,
                    1 => 2,
                    2 => 4,
                    3 => 8,
                    _ => 7,
                };
                let len = words * 4;
                if off + len > SRC_LEN {
                    off = (i * 16) % (SRC_LEN - 256);
                }
                ranges.push((off, off + len));
                off += len + 16;
            }
            let total_words: usize = ranges.iter().map(|&(a, b)| (b - a) / 4).sum();
            let scatter_direct = |to_base: usize| {
                let mut to = to_base as *mut [u32; 2];
                for &(a, b) in &ranges {
                    for o in (a..b).step_by(4) {
                        unsafe {
                            let w = ((wb_src as usize + o) as *const u32).read_unaligned();
                            to.write([o as u32, w]);
                            to = to.add(1);
                        }
                    }
                }
            };
            let scatter_buf = |to_base: usize, stream: bool| {
                #[repr(C, align(32))]
                struct Stage([u64; 64]);
                let mut stage = Stage([0u64; 64]);
                let mut count = 0usize;
                let mut dst = to_base as *mut u8;
                let flush = |dst: &mut *mut u8, buf: &[u64], n: usize| {
                    if n == 0 { return; }
                    let bytes = n * 8;
                    unsafe {
                        if stream && bytes >= 256 {
                            copy_to_wc_stream(*dst, buf.as_ptr().cast(), bytes);
                        } else {
                            std::ptr::copy_nonoverlapping(buf.as_ptr().cast::<u8>(), *dst, bytes);
                        }
                        *dst = (*dst).add(bytes);
                    }
                };
                for &(a, b) in &ranges {
                    let mut o = a;
                    while o + 16 <= b {
                        if count + 4 > 64 { flush(&mut dst, &stage.0, count); count = 0; }
                        unsafe {
                            let p = (wb_src as usize + o) as *const u32;
                            *stage.0.get_unchecked_mut(count) = u64::from(o as u32) | (u64::from(p.read_unaligned()) << 32);
                            *stage.0.get_unchecked_mut(count + 1) = u64::from((o + 4) as u32) | (u64::from(p.add(1).read_unaligned()) << 32);
                            *stage.0.get_unchecked_mut(count + 2) = u64::from((o + 8) as u32) | (u64::from(p.add(2).read_unaligned()) << 32);
                            *stage.0.get_unchecked_mut(count + 3) = u64::from((o + 12) as u32) | (u64::from(p.add(3).read_unaligned()) << 32);
                        }
                        count += 4;
                        o += 16;
                    }
                    while o < b {
                        if count == 64 { flush(&mut dst, &stage.0, count); count = 0; }
                        unsafe {
                            let w = ((wb_src as usize + o) as *const u32).read_unaligned();
                            *stage.0.get_unchecked_mut(count) = u64::from(o as u32) | (u64::from(w) << 32);
                        }
                        count += 1;
                        o += 4;
                    }
                }
                flush(&mut dst, &stage.0, count);
                if stream { stream_fence(); }
            };
            let mut best_dir = f64::MAX;
            let mut best_buf_std = f64::MAX;
            let mut best_buf_nt = f64::MAX;
            for _ in 0..7 {
                let t0 = std::time::Instant::now();
                scatter_direct(wc_dst as usize);
                best_dir = best_dir.min(t0.elapsed().as_secs_f64() * 1e3);
                let t0 = std::time::Instant::now();
                scatter_buf(wc_dst as usize, false);
                best_buf_std = best_buf_std.min(t0.elapsed().as_secs_f64() * 1e3);
                let t0 = std::time::Instant::now();
                scatter_buf(wc_dst as usize, true);
                best_buf_nt = best_buf_nt.min(t0.elapsed().as_secs_f64() * 1e3);
            }
            println!(
                "[scatter {total_words} words (108k ranges) WB->WC 1T] direct {best_dir:.3} ms vs buffered(memcpy) {best_buf_std:.3} ms ({:.2}x) vs buffered(nt) {best_buf_nt:.3} ms ({:.2}x)",
                best_dir / best_buf_std,
                best_dir / best_buf_nt,
            );

            // (c) safecopy::copy (rep movsb vs AVX2 fast) for small copies into WC upload_buffer & WB shared_buffer
            let (_sb2, wb_dst) = host.shared_buffer(DST_LEN as u64).expect("shared dst");
            for (label, dst_ptr) in [("WC upload", wc_dst), ("WB shared", wb_dst)] {
                for piece in [64usize, 256, 512, 1024, 4096, 65_536] {
                    let count = (DST_LEN / piece).min(8192);
                    let at = |i: usize| (i * 7919 % (DST_LEN / piece)) * piece;
                    let run_c = |fast: bool| -> (f64, f64) {
                        let _g = TestFastCopies::set(fast);
                        let mut best = f64::MAX;
                        for _ in 0..5 {
                            let t0 = std::time::Instant::now();
                            for i in 0..count {
                                let o = at(i);
                                assert!(unsafe { copy(dst_ptr.add(o), wb_src.add(o), piece) });
                            }
                            best = best.min(t0.elapsed().as_secs_f64());
                        }
                        (best * 1e6 / count as f64, count as f64 * piece as f64 / best / 1e9)
                    };
                    let (us_off, gbs_off) = run_c(false);
                    let (us_on, gbs_on) = run_c(true);
                    println!(
                        "[safecopy {piece:>5}B -> {label}] rep movsb {us_off:.3} us ({gbs_off:.1} GB/s) vs fast {us_on:.3} us ({gbs_on:.1} GB/s, {:.2}x)",
                        us_off / us_on,
                    );
                }
            }
        }
    }

    #[test]
    fn wc_stream_fast_unset_defaults_off() {
        assert!(!wc_stream_fast(), "VICTORY_WC_STREAM_FAST must default to OFF when unset");
        {
            let _on = TestWcStreamFast::on();
            assert!(wc_stream_fast());
            {
                let _off = TestWcStreamFast::off();
                assert!(!wc_stream_fast());
            }
            assert!(wc_stream_fast());
        }
        assert!(!wc_stream_fast(), "TestWcStreamFast drop must restore OFF");
    }

    #[test]
    fn wc_stream_fast_copy_all_alignments_and_sizes() {
        use windows_sys::Win32::System::Memory::PAGE_WRITECOMBINE;
        assert!(on());
        let src_pages = Pages::new((1 << 20) + 256);
        let dst_pages = Pages::new((1 << 20) + 256);
        src_pages.fill();

        // Exhaustive 0..32 misalignments on BOTH dst and src across small, boundary, and medium sizes.
        let small_med_sizes = [0usize, 1, 3, 7, 15, 31, 32, 33, 63, 64, 4095, 4096, 4097];
        for &len in &small_med_sizes {
            for da in 0..32usize {
                for sa in [0usize, 1, 3, 7, 15, 16, 17, 31] {
                    // 1. copy_to_wc_stream_v2
                    // SAFETY: inside `src_pages` and `dst_pages`.
                    unsafe {
                        std::ptr::write_bytes(dst_pages.0, 0xA5, len + da + 64);
                        let used_nt = copy_to_wc_stream_v2(dst_pages.0.add(da), src_pages.0.add(sa), len);
                        if used_nt {
                            stream_fence();
                        }
                        if avx2() {
                            assert_eq!(used_nt, len >= WC_STREAM_THRESHOLD, "used_nt flag len={len} da={da} sa={sa}");
                        }
                        let to = std::slice::from_raw_parts(dst_pages.0, len + da + 64);
                        let from = std::slice::from_raw_parts(src_pages.0, len + sa + 64);
                        assert_eq!(&to[da..da + len], &from[sa..sa + len], "wc_v2 len={len} da={da} sa={sa}");
                        assert!(to[..da].iter().all(|&b| b == 0xA5), "wc_v2 prefix clobber len={len} da={da}");
                        assert!(to[da + len..da + len + 64].iter().all(|&b| b == 0xA5), "wc_v2 suffix clobber len={len} da={da}");
                    }
                    // 2. copy_wc (fault-safe WC copy)
                    // SAFETY: inside `src_pages` and `dst_pages`.
                    unsafe {
                        std::ptr::write_bytes(dst_pages.0, 0x5A, len + da + 64);
                        let res = copy_wc(dst_pages.0.add(da), src_pages.0.add(sa), len);
                        let used_nt = res.expect("copy_wc must succeed on valid pages");
                        if used_nt {
                            stream_fence();
                        }
                        let to = std::slice::from_raw_parts(dst_pages.0, len + da + 64);
                        let from = std::slice::from_raw_parts(src_pages.0, len + sa + 64);
                        assert_eq!(&to[da..da + len], &from[sa..sa + len], "copy_wc len={len} da={da} sa={sa}");
                        assert!(to[..da].iter().all(|&b| b == 0x5A));
                        assert!(to[da + len..da + len + 64].iter().all(|&b| b == 0x5A));
                    }
                    // 3. safecopy::copy with VICTORY_WC_STREAM_FAST=1 (victory_safe_copy_avx2)
                    {
                        let _g = TestWcStreamFast::on();
                        // SAFETY: inside `src_pages` and `dst_pages`.
                        unsafe {
                            std::ptr::write_bytes(dst_pages.0, 0xC3, len + da + 64);
                            assert!(copy(dst_pages.0.add(da), src_pages.0.add(sa), len));
                            let to = std::slice::from_raw_parts(dst_pages.0, len + da + 64);
                            let from = std::slice::from_raw_parts(src_pages.0, len + sa + 64);
                            assert_eq!(&to[da..da + len], &from[sa..sa + len], "copy_avx2 len={len} da={da} sa={sa}");
                            assert!(to[..da].iter().all(|&b| b == 0xC3));
                            assert!(to[da + len..da + len + 64].iter().all(|&b| b == 0xC3));
                        }
                    }
                }
            }
        }

        // Large sizes (64 KiB and 1 MiB) across all 0..32 destination and source misalignments.
        for &len in &[65_536usize, 1_048_576usize] {
            for off in 0..32usize {
                let (da, sa) = (off, (off * 7 + 3) & 31);
                // SAFETY: inside `src_pages` and `dst_pages` (1 MiB + 256 bytes).
                unsafe {
                    std::ptr::write_bytes(dst_pages.0, 0xEE, 64);
                    std::ptr::write_bytes(dst_pages.0.add(da + len), 0xEE, 64);
                    let used_nt = copy_to_wc_stream_v2(dst_pages.0.add(da), src_pages.0.add(sa), len);
                    if used_nt {
                        stream_fence();
                    }
                    let to = std::slice::from_raw_parts(dst_pages.0, da + len + 64);
                    let from = std::slice::from_raw_parts(src_pages.0, sa + len + 64);
                    assert_eq!(&to[da..da + len], &from[sa..sa + len], "large wc_v2 len={len} da={da} sa={sa}");
                    assert!(to[..da].iter().all(|&b| b == 0xEE));
                    assert!(to[da + len..da + len + 64].iter().all(|&b| b == 0xEE));
                }
            }
        }

        // Streaming readback `copy_from_wc_stream` (`vmovntdqa`) across ALL 0..32 src/dst alignments
        // from real `PAGE_WRITECOMBINE` memory (falling back to WB only if OS refuses WC alloc).
        let wc_len = 131_072 + 256;
        // SAFETY: VirtualAlloc with PAGE_WRITECOMBINE.
        let wc_raw = unsafe {
            VirtualAlloc(std::ptr::null(), wc_len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE | PAGE_WRITECOMBINE)
        } as *mut u8;
        let wc_src = if wc_raw.is_null() { src_pages.0 } else { wc_raw };
        if !wc_raw.is_null() {
            // SAFETY: populate WC source buffer.
            unsafe {
                copy_to_wc_stream_v2(wc_raw, src_pages.0, wc_len);
                stream_fence();
            }
        }
        for &len in &[0usize, 1, 3, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 4095, 4096, 4097, 65_536] {
            for sa in 0..32usize {
                let da = (sa * 5 + 1) & 31;
                // SAFETY: inside `wc_src` and `dst_pages`.
                unsafe {
                    std::ptr::write_bytes(dst_pages.0, 0x3C, len + da + 64);
                    copy_from_wc_stream(dst_pages.0.add(da), wc_src.add(sa), len);
                    let to = std::slice::from_raw_parts(dst_pages.0, len + da + 64);
                    let expect = std::slice::from_raw_parts(src_pages.0, len + sa + 64);
                    assert_eq!(&to[da..da + len], &expect[sa..sa + len], "from_wc len={len} sa={sa} da={da}");
                    assert!(to[..da].iter().all(|&b| b == 0x3C));
                    assert!(to[da + len..da + len + 64].iter().all(|&b| b == 0x3C));
                }
            }
        }
        if !wc_raw.is_null() {
            // SAFETY: our VirtualAlloc.
            unsafe { VirtualFree(wc_raw.cast(), 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn wc_stream_fast_seh_guard_page_faults() {
        assert!(on());
        let (a, b) = (Pages::new(4 << 12), Pages::new(4 << 12));
        a.fill();
        let mut old = 0u32;
        // Guard page 1 (offset 4096..8192) as PAGE_NOACCESS; pages 0, 2, 3 remain readable.
        // SAFETY: page 1 of our 4-page allocation.
        unsafe { VirtualProtect(a.0.add(4096).cast(), 4096, PAGE_NOACCESS, &mut old) };

        // 1. Reading right up to the EXACT last valid byte before the guard page MUST succeed (zero over-read!).
        for &len in &[1usize, 2, 3, 4, 7, 8, 15, 16, 31, 32, 33, 63, 64, 127, 128, 255, 4095, 4096] {
            let src_off = 4096 - len;
            for da in [0usize, 1, 7, 16, 31, 63] {
                // SAFETY: `a[src_off..4096]` is committed RW; `b[da..da+len]` is committed RW.
                unsafe {
                    let res = copy_wc(b.0.add(da), a.0.add(src_off), len);
                    assert!(res.is_some(), "copy_wc over-read into guard page at len={len} da={da}");
                    if res == Some(true) {
                        stream_fence();
                    }
                    let _g = TestWcStreamFast::on();
                    assert!(copy(b.0.add(da), a.0.add(src_off), len), "copy_avx2 over-read at len={len} da={da}");
                }
            }
        }

        // 2. Crossing into PAGE_NOACCESS MUST fail cleanly (return None / false) across tiny, temporal AVX2, and >=4KiB NT paths!
        for &(src_off, len) in &[
            (4095usize, 2usize),
            (4094, 4),
            (4092, 8),
            (4088, 16),
            (4080, 32),
            (4064, 64),
            (4032, 128),
            (3900, 256),
            (0, 4097),
            (0, 8192),
            (3, 8192),
            (63, 8192),
            (4096, 1),
            (4096, 4096),
        ] {
            for da in [0usize, 3, 31, 63] {
                // SAFETY: intentionally crosses into PAGE_NOACCESS; VEH catches via `failing_exit`.
                unsafe {
                    assert!(copy_wc(b.0.add(da), a.0.add(src_off), len).is_none(), "copy_wc missed fault off={src_off} len={len} da={da}");
                    let _g = TestWcStreamFast::on();
                    assert!(!copy(b.0.add(da), a.0.add(src_off), len), "copy_avx2 missed fault off={src_off} len={len} da={da}");
                }
            }
        }

        // 3. `copy_batch_wc` with mixed valid + faulting + valid ranges.
        let mut faults = Vec::new();
        // SAFETY: valid `b` destinations, middle range hits PAGE_NOACCESS page 1.
        unsafe {
            std::ptr::write_bytes(b.0, 0x77, b.1);
            let ranges = [
                (b.0 as usize, a.0 as usize, 4096),
                (b.0.add(4096) as usize, a.0.add(4096) as usize, 4096),
                (b.0.add(8192) as usize, a.0.add(8192) as usize, 4096),
                (b.0.add(12288) as usize, a.0.add(12288) as usize, 256),
            ];
            copy_batch_wc(&ranges, |dst, src, len| {
                faults.push((dst as usize, src as usize, len));
            });
            assert_eq!(faults, vec![(b.0.add(4096) as usize, a.0.add(4096) as usize, 4096)]);
            assert_eq!(std::slice::from_raw_parts(b.0, 4096), std::slice::from_raw_parts(a.0, 4096));
            assert_eq!(std::slice::from_raw_parts(b.0.add(8192), 4096), std::slice::from_raw_parts(a.0.add(8192), 4096));
            assert_eq!(std::slice::from_raw_parts(b.0.add(12288), 256), std::slice::from_raw_parts(a.0.add(12288), 256));
        }

        // 4. Read-only destination faults cleanly too (both <4 KiB and >=4 KiB NT path).
        // SAFETY: restore `a` page 1, mark `b` page 1 read-only.
        unsafe {
            VirtualProtect(a.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old);
            VirtualProtect(b.0.add(4096).cast(), 4096, PAGE_READONLY, &mut old);
            assert!(copy_wc(b.0.add(4096), a.0, 64).is_none());
            assert!(copy_wc(b.0, a.0, 8192).is_none());
            {
                let _g = TestWcStreamFast::on();
                assert!(!copy(b.0.add(4096), a.0, 64));
                assert!(!copy(b.0, a.0, 8192));
            }
            VirtualProtect(b.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old);
            VirtualProtect(a.0.add(4096).cast(), 4096, PAGE_NOACCESS, &mut old);
        }

        // 5. Multi-threaded concurrent fault stress across 4 threads.
        let src_bad = a.0.wrapping_add(4096) as usize;
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(move || {
                    let mut dst = vec![0u8; 8192];
                    let _g = TestWcStreamFast::on();
                    for _ in 0..200 {
                        // SAFETY: `src_bad` is PAGE_NOACCESS, caught cleanly by VEH.
                        unsafe {
                            assert!(copy_wc(dst.as_mut_ptr(), src_bad as *const u8, 64).is_none());
                            assert!(copy_wc(dst.as_mut_ptr(), src_bad as *const u8, 4096).is_none());
                            assert!(!copy(dst.as_mut_ptr(), src_bad as *const u8, 64));
                            assert!(!copy(dst.as_mut_ptr(), src_bad as *const u8, 4096));
                        }
                    }
                });
            }
        });
        // SAFETY: restore before Drop.
        unsafe { VirtualProtect(a.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old) };
    }

    #[test]
    fn wc_stream_fast_scatter_pairs_bit_exact() {
        let src: Vec<u8> = (0usize..65_536).map(|i| (i.wrapping_mul(53).wrapping_add(19)) as u8).collect();
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut off = 0usize;
        for words in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 31, 32, 63, 64, 65, 128] {
            let len = words * 4;
            ranges.push((off, off + len));
            off += len + 4;
        }
        // Add an unaligned short range (must be skipped when all_short == false).
        ranges.push((off + 1, off + 9));

        for all_short in [false, true] {
            let active: Vec<(usize, usize)> = if all_short {
                ranges.iter().copied().filter(|&(a, b)| b - a <= 256 && a.is_multiple_of(4) && (b - a).is_multiple_of(4)).collect()
            } else {
                ranges.clone()
            };
            let words: usize = active
                .iter()
                .filter(|&&(a, b)| b - a <= 256 && a.is_multiple_of(4) && (b - a).is_multiple_of(4))
                .map(|&(a, b)| (b - a) / 4)
                .sum();
            let mut ref_out = vec![[0u32; 2]; words];
            let mut idx = 0usize;
            for &(a, b) in &active {
                let len = b - a;
                if !(len <= 256 && a.is_multiple_of(4) && len.is_multiple_of(4)) {
                    continue;
                }
                for o in (a..b).step_by(4) {
                    let w = u32::from_le_bytes(src[o..o + 4].try_into().unwrap());
                    ref_out[idx] = [o as u32, w];
                    idx += 1;
                }
            }
            assert_eq!(idx, words);

            let mut avx_out = vec![[0u32; 2]; words];
            #[cfg(target_arch = "x86_64")]
            if avx2() {
                // SAFETY: AVX2 checked; `src` covers all offsets and `avx_out` has exact room.
                unsafe { scatter_pairs_wc_avx2(src.as_ptr() as usize, &active, all_short, avx_out.as_mut_ptr() as usize) };
                assert_eq!(avx_out, ref_out, "scatter_pairs_wc_avx2 mismatch all_short={all_short}");
            }
        }
    }

    #[test]
    fn wc_stream_fast_differ_and_merge_parity() {
        assert!(on());
        // 1. Exhaustive `first_diff_byte` & `differ_first_fast` parity across sizes & alignments.
        for &len in &[0usize, 1, 3, 7, 15, 31, 32, 33, 63, 64, 127, 128, 129, 255, 256, 513, 4095, 4096, 4097] {
            let mut a = vec![0x42u8; len + 32];
            let mut b = vec![0x42u8; len + 32];
            for (i, byte) in a.iter_mut().enumerate() {
                *byte = (i.wrapping_mul(29).wrapping_add(3)) as u8;
            }
            b.copy_from_slice(&a);
            for off in [0usize, 1, 7, 16, 31] {
                // SAFETY: valid slices of length `len` at `off`.
                unsafe {
                    assert_eq!(first_diff_byte(a.as_ptr().add(off), b.as_ptr().add(off), len), None);
                    assert_eq!(differ_first_fast(a.as_ptr().add(off), b.as_ptr().add(off), len), None);
                }
                let step = if len > 300 { 19 } else { 1 };
                for at in (0..len).step_by(step) {
                    b[off + at] ^= 0x81;
                    // SAFETY: valid slices.
                    unsafe {
                        let got_byte = first_diff_byte(a.as_ptr().add(off), b.as_ptr().add(off), len);
                        let got_blk = differ_first_fast(a.as_ptr().add(off), b.as_ptr().add(off), len);
                        let ref_blk = differ_first(a.as_ptr().add(off), b.as_ptr().add(off), len);
                        assert_eq!(got_byte, Some(at), "first_diff_byte len={len} off={off} at={at}");
                        assert_eq!(got_blk, Some(at & !31), "differ_first_fast len={len} off={off} at={at}");
                        assert_eq!(got_blk, ref_blk, "differ_first parity len={len} off={off} at={at}");
                    }
                    b[off + at] = a[off + at];
                }
            }
        }

        // 2. Randomized merge parity (`VICTORY_WC_STREAM_FAST=1` vs baseline OFF) across 2,000 rounds.
        let pages_off = Pages::new(1 << 12);
        let pages_on = Pages::new(1 << 12);
        let mut seed = 0xCAFE_BABEu32;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for round in 0..2000u32 {
            let at = random() as usize % 96;
            let len = random() as usize % 640;
            let (from, to) = (at, (at + len).min(4096));
            let n = to - from;
            let base: Vec<u8> = (0..4096).map(|_| random() as u8).collect();
            let was: Vec<u8> = base[from..to].to_vec();
            let (mut held_off, mut held_on) = (was.clone(), was.clone());
            let mut now = was.clone();
            let mut title_init = base.clone();
            let mode_pat = round % 5;
            if mode_pat != 0 {
                let stride = match mode_pat {
                    1 => 1,
                    2 => 7,
                    3 => 37,
                    _ => 113,
                };
                for i in (0..n).step_by(stride) {
                    if random() % 3 != 0 {
                        now[i] ^= (random() as u8) | 1;
                    }
                }
            }
            for i in (0..n).step_by(19) {
                if random() % 2 == 0 {
                    title_init[from + i] ^= 0x3C;
                }
            }
            // SAFETY: inside our allocations.
            unsafe {
                std::ptr::copy_nonoverlapping(title_init.as_ptr(), pages_off.0, 4096);
                std::ptr::copy_nonoverlapping(title_init.as_ptr(), pages_on.0, 4096);
                let res_off = {
                    let _g = TestWcStreamFast::off();
                    merge(pages_off.0.add(from), now.as_ptr(), held_off.as_mut_ptr(), n, false, false)
                };
                let res_on = {
                    let _g = TestWcStreamFast::on();
                    merge(pages_on.0.add(from), now.as_ptr(), held_on.as_mut_ptr(), n, false, false)
                };
                assert_eq!(res_on, res_off, "merge round {round} at={from} n={n}");
                assert_eq!(held_on, held_off, "merge held round {round}");
                assert_eq!(
                    std::slice::from_raw_parts(pages_on.0, 4096),
                    std::slice::from_raw_parts(pages_off.0, 4096),
                    "merge title round {round}"
                );
            }
        }

        // 3. Fault parity for `victory_safe_merge_stream` on PAGE_NOACCESS / PAGE_READONLY.
        let fpages = Pages::new(2 << 12);
        let mut old = 0u32;
        for (missing, take) in [(true, false), (true, true), (false, false), (false, true)] {
            for (at, len) in [(0usize, 4096usize), (32, 256), (4, 64), (7, 1), (40, 100)] {
                let was = vec![1u8; len];
                let mut now = was.clone();
                now[len - 1] = 9;
                let (mut held_off, mut held_on) = (was.clone(), was.clone());
                // SAFETY: our allocation.
                let (done_off, done_on) = unsafe {
                    if missing {
                        VirtualProtect(fpages.0.cast(), 4096, PAGE_NOACCESS, &mut old);
                    } else {
                        VirtualProtect(fpages.0.cast(), 4096, PAGE_READONLY, &mut old);
                    }
                    let done_off = {
                        let _g = TestWcStreamFast::off();
                        merge(fpages.0.add(at), now.as_ptr(), held_off.as_mut_ptr(), len, take, false)
                    };
                    let done_on = {
                        let _g = TestWcStreamFast::on();
                        merge(fpages.0.add(at), now.as_ptr(), held_on.as_mut_ptr(), len, take, false)
                    };
                    VirtualProtect(fpages.0.cast(), 4096, PAGE_READWRITE, &mut old);
                    (done_off, done_on)
                };
                assert_eq!(done_on, done_off, "merge fault {missing} {take} {at} {len}");
                assert_eq!(held_on, held_off, "merge fault held {missing} {take} {at} {len}");
                assert!(!done_on.there);
            }
        }
    }

    #[test]
    fn wc_stream_fast_batch_wc_host_integration() {
        assert!(on());
        let src = Pages::new(3 << 12);
        let dst_ref = Pages::new(3 << 12);
        let dst_wc = Pages::new(3 << 12);
        src.fill();
        let mut old = 0u32;
        // Make middle page PAGE_NOACCESS so fallback `read_pieces` zeros the hole bit-identically.
        // SAFETY: our allocations.
        unsafe {
            VirtualProtect(src.0.add(4096).cast(), 4096, PAGE_NOACCESS, &mut old);
            std::ptr::write_bytes(dst_ref.0, 0xCC, dst_ref.1);
            std::ptr::write_bytes(dst_wc.0, 0xCC, dst_wc.1);
            crate::host::copy_mapped(dst_ref.0, src.0, 3 << 12, false);
            crate::host::copy_mapped_wc_batch(&[(dst_wc.0 as usize, src.0 as usize, 3 << 12)]);
            assert_eq!(
                std::slice::from_raw_parts(dst_wc.0, 3 << 12),
                std::slice::from_raw_parts(dst_ref.0, 3 << 12),
                "copy_mapped_wc_batch with guard hole must match copy_mapped bit-for-bit"
            );
            VirtualProtect(src.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old);
        }
    }

    /// Release throughput microbenchmark (`--release --nocapture wc_stream_fast_throughput_bench`):
    /// measures real `PAGE_WRITECOMBINE` uploads (100k small ranges + 22.3 MB large runs + 108k scatter),
    /// `vmovntdqa` WC streaming readback, and 14.0 MB readback compare+merge.
    #[test]
    fn wc_stream_fast_throughput_bench() {
        use windows_sys::Win32::System::Memory::PAGE_WRITECOMBINE;
        assert!(on());
        // Brief pause so sibling unit tests in parallel `cargo test` finish before timing.
        std::thread::sleep(std::time::Duration::from_millis(60));

        const WC_LEN: usize = 32 << 20;
        // SAFETY: real PAGE_WRITECOMBINE memory allocation.
        let wc_ptr = unsafe {
            VirtualAlloc(std::ptr::null(), WC_LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE | PAGE_WRITECOMBINE)
        } as *mut u8;
        let wb_src = Pages::new(WC_LEN);
        wb_src.fill();
        if !wc_ptr.is_null() {
            // 1. 100,000 small fault-safe ranges (64B..256B, avg 160B = 16 MB) WB -> WC
            const N_SMALL: usize = 100_000;
            let mut small_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(N_SMALL);
            let mut total_small_bytes = 0usize;
            for i in 0..N_SMALL {
                let len = [64usize, 128, 192, 256][i & 3];
                let s_off = (i * 256) % (WC_LEN - 256);
                let d_off = (i * 256) % (WC_LEN - 256);
                small_ranges.push((wc_ptr as usize + d_off, wb_src.0 as usize + s_off, len));
                total_small_bytes += len;
            }
            let mut best_old = f64::MAX;
            let mut best_new = f64::MAX;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                {
                    let _off = TestWcStreamFast::off();
                    for &(d, s, l) in &small_ranges {
                        // SAFETY: valid WB src and WC dst.
                        assert!(unsafe { copy(d as *mut u8, s as *const u8, l) });
                    }
                }
                best_old = best_old.min(t0.elapsed().as_secs_f64());

                let t0 = std::time::Instant::now();
                // SAFETY: valid WB src and WC dst; VEH installed by `on()`.
                unsafe { copy_batch_wc(&small_ranges, |_, _, _| panic!("unexpected fault")) };
                best_new = best_new.min(t0.elapsed().as_secs_f64());
            }
            let small_gb = total_small_bytes as f64 / 1e9;
            println!(
                "WC_BENCH 100k_small_WC ({:.1}MB): rep_movsb {:.3}ms ({:.1}ns/call, {:.2}GB/s) -> copy_batch_wc {:.3}ms ({:.1}ns/call, {:.2}GB/s, {:.2}x)",
                total_small_bytes as f64 / 1e6,
                best_old * 1e3, best_old * 1e9 / N_SMALL as f64, small_gb / best_old,
                best_new * 1e3, best_new * 1e9 / N_SMALL as f64, small_gb / best_new,
                best_old / best_new,
            );

            // 2. Large WC upload: 22.3 MB in 999 runs (10..128 KiB) WB -> WC (1T & 6T)
            let mut moves = Vec::with_capacity(999);
            let mut d_off = 0usize;
            for i in 0..999usize {
                let len = if i % 10 == 0 { 128 << 10 } else { 10 << 10 };
                let s_off = (i * 29_696) % (WC_LEN - len);
                moves.push((wb_src.0 as usize + s_off, wc_ptr as usize + d_off, len));
                d_off = (d_off + len).next_multiple_of(16);
            }
            let mb = moves.iter().map(|m| m.2).sum::<usize>() as f64 / 1e6;
            for threads in [1usize, 6] {
                let time_mv = |mode: u8| -> f64 {
                    let mut best = f64::MAX;
                    for _ in 0..5 {
                        let t0 = std::time::Instant::now();
                        let per = moves.len().div_ceil(threads);
                        std::thread::scope(|s| {
                            for tid in 0..threads {
                                let sl = &moves[tid * per..((tid + 1) * per).min(moves.len())];
                                s.spawn(move || {
                                    let mut used_nt = false;
                                    for &(f, t, l) in sl {
                                        // SAFETY: disjoint WC destination slices.
                                        unsafe {
                                            match mode {
                                                0 => std::ptr::copy_nonoverlapping(f as *const u8, t as *mut u8, l),
                                                1 => { copy_to_wc_stream(t as *mut u8, f as *const u8, l); used_nt = true; }
                                                _ => { used_nt |= copy_to_wc_stream_v2(t as *mut u8, f as *const u8, l); }
                                            }
                                        }
                                    }
                                    if used_nt {
                                        stream_fence();
                                    }
                                });
                            }
                        });
                        best = best.min(t0.elapsed().as_secs_f64() * 1e3);
                    }
                    best
                };
                let t_std = time_mv(0);
                let t_v1 = time_mv(1);
                let t_v2 = time_mv(2);
                println!(
                    "WC_BENCH upload_{mb:.1}MB_WC_{threads}T: memcpy {t_std:.3}ms ({:.1}GB/s) | v1 {t_v1:.3}ms ({:.1}GB/s) | v2 {t_v2:.3}ms ({:.1}GB/s, {:.2}x)",
                    mb / t_std, mb / t_v1, mb / t_v2, t_std / t_v2,
                );
            }

            // 3. 108,000 short ranges (~475k words = 3.8 MB pairs) WB -> WC (1T)
            let mut s_ranges = Vec::with_capacity(108_000);
            let mut off = 0usize;
            for i in 0..108_000usize {
                let len = ([1, 2, 4, 8, 7][i % 5]) * 4;
                if off + len > WC_LEN {
                    off = (i * 16) % (WC_LEN - 256);
                }
                s_ranges.push((off, off + len));
                off += len + 16;
            }
            let total_words: usize = s_ranges.iter().map(|&(a, b)| (b - a) / 4).sum();
            let scatter_mb = (total_words * 8) as f64 / 1e6;
            let mut best_sc_old = f64::MAX;
            let mut best_sc_avx = f64::MAX;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                let mut to = wc_ptr as *mut [u32; 2];
                for &(a, b) in &s_ranges {
                    let len = b - a;
                    if !(len <= 256 && a.is_multiple_of(4) && len.is_multiple_of(4)) {
                        continue;
                    }
                    for o in (a..b).step_by(4) {
                        // SAFETY: valid WB src and WC dst.
                        unsafe {
                            let w = ((wb_src.0 as usize + o) as *const u32).read_unaligned();
                            to.write([o as u32, w]);
                            to = to.add(1);
                        }
                    }
                }
                best_sc_old = best_sc_old.min(t0.elapsed().as_secs_f64() * 1e3);

                let t0 = std::time::Instant::now();
                // SAFETY: AVX2 checked; valid WB src and WC dst.
                unsafe { scatter_pairs_wc_avx2(wb_src.0 as usize, &s_ranges, true, wc_ptr as usize) };
                best_sc_avx = best_sc_avx.min(t0.elapsed().as_secs_f64() * 1e3);
            }
            println!(
                "WC_BENCH scatter_108k_{total_words}w_WC_1T: scalar {best_sc_old:.3}ms ({:.1}GB/s) -> avx2 {best_sc_avx:.3}ms ({:.1}GB/s, {:.2}x)",
                scatter_mb / best_sc_old, scatter_mb / best_sc_avx, best_sc_old / best_sc_avx,
            );

            // 4. WC Streaming Readback (4 MiB real PAGE_WRITECOMBINE -> WB)
            const RB_LEN: usize = 4 << 20;
            let wb_dst = Pages::new(RB_LEN);
            // SAFETY: seed WC buffer.
            unsafe {
                copy_to_wc_stream_v2(wc_ptr, wb_src.0, RB_LEN);
                stream_fence();
            }
            let mut best_rb_std = f64::MAX;
            let mut best_rb_nt = f64::MAX;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                // SAFETY: valid WC src and WB dst.
                unsafe { std::ptr::copy_nonoverlapping(wc_ptr, wb_dst.0, RB_LEN) };
                std::hint::black_box(unsafe { *wb_dst.0 });
                best_rb_std = best_rb_std.min(t0.elapsed().as_secs_f64() * 1e3);

                let t0 = std::time::Instant::now();
                // SAFETY: valid WC src and WB dst.
                unsafe { copy_from_wc_stream(wb_dst.0, wc_ptr, RB_LEN) };
                std::hint::black_box(unsafe { *wb_dst.0 });
                best_rb_nt = best_rb_nt.min(t0.elapsed().as_secs_f64() * 1e3);
            }
            let rb_mb = RB_LEN as f64 / 1e6;
            println!(
                "WC_BENCH readback_4MB_WC->WB_1T: memcpy {best_rb_std:.3}ms ({:.2}GB/s) -> vmovntdqa {best_rb_nt:.3}ms ({:.2}GB/s, {:.2}x)",
                rb_mb / best_rb_std, rb_mb / best_rb_nt, best_rb_std / best_rb_nt,
            );

            // SAFETY: our VirtualAlloc.
            unsafe { VirtualFree(wc_ptr.cast(), 0, MEM_RELEASE) };
        }

        // 5. Readback compare (`differ` vs `differ_first_fast`) + `merge` (14.0 MB = 3,556 pages, 59% unchanged, 1T & 6T)
        const PAGES_TOTAL: usize = 3556;
        const BYTES: usize = PAGES_TOTAL * 4096;
        let title_buf = Pages::new(BYTES);
        let now_buf = Pages::new(BYTES);
        let held_init = Pages::new(BYTES);
        let held_buf = Pages::new(BYTES);
        title_buf.fill();
        // SAFETY: valid page allocations.
        unsafe {
            std::ptr::copy_nonoverlapping(title_buf.0, held_init.0, BYTES);
            std::ptr::copy_nonoverlapping(title_buf.0, now_buf.0, BYTES);
            let mut seed = 0x1234_5678u32;
            for p in 0..PAGES_TOTAL {
                if p * 100 % 243 >= 100 {
                    continue;
                }
                let base = p * 4096;
                for b in (0..128).step_by(4) {
                    let mask = match b % 16 {
                        0 => 0x01u8,
                        4 => 0x03u8,
                        8 => 0x0Fu8,
                        _ => 0xFFu8,
                    };
                    for d in 0..8 {
                        if (mask >> d) & 1 != 0 {
                            seed ^= seed << 13;
                            seed ^= seed >> 17;
                            seed ^= seed << 5;
                            std::ptr::copy_nonoverlapping(seed.to_le_bytes().as_ptr(), now_buf.0.add(base + b * 32 + d * 4), 4);
                        }
                    }
                }
            }
        }
        let mut best_df_old = f64::MAX;
        let mut best_df_new = f64::MAX;
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            let mut hits_old = 0usize;
            for p in 0..PAGES_TOTAL {
                // SAFETY: inside `now_buf` and `held_init`.
                if unsafe { differ(now_buf.0.add(p * 4096), held_init.0.add(p * 4096), 4096) } {
                    hits_old += 1;
                }
            }
            best_df_old = best_df_old.min(t0.elapsed().as_secs_f64() * 1e3);

            let t0 = std::time::Instant::now();
            let mut hits_new = 0usize;
            for p in 0..PAGES_TOTAL {
                // SAFETY: inside `now_buf` and `held_init`.
                if unsafe { differ_first_fast(now_buf.0.add(p * 4096), held_init.0.add(p * 4096), 4096) }.is_some() {
                    hits_new += 1;
                }
            }
            best_df_new = best_df_new.min(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(hits_old, hits_new);
        }
        let m_mb = BYTES as f64 / 1e6;
        println!(
            "WC_BENCH differ_14MB_1T: differ {best_df_old:.3}ms ({:.1}GB/s) -> differ_first_fast {best_df_new:.3}ms ({:.1}GB/s, {:.2}x)",
            m_mb / best_df_old, m_mb / best_df_new, best_df_old / best_df_new,
        );

        let run_merge = |wc_on: bool, threads: usize| -> (f64, u64, u64) {
            let mut best = f64::MAX;
            let (mut tb, mut td) = (0, 0);
            for _ in 0..5 {
                // SAFETY: reset buffers.
                unsafe {
                    std::ptr::copy_nonoverlapping(held_init.0, held_buf.0, BYTES);
                    std::ptr::copy_nonoverlapping(held_init.0, title_buf.0, BYTES);
                }
                let t0 = std::time::Instant::now();
                let blk = std::sync::atomic::AtomicU64::new(0);
                let dw = std::sync::atomic::AtomicU64::new(0);
                let (t_a, n_a, h_a) = (title_buf.0 as usize, now_buf.0 as usize, held_buf.0 as usize);
                let per = PAGES_TOTAL.div_ceil(threads);
                std::thread::scope(|s| {
                    for tid in 0..threads {
                        let (lo, hi) = (tid * per, ((tid + 1) * per).min(PAGES_TOTAL));
                        let (blk, dw) = (&blk, &dw);
                        s.spawn(move || {
                            let _g = TestWcStreamFast::set(wc_on);
                            let (mut lb, mut ld) = (0u64, 0u64);
                            for p in lo..hi {
                                let off = p * 4096;
                                // SAFETY: disjoint 4 KiB pages.
                                let m = unsafe { merge((t_a + off) as *mut u8, (n_a + off) as *const u8, (h_a + off) as *mut u8, 4096, false, false) };
                                lb += m.new;
                                ld += m.dwords;
                            }
                            blk.fetch_add(lb, std::sync::atomic::Ordering::Relaxed);
                            dw.fetch_add(ld, std::sync::atomic::Ordering::Relaxed);
                        });
                    }
                });
                best = best.min(t0.elapsed().as_secs_f64() * 1e3);
                tb = blk.into_inner();
                td = dw.into_inner();
            }
            (best, tb, td)
        };
        let (m1_off, b_off, d_off) = run_merge(false, 1);
        let (m1_on, b_on, d_on) = run_merge(true, 1);
        assert_eq!((b_off, d_off), (b_on, d_on));
        let (m6_off, _, _) = run_merge(false, 6);
        let (m6_on, _, _) = run_merge(true, 6);
        println!(
            "WC_BENCH merge_14MB (blk={b_off} dw={d_off}): 1T {m1_off:.3}->{m1_on:.3}ms ({:.2}x), 6T {m6_off:.3}->{m6_on:.3}ms ({:.2}x)",
            m1_off / m1_on, m6_off / m6_on,
        );
    }
}
