//! The DSP's convolution, computed on the CPU.
//!
//! The title hands over each impulse response already in the coprocessor's
//! layout. Read from the responses the retail title passes to `XDspActivate`
//! (every block below checked against its neighbours): blocks of 2048 floats, each
//! the unscaled 2048-point FFT of a 2048-sample window of the response that
//! starts one block (1024 samples) before that block's own 1024 samples
//! (window k covers samples (k-1)*1024 .. (k+1)*1024, zeros before 0). The
//! bins are interleaved re/im, 0 to 1023 in natural order; bin 0's imaginary
//! slot is 0 (the Nyquist bin is not kept). A last block that starts with
//! the word 0xFFFFACE1 holds the hardware's schedule and is not response data.
//!
//! With windows like that, an input block zero-padded to 2048 samples and
//! multiplied with window k gives, in the second half of the inverse FFT,
//! that block's part of the output k blocks later: each output block is the
//! second half of IFFT(sum over k of X[t-k] * H[k]) / 2048. How the hardware
//! scales its result is not known; `dsp::GAIN` makes up for it.

const N: usize = 2048;
const B: usize = 1024;
const M: usize = N / 2; // 1024: half-size complex FFT for real 2048-pt transform
const M_HALF: usize = M / 2;
const TRAILER: u32 = 0xFFFF_ACE1;

/// A complex radix-2 FFT of 2048 points (legacy baseline path).
struct Fft {
    cos: Vec<f32>,
    sin: Vec<f32>,
    rev: Vec<u16>,
}

fn fft() -> &'static Fft {
    static FFT: std::sync::OnceLock<Fft> = std::sync::OnceLock::new();
    FFT.get_or_init(|| {
        let bits = N.trailing_zeros();
        let rev = (0..N).map(|i| (i.reverse_bits() >> (usize::BITS - bits)) as u16).collect();
        let (cos, sin) = (0..N / 2)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / N as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .unzip();
        Fft { cos, sin, rev }
    })
}

/// Fast 1024-point complex FFT + real-2048 pack/unpack tables with contiguous per-stage twiddles
/// and runtime-dispatched AVX2+FMA butterflies (`VICTORY_HLE_FAST=1`).
struct FastFft {
    rev: [u16; M],
    /// Contiguous per-stage twiddles for stages `len = 2, 4, ..., 1024`.
    stage_cos: Vec<f32>,
    stage_sin_fwd: Vec<f32>,
    stage_sin_inv: Vec<f32>,
    stage_off: [usize; 10],
    /// Twiddles `W_N^k = cos(-2*pi*k/N) + i*sin(-2*pi*k/N)` for `k = 0..M_HALF`.
    r_cos: [f32; M_HALF],
    r_sin: [f32; M_HALF],
    #[cfg(target_arch = "x86_64")]
    has_avx2_fma: bool,
}

fn fast_fft() -> &'static FastFft {
    static FAST: std::sync::OnceLock<FastFft> = std::sync::OnceLock::new();
    FAST.get_or_init(|| {
        let bits = M.trailing_zeros();
        let mut rev = [0u16; M];
        for (i, slot) in rev.iter_mut().enumerate() {
            *slot = (i.reverse_bits() >> (usize::BITS - bits)) as u16;
        }
        let mut stage_cos = Vec::with_capacity(M);
        let mut stage_sin_fwd = Vec::with_capacity(M);
        let mut stage_sin_inv = Vec::with_capacity(M);
        let mut stage_off = [0usize; 10];
        for (s, off) in stage_off.iter_mut().enumerate() {
            *off = stage_cos.len();
            let len = 2usize << s;
            let half = len / 2;
            for k in 0..half {
                let a = -2.0 * std::f64::consts::PI * k as f64 / len as f64;
                let (s_val, c_val) = a.sin_cos();
                stage_cos.push(c_val as f32);
                stage_sin_fwd.push(s_val as f32);
                stage_sin_inv.push((-s_val) as f32);
            }
        }
        let mut r_cos = [0f32; M_HALF];
        let mut r_sin = [0f32; M_HALF];
        for k in 0..M_HALF {
            let a = -2.0 * std::f64::consts::PI * k as f64 / N as f64;
            let (s_val, c_val) = a.sin_cos();
            r_cos[k] = c_val as f32;
            r_sin[k] = s_val as f32;
        }
        FastFft {
            rev,
            stage_cos,
            stage_sin_fwd,
            stage_sin_inv,
            stage_off,
            r_cos,
            r_sin,
            #[cfg(target_arch = "x86_64")]
            has_avx2_fma: std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma"),
        }
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fft_stage_avx2(
    re: &mut [f32; M],
    im: &mut [f32; M],
    len: usize,
    w_cos: &[f32],
    w_sin: &[f32],
) {
    use std::arch::x86_64::*;
    let half = len / 2;
    debug_assert!(half >= 8 && half % 8 == 0);
    let mut start = 0;
    while start < M {
        let mut k = 0;
        while k < half {
            // SAFETY: `start + k + half + 8 <= M` and `k + 8 <= half == w_cos.len()`.
            unsafe {
                let wr = _mm256_loadu_ps(w_cos.as_ptr().add(k));
                let wi = _mm256_loadu_ps(w_sin.as_ptr().add(k));
                let ra = _mm256_loadu_ps(re.as_ptr().add(start + k));
                let ia = _mm256_loadu_ps(im.as_ptr().add(start + k));
                let rb = _mm256_loadu_ps(re.as_ptr().add(start + k + half));
                let ib = _mm256_loadu_ps(im.as_ptr().add(start + k + half));
                let br = _mm256_fmsub_ps(rb, wr, _mm256_mul_ps(ib, wi));
                let bi = _mm256_fmadd_ps(rb, wi, _mm256_mul_ps(ib, wr));
                _mm256_storeu_ps(re.as_mut_ptr().add(start + k), _mm256_add_ps(ra, br));
                _mm256_storeu_ps(im.as_mut_ptr().add(start + k), _mm256_add_ps(ia, bi));
                _mm256_storeu_ps(re.as_mut_ptr().add(start + k + half), _mm256_sub_ps(ra, br));
                _mm256_storeu_ps(im.as_mut_ptr().add(start + k + half), _mm256_sub_ps(ia, bi));
            }
            k += 8;
        }
        start += len;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mac_bins_avx2(
    yr: &mut [f32; B],
    yi: &mut [f32; B],
    xr: &[f32],
    xi: &[f32],
    hr: &[f32],
    hi: &[f32],
) {
    use std::arch::x86_64::*;
    debug_assert!(xr.len() == B && xi.len() == B && hr.len() == B && hi.len() == B);
    let mut bin = 0;
    while bin < B {
        // SAFETY: all slices have exact length `B = 1024`, a multiple of 8.
        unsafe {
            let xrv = _mm256_loadu_ps(xr.as_ptr().add(bin));
            let xiv = _mm256_loadu_ps(xi.as_ptr().add(bin));
            let hrv = _mm256_loadu_ps(hr.as_ptr().add(bin));
            let hiv = _mm256_loadu_ps(hi.as_ptr().add(bin));
            let mut yrv = _mm256_loadu_ps(yr.as_ptr().add(bin));
            let mut yiv = _mm256_loadu_ps(yi.as_ptr().add(bin));
            // yr += xr * hr - xi * hi
            yrv = _mm256_fmadd_ps(xrv, hrv, yrv);
            yrv = _mm256_fnmadd_ps(xiv, hiv, yrv);
            // yi += xr * hi + xi * hr
            yiv = _mm256_fmadd_ps(xrv, hiv, yiv);
            yiv = _mm256_fmadd_ps(xiv, hrv, yiv);
            _mm256_storeu_ps(yr.as_mut_ptr().add(bin), yrv);
            _mm256_storeu_ps(yi.as_mut_ptr().add(bin), yiv);
        }
        bin += 8;
    }
}

impl FastFft {
    fn run_1024(&self, re: &mut [f32; M], im: &mut [f32; M], inverse: bool) {
        for i in 0..M {
            let j = self.rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        // Stage 0 (len = 2): twiddle is (1, 0).
        for start in (0..M).step_by(2) {
            let (a, b) = (start, start + 1);
            let (ar, ai, br, bi) = (re[a], im[a], re[b], im[b]);
            re[a] = ar + br;
            im[a] = ai + bi;
            re[b] = ar - br;
            im[b] = ai - bi;
        }
        // Stage 1 (len = 4): twiddles are (1, 0) and (0, +-1).
        if inverse {
            for start in (0..M).step_by(4) {
                let (r0, i0, r2, i2) = (re[start], im[start], re[start + 2], im[start + 2]);
                re[start] = r0 + r2;
                im[start] = i0 + i2;
                re[start + 2] = r0 - r2;
                im[start + 2] = i0 - i2;

                let (r1, i1, r3, i3) = (re[start + 1], im[start + 1], re[start + 3], im[start + 3]);
                // W = +i => br = -i3, bi = r3
                re[start + 1] = r1 - i3;
                im[start + 1] = i1 + r3;
                re[start + 3] = r1 + i3;
                im[start + 3] = i1 - r3;
            }
        } else {
            for start in (0..M).step_by(4) {
                let (r0, i0, r2, i2) = (re[start], im[start], re[start + 2], im[start + 2]);
                re[start] = r0 + r2;
                im[start] = i0 + i2;
                re[start + 2] = r0 - r2;
                im[start + 2] = i0 - i2;

                let (r1, i1, r3, i3) = (re[start + 1], im[start + 1], re[start + 3], im[start + 3]);
                // W = -i => br = i3, bi = -r3
                re[start + 1] = r1 + i3;
                im[start + 1] = i1 - r3;
                re[start + 3] = r1 - i3;
                im[start + 3] = i1 + r3;
            }
        }
        let stage_sin = if inverse {
            &self.stage_sin_inv
        } else {
            &self.stage_sin_fwd
        };
        // Stage 2 (len = 8, half = 4): scalar contiguous twiddles.
        {
            let off = self.stage_off[2];
            let wc = &self.stage_cos[off..off + 4];
            let ws = &stage_sin[off..off + 4];
            for start in (0..M).step_by(8) {
                for k in 0..4 {
                    let (wr, wi) = (wc[k], ws[k]);
                    let (a, b) = (start + k, start + k + 4);
                    let (br, bi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                    re[b] = re[a] - br;
                    im[b] = im[a] - bi;
                    re[a] += br;
                    im[a] += bi;
                }
            }
        }
        // Stages 3..10 (len = 16..=1024, half = 8..=512): AVX2+FMA or scalar contiguous.
        for s in 3..10 {
            let len = 2usize << s;
            let half = len / 2;
            let off = self.stage_off[s];
            let wc = &self.stage_cos[off..off + half];
            let ws = &stage_sin[off..off + half];
            #[cfg(target_arch = "x86_64")]
            if self.has_avx2_fma {
                // SAFETY: `has_avx2_fma` checked via `is_x86_feature_detected!`.
                unsafe { fft_stage_avx2(re, im, len, wc, ws) };
                continue;
            }
            for start in (0..M).step_by(len) {
                for k in 0..half {
                    let (wr, wi) = (wc[k], ws[k]);
                    let (a, b) = (start + k, start + k + half);
                    let (br, bi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                    re[b] = re[a] - br;
                    im[b] = im[a] - bi;
                    re[a] += br;
                    im[a] += bi;
                }
            }
        }
    }

    /// Forward 2048-point real FFT of a zero-padded 1024-sample block, producing bins `0..1024`.
    fn real_forward_2048(
        &self,
        input: &[f32],
        re: &mut [f32; M],
        im: &mut [f32; M],
        out_re: &mut [f32],
        out_im: &mut [f32],
    ) {
        for k in 0..M_HALF {
            let even = input[2 * k];
            let odd = input[2 * k + 1];
            re[k] = if even.is_finite() { even } else { 0.0 };
            im[k] = if odd.is_finite() { odd } else { 0.0 };
        }
        re[M_HALF..].fill(0.0);
        im[M_HALF..].fill(0.0);
        self.run_1024(re, im, false);
        out_re[0] = re[0] + im[0];
        out_im[0] = 0.0;
        out_re[M_HALF] = re[M_HALF];
        out_im[M_HALF] = -im[M_HALF];
        for k in 1..M_HALF {
            let j = M - k;
            let (rk, ik, rj, ij) = (re[k], im[k], re[j], im[j]);
            let er = 0.5 * (rk + rj);
            let ei = 0.5 * (ik - ij);
            let or = 0.5 * (ik + ij);
            let oi = 0.5 * (rj - rk);
            let (wr, wi) = (self.r_cos[k], self.r_sin[k]);
            let tr = or * wr - oi * wi;
            let ti = or * wi + oi * wr;
            out_re[k] = er + tr;
            out_im[k] = ei + ti;
            out_re[j] = er - tr;
            out_im[j] = ti - ei;
        }
    }

    /// Inverse 2048-point real FFT from Hermitian-symmetric lower bins `0..1024` (Nyquist = 0),
    /// writing the second half (`1024..2048`) scaled by `gain / 2048` into `output[0..1024]`.
    fn real_inverse_2048_second_half(
        &self,
        yr: &[f32; B],
        yi: &[f32; B],
        z_re: &mut [f32; M],
        z_im: &mut [f32; M],
        output: &mut [f32],
        gain: f32,
    ) {
        z_re[0] = 0.5 * yr[0];
        z_im[0] = 0.5 * yr[0];
        z_re[M_HALF] = yr[M_HALF];
        z_im[M_HALF] = -yi[M_HALF];
        for k in 1..M_HALF {
            let j = M - k;
            let (rk, ik, rj, ij) = (yr[k], yi[k], yr[j], yi[j]);
            let er = 0.5 * (rk + rj);
            let ei = 0.5 * (ik - ij);
            let dr = 0.5 * (rk - rj);
            let di = 0.5 * (ik + ij);
            let (wr, wi) = (self.r_cos[k], self.r_sin[k]);
            let or = dr * wr + di * wi;
            let oi = di * wr - dr * wi;
            z_re[k] = er - oi;
            z_im[k] = ei + or;
            z_re[j] = er + oi;
            z_im[j] = or - ei;
        }
        self.run_1024(z_re, z_im, true);
        let scale = gain / M as f32;
        for i in 0..M_HALF {
            output[2 * i] = z_re[M_HALF + i] * scale;
            output[2 * i + 1] = z_im[M_HALF + i] * scale;
        }
    }
}

struct FastScratch {
    re: [f32; M],
    im: [f32; M],
    yr: [f32; B],
    yi: [f32; B],
    h_nonzero: Vec<bool>,
    x_nonzero: Vec<bool>,
}

impl Fft {
    /// In place; `inverse` flips the sign of the exponent and does not scale.
    fn run(&self, re: &mut [f32; N], im: &mut [f32; N], inverse: bool) {
        for i in 0..N {
            let j = self.rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sign = if inverse { -1.0 } else { 1.0 };
        let mut len = 2;
        while len <= N {
            let half = len / 2;
            let step = N / len;
            for start in (0..N).step_by(len) {
                for k in 0..half {
                    let (wr, wi) = (self.cos[k * step], sign * self.sin[k * step]);
                    let (a, b) = (start + k, start + k + half);
                    let (br, bi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                    re[b] = re[a] - br;
                    im[b] = im[a] - bi;
                    re[a] += br;
                    im[a] += bi;
                }
            }
            len *= 2;
        }
    }
}

/// One mono convolution stream's state.
pub(super) struct Convolver {
    /// The response's windows: `parts` blocks of 1024 bins, split re/im.
    h_re: Vec<f32>,
    h_im: Vec<f32>,
    parts: usize,
    /// The last `parts` input spectra, a ring; `head` is the newest.
    x_re: Vec<f32>,
    x_im: Vec<f32>,
    head: usize,
    /// Input blocks in a row that were silent: once the ring holds only
    /// silence, the output is silence without any arithmetic.
    quiet: usize,
    /// Opt-in fast real-FFT + AVX2 scratch (`VICTORY_HLE_FAST=1`, `None` when off).
    fast: Option<Box<FastScratch>>,
}

impl Convolver {
    /// `None` when the response is not in the layout described above.
    pub(super) fn new(ir: &[f32]) -> Option<Self> {
        if ir.is_empty() || !ir.len().is_multiple_of(N) {
            return None;
        }
        let mut blocks = ir.len() / N;
        if ir[(blocks - 1) * N].to_bits() == TRAILER {
            blocks -= 1;
        }
        // trailing windows of zeros add nothing
        while blocks > 0 && ir[(blocks - 1) * N..blocks * N].iter().all(|&v| v == 0.0) {
            blocks -= 1;
        }
        let parts = blocks.max(1);
        let mut h_re = vec![0f32; parts * B];
        let mut h_im = vec![0f32; parts * B];
        for k in 0..blocks {
            let block = &ir[k * N..(k + 1) * N];
            for bin in 0..B {
                let (r, i) = (block[2 * bin], block[2 * bin + 1]);
                // a non-finite value is not response data; leave it out
                h_re[k * B + bin] = if r.is_finite() { r } else { 0.0 };
                h_im[k * B + bin] = if i.is_finite() { i } else { 0.0 };
            }
        }
        let fast = crate::fast::enabled().then(|| Self::make_fast_scratch(&h_re, &h_im, parts));
        Some(Self {
            h_re,
            h_im,
            parts,
            x_re: vec![0f32; parts * B],
            x_im: vec![0f32; parts * B],
            head: 0,
            quiet: usize::MAX,
            fast,
        })
    }

    fn make_fast_scratch(h_re: &[f32], h_im: &[f32], parts: usize) -> Box<FastScratch> {
        let mut h_nonzero = vec![false; parts];
        for (k, flag) in h_nonzero.iter_mut().enumerate() {
            let base = k * B;
            *flag = h_re[base..base + B].iter().any(|&v| v != 0.0)
                || h_im[base..base + B].iter().any(|&v| v != 0.0);
        }
        Box::new(FastScratch {
            re: [0.0; M],
            im: [0.0; M],
            yr: [0.0; B],
            yi: [0.0; B],
            h_nonzero,
            x_nonzero: vec![false; parts],
        })
    }

    /// One block: 1024 input samples in, 1024 output samples out, times `gain`.
    pub(super) fn process(&mut self, input: &[f32], output: &mut [f32], gain: f32) {
        if self.fast.is_some() {
            self.process_fast(input, output, gain);
            return;
        }
        self.process_legacy(input, output, gain);
    }

    fn process_fast(&mut self, input: &[f32], output: &mut [f32], gain: f32) {
        let silent = input.iter().all(|&v| v == 0.0 || !v.is_finite());
        self.quiet = if silent { self.quiet.saturating_add(1) } else { 0 };
        self.head = (self.head + 1) % self.parts;
        let slot = self.head * B;
        let fft = fast_fft();
        let scratch = self
            .fast
            .get_or_insert_with(|| Self::make_fast_scratch(&self.h_re, &self.h_im, self.parts));
        if silent {
            if scratch.x_nonzero[self.head] {
                self.x_re[slot..slot + B].fill(0.0);
                self.x_im[slot..slot + B].fill(0.0);
                scratch.x_nonzero[self.head] = false;
            }
            if self.quiet >= self.parts {
                output.fill(0.0);
                return;
            }
        } else {
            fft.real_forward_2048(
                input,
                &mut scratch.re,
                &mut scratch.im,
                &mut self.x_re[slot..slot + B],
                &mut self.x_im[slot..slot + B],
            );
            scratch.x_nonzero[self.head] = true;
        }
        scratch.yr.fill(0.0);
        scratch.yi.fill(0.0);
        let mut any_term = false;
        for k in 0..self.parts {
            if !scratch.h_nonzero[k] {
                continue;
            }
            let x_idx = (self.head + self.parts - k) % self.parts;
            if !scratch.x_nonzero[x_idx] {
                continue;
            }
            any_term = true;
            let x = x_idx * B;
            let h = k * B;
            let (xr, xi) = (&self.x_re[x..x + B], &self.x_im[x..x + B]);
            let (hr, hi) = (&self.h_re[h..h + B], &self.h_im[h..h + B]);
            #[cfg(target_arch = "x86_64")]
            if fft.has_avx2_fma {
                // SAFETY: `has_avx2_fma` verified via `is_x86_feature_detected!`; slices are length `B`.
                unsafe { mac_bins_avx2(&mut scratch.yr, &mut scratch.yi, xr, xi, hr, hi) };
                continue;
            }
            for bin in 0..B {
                scratch.yr[bin] += xr[bin] * hr[bin] - xi[bin] * hi[bin];
                scratch.yi[bin] += xr[bin] * hi[bin] + xi[bin] * hr[bin];
            }
        }
        if !any_term {
            output.fill(0.0);
            return;
        }
        scratch.yi[0] = 0.0;
        fft.real_inverse_2048_second_half(
            &scratch.yr,
            &scratch.yi,
            &mut scratch.re,
            &mut scratch.im,
            output,
            gain,
        );
    }

    fn process_legacy(&mut self, input: &[f32], output: &mut [f32], gain: f32) {
        let silent = input.iter().all(|&v| v == 0.0 || !v.is_finite());
        self.quiet = if silent { self.quiet.saturating_add(1) } else { 0 };
        self.head = (self.head + 1) % self.parts;
        let slot = self.head * B;
        if silent {
            self.x_re[slot..slot + B].fill(0.0);
            self.x_im[slot..slot + B].fill(0.0);
            if self.quiet >= self.parts {
                output.fill(0.0);
                return;
            }
        } else {
            let mut re = [0f32; N];
            let mut im = [0f32; N];
            for (r, &v) in re.iter_mut().zip(input) {
                *r = if v.is_finite() { v } else { 0.0 };
            }
            fft().run(&mut re, &mut im, false);
            self.x_re[slot..slot + B].copy_from_slice(&re[..B]);
            self.x_im[slot..slot + B].copy_from_slice(&im[..B]);
        }
        // sum over k of X[t-k] * H[k]
        let mut yr = [0f32; N];
        let mut yi = [0f32; N];
        for k in 0..self.parts {
            let x = ((self.head + self.parts - k) % self.parts) * B;
            let h = k * B;
            let (xr, xi) = (&self.x_re[x..x + B], &self.x_im[x..x + B]);
            let (hr, hi) = (&self.h_re[h..h + B], &self.h_im[h..h + B]);
            for bin in 0..B {
                yr[bin] += xr[bin] * hr[bin] - xi[bin] * hi[bin];
                yi[bin] += xr[bin] * hi[bin] + xi[bin] * hr[bin];
            }
        }
        // the spectrum of a real signal: the upper half mirrors the lower (Nyquist bin stays 0)
        for bin in 1..B {
            yr[N - bin] = yr[bin];
            yi[N - bin] = -yi[bin];
        }
        yi[0] = 0.0;
        fft().run(&mut yr, &mut yi, true);
        let scale = gain / N as f32;
        for (o, &v) in output.iter_mut().zip(&yr[B..]) {
            *o = v * scale;
        }
    }
}

/// Builds a response in the hardware layout from time-domain samples, as
/// the title's responses were found to be laid out.
#[cfg(test)]
pub(super) fn layout(ir: &[f32]) -> Vec<f32> {
    // one window more than the response has blocks: its first half holds the last block
    let blocks = ir.len().div_ceil(B) + 1;
    let mut out = vec![0f32; (blocks + 1) * N];
    for k in 0..blocks {
        let mut re = [0f32; N];
        let mut im = [0f32; N];
        for (i, r) in re.iter_mut().enumerate() {
            let t = (k * B + i) as isize - B as isize;
            if t >= 0 && (t as usize) < ir.len() {
                *r = ir[t as usize];
            }
        }
        fft().run(&mut re, &mut im, false);
        for bin in 0..B {
            out[k * N + 2 * bin] = re[bin];
            out[k * N + 2 * bin + 1] = if bin == 0 { 0.0 } else { im[bin] };
        }
    }
    out[blocks * N] = f32::from_bits(TRAILER);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_a_direct_convolution_across_blocks() {
        let ir: Vec<f32> = (0..2500).map(|i| ((i * 37 % 101) as f32 - 50.0) / 400.0 * (-(i as f32) / 900.0).exp()).collect();
        let mut c = Convolver::new(&layout(&ir)).unwrap();
        let input: Vec<f32> = (0..B * 5).map(|i| ((i * 13 % 29) as f32 - 14.0) / 20.0).collect();
        let mut got = vec![0f32; B * 5];
        for (i, o) in input.chunks(B).zip(got.chunks_mut(B)) {
            c.process(i, o, 1.0);
        }
        for n in 0..B * 5 {
            let want: f32 = (0..=n).filter(|&m| n - m < ir.len()).map(|m| input[m] * ir[n - m]).sum();
            assert!((got[n] - want).abs() < 2e-3, "sample {n}: {} vs {want}", got[n]);
        }
    }

    #[test]
    fn a_silent_ring_gives_silence() {
        let mut c = Convolver::new(&layout(&[1.0, 0.5])).unwrap();
        let mut out = vec![1f32; B];
        for _ in 0..4 {
            c.process(&[0.0; B], &mut out, 1.0);
        }
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn fast_convolver_matches_legacy_dense_and_sparse_ir() {
        // Dense 20,000-sample decaying IR + sparse IR with silent partitions.
        let dense_ir: Vec<f32> = (0..20_000)
            .map(|i| (((i * 37 + 11) % 101) as f32 - 50.0) / 350.0 * (-(i as f32) / 5000.0).exp())
            .collect();
        let mut sparse_ir = vec![0f32; 16 * B];
        for b in [0usize, 5, 11] {
            for j in 0..B {
                sparse_ir[b * B + j] = ((j * 17 % 53) as f32 - 26.0) / 200.0;
            }
        }
        for ir in [&dense_ir[..], &sparse_ir[..]] {
            let hw = layout(ir);
            let mut legacy = Convolver::new(&hw).unwrap();
            legacy.fast = None;
            let mut fast = Convolver::new(&hw).unwrap();
            fast.fast = Some(Convolver::make_fast_scratch(&fast.h_re, &fast.h_im, fast.parts));

            let mut out_legacy = vec![0f32; B];
            let mut out_fast = vec![0f32; B];
            for blk in 0..14usize {
                let input: Vec<f32> = if blk == 4 || blk == 5 {
                    vec![0.0; B]
                } else {
                    (0..B)
                        .map(|i| {
                            if blk == 7 && i == 13 {
                                f32::NAN
                            } else {
                                (((blk * B + i) * 19 % 97) as f32 - 48.0) / 48.0
                            }
                        })
                        .collect()
                };
                legacy.process_legacy(&input, &mut out_legacy, 2.0);
                fast.process_fast(&input, &mut out_fast, 2.0);
                let mut max_diff = 0f32;
                for (a, b) in out_legacy.iter().zip(&out_fast) {
                    max_diff = max_diff.max((a - b).abs());
                }
                assert!(
                    max_diff < 1e-4,
                    "block {blk} ir_len={}: max_diff={max_diff}",
                    ir.len()
                );
            }
        }
    }
}

#[cfg(test)]
pub(super) fn bench_convolve_pair() -> (f64, f64) {
    let mut ir = vec![0f32; 24 * B];
    for p in 0..24 {
        if p % 2 == 0 {
            for j in 0..B {
                ir[p * B + j] = (((p * B + j) * 31 % 89) as f32 - 44.0) / 400.0
                    * (-((p * B + j) as f32) / 12_000.0).exp();
            }
        }
    }
    let hw = layout(&ir);
    let mut legacy = Convolver::new(&hw).unwrap();
    legacy.fast = None;
    let mut fast = Convolver::new(&hw).unwrap();
    fast.fast = Some(Convolver::make_fast_scratch(&fast.h_re, &fast.h_im, fast.parts));
    let input: Vec<f32> = (0..B).map(|i| ((i * 13 % 59) as f32 - 29.0) / 30.0).collect();
    let mut out = vec![0f32; B];
    // Warm up caches & FFT tables.
    for _ in 0..8 {
        legacy.process_legacy(&input, &mut out, 2.0);
        fast.process_fast(&input, &mut out, 2.0);
    }
    const ITERS: usize = 200;
    let t0 = std::time::Instant::now();
    for _ in 0..ITERS {
        legacy.process_legacy(&input, &mut out, 2.0);
    }
    let legacy_us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
    let t1 = std::time::Instant::now();
    for _ in 0..ITERS {
        fast.process_fast(&input, &mut out, 2.0);
    }
    let fast_us = t1.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
    std::hint::black_box(out[0]);
    (legacy_us, fast_us)
}
