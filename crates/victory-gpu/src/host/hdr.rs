//! Display HDR capability queries across DXGI adapters.
//!
//! Port of Darner `45faf75` (Darner contributors, GPL-3.0-or-later):
//! when the rendering GPU has no display attached (e.g. monitor plugged into
//! integrated graphics on a desktop or hybrid laptop), query the displays of
//! every adapter, preferring one in HDR10 (`G2084_NONE_P2020`) first.

use windows::Win32::Graphics::Dxgi::Common::DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_OUTPUT_DESC1, IDXGIFactory1, IDXGIOutput, IDXGIOutput6,
};
use windows::core::Interface;

/// The display's HDR luminance bounds `[min_nits, max_nits, max_full_frame_nits]`
/// when the chosen output is currently in HDR10 (`G2084_NONE_P2020`), else `None`.
#[allow(dead_code)]
pub(crate) fn hdr_display_info() -> Option<[f32; 3]> {
    let desc = output_desc()?;
    (desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020)
        .then_some([desc.MinLuminance, desc.MaxLuminance, desc.MaxFullFrameLuminance])
}

/// The first output's DXGI description: of the card we run on, or before
/// there is one, of the first card. A card with no display of its own (the
/// monitor on the CPU's graphics while the card draws, or a laptop's hybrid
/// graphics) left HDR off with "could not be asked" (#129, an RTX 3070 Ti
/// beside a Ryzen 7950X's graphics): the displays of every card are asked
/// then, one in HDR first ([`pick_output`]).
#[allow(dead_code)]
pub(crate) fn output_desc() -> Option<DXGI_OUTPUT_DESC1> {
    // SAFETY: DXGI calls on interfaces we own.
    unsafe {
        let own = super::host()
            .and_then(|h| h.adapter.as_ref())
            .map(|adapter| adapter.EnumOutputs(0));
        if let Some(Ok(output)) = &own
            && let Some(d) = desc1(output)
        {
            return Some(d);
        }
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let mut all = Vec::new();
        for a in 0.. {
            let Ok(adapter) = factory.EnumAdapters1(a) else {
                break;
            };
            for o in 0.. {
                let Ok(output) = adapter.EnumOutputs(o) else {
                    break;
                };
                all.extend(desc1(&output));
            }
        }
        let picked = pick_output(&all, |d| d.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020)?;
        if own.is_some() {
            tracing::info!(
                displays = all.len(),
                "HDR: the card we draw on has no display of its own; asked the displays of every card"
            );
        }
        Some(all[picked])
    }
}

/// `IDXGIOutput6::GetDesc1` of an output.
#[allow(dead_code)]
fn desc1(output: &IDXGIOutput) -> Option<DXGI_OUTPUT_DESC1> {
    // SAFETY: a live output.
    unsafe { output.cast::<IDXGIOutput6>().ok()?.GetDesc1().ok() }
}

/// Which of the displays to go by: the first in HDR, else the first.
pub(crate) fn pick_output<T>(all: &[T], hdr: impl Fn(&T) -> bool) -> Option<usize> {
    all.iter().position(hdr).or((!all.is_empty()).then_some(0))
}

#[cfg(test)]
mod tests {
    use super::pick_output;

    #[test]
    fn darner_vram_hdr_multi_adapter_output_pick() {
        assert_eq!(pick_output(&[false, true, true], |&h| h), Some(1));
        assert_eq!(pick_output(&[false, false], |&h| h), Some(0));
        assert_eq!(pick_output(&[true, false], |&h| h), Some(0));
        assert_eq!(pick_output::<bool>(&[], |&h| h), None);
    }
}
