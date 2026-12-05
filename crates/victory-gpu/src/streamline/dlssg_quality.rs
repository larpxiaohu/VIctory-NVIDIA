//! Off-by-default DLSS Frame Generation input and option fixes
//! (unset = exact existing behaviour):
//!
//! - `VICTORY_DLSSG_FIX_CONSTANTS=1`:
//!   - sets `sl::Constants::motion_vectors_invalid_value` to `abi::INVALID_FLOAT`
//!     (`f32::MAX`) instead of `0.0` (which marks stationary/zero-MV pixels as
//!     invalid motion vectors);
//!   - forces `constants.reset = TRUE` on the first frame of a DLSS-G switch-on
//!     so retained optical-flow history (`DLSSG_RETAIN_RESOURCES_WHEN_OFF`) is
//!     flushed cleanly after loads, menus, and cutscenes;
//!   - honours `FFX_DEPTH_INFINITE` in the synthesized projection matrix, uses
//!     the output aspect ratio when non-zero, and puts near/far planes in order
//!     for DLSS Super Resolution too.
//! - `VICTORY_DLSSG_OPTIONS_META=1`:
//!   - populates `sl::DLSSGOptions` with actual depth/MV dimensions
//!     (`mvec_depth_width/height`) and native `DXGI_FORMAT`s (`color`, `mvec`,
//!     `depth`, `hudless`, `ui`), re-issuing `slDLSSGSetOptions` if they change
//!     while frame generation is on;
//!   - expands the Series X HUDless copy ring from 2 to 4 slots to prevent
//!     in-flight overwrite races.
//! - `VICTORY_DLSSG_HUDLESS_ONLY=1`:
//!   - on two-plane (Series S) presents, tags `kBufferTypeHUDLessColor` alone
//!     and omits `kBufferTypeUIColorAndAlpha` (letting DLSS-G diff BackBuffer
//!     vs HUDLessColor so both title UI and Victory's overlays are protected,
//!     matching AMD FSR 3 FG); also expands the Series X HUDless ring to 4.
//! - `VICTORY_DLSSG_TAG_NOW=1`:
//!   - on the default inline-present path (`VICTORY_PRESENT_THREAD=0`), calls
//!     `present_begins` with the open present command list (`ONLY_VALID_NOW`)
//!     right before closing it, then marks `PRESENT_START` right before
//!     `Present()`, matching the synchronous GPU-ordered capture of FSR 3 FG.
//! - `VICTORY_DLSSG_MV=x,y`:
//!   - optional DLSS-G-only motion-vector scale/sign multiplier applied on top
//!     of `VICTORY_DLSS_MV` (default `[1.0, 1.0]`).

use std::sync::OnceLock;

use super::{abi, plan};

fn env_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == "1")
}

/// `VICTORY_DLSSG_FIX_CONSTANTS=1` (read once; off when unset).
pub(super) fn fix_constants() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("VICTORY_DLSSG_FIX_CONSTANTS"))
}

/// `VICTORY_DLSSG_OPTIONS_META=1` (read once; off when unset).
pub(super) fn options_meta() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("VICTORY_DLSSG_OPTIONS_META"))
}

/// `VICTORY_DLSSG_HUDLESS_ONLY=1` (read once; off when unset).
pub(super) fn hudless_only() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("VICTORY_DLSSG_HUDLESS_ONLY"))
}

/// `VICTORY_DLSSG_TAG_NOW=1` (read once; off when unset).
pub(crate) fn tag_now() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("VICTORY_DLSSG_TAG_NOW"))
}

/// `VICTORY_DLSSG_MV=x,y` (read once; `[1.0, 1.0]` when unset).
pub(super) fn mvec_multiplier() -> [f32; 2] {
    static PAIR: OnceLock<[f32; 2]> = OnceLock::new();
    *PAIR.get_or_init(|| plan::pair(std::env::var("VICTORY_DLSSG_MV").ok().as_deref()))
}

/// Number of Series X HUDless copy ring slots: 2 when both switches are off
/// (exact existing behaviour), 4 when `VICTORY_DLSSG_OPTIONS_META` or
/// `VICTORY_DLSSG_HUDLESS_ONLY` is on.
pub(super) fn hudless_ring_slots(expanded: bool) -> usize {
    if expanded { 4 } else { 2 }
}

/// Whether `VICTORY_DLSSG_OPTIONS_META` or `VICTORY_DLSSG_HUDLESS_ONLY` asks
/// for the expanded 4-slot Series X HUDless ring.
pub(super) fn expanded_hudless_ring() -> bool {
    options_meta() || hudless_only()
}

/// Whether a two-plane UI overlay should be tagged as `BUFFER_UI_COLOR_AND_ALPHA`:
/// requires `VICTORY_DLSSG_HUDLESS_ONLY` to be off AND the overlay's native
/// dimensions to match the backbuffer (`planes.size`). On Series S, the title
/// presents a 3840x2160 overlay onto a 1920x1080 backbuffer; tagging it with
/// `[1920, 1080]` masks only the top-left quarter of the UI, so mismatched
/// overlays fall back to HUDLess-only diffing (BackBuffer vs HUDLessColor).
pub(super) fn should_tag_ui_overlay(
    hudless_only: bool,
    overlay_size: [u32; 2],
    backbuffer_size: [u32; 2],
) -> bool {
    !hudless_only && overlay_size == backbuffer_size && overlay_size[0] > 0 && overlay_size[1] > 0
}

/// Resource dimensions and native `DXGI_FORMAT`s for `sl::DLSSGOptions`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct OptionsMeta {
    pub mvec_depth: [u32; 2],
    pub color: [u32; 2],
    pub color_format: u32,
    pub mvec_format: u32,
    pub depth_format: u32,
    pub hudless_format: u32,
    pub ui_format: u32,
}

/// Applies `meta` onto `options` when `VICTORY_DLSSG_OPTIONS_META=1`.
pub(super) fn apply_options_meta(options: &mut abi::DlssgOptions, meta: OptionsMeta) {
    options.mvec_depth_width = meta.mvec_depth[0];
    options.mvec_depth_height = meta.mvec_depth[1];
    if meta.color[0] > 0 && meta.color[1] > 0 {
        options.color_width = meta.color[0];
        options.color_height = meta.color[1];
    }
    options.color_buffer_format = meta.color_format;
    options.mvec_buffer_format = meta.mvec_format;
    options.depth_buffer_format = meta.depth_format;
    options.hud_less_buffer_format = meta.hudless_format;
    options.ui_buffer_format = meta.ui_format;
}

/// Whether `slDLSSGSetOptions` must be called for this present.
/// With `meta_on == false` this matches the exact existing rule
/// (`on != prev_on || times != prev_times`).
pub(super) fn options_need_update(
    on: bool,
    times: u32,
    prev_on: bool,
    prev_times: u32,
    meta_on: bool,
    meta: Option<OptionsMeta>,
    prev_meta: Option<OptionsMeta>,
) -> bool {
    on != prev_on || times != prev_times || (meta_on && on && meta.is_some() && meta != prev_meta)
}

/// Builds the `plan::ConstantsOptions` for DLSS-G on this present.
/// `was_on`: whether DLSS-G was already on at the previous present.
pub(super) fn constants_options(fix: bool, was_on: bool) -> plan::ConstantsOptions {
    if !fix {
        return plan::ConstantsOptions::LEGACY;
    }
    plan::ConstantsOptions {
        fix_invalid_value: true,
        force_reset: !was_on,
        use_output_aspect: true,
        honor_depth_infinite: true,
    }
}

/// Builds the `plan::ConstantsOptions` for DLSS Super Resolution.
pub(super) fn dlss_constants_options(fix: bool) -> plan::ConstantsOptions {
    if !fix {
        return plan::ConstantsOptions::LEGACY;
    }
    plan::ConstantsOptions {
        fix_invalid_value: true,
        force_reset: false,
        use_output_aspect: true,
        honor_depth_infinite: true,
    }
}

/// Logs the DLSS-G quality switches once at Streamline start.
pub(super) fn log_switches() {
    tracing::info!(
        fix_constants = fix_constants(),
        options_meta = options_meta(),
        hudless_only = hudless_only(),
        tag_now = tag_now(),
        dlssg_mv = ?mvec_multiplier(),
        "DLSS Frame Generation quality switches (all off when unset: VICTORY_DLSSG_FIX_CONSTANTS, \
         VICTORY_DLSSG_OPTIONS_META, VICTORY_DLSSG_HUDLESS_ONLY, VICTORY_DLSSG_TAG_NOW, VICTORY_DLSSG_MV)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_options_leave_existing_behaviour_untouched() {
        assert_eq!(constants_options(false, false), plan::ConstantsOptions::LEGACY);
        assert_eq!(constants_options(false, true), plan::ConstantsOptions::LEGACY);
        assert_eq!(dlss_constants_options(false), plan::ConstantsOptions::LEGACY);
        assert_eq!(hudless_ring_slots(false), 2);
        assert_eq!(hudless_ring_slots(true), 4);
    }

    #[test]
    fn fix_constants_forces_reset_only_on_switch_on() {
        let on_resume = constants_options(true, false);
        assert!(on_resume.fix_invalid_value);
        assert!(on_resume.force_reset);
        assert!(on_resume.use_output_aspect);
        assert!(on_resume.honor_depth_infinite);

        let steady = constants_options(true, true);
        assert!(steady.fix_invalid_value);
        assert!(!steady.force_reset);
        assert!(steady.use_output_aspect);
        assert!(steady.honor_depth_infinite);

        let sr = dlss_constants_options(true);
        assert!(sr.fix_invalid_value);
        assert!(!sr.force_reset);
        assert!(sr.use_output_aspect);
        assert!(sr.honor_depth_infinite);
    }

    #[test]
    fn options_meta_populates_dimensions_and_formats() {
        let mut opts = abi::DlssgOptions::new(abi::DLSSG_ON);
        let meta = OptionsMeta {
            mvec_depth: [960, 540],
            color: [1920, 1080],
            color_format: 28,
            mvec_format: 34,
            depth_format: 19,
            hudless_format: 28,
            ui_format: 0,
        };
        apply_options_meta(&mut opts, meta);
        assert_eq!((opts.mvec_depth_width, opts.mvec_depth_height), (960, 540));
        assert_eq!((opts.color_width, opts.color_height), (1920, 1080));
        assert_eq!(opts.color_buffer_format, 28);
        assert_eq!(opts.mvec_buffer_format, 34);
        assert_eq!(opts.depth_buffer_format, 19);
        assert_eq!(opts.hud_less_buffer_format, 28);
        assert_eq!(opts.ui_buffer_format, 0);
    }

    #[test]
    fn options_update_triggers_on_meta_change_only_when_enabled_and_on() {
        let a = OptionsMeta {
            mvec_depth: [960, 540],
            color: [1920, 1080],
            color_format: 28,
            mvec_format: 34,
            depth_format: 19,
            hudless_format: 28,
            ui_format: 0,
        };
        let b = OptionsMeta { mvec_depth: [1280, 720], ..a };
        // Unset (meta_on = false): size change while on does NOT re-call set_options.
        assert!(!options_need_update(true, 2, true, 2, false, Some(b), Some(a)));
        // Enabled (meta_on = true): same meta does NOT re-call; changed meta DOES.
        assert!(!options_need_update(true, 2, true, 2, true, Some(a), Some(a)));
        assert!(options_need_update(true, 2, true, 2, true, Some(b), Some(a)));
        // Turning off or staying off: meta changes do NOT trigger extra calls.
        assert!(!options_need_update(false, 0, false, 0, true, None, Some(a)));
        assert!(options_need_update(false, 0, true, 2, true, None, Some(a)));
    }

    #[test]
    fn mismatched_series_s_4k_overlay_falls_back_to_hudless_only() {
        // Matching native overlay dimensions -> tag UI overlay when hudless_only is off.
        assert!(should_tag_ui_overlay(false, [1920, 1080], [1920, 1080]));
        assert!(should_tag_ui_overlay(false, [3840, 2160], [3840, 2160]));
        // Series S 4K overlay on 1080p backbuffer -> skip UI tag (HUDLess-only diff).
        assert!(!should_tag_ui_overlay(false, [3840, 2160], [1920, 1080]));
        // Explicit VICTORY_DLSSG_HUDLESS_ONLY=1 always skips UI tag.
        assert!(!should_tag_ui_overlay(true, [1920, 1080], [1920, 1080]));
        // Degenerate zero dimension never tags.
        assert!(!should_tag_ui_overlay(false, [0, 0], [0, 0]));
    }
}
