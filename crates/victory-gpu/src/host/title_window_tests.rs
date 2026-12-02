use super::{Candidate, pick_title_window};

fn window(hwnd: usize, hooked: bool, sized: bool) -> Candidate {
    Candidate { hwnd, hooked, sized }
}

/// A pseudoconsole's 0x0 window above the title's in z-order.
#[test]
fn the_titles_window_wins_over_a_pseudo_console_above_it() {
    let found = [window(1, false, false), window(2, true, true)];
    assert_eq!(pick_title_window(&found), Some(2));
}

#[test]
fn the_titles_window_counts_even_while_its_client_area_is_empty() {
    let found = [window(1, false, true), window(2, true, false)];
    assert_eq!(pick_title_window(&found), Some(2));
}

#[test]
fn without_one_of_the_titles_the_first_with_a_client_area() {
    let found = [window(1, false, false), window(2, false, true), window(3, false, true)];
    assert_eq!(pick_title_window(&found), Some(2));
}

#[test]
fn a_pseudo_console_alone_is_no_window_to_present_to() {
    assert_eq!(pick_title_window(&[window(1, false, false)]), None);
    assert_eq!(pick_title_window(&[]), None);
}
