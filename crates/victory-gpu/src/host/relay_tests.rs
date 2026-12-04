use super::{
    FLIGHT_PACE_LISTS, WHY_FENCE, WHY_MOST, WHY_SYNC, WHY_VALUE, flagged_pieces, landable,
    resolve_late_most, settle_now_releases_submit_lock, settle_snapshot_target,
    settle_target_reached,
};

/// Two flights and what follows each: nothing of the second lands
/// before the card has run it, and nothing behind a flight lands
/// before the flight.
#[test]
fn flights_land_in_the_order_they_were_sent() {
    // Flight (fence 5), its write, a signal, flight (fence 6), its write.
    let line = [Some(5), None, None, Some(6), None];
    assert_eq!(landable(&line, 4), 0);
    assert_eq!(landable(&line, 5), 3);
    assert_eq!(landable(&line, 6), 5);
    assert_eq!(landable(&line, u64::MAX), 5);
    // Signals with no flight ahead land at once; behind one they wait.
    assert_eq!(landable(&[None, None], 0), 2);
    assert_eq!(landable(&[None, Some(9), None], 8), 1);
    assert_eq!(landable(&[], 3), 0);
    // After the first three landed, the rest when its turn comes.
    assert_eq!(landable(&line[3..], 5), 0);
    assert_eq!(landable(&line[3..], 6), 2);
}

/// A piece flagged under one range of a plan is fetched under every
/// range that holds a part of it; pieces of other copies are not.
#[test]
fn a_piece_flagged_under_one_range_is_fetched_under_all() {
    let (a, b) = (0x1000usize, 0x2000usize);
    // Copy a: piece 3 under two ranges, flagged under the first only;
    // piece 4 not flagged; copy b: piece 3 not flagged, piece 9 flagged.
    let flags = [(a, 3, true), (a, 4, false), (a, 3, false), (b, 3, false), (b, 9, true)];
    let fetch = flagged_pieces(&flags);
    assert!(fetch.contains(&(a, 3)));
    assert!(!fetch.contains(&(a, 4)));
    assert!(!fetch.contains(&(b, 3)));
    assert!(fetch.contains(&(b, 9)));
    assert_eq!(fetch.len(), 2);
}

#[test]
fn flight_pace_unset_matches_v21_defaults() {
    assert_eq!(resolve_late_most(None, false), 256);
    assert_eq!(resolve_late_most(Some(128), false), 128);
    assert_eq!(resolve_late_most(Some(0), false), 1);
    for why in [WHY_SYNC, WHY_VALUE, WHY_MOST, WHY_FENCE] {
        assert!(!settle_now_releases_submit_lock(why, true, false));
        assert!(!settle_now_releases_submit_lock(why, false, false));
    }
}

#[test]
fn flight_pace_on_raises_late_most_and_respects_override() {
    assert_eq!(resolve_late_most(None, true), FLIGHT_PACE_LISTS);
    assert_eq!(FLIGHT_PACE_LISTS, 512);
    assert_eq!(resolve_late_most(Some(384), true), 384);
    assert_eq!(resolve_late_most(Some(0), true), 1);
}

#[test]
fn flight_pace_releases_submit_lock_only_for_fence_and_value_with_relay() {
    assert!(settle_now_releases_submit_lock(WHY_FENCE, true, true));
    assert!(settle_now_releases_submit_lock(WHY_VALUE, true, true));
    assert!(!settle_now_releases_submit_lock(WHY_SYNC, true, true));
    assert!(!settle_now_releases_submit_lock(WHY_MOST, true, true));
    assert!(!settle_now_releases_submit_lock(WHY_FENCE, false, true));
    assert!(!settle_now_releases_submit_lock(WHY_VALUE, false, true));
}

#[test]
fn settle_snapshot_watermark_covers_queued_and_settling_items() {
    // Idle line: already satisfied without waiting.
    let idle = settle_snapshot_target(10, 0);
    assert_eq!(idle, 10);
    assert!(settle_target_reached(10, idle));

    // Currently settling (`taken > landed_items`, `queued == 0`): waits until
    // the in-hand batch completes and advances `landed_items` to `taken`.
    let settling = settle_snapshot_target(10, 0);
    assert!(!settle_target_reached(8, settling));
    assert!(!settle_target_reached(9, settling));
    assert!(settle_target_reached(10, settling));

    // Queued items wait for all items present at the snapshot, and also wake
    // when a later batch lands past the snapshot.
    let queued = settle_snapshot_target(10, 3);
    assert_eq!(queued, 13);
    assert!(!settle_target_reached(12, queued));
    assert!(settle_target_reached(13, queued));
    assert!(settle_target_reached(15, queued));
}

#[test]
fn target_snapshot_settle_does_not_block_concurrent_submitter() {
    use std::sync::{Arc, Condvar, Mutex};

    struct MockLine {
        taken: u64,
        queued: usize,
        landed_items: u64,
        waiting: bool,
    }

    let submitted = Arc::new(Mutex::new(2u64));
    let line = Arc::new(Mutex::new(MockLine {
        taken: 0,
        queued: 2,
        landed_items: 0,
        waiting: false,
    }));
    let landed = Arc::new(Condvar::new());

    // Thread A: models `settle_now(WHY_FENCE)` with `VICTORY_FLIGHT_PACE=1`.
    let sub_a = Arc::clone(&submitted);
    let line_a = Arc::clone(&line);
    let cv_a = Arc::clone(&landed);
    let waiter = std::thread::spawn(move || {
        let want = {
            let _s = sub_a.lock().unwrap();
            let l = line_a.lock().unwrap();
            settle_snapshot_target(l.taken, l.queued)
        };
        assert_eq!(want, 2);
        let mut l = line_a.lock().unwrap();
        l.waiting = true;
        cv_a.notify_all();
        while !settle_target_reached(l.landed_items, want) {
            l = cv_a.wait(l).unwrap();
        }
        l.landed_items
    });

    // Wait until Thread A is sleeping on the relay wait.
    {
        let mut l = line.lock().unwrap();
        while !l.waiting {
            l = landed.wait(l).unwrap();
        }
    }

    // Thread B (`victory-submit`): must be able to acquire `submitted` and push
    // a newer flight while Thread A is still waiting on the relay.
    {
        let mut s = submitted.try_lock().expect("submit lock must not be held across relay wait");
        *s += 1;
        let mut l = line.lock().unwrap();
        l.queued += 1;
    }

    // Thread C (`victory-relay`): lands only the first 2 flights (leaving flight 3
    // still in flight). Thread A must wake immediately.
    {
        let mut l = line.lock().unwrap();
        l.taken += 2;
        l.queued -= 2;
        l.landed_items = l.taken;
        landed.notify_all();
    }

    let seen_landed = waiter.join().expect("waiter thread panicked");
    assert_eq!(seen_landed, 2);
    // Flight 3 pushed by `victory-submit` is still queued undisturbed.
    assert_eq!(line.lock().unwrap().queued, 1);
}
