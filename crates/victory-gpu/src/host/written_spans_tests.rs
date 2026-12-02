use super::{Touch, front_spans, split, written_spans};

#[test]
fn everything_is_refreshed_in_front_but_what_a_part_gave_its_shaders() {
    use Touch::{Nothing, Part, Refresh, Title, Write};
    let found = front_spans(
        [
            Refresh(1, 10, 20),
            Refresh(1, 12, 25),
            Refresh(2, 0, 5),
            Nothing,
            Write(1),
            // (Around what the part's own shaders write.)
            Refresh(1, 0, 100),
            Write(3),
            Refresh(3, 1, 2),
            Title,
            Refresh(4, 7, 9),
            Part,
            // The next part's bytes under the first one's writes.
            Refresh(1, 30, 40),
            Write(4),
            Refresh(4, 0, 9),
        ]
        .into_iter(),
    );
    assert_eq!(found, [(1, 10, 40), (2, 0, 5), (4, 7, 9)]);
}

#[test]
fn a_submission_is_cut_between_its_lists() {
    // Lists c and e are in neither half's order: they go with the first.
    let Ok([first, second]) = split(vec!['a', 'b', 'c', 'd', 'e'], vec![1, 3, 0], 1) else {
        panic!("no list is named twice");
    };
    let run = |(lists, order): &(Vec<char>, Vec<usize>)| order.iter().map(|&i| lists[i]).collect::<String>();
    assert_eq!((run(&first), run(&second)), ("b".into(), "da".into()));
    assert_eq!(first.0.len() + second.0.len(), 5);
    assert!(split(vec!['a', 'b'], vec![0, 1, 0], 2).is_err());
    assert!(split(vec!['a', 'b'], vec![0, 1], 0).is_err());
}

#[test]
fn what_is_written_is_refreshed_ahead_up_to_its_write_and_to_title_writes() {
    use Touch::{Nothing, Refresh, Title, Write};
    let mut found = written_spans(
        [
            Refresh(1, 10, 20),
            Refresh(2, 0, 5),
            Nothing,
            Refresh(1, 30, 40),
            Write(1),
            Refresh(1, 0, 100),
            Write(3),
            Refresh(3, 1, 2),
            Refresh(4, 7, 9),
            Write(4),
            Title,
            Write(2),
        ]
        .into_iter(),
    );
    found.sort_unstable();
    assert_eq!(found, [(1, 10, 40), (4, 7, 9)]);
}
