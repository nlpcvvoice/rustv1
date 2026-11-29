//! Tests of the production saved-JSON byte accessors.
//!
//! These are lexical/selection tests, not acceptance evidence.

use super::{saved_json_object_member, saved_jsonl_record};

#[test]
fn saved_accessors_nested_arrays_and_objects() {
    let bytes = br#"{"outer":{"rows":[{"a":[1,{"b":true}]},null,[]],"tail":false},"end":0}"#;

    assert_eq!(
        saved_json_object_member(bytes, &["outer", "rows"]).unwrap(),
        br#"[{"a":[1,{"b":true}]},null,[]]"#
    );
    assert_eq!(
        saved_json_object_member(bytes, &["outer"]).unwrap(),
        br#"{"rows":[{"a":[1,{"b":true}]},null,[]],"tail":false}"#
    );
    assert_eq!(saved_json_object_member(bytes, &["end"]).unwrap(), b"0");
}

#[test]
fn saved_accessors_escaped_quotes_backslashes_and_keys() {
    let bytes = br#"{"a\"\\b":{"text":"quote: \" slash: \\ end"},"tail":7}"#;

    assert_eq!(
        saved_json_object_member(bytes, &["a\"\\b", "text"]).unwrap(),
        br#""quote: \" slash: \\ end""#
    );
    assert_eq!(saved_json_object_member(bytes, &["tail"]).unwrap(), b"7");
}

#[test]
fn saved_accessors_delimiters_inside_strings_are_not_boundaries() {
    let bytes = br#"{"text":"},],{,[,:","rows":["}",",",{"x":"["}],"tail":false}"#;

    assert_eq!(
        saved_json_object_member(bytes, &["text"]).unwrap(),
        br#""},],{,[,:""#
    );
    assert_eq!(
        saved_json_object_member(bytes, &["rows"]).unwrap(),
        br#"["}",",",{"x":"["}]"#
    );
    assert_eq!(
        saved_json_object_member(bytes, &["tail"]).unwrap(),
        b"false"
    );
}

#[test]
fn saved_accessors_exponent_and_negative_number_tokens_are_unchanged() {
    let bytes = br#"{"a":-1.2300e-17,"b":6.0200E+23,"c":-0.0,"d":-42}"#;

    for (key, expected) in [
        ("a", b"-1.2300e-17".as_slice()),
        ("b", b"6.0200E+23".as_slice()),
        ("c", b"-0.0".as_slice()),
        ("d", b"-42".as_slice()),
    ] {
        assert_eq!(saved_json_object_member(bytes, &[key]).unwrap(), expected);
    }
}

#[test]
fn saved_accessors_duplicate_selected_cases_are_rejected() {
    let bytes = concat!(
        "{\"acceptance_phase\":\"p\",\"case_id\":\"c\",\"details\":1}\n",
        "{\"acceptance_phase\":\"q\",\"case_id\":\"c\",\"details\":2}\n",
    )
    .as_bytes();

    assert_eq!(
        saved_jsonl_record(bytes, Some("p"), "c").unwrap(),
        br#"{"acceptance_phase":"p","case_id":"c","details":1}"#
    );
    assert_eq!(
        saved_jsonl_record(bytes, Some("q"), "c").unwrap(),
        br#"{"acceptance_phase":"q","case_id":"c","details":2}"#
    );

    // With no phase filter, both records select the same case.
    assert!(saved_jsonl_record(bytes, None, "c").is_err());

    let duplicate = concat!(
        "{\"acceptance_phase\":\"p\",\"case_id\":\"c\"}\n",
        "{\"acceptance_phase\":\"p\",\"case_id\":\"c\"}\n",
    )
    .as_bytes();
    assert!(saved_jsonl_record(duplicate, Some("p"), "c").is_err());
    assert!(saved_jsonl_record(bytes, Some("missing"), "c").is_err());
    assert!(saved_jsonl_record(bytes, Some("p"), "missing").is_err());
}

#[test]
fn saved_accessors_duplicate_keys_in_traversed_objects_are_rejected() {
    for bytes in [
        br#"{"x":1,"x":2}"#.as_slice(),
        br#"{"x":1,"\u0078":2}"#.as_slice(),
        br#"{"x":1,"other":2,"other":3}"#.as_slice(),
    ] {
        assert!(saved_json_object_member(bytes, &["x"]).is_err());
    }

    assert!(saved_json_object_member(br#"{"outer":{"x":1,"x":2}}"#, &["outer", "x"],).is_err());

    // The contract is duplicate rejection in traversed objects, not a
    // recursive duplicate-key validator for an opaque returned subtree.
    assert_eq!(
        saved_json_object_member(br#"{"outer":{"x":1,"x":2}}"#, &["outer"],).unwrap(),
        br#"{"x":1,"x":2}"#
    );
}

#[test]
fn saved_accessors_missing_members_and_nonobject_traversal_fail() {
    assert!(saved_json_object_member(br#"{"a":1}"#, &["missing"]).is_err());

    for bytes in [
        br#"{"a":1}"#.as_slice(),
        br#"{"a":null}"#.as_slice(),
        br#"{"a":true}"#.as_slice(),
        br#"{"a":"text"}"#.as_slice(),
        br#"{"a":[]}"#.as_slice(),
    ] {
        assert!(saved_json_object_member(bytes, &["a", "b"]).is_err());
    }

    assert!(saved_json_object_member(b"[]", &["a"]).is_err());
    assert!(saved_json_object_member(b"null", &["a"]).is_err());
    assert!(saved_json_object_member(br#"{"a":1"#, &["a"]).is_err());

    // An empty path returns the entire original, syntax-validated input.
    let complete = b" \n {\"a\":1} \t";
    assert_eq!(saved_json_object_member(complete, &[]).unwrap(), complete);
    assert!(saved_json_object_member(b"{", &[]).is_err());
}

#[test]
fn saved_accessors_truncated_blank_and_invalid_jsonl_are_rejected() {
    for bytes in [
        b"".as_slice(),
        b"\n".as_slice(),
        b"{}\n\n".as_slice(),
        b" \n".as_slice(),
        br#"{"case_id":"c"}"#.as_slice(),
        b"{\"case_id\":\"c\"}\n{".as_slice(),
        b"{\"case_id\":\"c\"}\nnot-json\n".as_slice(),
    ] {
        assert!(saved_jsonl_record(bytes, None, "c").is_err());
    }

    // The whole ledger must be valid, even after a matching record.
    assert!(saved_jsonl_record(b"{\"case_id\":\"c\"}\n{\"unfinished\":\n", None, "c",).is_err());
}

#[test]
fn saved_accessors_return_original_record_and_numerical_slice() {
    let line = concat!(
        "  { \"case_id\" : \"c\", \"acceptance_phase\" : \"p\", ",
        "\"details\" : {\"execution\":{\"rows\":",
        "[ { \"metric\" : -1.2345678901234567e-17 }, ",
        "{\"metric\":6.0200E+23}]",
        "}} } \r"
    );
    let ledger = format!("{line}\n");
    let record = saved_jsonl_record(ledger.as_bytes(), Some("p"), "c").unwrap();

    // LF is excluded; original leading/trailing whitespace, including CR,
    // is retained.
    assert_eq!(record, line.as_bytes());

    let rows = saved_json_object_member(record, &["details", "execution", "rows"]).unwrap();
    assert_eq!(
        rows,
        br#"[ { "metric" : -1.2345678901234567e-17 }, {"metric":6.0200E+23}]"#
    );

    // These must be borrowed slices of the original ledger allocation,
    // not equivalent byte vectors produced by serialization.
    assert_eq!(record.as_ptr(), ledger.as_bytes().as_ptr());
    let offset = line.find("[ {").unwrap();
    assert_eq!(rows.as_ptr(), ledger.as_bytes()[offset..].as_ptr());
}
