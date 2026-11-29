// Persistence-boundary tests calling the actual imported() consumer.
//
// The wrapper construction below reproduces the visible Ledger::import
// format. It does not invoke Ledger::import itself.

use super::imported;
use crate::{
    acceptance_core::{jsonl, saved_json_object_member, saved_jsonl_record},
    contract::sha,
};
use serde_json::{json, Value};

fn line(value: &Value) -> Vec<u8> {
    let mut bytes = serde_json::to_vec(value).unwrap();
    bytes.push(b'\n');
    bytes
}

/// Find a finite f64 whose serialization is not bit-preserved by the
/// active default serde_json parser. No witness is a failure, not a skip.
fn parser_witness() -> f64 {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..100_000 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;

        let bits = 0x3ff0_0000_0000_0000 | (state & 0x000f_ffff_ffff_ffff);
        let original = f64::from_bits(bits);
        let bytes = serde_json::to_vec(&original).unwrap();
        let decoded: f64 = serde_json::from_slice(&bytes).unwrap();
        if original.to_bits() != decoded.to_bits() {
            return original;
        }
    }
    panic!("no default-parser round-trip witness found in fixed search");
}

fn producer(metric: f64) -> Value {
    json!({
        "acceptance_phase": "phase",
        "case_id": "case",
        "status": "executed",
        "pass": true,
        "details": {
            "execution": {
                "rows": [{"metric": metric, "fixture_index": 0}]
            }
        }
    })
}

fn wrapper(source_bytes: &[u8]) -> Value {
    let source = jsonl(source_bytes).unwrap();
    assert_eq!(source.len(), 1);

    json!({
        "acceptance_phase": "phase",
        "case_id": "case",
        "status": "executed",
        "pass": true,
        "details": {
            "source_records_sha256": sha(source_bytes),
            "producer_record": source[0]
        }
    })
}

#[test]
fn imported_original_once_parsed_source_wrapper_is_accepted() {
    let metric = parser_witness();
    let original = producer(metric);
    let source_bytes = line(&original);
    let decoded = jsonl(&source_bytes).unwrap();

    assert_ne!(
        decoded[0]["details"]["execution"]["rows"][0]["metric"]
            .as_f64()
            .unwrap()
            .to_bits(),
        metric.to_bits()
    );

    // The historical importer embeds the once-decoded source.
    let global_bytes = line(&wrapper(&source_bytes));
    let required = vec!["case".to_owned()];
    let returned = imported(&global_bytes, "phase", &required, &source_bytes).unwrap();

    assert_eq!(returned, decoded);
    assert_ne!(returned[0], original);
}

#[test]
fn imported_wrong_digest_and_altered_embedded_metric_are_rejected() {
    let source_bytes = line(&producer(parser_witness()));
    let original_wrapper = wrapper(&source_bytes);
    let required = vec!["case".to_owned()];

    assert!(
        imported(
            &line(&original_wrapper),
            "phase",
            &required,
            &source_bytes,
        )
        .is_ok()
    );

    let mut wrong_digest = original_wrapper.clone();
    wrong_digest["details"]["source_records_sha256"] = json!(sha(b"other"));
    assert!(
        imported(
            &line(&wrong_digest),
            "phase",
            &required,
            &source_bytes,
        )
        .is_err()
    );

    let mut changed_metric = original_wrapper.clone();
    changed_metric["details"]["producer_record"]["details"]["execution"]["rows"][0]
        ["metric"] = json!(0.0);
    assert!(
        imported(
            &line(&changed_metric),
            "phase",
            &required,
            &source_bytes,
        )
        .is_err()
    );

    let mut extra_field = original_wrapper.clone();
    extra_field["details"]["producer_record"]["details"]["execution"]["rows"][0]
        ["invented"] = json!(true);
    assert!(
        imported(
            &line(&extra_field),
            "phase",
            &required,
            &source_bytes,
        )
        .is_err()
    );

    let mut missing_field = original_wrapper;
    missing_field["details"]["producer_record"]["details"]["execution"]["rows"][0]
        .as_object_mut()
        .unwrap()
        .remove("fixture_index");
    assert!(
        imported(
            &line(&missing_field),
            "phase",
            &required,
            &source_bytes,
        )
        .is_err()
    );
}

#[test]
fn imported_wrapper_does_not_replace_original_http_row_boundary() {
    let original = producer(parser_witness());
    let original_rows = original["details"]["execution"]["rows"].clone();
    let expected_rows = serde_json::to_vec(&original_rows).unwrap();
    let source_bytes = line(&original);
    let global_bytes = line(&wrapper(&source_bytes));

    let source_record = saved_jsonl_record(&source_bytes, None, "case").unwrap();
    let source_rows =
        saved_json_object_member(source_record, &["details", "execution", "rows"]).unwrap();
    assert_eq!(source_rows, expected_rows);

    let imported_record =
        saved_jsonl_record(&global_bytes, Some("phase"), "case").unwrap();
    let imported_rows = saved_json_object_member(
        imported_record,
        &["details", "producer_record", "details", "execution", "rows"],
    )
    .unwrap();

    // Parsed-source wrapper bytes cannot replace original numerical bytes.
    assert_ne!(imported_rows, source_rows);

    assert!(
        imported(
            &global_bytes,
            "phase",
            &["case".to_owned()],
            &source_bytes,
        )
        .is_ok()
    );

    // Alter the source without changing its historically bound wrapper.
    let mut changed = original;
    changed["details"]["execution"]["rows"][0]["metric"] = json!(0.0);
    assert!(
        imported(
            &global_bytes,
            "phase",
            &["case".to_owned()],
            &line(&changed),
        )
        .is_err()
    );
}
