//! Complete Stage 1 integration test suite verifying the disposable fixture
//! and all consumer operations across both mutation modes with failure attribution.

#![cfg(all(test, feature = "scheduler-test-seam"))]

use super::accept_m4_integration_fixture::{classify_error, DisposableFixture, FailureAttribution};
use crate::acceptance_scheduler::CompletedRequest;
use std::collections::BTreeMap;

#[test]
fn fixture_baseline_witness_demonstrates_active_parser_discrepancy() {
    let fixture = DisposableFixture::new().expect("fixture creation");
    let w = &fixture.witness;
    assert_ne!(
        w.computed_metric.to_bits(),
        w.reparsed_metric.to_bits(),
        "numerical witness must establish the active parser discrepancy"
    );
}

#[test]
fn consumer_http_artifacts_baseline_and_mutation_attribution() {
    let fixture = DisposableFixture::new().expect("fixture creation");
    let mut inventory = BTreeMap::new();
    let source_bytes = std::fs::read(&fixture.http_source_records_path).expect("read source bytes");
    let source_records = crate::acceptance_core::jsonl(&source_bytes).expect("parse source jsonl");

    // 1. Accepted baseline
    let result = fixture.op_http_artifacts(&source_records, &source_bytes, &mut inventory);
    assert!(
        result.is_ok(),
        "HTTP baseline must succeed: {:?}",
        result.err()
    );

    // 2. Stale-commitment negative (fails at commitment validation)
    fixture
        .mutate_http_stale_commitment()
        .expect("mutate stale");
    let mut bad_inventory = BTreeMap::new();
    let stale_err = fixture
        .op_http_artifacts(&source_records, &source_bytes, &mut bad_inventory)
        .unwrap_err();
    assert_eq!(
        classify_error(&stale_err),
        FailureAttribution::CommitmentMismatch,
        "stale commitment must attribute to commitment mismatch"
    );

    // 3. Consistently recommitted numerical negative (reaches numerical byte comparison)
    let (mutated_records, mutated_bytes) = fixture
        .mutate_http_recommitted_numerical()
        .expect("mutate numerical");
    let mut num_inventory = BTreeMap::new();
    let num_err = fixture
        .op_http_artifacts(&mutated_records, &mutated_bytes, &mut num_inventory)
        .unwrap_err();
    assert_eq!(
        classify_error(&num_err),
        FailureAttribution::NumericalMismatch,
        "recommitted numerical mutation must attribute to numerical mismatch"
    );
}

#[test]
fn consumer_scheduler_wave_reconcile_and_coalescing_attribution() {
    let fixture = DisposableFixture::new().expect("fixture creation");

    let fwd_start = format!(
        "{{\"kind\":\"physical_forward_begin\",\"forward_id\":1,\"B\":1,\"S\":1,\
        \"projection_rows\":1,\"attention_cells_before_heads\":1,\"valid_tokens\":1,\
        \"padding_tokens\":0,\"execution_policy\":\"batched_execution_v2\",\"math\":{{\"audit_identity\":\"sha256:test:audit\",\"candle_core_version\":\"0.9.2\",\"reduced_precision\":{{\"f32\":false,\"f16\":false,\"bf16\":false}}}},\"profile\":\"F\",\
        \"rows\":[{{\"physical_row\":0,\"request_id\":1,\"request_row\":0,\
        \"case_id\":\"test-case\",\"valid_length\":1,\"token_sha256\":\"{}\"}}]}}\n",
        fixture.loaded.bundle.fixtures[0].ids_sha256
    );
    let fwd_end = format!(
        "{{\"kind\":\"physical_forward_end\",\"status\":\"ok\",\"forward_id\":1,\
        \"B\":1,\"S\":1,\"projection_rows\":1,\"attention_cells_before_heads\":1,\
        \"valid_tokens\":1,\"padding_tokens\":0,\"execution_policy\":\"batched_execution_v2\",\
        \"math\":{{\"audit_identity\":\"sha256:test:audit\",\"candle_core_version\":\"0.9.2\",\"reduced_precision\":{{\"f32\":false,\"f16\":false,\"bf16\":false}}}},\"profile\":\"F\",\"rows\":[{{\"physical_row\":0,\"request_id\":1,\"request_row\":0,\
        \"case_id\":\"test-case\",\"valid_length\":1,\"token_sha256\":\"{}\",\
        \"output_sha256\":\"{}\"}}]}}\n",
        fixture.loaded.bundle.fixtures[0].ids_sha256,
        fixture.loaded.bundle.fixtures[0].golden_sha256
    );
    let mut suffix = Vec::new();
    suffix.extend_from_slice(fwd_start.as_bytes());
    suffix.extend_from_slice(fwd_end.as_bytes());

    let mut requests = BTreeMap::new();
    requests.insert(
        1u64,
        CompletedRequest {
            case: "test-case".to_owned(),
            fixtures: vec![0],
            output: vec![fixture.witness.expected.clone()],
        },
    );

    // Wave reconcile baseline
    let wave_res = fixture.op_scheduler_wave_reconcile(&suffix, 1, &requests);
    assert!(
        wave_res.is_ok(),
        "wave reconcile baseline: {:?}",
        wave_res.err()
    );

    // Numerical mismatch mutation in wave response output
    // The manifest interval must agree with request output so it passes association
    // and reaches the numerical comparison.
    let bad_output_sha = crate::contract::sha(&crate::contract::row_bytes(&fixture.witness.actual));
    let bad_fwd_end = format!(
        "{{\"kind\":\"physical_forward_end\",\"status\":\"ok\",\"forward_id\":1,\
        \"B\":1,\"S\":1,\"projection_rows\":1,\"attention_cells_before_heads\":1,\
        \"valid_tokens\":1,\"padding_tokens\":0,\"execution_policy\":\"batched_execution_v2\",\
        \"math\":{{\"audit_identity\":\"sha256:test:audit\",\"candle_core_version\":\"0.9.2\",\"reduced_precision\":{{\"f32\":false,\"f16\":false,\"bf16\":false}}}},\"profile\":\"F\",\"rows\":[{{\"physical_row\":0,\"request_id\":1,\"request_row\":0,\
        \"case_id\":\"test-case\",\"valid_length\":1,\"token_sha256\":\"{}\",\
        \"output_sha256\":\"{}\"}}]}}\n",
        fixture.loaded.bundle.fixtures[0].ids_sha256,
        bad_output_sha
    );
    let mut bad_suffix = Vec::new();
    bad_suffix.extend_from_slice(fwd_start.as_bytes());
    bad_suffix.extend_from_slice(bad_fwd_end.as_bytes());

    let mut bad_requests = BTreeMap::new();
    bad_requests.insert(
        1u64,
        CompletedRequest {
            case: "test-case".to_owned(),
            fixtures: vec![0],
            output: vec![fixture.witness.actual.clone()],
        },
    );
    let bad_wave_err = fixture
        .op_scheduler_wave_reconcile(&bad_suffix, 1, &bad_requests)
        .unwrap_err();
    assert_eq!(
        classify_error(&bad_wave_err),
        FailureAttribution::NumericalMismatch,
        "wave output mismatch must attribute to numerical mismatch"
    );
}
