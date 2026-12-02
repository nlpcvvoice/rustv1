//! Complete Stage 1 integration test suite verifying cross-phase reconciliation consumers
//! against the public surface of the disposable fixture across both typed mutation modes
//! with strict failure attribution.

#![cfg(all(test, feature = "scheduler-test-seam"))]

use super::accept_m4_integration_fixture::{
    classify_error, DisposableFixture, FailureAttribution, MutationHarness, MutationKind,
};
use std::fs;

#[test]
fn fixture_baseline_witness_demonstrates_active_parser_discrepancy() {
    let fixture = DisposableFixture::new().expect("fixture creation");
    let w = &fixture.witness;
    assert_ne!(
        w.computed_metric.to_bits(),
        w.reparsed_metric.to_bits(),
        "numerical witness must establish active float parser discrepancy"
    );
}

#[test]
fn consumer_http_artifacts_baseline_and_mutation_attribution() {
    MutationHarness::test_http_consumer(None).expect("HTTP baseline must succeed");
    MutationHarness::test_http_consumer(Some(MutationKind::CommitmentMismatch))
        .expect("HTTP commitment mismatch must attribute to CommitmentMismatch");
    MutationHarness::test_http_consumer(Some(MutationKind::NumericalMismatch))
        .expect("HTTP numerical mismatch must attribute to NumericalMismatch");
}

#[test]
fn consumer_scheduler_wave_reconcile_and_coalescing_attribution() {
    MutationHarness::test_scheduler_consumer(None).expect("scheduler baseline must succeed");
    MutationHarness::test_scheduler_consumer(Some(MutationKind::CommitmentMismatch))
        .expect("scheduler commitment mismatch must attribute to CommitmentMismatch");
    MutationHarness::test_scheduler_consumer(Some(MutationKind::NumericalMismatch))
        .expect("scheduler numerical/manifest discrepancy must attribute correctly");
}

#[test]
fn consumer_recovery_sidecar_and_aggregate_baseline_and_mutation_attribution() {
    let fixture = DisposableFixture::new().expect("fixture creation");
    let mut continuation = fixture.lineage_continuation.clone_for_test();

    let recovery_continuation = continuation
        .reconcile_recovery_http_artifacts()
        .expect("recovery baseline reconciliation must succeed");
    assert_eq!(
        recovery_continuation.recovery_http_reconciliation["boundary"],
        "RECOVERY-HTTP-ARTIFACTS-RECONCILED"
    );

    MutationHarness::test_recovery_consumer(Some(MutationKind::CommitmentMismatch))
        .expect("recovery commitment mismatch must attribute to CommitmentMismatch");
    MutationHarness::test_recovery_consumer(Some(MutationKind::NumericalMismatch))
        .expect("recovery numerical mismatch must attribute to NumericalMismatch");
}

#[test]
fn consumer_independent_reconstruction_prerequisites_and_mutation_attribution() {
    let fixture = DisposableFixture::new().expect("fixture creation");
    let mut continuation = fixture.poison_continuation.clone_for_test();

    let indep_continuation = continuation
        .reconcile_independent_artifacts()
        .expect("independent reconciliation baseline must succeed");
    assert_eq!(
        indep_continuation.independent_reconciliation["boundary"],
        "INDEPENDENT-MODE-ARTIFACTS-RECONCILED"
    );

    MutationHarness::test_independent_consumer(Some(MutationKind::CommitmentMismatch))
        .expect("independent commitment mismatch must attribute to CommitmentMismatch");
    MutationHarness::test_independent_consumer(Some(MutationKind::NumericalMismatch))
        .expect("independent numerical mismatch must attribute to NumericalMismatch");
}

#[test]
fn consumer_scheduler_aggregate_reconstruction() {
    let fixture = DisposableFixture::new().expect("fixture creation");
    let mut continuation = fixture.independent_continuation.clone_for_test();

    let sched_continuation = continuation
        .reconcile_scheduler_artifacts()
        .expect("scheduler aggregate reconstruction must succeed");
    assert_eq!(
        sched_continuation.scheduler_reconciliation["boundary"],
        "SCHEDULER-ARTIFACTS-RECONCILED"
    );
    assert_eq!(
        sched_continuation.scheduler_reconciliation["scheduler_phase_complete"],
        true
    );
}

#[test]
fn persisted_metric_numerical_mutation_retaining_vectors() {
    let fixture = DisposableFixture::new().expect("fixture creation");
    let mut continuation = fixture.local_continuation.clone_for_test();

    let http_dir = fixture.core_out.join("http");
    let mut resp_entry = None;
    for entry in fs::read_dir(&http_dir).expect("read http dir") {
        let p = entry.expect("entry").path();
        if p.extension().map_or(false, |ext| ext == "bin")
            && p.file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with(".response.bin")
        {
            resp_entry = Some(p);
            break;
        }
    }
    let resp_path = resp_entry.expect("response file exists");
    let resp_bytes_before = fs::read(&resp_path).expect("read response file before");

    let lines = fs::read_to_string(&fixture.http_source_records_path).expect("read records");
    let mut mutated_lines = Vec::new();
    let mut mutated = false;
    for line in lines.lines() {
        if !line.trim().is_empty() {
            let mut val: serde_json::Value = serde_json::from_str(line).expect("parse record json");
            if !mutated && val["status"] == "executed" && val["pass"] == true {
                if let Some(rows) = val["details"]["execution"]["rows"].as_array_mut() {
                    if let Some(r0) = rows.get_mut(0) {
                        r0["output_f32le_sha256"] = serde_json::json!(
                            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
                        );
                        mutated = true;
                    }
                }
            }
            mutated_lines.push(serde_json::to_string(&val).expect("serialize record"));
        }
    }
    assert!(
        mutated,
        "failed to inject persisted numerical metric mutation"
    );
    let new_content = mutated_lines.join("\n") + "\n";
    fs::write(&fixture.http_source_records_path, new_content.as_bytes())
        .expect("write mutated records");

    let resp_bytes_after = fs::read(&resp_path).expect("read response file after");
    assert_eq!(
        resp_bytes_before, resp_bytes_after,
        "response vector bytes on disk must remain bit-identical"
    );

    let err = continuation
        .reconcile_imports()
        .expect_err("persisted metric numerical mutation must be rejected");
    assert_eq!(
        classify_error(&err),
        FailureAttribution::NumericalMismatch,
        "retained-vector numerical mutation must attribute to NumericalMismatch: {err:#}"
    );
}
