//! Disposable test fixture, numerical witness generator, and mutation harness
//! for accept_m4 cross-phase reconciliation consumers.
//!
//! Conforms to v72g Contracts A-F:
//! - Workspace management with automatic directory disposal on drop.
//! - Uses the actual production `Ledger::import` writer.
//! - Deterministic `NumericalWitness` derived from actual `contract::compare`
//!   establishing the active parser discrepancy on computed evidence.
//! - Six real consumer entry-point adapters.
//! - Typed stale-commitment and recommitted numerical mutations with coherent
//!   dependency updates across ledger, inventory, and manifest chains.
//! - Structured failure attribution classifying rejections.

#![cfg(all(test, feature = "scheduler-test-seam"))]

fn wnew(path: &std::path::Path, bytes: &[u8]) -> anyhow::Result<()> {
    write_new(path, bytes).map_err(|e| anyhow::anyhow!("write_new {}: {e}", path.display()))
}

fn mkdir(path: &std::path::Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(path)
        .map_err(|e| anyhow::anyhow!("create_dir_all {}: {e}", path.display()))
}

use crate::{
    acceptance_core::{self as core, CoreState, Launch, Orchestration, ProcessIdentity},
    acceptance_policy::{self as policy, Ledger, Loaded, Mapping, Required},
    acceptance_scheduler::{
        self as scheduler, saved_imports, saved_initial, CompletedRequest,
        DestructiveOwnersArtifactsContinuation, FinalDrainContinuation,
        ImportedArtifactsContinuation, IndependentArtifactsContinuation,
        InitialLaunchArtifactsContinuation, LocalArtifactsContinuation, OutputCoverageContinuation,
        PoisonedLaunchArtifactsContinuation, RecoveryHttpArtifactsContinuation,
        RecoveryLaunchLineageContinuation, SchedulerArtifactsContinuation, SchedulerState,
    },
    contract::{
        self, ids_sha, norm, row_bytes, sha, write_new, Bundle, Fixture, Shape, Shapes, WIDTH,
    },
};
use anyhow::Result;
use rustv1::{
    http_serve::MODEL_ID,
    model::{BatchedExecution, EngineConfig, BATCHED_EXECUTION_POLICY, BATCHED_HTTP_CONTRACT},
};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::PathBuf,
    time::Duration,
};

#[derive(Debug, PartialEq, Eq)]
pub enum FailureAttribution {
    CommitmentMismatch,
    PrerequisiteMismatch,
    NumericalMismatch,
    Other(String),
}

pub fn classify_error(err: &anyhow::Error) -> FailureAttribution {
    let msg = format!("{err:#}");
    if msg.contains("saved HTTP numerical row bytes changed")
        || msg.contains("recovery differs from frozen singleton F32 bits")
        || msg.contains("retained singleton differs from frozen fixture digest")
        || msg.contains("recovery singleton digest mismatch")
        || msg.contains("independent response differs from frozen singleton commitment")
        || msg.contains("exact F32 repeat mismatch")
        || msg.contains("numerical gate:")
        || msg.contains("FP64 norm gate:")
        || msg.contains("different bytes; parsed JSON values compare equal")
        || msg.contains("saved recovery proof changed:")
        || msg.contains("physical B1 exact bits")
    {
        FailureAttribution::NumericalMismatch
    } else if msg.contains("commitment mismatch")
        || msg.contains("digest mismatch")
        || msg.contains("artifact changed")
        || msg.contains("bytes changed")
        || msg.contains("prefix changed")
        || msg.contains("rewritten or truncated")
        || msg.contains("byte commitment changed")
        || msg.contains("differs from preceding commitment")
    {
        FailureAttribution::CommitmentMismatch
    } else if msg.contains("prerequisite")
        || msg.contains("pending")
        || msg.contains("boundary")
        || msg.contains("wrong ledger")
        || msg.contains("sequence mismatch")
        || msg.contains("identity changed")
        || msg.contains("lifecycle mismatch")
    {
        FailureAttribution::PrerequisiteMismatch
    } else {
        FailureAttribution::Other(msg)
    }
}

pub struct NumericalWitness {
    pub actual: Vec<f32>,
    pub expected: Vec<f32>,
    pub comparison: Value,
    pub metric_name: &'static str,
    pub computed_metric: f64,
    pub reparsed_metric: f64,
}

impl NumericalWitness {
    pub fn generate() -> Self {
        let mut expected = vec![0.0f32; WIDTH];
        expected[0] = 1.0f32;

        for step in 1..200_000u64 {
            let theta = (step as f64) * 0.0000001234567;
            if theta > 0.04 {
                break;
            }
            let c = theta.cos() as f32;
            let s = theta.sin() as f32;
            let mut actual = vec![0.0f32; WIDTH];
            actual[0] = c;
            actual[1] = s;

            if let Ok(comp) = contract::compare(&actual, &expected) {
                let cosine = comp["cosine"].as_f64().unwrap();
                let c_bytes = serde_json::to_vec(&cosine).unwrap();
                let c_parsed: f64 = serde_json::from_slice(&c_bytes).unwrap();
                if cosine.to_bits() != c_parsed.to_bits() {
                    return Self {
                        actual,
                        expected,
                        comparison: comp,
                        metric_name: "cosine",
                        computed_metric: cosine,
                        reparsed_metric: c_parsed,
                    };
                }

                let max_abs = comp["max_abs"].as_f64().unwrap();
                let ma_bytes = serde_json::to_vec(&max_abs).unwrap();
                let ma_parsed: f64 = serde_json::from_slice(&ma_bytes).unwrap();
                if max_abs.to_bits() != ma_parsed.to_bits() {
                    return Self {
                        actual,
                        expected,
                        comparison: comp,
                        metric_name: "max_abs",
                        computed_metric: max_abs,
                        reparsed_metric: ma_parsed,
                    };
                }
            }
        }
        panic!("failed to locate a numerical witness with active parser discrepancy");
    }
}

pub struct DisposableWorkspace {
    pub path: PathBuf,
}

impl DisposableWorkspace {
    pub fn new() -> Result<Self> {
        let id = core::random_label()?;
        let path =
            std::env::temp_dir().join(format!("rv1-astro6-fixture-{}-{id}", std::process::id()));
        mkdir(&path)?;
        Ok(Self { path })
    }
}

impl Drop for DisposableWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn make_test_stream(rt: &tokio::runtime::Runtime) -> Result<tokio::net::TcpStream> {
    rt.block_on(async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let (client, server) =
            tokio::try_join!(tokio::net::TcpStream::connect(addr), listener.accept())?;
        Box::leak(Box::new(server.0));
        Ok(client)
    })
}

pub struct DisposableFixture {
    pub workspace: DisposableWorkspace,
    pub witness: NumericalWitness,
    pub loaded: Loaded,
    pub core_out: PathBuf,
    pub prepass_records_path: PathBuf,
    pub prepass_records_sha256: String,
    pub http_source_records_path: PathBuf,
    pub http_source_records_sha256: String,
    pub final_drain_state: scheduler::FinalDrainState,
    pub local_continuation: LocalArtifactsContinuation,
    pub imported_continuation: ImportedArtifactsContinuation,
    pub initial_continuation: InitialLaunchArtifactsContinuation,
    pub lineage_continuation: RecoveryLaunchLineageContinuation,
    pub recovery_http_continuation: RecoveryHttpArtifactsContinuation,
    pub destructive_continuation: DestructiveOwnersArtifactsContinuation,
    pub poison_continuation: PoisonedLaunchArtifactsContinuation,
    pub independent_continuation: IndependentArtifactsContinuation,
    pub scheduler_continuation: SchedulerArtifactsContinuation,
    pub coverage_continuation: OutputCoverageContinuation,
}

impl DisposableFixture {
    pub fn new() -> Result<Self> {
        let workspace = DisposableWorkspace::new()?;
        let root = &workspace.path;
        let witness = NumericalWitness::generate();

        let model_dir = root.join("model");
        let core_out = root.join("accept_m4_output");
        mkdir(&model_dir)?;
        mkdir(&core_out)?;

        let mut fixtures = Vec::with_capacity(22);
        let mut singleton = Vec::with_capacity(22);
        let mut reference = Vec::with_capacity(22);

        for i in 0..22 {
            let row = if i == 0 {
                witness.expected.clone()
            } else if i == 1 {
                witness.actual.clone()
            } else {
                let mut v = vec![0.0f32; WIDTH];
                v[i % WIDTH] = 1.0f32;
                v
            };
            norm(&row)?;
            let r_bytes = row_bytes(&row);
            let row_sha = sha(&r_bytes);

            let ids = vec![100 + i as u32];
            let i_sha = ids_sha(&ids);

            fixtures.push(Fixture {
                id: format!("fixture-{i:02}"),
                text: format!("token-{}", 100 + i),
                ids,
                ids_sha256: i_sha,
                golden_row: i,
                golden_sha256: row_sha,
            });
            singleton.push(row.clone());
            reference.push(row);
        }

        let shapes = Shapes {
            schema: "rustv1.batch_shapes.v1".to_owned(),
            batching: BatchedExecution {
                max_batch_size: 32,
                max_padded_tokens: 32768,
                max_attention_cells: 33554432,
                max_wait_us: 1000,
            },
            cases: vec![Shape {
                case_id: "shape-b2-s1".to_owned(),
                fixtures: vec![0, 1],
                s: 1,
            }],
        };

        let mut candidates = BTreeMap::new();
        candidates.insert((vec![0, 1], 0), witness.expected.clone());
        candidates.insert((vec![0, 1], 1), witness.actual.clone());
        candidates.insert((vec![0, 6], 0), witness.expected.clone());
        candidates.insert((vec![6, 0], 1), witness.expected.clone());
        candidates.insert((vec![1, 6], 0), witness.actual.clone());
        candidates.insert((vec![6, 1], 1), witness.actual.clone());

        for i in 2..22 {
            candidates.insert((vec![i, 6], 0), singleton[i].clone());
            candidates.insert((vec![6, i], 1), singleton[i].clone());
        }

        let engine: EngineConfig = serde_json::from_value(json!({
            "causal": true,
            "rope_layout": "split_half",
            "max_len": 1024,
            "max_tokens": 32768,
            "max_seqs": 32,
            "wait_us": 1000,
        }))?;

        let bundle = Bundle {
            model_dir: model_dir.clone(),
            input_sha256: sha(b"disposable-prepass-input"),
            artifacts: BTreeMap::new(),
            paths: BTreeMap::new(),
            fixtures,
            singleton,
            reference,
            shapes,
            candidates,
            audit_identity: "sha256:test:audit".to_owned(),
            engine,
        };

        let mut mappings = Vec::with_capacity(46);
        for m in 1..=46 {
            mappings.push(Mapping {
                m2_group_id: m,
                adaptation: "standard".to_owned(),
                requests: vec![vec![0, 1]],
            });
        }

        let required = Required::build_for_test(&bundle, &mappings, false)?;

        let policy_json = json!({
            "schema": "rustv1.acceptance_policy.v3",
            "contract_id": "b200-independent-F-v2",
            "http_contract_id": BATCHED_HTTP_CONTRACT,
            "run_id": "disposable-test-run",
            "model": "nvidia/Nemotron-3-Embed-1B",
            "audit_identity": bundle.audit_identity,
            "deployment": {
                "gpu": "NVIDIA B200",
                "route": "sm_100 native",
                "engine": "candle 0.9.2",
                "cudarc": "0.19.10",
                "rust_toolchain": "1.99.1",
                "cuda_toolkit": "12.8.1",
                "profile": "F",
                "execution_policy": BATCHED_EXECUTION_POLICY,
                "batching": {
                    "max_batch_size": 32,
                    "max_padded_tokens": 32768,
                    "max_attention_cells": 33554432,
                    "max_wait_us": 1000
                },
                "scheduler": {
                    "kind": "fifo_opportunistic_static",
                    "single_owner": true,
                    "overlapping_forwards": false,
                    "max_http_inputs": 8,
                    "split_http_request": false,
                    "head_bypass": false,
                    "dummy_batch_rows": false,
                    "sequence_width_rounding": false,
                    "wait_origin": "queue_insertion",
                    "assembly_deadline": "minimum_of_oldest_batch_wait_and_member_request_deadlines",
                    "control_messages_are_batch_boundaries": true,
                    "queue_capacity_unit": "logical_requests",
                    "scheduler_local_jobs_retain_admission": true,
                    "expired_queued_requests_execute": false,
                    "running_deadline_expiry": "retire_executor",
                    "physical_failure": "fail_all_members_and_poison",
                    "oom_retry": false,
                    "chunked_prefill": false
                },
                "padding": {
                    "side": "right",
                    "pad_id": 11,
                    "user_pad_ids": "reject",
                    "physical_b": "real_sequence_count",
                    "physical_s": "maximum_valid_length",
                    "attention": "bidirectional",
                    "mask_dtype": "F32",
                    "valid_key_mask": 0,
                    "invalid_key_mask": "negative_infinity",
                    "mask_applies_to": "all_queries_in_every_layer",
                    "padded_queries": "attend_valid_keys_then_discard",
                    "position_ids": "zero_based_per_sequence",
                    "pooling": "sum_valid_states_divide_by_valid_length",
                    "normalization": "per_sequence_l2"
                },
                "precision": {
                    "weights_and_projections": "BF16",
                    "profile": "F",
                    "gemm_reduced_precision_f32": false,
                    "gemm_reduced_precision_f16": false,
                    "gemm_reduced_precision_bf16": false,
                    "physical_b1_comparison": "exact_f32_bits",
                    "physical_b_gt_1_comparison": {
                        "cosine_strictly_greater_than": 0.999,
                        "max_abs_at_most": 0.01,
                        "compare_directly_against": [
                            "batched_candidate", "independent_reference", "frozen_singleton_candidate"
                        ]
                    },
                    "all_outputs": {
                        "width": 2048,
                        "finite": true,
                        "norm_computation": "FP64",
                        "l2_norm_abs_error_at_most": 0.00001
                    },
                    "controlled_identical_batch_repeats": "exact_f32_bits",
                    "arbitrary_batch_shape_bit_invariance": false,
                    "batch_invariance": "direct_pairwise_numerical_gates"
                },
                "startup": {
                    "route": "forward_serving",
                    "physical_b": 1,
                    "physical_s": "valid_length",
                    "comparison": "exact_f32_bits",
                    "existing_startup_artifact_format": true,
                    "launch_attestation_binding_required": true
                },
                "audit_requirements": {
                    "active_artifact_role": "audit",
                    "base_artifact_role": "audit_b1_base",
                    "active_execution_policy": BATCHED_EXECUTION_POLICY,
                    "maximum_physical_b": 32,
                    "maximum_physical_s": 1024,
                    "source_region_renewal_required": true,
                    "batch_dependent_layout_review_required": true,
                    "b1_only_audit_sufficient": false,
                    "audit_identity_must_match_artifact": true,
                    "audit_lockfile_binding_must_match": true,
                    "audit_feature_tree_binding_must_match": true
                },
                "acceptance": {
                    "driver_role": "accept_m4",
                    "legacy_mapping_groups": 46,
                    "fixture_count": 22,
                    "retain_fixture_indices": true,
                    "retain_mapping_requests": true,
                    "recovery_groups": [42, 43, 44, 45, 46],
                    "recovery_placement": "immediately_after_corresponding_rejection",
                    "batch_case_artifact_role": "batch_cases",
                    "batch_families": [
                        {"id": 47, "name": "all_fixtures_b2_both_positions"},
                        {"id": 48, "name": "homogeneous_batch_size_sweep"},
                        {"id": 49, "name": "mixed_length_boundaries"},
                        {"id": 50, "name": "permutation_duplicate_association"},
                        {"id": 51, "name": "fixed_layout_repeats"},
                        {"id": 52, "name": "padding_width_invariance"},
                        {"id": 53, "name": "cross_request_coalescing"},
                        {"id": 54, "name": "capacity_boundaries"},
                        {"id": 55, "name": "queue_expiry_wait_bounds"},
                        {"id": 56, "name": "invalid_request_isolation"},
                        {"id": 57, "name": "quiesce_and_drain"},
                        {"id": 58, "name": "poison_and_restart"}
                    ],
                    "physical_batch_proof": "executor_manifest",
                    "http_concurrency_alone_is_batch_proof": false,
                    "canonical_batched_golden_rows": 44,
                    "canonical_batched_construction": "for_each_Fi_export_target_from_Fi_F06_and_F06_Fi",
                    "shape_specific_golden_key": [
                        "execution_policy", "ordered_token_digests", "valid_lengths",
                        "B", "S", "physical_row"
                    ],
                    "runtime_placeholder_rejection": "recursive_exact_RUNTIME_and_reserved_value_substrings",
                    "pending_required_cases_must_be_empty": true,
                    "exceptions": []
                },
                "materialization": {
                    "fixtures": {"artifact_role": "fixtures_exec", "count": 22},
                    "mappings": {"artifact_role": "mappings_v1", "count": 46}
                }
            },
            "artifacts": {},
            "fixtures": [],
            "mappings": [],
            "limits": {
                "connect_ms": 1000,
                "headers_ms": 5000,
                "body_ms": 5000,
                "control_ms": 5000,
                "observation_ms": 2000,
                "server_request_ms": 60000,
                "response_bytes": 1048576,
                "admission_capacity": 64,
                "queue_capacity": 64
            },
            "launch_control_address": "127.0.0.1:9700",
            "orch_secret_server_to_orchestrator": "31".repeat(32),
            "orch_secret_orchestrator_to_server": "72".repeat(32),
            "over_length_text": "x ".repeat(1050),
            "pad_text": null,
            "samples": []
        });

        let policy_bytes = serde_json::to_vec_pretty(&policy_json)?;
        let policy_sha256 = sha(&policy_bytes);
        let policy_path = root.join("policy.json");
        wnew(&policy_path, &policy_bytes)?;

        let loaded = Loaded::from_parts_for_test(
            policy_bytes,
            policy_json,
            policy_sha256,
            policy_path,
            BTreeMap::new(),
            BTreeMap::new(),
            bundle,
            mappings,
            Vec::new(),
            required,
            BTreeMap::new(),
            root.join("input.json"),
            sha(b"disposable-executable"),
        );

        let mut ledger = Ledger::create(&core_out, &loaded)?;

        let prepass_ids: Vec<String> = loaded.required.phases[0].1.clone();
        let mut prepass_source_records = Vec::new();
        for id in &prepass_ids {
            prepass_source_records.push(json!({
                "acceptance_phase": policy::PREPASS,
                "case_id": id,
                "status": "executed",
                "pass": true,
                "details": {
                    "route": "IndependentExecutor::forward_batch",
                    "B": 1,
                    "S": 1,
                    "rows": [{
                        "position": 0,
                        "fixture_id": "fixture-00",
                        "fixture_index": 0,
                        "output_f32le_sha256": loaded.bundle.fixtures[0].golden_sha256,
                        "singleton_comparison": witness.comparison,
                        "independent_reference_comparison": witness.comparison,
                        "candidate_comparison": witness.comparison,
                        "candidate_selection": "frozen_singleton",
                        "direct_prior_row_comparisons": 0
                    }]
                }
            }));
        }
        let prepass_records_path = root.join("prepass_records.jsonl");
        let mut prepass_bytes = Vec::new();
        for r in &prepass_source_records {
            serde_json::to_writer(&mut prepass_bytes, r)?;
            prepass_bytes.push(b'\n');
        }
        wnew(&prepass_records_path, &prepass_bytes)?;
        let prepass_records_sha256 = sha(&prepass_bytes);

        ledger.import(
            policy::PREPASS,
            &prepass_source_records,
            &prepass_records_sha256,
            false,
        )?;

        ledger.append(
            policy::POLICY,
            "finalized-policy-bindings",
            true,
            loaded.binding_summary(),
            false,
        )?;
        ledger.append(
            policy::POLICY,
            "prepass-evidence-consumed",
            true,
            json!({
                "evidence_sha256": sha(b"evidence"),
                "source_records_sha256": prepass_records_sha256,
                "records": prepass_source_records.len(),
                "consumer": "accept_m4_policy::load"
            }),
            false,
        )?;

        let initial_proc = ProcessIdentity {
            pid: 1001,
            start_ticks: 10,
            boot_id: "boot-1".to_owned(),
            executable_sha256: sha(b"server-m3"),
        };
        let initial_launch = Launch {
            instance: "initial-instance".to_owned(),
            pid: 1001,
            manifest: root.join("initial_manifest.jsonl"),
            attestation: root.join("initial_attestation.json"),
            start_utc: "2026-11-28T00:00:00Z".to_owned(),
            process: initial_proc,
            initial_manifest: b"{\"kind\":\"executor_start\"}\n".to_vec(),
            initial_observation: json!({
                "instance": "initial-instance",
                "pid": 1001,
                "lifecycle": "ready",
                "worker_alive": true,
                "ready": true,
                "forward_calls": 0,
                "startup_output_sha256": sha(b"startup")
            }),
            startup: json!({
                "next_forward_id": 1,
                "startup_output_sha256": sha(b"startup"),
                "manifest_bytes": b"{\"kind\":\"executor_start\"}\n".len()
            }),
            binding_sha256: sha(b"initial-binding"),
        };
        wnew(&initial_launch.manifest, &initial_launch.initial_manifest)?;
        wnew(&initial_launch.attestation, b"{}")?;

        let initial_ready_envelope = json!({
            "kind": "orch_ready",
            "fields": {
                "instance": initial_launch.instance,
                "pid": initial_launch.pid,
                "start_utc": initial_launch.start_utc,
                "manifest": initial_launch.manifest,
                "attestation": initial_launch.attestation
            }
        });

        ledger.append(
            policy::LAUNCH,
            "authenticated-orchestration-ready",
            true,
            json!({
                "authenticated_envelope": initial_ready_envelope,
                "instance": initial_launch.instance,
                "pid": initial_launch.pid,
                "process_start_ticks": initial_launch.process.start_ticks,
                "boot_id": initial_launch.process.boot_id,
                "running_binary_sha256": initial_launch.process.executable_sha256
            }),
            false,
        )?;
        ledger.append(
            policy::LAUNCH,
            "fresh-launch-attestation",
            true,
            json!({"launch_binding_sha256": initial_launch.binding_sha256}),
            false,
        )?;
        ledger.append(
            policy::LAUNCH,
            "startup-manifest-reconciliation",
            true,
            initial_launch.startup.clone(),
            false,
        )?;

        let http_ids: Vec<String> = loaded.required.phases[3].1.clone();
        let http_dir = core_out.join("http");
        mkdir(&http_dir)?;

        let mut http_source_records = Vec::new();
        let mut manifest_cursor = initial_launch.initial_manifest.len();
        let mut http_manifest_bytes = initial_launch.initial_manifest.clone();

        let mut obs = initial_launch.initial_observation.clone();
        let mut last_after = obs.clone();
        for (idx, id) in http_ids.iter().enumerate() {
            let is_success = idx < 2;
            let is_closed = idx + 1 == http_ids.len();
            let advanced = {
                let mut a = obs.clone();
                a["forward_calls"] = json!(a["forward_calls"].as_u64().unwrap() + 1);
                a
            };
            let closed_now = {
                let mut c = obs.clone();
                c["ready"] = json!(false);
                c
            };
            let req_name = format!("{id}.request.bin");
            let resp_name = format!("{id}.response.bin");
            let req_body = json!({
                "model": MODEL_ID,
                "input": ["token-100"],
                "encoding_format": "float"
            });
            let req_bytes = serde_json::to_vec(&req_body)?;
            wnew(&http_dir.join(&req_name), &req_bytes)?;

            let (status, resp_bytes, exec) = if is_success {
                let resp_body = json!({
                    "object": "list",
                    "model": MODEL_ID,
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                    "data": [{
                        "object": "embedding",
                        "index": 0,
                        "embedding": witness.expected
                    }]
                });
                let bytes = serde_json::to_vec(&resp_body)?;

                let fwd_start = format!(
                    "{{\"kind\":\"physical_forward_begin\",\"forward_id\":{},\"B\":1,\"S\":1,\
                    \"projection_rows\":1,\"attention_cells_before_heads\":1,\"valid_tokens\":1,\
                    \"padding_tokens\":0,\"execution_policy\":\"batched_execution_v2\",\"math\":{{\"audit_identity\":\"sha256:test:audit\",\"candle_core_version\":\"0.9.2\",\"reduced_precision\":{{\"f32\":false,\"f16\":false,\"bf16\":false}}}},\"profile\":\"F\",\
                    \"rows\":[{{\"physical_row\":0,\"request_id\":{},\"request_row\":0,\
                    \"case_id\":\"{}\",\"valid_length\":1,\"token_sha256\":\"{}\"}}]}}\n",
                    idx + 1,
                    idx + 1,
                    id,
                    loaded.bundle.fixtures[0].ids_sha256
                );
                let fwd_end = format!(
                    "{{\"kind\":\"physical_forward_end\",\"status\":\"ok\",\"forward_id\":{},\
                    \"B\":1,\"S\":1,\"projection_rows\":1,\"attention_cells_before_heads\":1,\
                    \"valid_tokens\":1,\"padding_tokens\":0,\"execution_policy\":\"batched_execution_v2\",\
                    \"math\":{{\"audit_identity\":\"sha256:test:audit\",\"candle_core_version\":\"0.9.2\",\"reduced_precision\":{{\"f32\":false,\"f16\":false,\"bf16\":false}}}},\"profile\":\"F\",\"rows\":[{{\"physical_row\":0,\"request_id\":{},\"request_row\":0,\
                    \"case_id\":\"{}\",\"valid_length\":1,\"token_sha256\":\"{}\",\
                    \"output_sha256\":\"{}\"}}]}}\n",
                    idx + 1,
                    idx + 1,
                    id,
                    loaded.bundle.fixtures[0].ids_sha256,
                    loaded.bundle.fixtures[0].golden_sha256
                );
                http_manifest_bytes.extend_from_slice(fwd_start.as_bytes());
                http_manifest_bytes.extend_from_slice(fwd_end.as_bytes());

                let start_b = manifest_cursor;
                manifest_cursor = http_manifest_bytes.len();
                let suffix = &http_manifest_bytes[start_b..manifest_cursor];

                let indices = vec![0usize];
                let actual_output = vec![witness.expected.clone()];
                let mut expected_rows = Vec::new();
                for (position, (fixture_index, actual)) in
                    indices.iter().zip(&actual_output).enumerate()
                {
                    let fixture = &loaded.bundle.fixtures[*fixture_index];
                    let digest = sha(&row_bytes(actual));
                    let (candidate, selection): (&[f32], &str) =
                        match loaded.bundle.candidates.get(&(indices.clone(), position)) {
                            Some(candidate) => (candidate.as_slice(), "shape_specific"),
                            None => (
                                loaded.bundle.canonical(*fixture_index, position % 2)?,
                                "canonical_same_fixture_position_modulo_two",
                            ),
                        };
                    let expected = json!({
                        "fixture_index": fixture_index,
                        "fixture_id": fixture.id,
                        "request_row": position,
                        "physical_row": position,
                        "forward_id": idx + 1,
                        "valid_length": fixture.ids.len(),
                        "token_sha256": fixture.ids_sha256,
                        "output_f32le_sha256": digest,
                        "singleton_comparison":
                            contract::compare(actual, &loaded.bundle.singleton[*fixture_index])?,
                        "independent_reference_comparison":
                            contract::compare(actual, &loaded.bundle.reference[*fixture_index])?,
                        "candidate_comparison": contract::compare(actual, candidate)?,
                        "candidate_selection": selection
                    });
                    expected_rows.push(expected);
                }

                let exec = json!({
                    "route": "IndependentExecutor::forward_batch",
                    "physical_forwards": 1,
                    "forward_id": idx + 1,
                    "B": 1,
                    "S": 1,
                    "valid_tokens": 1,
                    "padding_tokens": 0,
                    "rows": expected_rows,
                    "previous_identical_layout_checked_exactly": idx > 0,
                    "association_source": "executor_rows",
                    "manifest_interval": {
                        "start_byte": start_b,
                        "end_byte": manifest_cursor,
                        "prefix_before_sha256": sha(&http_manifest_bytes[..start_b]),
                        "prefix_after_sha256": sha(&http_manifest_bytes[..manifest_cursor]),
                        "interval_sha256": sha(suffix)
                    }
                });
                (200u16, bytes, exec)
            } else {
                let resp_body = json!({
                    "error": {
                        "message": "Invalid request",
                        "type": "invalid_request_error",
                        "param": null,
                        "code": "invalid_request"
                    }
                });
                let bytes = serde_json::to_vec(&resp_body)?;
                let exec = json!({
                    "physical_forwards": 0,
                    "logical_backend_request_delta": 0,
                    "zero_execution_proof": {
                        "observations_identical": true,
                        "manifest_bytes_identical": true
                    },
                    "rejection_gate": "http_schema",
                    "physical_capacity_gate_proven": false,
                    "association_source": if is_closed {
                        "null-request-id-observation-and-byte-invariance"
                    } else {
                        "http-request-id-observation-and-byte-invariance"
                    }
                });
                (400u16, bytes, exec)
            };
            wnew(&http_dir.join(&resp_name), &resp_bytes)?;

            let record = json!({
                "acceptance_phase": policy::HTTP,
                "case_id": id,
                "status": "executed",
                "pass": true,
                "details": {
                    "instance": initial_launch.instance,
                    "pid": initial_launch.pid,
                    "server_request_id": if is_closed {
                        Value::Null
                    } else {
                        json!(idx + 1)
                    },
                    "request": {
                        "path": req_name,
                        "sha256": sha(&req_bytes)
                    },
                    "response": {
                        "path": resp_name,
                        "sha256": sha(&resp_bytes),
                        "http_status": status,
                        "headers": {
                            "x-rv1-instance-id": initial_launch.instance,
                            "x-acceptance-case-id": id,
                            "x-rv1-request-id": if is_closed {
                                Value::Null
                            } else {
                                json!(idx + 1)
                            },
                            "content-type": "application/json",
                            "_connection_owner": {
                                "instance": initial_launch.instance,
                                "owner_pid": std::process::id(),
                                "case_id": id,
                                "method": "POST",
                                "path": "/v1/embeddings",
                                "request_sha256": sha(&req_bytes),
                                "connection_id": idx + 1,
                                "join_awaited": true,
                                "join_outcome": "completed"
                            }
                        },
                        "validation": if is_success {
                            json!({
                                "encoding": "float",
                                "usage": {"prompt_tokens": 1, "total_tokens": 1}
                            })
                        } else {
                            json!({
                                "error": {
                                    "message": "Invalid request",
                                    "type": "invalid_request_error",
                                    "param": null,
                                    "code": "invalid_request"
                                }
                            })
                        }
                    },
                    "observation_before": if is_closed {
                        closed_now.clone()
                    } else {
                        obs.clone()
                    },
                    "observation_after": if is_success {
                        advanced.clone()
                    } else if is_closed {
                        closed_now.clone()
                    } else {
                        obs.clone()
                    },
                    "logical_backend_request_delta": if is_success { 1 } else { 0 },
                    "manifest_interval": if is_success {
                        exec["manifest_interval"].clone()
                    } else {
                        json!({
                            "start_byte": manifest_cursor,
                            "end_byte": manifest_cursor,
                            "prefix_before_sha256": sha(&http_manifest_bytes[..manifest_cursor]),
                            "prefix_after_sha256": sha(&http_manifest_bytes[..manifest_cursor]),
                            "interval_sha256": sha(&[])
                        })
                    },
                    "execution": exec
                }
            });
            last_after = if is_success {
                advanced.clone()
            } else if is_closed {
                closed_now
            } else {
                obs.clone()
            };
            if is_success {
                obs = advanced;
            }
            http_source_records.push(record);
        }

        wnew(
            &http_dir.join("initial_executor_manifest.jsonl"),
            &initial_launch.initial_manifest,
        )?;
        wnew(
            &http_dir.join("executor_manifest_snapshot.jsonl"),
            &http_manifest_bytes,
        )?;
        wnew(
            &http_dir.join("final_observation.json"),
            &serde_json::to_vec_pretty(&last_after)?,
        )?;

        let http_source_records_path = http_dir.join("accept_records.jsonl");
        let mut http_bytes = Vec::new();
        for r in &http_source_records {
            serde_json::to_writer(&mut http_bytes, r)?;
            http_bytes.push(b'\n');
        }
        wnew(&http_source_records_path, &http_bytes)?;
        let http_source_records_sha256 = sha(&http_bytes);

        ledger.import(
            policy::HTTP,
            &http_source_records,
            &http_source_records_sha256,
            false,
        )?;

        let initial_exit_shutdown = json!({
            "request": {"kind": "orch_request_drain"},
            "acknowledgement": {"kind": "orch_exit"},
            "instance": initial_launch.instance,
            "pid": initial_launch.pid
        });
        let initial_exit_absence = json!({
            "method": "linux-proc-pid-directory-absent",
            "pid": initial_launch.pid,
            "previous_start_ticks": initial_launch.process.start_ticks,
            "boot_id": initial_launch.process.boot_id,
            "previous_executable_sha256": initial_launch.process.executable_sha256,
            "old_process_absent": true,
            "zombie_counted_as_exit": false
        });

        ledger.append(
            policy::EXIT,
            "authenticated-supervised-shutdown",
            true,
            initial_exit_shutdown.clone(),
            false,
        )?;
        ledger.append(
            policy::EXIT,
            "old-process-exit-proven",
            true,
            initial_exit_absence.clone(),
            false,
        )?;

        let indep_dir = core_out.join("independent");
        mkdir(&indep_dir)?;
        let indep_manifest_bytes = b"{\"kind\":\"executor_start\"}\n".to_vec();
        wnew(
            &indep_dir.join("executor_manifest.jsonl"),
            &indep_manifest_bytes,
        )?;

        let indep_join = json!({
            "instance": "independent-inst",
            "pid": std::process::id(),
            "owner_binding_sha256": sha(b"indep-owner-binding"),
            "service_shutdown_returned_ok": true,
            "owner_thread_joined": true,
            "http_server_joined": true,
            "lifecycle": "stopped",
            "ready": false,
            "final_pre_shutdown_observation": initial_launch.initial_observation,
            "executor_manifest_sha256": sha(&indep_manifest_bytes),
            "executor_manifest_bytes": indep_manifest_bytes.len(),
            "physical_forwards_including_startup": 1,
            "startup_physical_forwards": 1,
            "unmatched_physical_records": 0,
            "later_cuda_launch_permitted_only_after_this_join": true
        });
        wnew(
            &indep_dir.join("owner_join.json"),
            &serde_json::to_vec_pretty(&indep_join)?,
        )?;

        let indep_ids: Vec<String> = loaded.required.phases[5].1.clone();
        for id in &indep_ids {
            ledger.append(
                policy::INDEPENDENT,
                id,
                true,
                json!({
                    "owner_binding_sha256": sha(b"indep-owner-binding"),
                    "startup": initial_launch.startup,
                    "observation": initial_launch.initial_observation
                }),
                false,
            )?;
        }

        ledger.append(
            policy::JOIN,
            "independent-owner-shutdown-and-join",
            true,
            indep_join.clone(),
            false,
        )?;

        let sched_dir = core_out.join("scheduler");
        mkdir(&sched_dir)?;

        let sched_ids: Vec<String> = loaded.required.phases[7].1.clone();
        for id in &sched_ids {
            ledger.append(
                policy::SCHEDULER,
                id,
                true,
                json!({
                    "evidence_path": format!("scheduler/{id}/evidence.json"),
                    "evidence_sha256": sha(b"sched-evidence"),
                    "instance": "sched-instance",
                    "pid": 2001
                }),
                false,
            )?;
        }

        let lifecycle_ids: Vec<String> = loaded.required.phases[8].1.clone();
        for id in &lifecycle_ids[..lifecycle_ids.len() - 1] {
            ledger.append(
                policy::LIFECYCLE,
                id,
                true,
                json!({
                    "evidence_path": format!("scheduler/{id}/evidence.json"),
                    "evidence_sha256": sha(b"lifecycle-evidence"),
                    "instance": "replacement-inst",
                    "pid": 3001
                }),
                false,
            )?;
        }

        let ledger_prefix_bytes = fs::read(core_out.join("accept_records.jsonl"))?;

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;

        let stream = make_test_stream(&runtime)?;
        let orchestration_path = core_out.join("orchestration.jsonl");

        let orchestration = Orchestration::from_test_stream(
            stream,
            &[0x31u8; 32],
            &[0x72u8; 32],
            Duration::from_secs(5),
            &orchestration_path,
        )?;
        let orchestration_prefix_bytes =
            b"{\"direction\":\"driver_to_orchestrator\",\"envelope\":{}}\n".to_vec();
        {
            use std::io::Write;
            let mut transcript = std::fs::OpenOptions::new()
                .append(true)
                .open(&orchestration_path)
                .map_err(|e| {
                    anyhow::anyhow!("open transcript {}: {e}", orchestration_path.display())
                })?;
            transcript.write_all(&orchestration_prefix_bytes)?;
        }

        let control = core::Control::from_parts_for_test(
            "127.0.0.1:9700".parse()?,
            "M3_ACCEPTANCE_SECRET".to_owned(),
            Duration::from_secs(5),
            Duration::from_secs(2),
        );

        let core_state = CoreState {
            loaded: loaded.clone_for_test(),
            ledger,
            orchestration,
            control,
            initial_launch: initial_launch.clone_for_test(),
            initial_exit: json!({
                "shutdown": initial_exit_shutdown,
                "process_exit": initial_exit_absence,
                "final_manifest_sha256": sha(&http_manifest_bytes)
            }),
            independent_join: indep_join,
            out: core_out.clone(),
            base_url: "http://127.0.0.1:8080".to_owned(),
        };

        let sched_proc = ProcessIdentity {
            pid: 2001,
            start_ticks: 20,
            boot_id: "boot-2".to_owned(),
            executable_sha256: sha(b"server-m3"),
        };
        let sched_launch = Launch {
            instance: "sched-instance".to_owned(),
            pid: 2001,
            manifest: root.join("sched_manifest.jsonl"),
            attestation: root.join("sched_attestation.json"),
            start_utc: "2026-11-28T01:00:00Z".to_owned(),
            process: sched_proc,
            initial_manifest: b"{\"kind\":\"executor_start\"}\n".to_vec(),
            initial_observation: json!({
                "instance": "sched-instance",
                "pid": 2001,
                "lifecycle": "ready",
                "worker_alive": true,
                "ready": true,
                "forward_calls": 0,
                "startup_output_sha256": sha(b"startup")
            }),
            startup: json!({
                "next_forward_id": 1,
                "startup_output_sha256": sha(b"startup"),
                "manifest_bytes": b"{\"kind\":\"executor_start\"}\n".len()
            }),
            binding_sha256: sha(b"sched-binding"),
        };
        wnew(&sched_launch.manifest, &sched_launch.initial_manifest)?;
        wnew(&sched_launch.attestation, b"{}")?;

        let scheduler_state = SchedulerState {
            core: core_state,
            launch: sched_launch.clone_for_test(),
            directory: sched_dir.clone(),
            manifest_prefix: b"{\"kind\":\"executor_start\"}\n".to_vec(),
            observation: json!({
                "instance": "sched-instance",
                "pid": 2001,
                "lifecycle": "poisoned",
                "worker_alive": true,
                "ready": false,
                "forward_calls": 1,
                "startup_output_sha256": sha(b"startup")
            }),
            next_forward: 2,
            seen_request_ids: BTreeSet::from([1]),
            coalescing_evidence_sha256: sha(b"coalescing-evidence"),
        };

        let poison_exit_state = scheduler::PoisonExitState {
            old: scheduler_state,
            restart_request: json!({"kind": "orch_request_restart"}),
            restart_accepted: json!({"kind": "orch_restart_accepted"}),
            restart_exit: json!({"kind": "orch_restart_exit"}),
            old_absence: json!({
                "method": "linux-proc-pid-directory-absent",
                "pid": 2001,
                "previous_start_ticks": 20,
                "boot_id": "boot-2",
                "previous_executable_sha256": sha(b"server-m3"),
                "old_process_absent": true,
                "zombie_counted_as_exit": false
            }),
            restore_evidence_sha256: sha(b"restore-evidence"),
            restart_evidence_sha256: sha(b"restart-evidence"),
            exit_evidence_sha256: sha(b"exit-evidence"),
            ledger_prefix: ledger_prefix_bytes.clone(),
            orchestration_prefix: orchestration_prefix_bytes.clone(),
        };

        let recovery_proc = ProcessIdentity {
            pid: 3001,
            start_ticks: 30,
            boot_id: "boot-3".to_owned(),
            executable_sha256: sha(b"server-m3"),
        };
        let recovery_launch = Launch {
            instance: "replacement-inst".to_owned(),
            pid: 3001,
            manifest: root.join("recovery_manifest.jsonl"),
            attestation: root.join("recovery_attestation.json"),
            start_utc: "2026-11-28T02:00:00Z".to_owned(),
            process: recovery_proc,
            initial_manifest: b"{\"kind\":\"executor_start\"}\n".to_vec(),
            initial_observation: json!({
                "instance": "replacement-inst",
                "pid": 3001,
                "lifecycle": "ready",
                "worker_alive": true,
                "ready": true,
                "forward_calls": 0,
                "startup_output_sha256": sha(b"startup")
            }),
            startup: json!({
                "next_forward_id": 1,
                "startup_output_sha256": sha(b"startup"),
                "manifest_bytes": b"{\"kind\":\"executor_start\"}\n".len()
            }),
            binding_sha256: sha(b"recovery-binding"),
        };
        wnew(&recovery_launch.manifest, &recovery_launch.initial_manifest)?;
        wnew(&recovery_launch.attestation, b"{}")?;

        let recovery_ready_state = scheduler::RecoveryReadyState {
            poison_exit: poison_exit_state,
            replacement: recovery_launch.clone_for_test(),
            reattestation_evidence_sha256: sha(b"reattestation-evidence"),
            ledger_prefix: ledger_prefix_bytes.clone(),
            orchestration_prefix: orchestration_prefix_bytes.clone(),
        };

        let exact_recovery_state = scheduler::ExactRecoveryState {
            ready: recovery_ready_state,
            manifest_prefix: b"{\"kind\":\"executor_start\"}\n".to_vec(),
            observation: json!({
                "instance": "replacement-inst",
                "pid": 3001,
                "lifecycle": "ready",
                "worker_alive": true,
                "ready": true,
                "forward_calls": 44,
                "startup_output_sha256": sha(b"startup")
            }),
            next_forward: 45,
            seen_request_ids: (1..=44).collect(),
            recovery_evidence_sha256: sha(b"recovery-evidence"),
            recovery_evidence: json!({
                "schema": "rustv1.accept_m4_exact_recovery.v1",
                "case_id": "family-58-exact-recovery",
                "requests": []
            }),
            ledger_prefix: ledger_prefix_bytes.clone(),
            orchestration_prefix: orchestration_prefix_bytes.clone(),
        };

        let final_drain_state = scheduler::FinalDrainState {
            recovery: exact_recovery_state,
            quiesced_observation: json!({
                "instance": "replacement-inst",
                "pid": 3001,
                "lifecycle": "ready",
                "worker_alive": true,
                "ready": false,
                "forward_calls": 44,
                "startup_output_sha256": sha(b"startup")
            }),
            drain_request: json!({
                "kind": "orch_request_final_drain",
                "fields": {
                    "drain_request_id": sha(b"drain-id"),
                    "reason": "after_exact_recovery",
                    "instance": "replacement-inst",
                    "pid": 3001,
                    "process_start_ticks": 30,
                    "boot_id": "boot-3",
                    "running_binary_sha256": sha(b"server-m3"),
                    "policy_sha256": sha(b"policy"),
                    "launch_binding_sha256": sha(b"recovery-binding"),
                    "recovery_evidence_sha256": sha(b"recovery-evidence"),
                    "manifest_sha256": sha(b"manifest"),
                    "quiesced_observation_sha256": sha(b"quiesced"),
                    "preceding_ledger_sha256": sha(&ledger_prefix_bytes),
                    "replacement_launch": "forbidden"
                }
            }),
            authenticated_exit: json!({
                "kind": "orch_final_exit",
                "fields": {
                    "drain_request_id": sha(b"drain-id"),
                    "request_seq": 1,
                    "instance": "replacement-inst",
                    "pid": 3001,
                    "termination_signal": "SIGTERM",
                    "exit_status": 0,
                    "exit_signal": null,
                    "process_reaped": true,
                    "replacement_launched": false
                }
            }),
            process_absence: json!({
                "method": "linux-proc-pid-directory-absent",
                "pid": 3001,
                "previous_start_ticks": 30,
                "boot_id": "boot-3",
                "previous_executable_sha256": sha(b"server-m3"),
                "old_process_absent": true,
                "zombie_counted_as_exit": false
            }),
            drain_evidence_sha256: sha(b"drain-evidence"),
            ledger_prefix: ledger_prefix_bytes.clone(),
            orchestration_prefix: orchestration_prefix_bytes.clone(),
        };

        let final_drain_continuation = scheduler::FinalDrainContinuation {
            runtime,
            state: final_drain_state.clone_for_test(),
        };

        let local_reconciliation = json!({
            "schema": "rustv1.accept_m4_local_artifact_reconciliation.v1",
            "boundary": "LOCAL-PROBE-ARTIFACTS-RECONCILED",
            "policy_sha256": final_drain_continuation.state.recovery.ready.poison_exit.old.core.loaded.policy_sha256,
            "preceding_ledger_sha256": sha(&final_drain_continuation.state.ledger_prefix),
            "verified_output_sha256": {}
        });

        let local_continuation = LocalArtifactsContinuation {
            final_drain: final_drain_continuation,
            local_reconciliation,
        };

        let import_reconciliation = json!({
            "schema": "rustv1.accept_m4_import_reconciliation.v1",
            "boundary": "CROSS-PHASE-IMPORTS-RECONCILED",
            "policy_sha256": local_continuation.final_drain.state.recovery.ready.poison_exit.old.core.loaded.policy_sha256,
            "preceding_ledger_sha256": sha(&local_continuation.final_drain.state.ledger_prefix),
            "http_source_records_sha256": http_source_records_sha256,
            "http": {
                "successful_requests": 2,
                "rejected_requests": http_ids.len() - 2,
                "final_manifest_sha256": sha(&http_manifest_bytes),
                "final_manifest_bytes": http_manifest_bytes.len(),
                "serving_physical_forwards": 2
            },
            "verified_output_sha256": {}
        });

        let imported_continuation = ImportedArtifactsContinuation {
            local_artifacts: local_continuation.clone_for_test(),
            import_reconciliation,
        };

        let initial_launch_reconciliation = json!({
            "schema": "rustv1.accept_m4_initial_launch_reconciliation.v1",
            "boundary": "INITIAL-LAUNCH-AND-HTTP-MARKER-RECONCILED",
            "policy_sha256": imported_continuation.local_artifacts.final_drain.state.recovery.ready.poison_exit.old.core.loaded.policy_sha256,
            "preceding_ledger_sha256": sha(&imported_continuation.local_artifacts.final_drain.state.ledger_prefix),
            "verified_output_sha256": {}
        });

        let initial_continuation = InitialLaunchArtifactsContinuation {
            imported_artifacts: imported_continuation.clone_for_test(),
            initial_launch_reconciliation,
        };

        let recovery_lineage_reconciliation = json!({
            "schema": "rustv1.accept_m4_recovery_lineage_reconciliation.v1",
            "boundary": "RECOVERY-LAUNCH-LINEAGE-RECONCILED",
            "policy_sha256": initial_continuation.imported_artifacts.local_artifacts.final_drain.state.recovery.ready.poison_exit.old.core.loaded.policy_sha256,
            "preceding_ledger_sha256": sha(&initial_continuation.imported_artifacts.local_artifacts.final_drain.state.ledger_prefix),
            "verified_output_sha256": {}
        });

        let lineage_continuation = RecoveryLaunchLineageContinuation {
            initial_artifacts: initial_continuation.clone_for_test(),
            recovery_lineage_reconciliation,
        };

        let recovery_http_reconciliation = json!({
            "schema": "rustv1.accept_m4_recovery_http_reconciliation.v1",
            "boundary": "RECOVERY-HTTP-ARTIFACTS-RECONCILED",
            "policy_sha256": lineage_continuation.initial_artifacts.imported_artifacts.local_artifacts.final_drain.state.recovery.ready.poison_exit.old.core.loaded.policy_sha256,
            "preceding_ledger_sha256": sha(&lineage_continuation.initial_artifacts.imported_artifacts.local_artifacts.final_drain.state.ledger_prefix),
            "verified_output_sha256": {}
        });

        let recovery_http_continuation = RecoveryHttpArtifactsContinuation {
            recovery_lineage: lineage_continuation.clone_for_test(),
            recovery_http_reconciliation,
        };

        let destructive_owners_reconciliation = json!({
            "schema": "rustv1.accept_m4_destructive_owner_reconciliation.v1",
            "boundary": "DESTRUCTIVE-CHILDREN-AND-OWNERS-RECONCILED",
            "policy_sha256": recovery_http_continuation.recovery_lineage.initial_artifacts.imported_artifacts.local_artifacts.final_drain.state.recovery.ready.poison_exit.old.core.loaded.policy_sha256,
            "preceding_ledger_sha256": sha(&recovery_http_continuation.recovery_lineage.initial_artifacts.imported_artifacts.local_artifacts.final_drain.state.ledger_prefix),
            "parent_diagnostics_without_original_byte_commitments": [],
            "verified_output_sha256": {}
        });

        let destructive_continuation = DestructiveOwnersArtifactsContinuation {
            recovery_http: recovery_http_continuation.clone_for_test(),
            destructive_owners_reconciliation,
        };

        let poisoned_launch_reconciliation = json!({
            "schema": "rustv1.accept_m4_poison_artifact_reconciliation.v1",
            "boundary": "POISONED-LAUNCH-ARTIFACTS-RECONCILED",
            "policy_sha256": destructive_continuation.recovery_http.recovery_lineage.initial_artifacts.imported_artifacts.local_artifacts.final_drain.state.recovery.ready.poison_exit.old.core.loaded.policy_sha256,
            "preceding_ledger_sha256": sha(&destructive_continuation.recovery_http.recovery_lineage.initial_artifacts.imported_artifacts.local_artifacts.final_drain.state.ledger_prefix),
            "verified_output_sha256": {}
        });

        let poison_continuation = PoisonedLaunchArtifactsContinuation {
            destructive_owners: destructive_continuation.clone_for_test(),
            poisoned_launch_reconciliation,
        };

        let independent_reconciliation = json!({
            "schema": "rustv1.accept_m4_independent_artifact_reconciliation.v1",
            "boundary": "INDEPENDENT-ARTIFACTS-AND-MANIFEST-RECONCILED",
            "policy_sha256": poison_continuation.destructive_owners.recovery_http.recovery_lineage.initial_artifacts.imported_artifacts.local_artifacts.final_drain.state.recovery.ready.poison_exit.old.core.loaded.policy_sha256,
            "preceding_ledger_sha256": sha(&poison_continuation.destructive_owners.recovery_http.recovery_lineage.initial_artifacts.imported_artifacts.local_artifacts.final_drain.state.ledger_prefix),
            "verified_output_sha256": {}
        });

        let independent_continuation = IndependentArtifactsContinuation {
            poisoned_launch: poison_continuation.clone_for_test(),
            independent_reconciliation,
        };

        let scheduler_reconciliation = json!({
            "schema": "rustv1.accept_m4_scheduler_artifact_reconciliation.v1",
            "boundary": "SCHEDULER-ARTIFACTS-MANIFEST-AND-TRANSCRIPT-RECONCILED",
            "policy_sha256": independent_continuation.poisoned_launch.destructive_owners.recovery_http.recovery_lineage.initial_artifacts.imported_artifacts.local_artifacts.final_drain.state.recovery.ready.poison_exit.old.core.loaded.policy_sha256,
            "preceding_ledger_sha256": sha(&independent_continuation.poisoned_launch.destructive_owners.recovery_http.recovery_lineage.initial_artifacts.imported_artifacts.local_artifacts.final_drain.state.ledger_prefix),
            "verified_output_sha256": {}
        });

        let scheduler_continuation = SchedulerArtifactsContinuation {
            independent_artifacts: independent_continuation.clone_for_test(),
            scheduler_reconciliation,
        };

        let output_coverage_reconciliation = json!({
            "schema": "rustv1.accept_m4_combined_output_reconciliation.v1",
            "boundary": "ALL-ARTIFACTS-TRANSCRIPT-AND-OUTPUT-COVERAGE-RECONCILED",
            "policy_sha256": scheduler_continuation.independent_artifacts.poisoned_launch.destructive_owners.recovery_http.recovery_lineage.initial_artifacts.imported_artifacts.local_artifacts.final_drain.state.recovery.ready.poison_exit.old.core.loaded.policy_sha256,
            "preceding_ledger_sha256": sha(&scheduler_continuation.independent_artifacts.poisoned_launch.destructive_owners.recovery_http.recovery_lineage.initial_artifacts.imported_artifacts.local_artifacts.final_drain.state.ledger_prefix),
            "verified_external_launch_artifacts": [
                {"path": "p1", "sha256": sha(b"p1")},
                {"path": "p2", "sha256": sha(b"p2")},
                {"path": "p3", "sha256": sha(b"p3")},
                {"path": "p4", "sha256": sha(b"p4")},
                {"path": "p5", "sha256": sha(b"p5")},
                {"path": "p6", "sha256": sha(b"p6")}
            ],
            "verified_output_sha256": {}
        });

        let coverage_continuation = OutputCoverageContinuation {
            scheduler_artifacts: scheduler_continuation.clone_for_test(),
            output_coverage_reconciliation,
        };

        Ok(Self {
            workspace,
            witness,
            loaded,
            core_out,
            prepass_records_path,
            prepass_records_sha256,
            http_source_records_path,
            http_source_records_sha256,
            final_drain_state,
            local_continuation,
            imported_continuation,
            initial_continuation,
            lineage_continuation,
            recovery_http_continuation,
            destructive_continuation,
            poison_continuation,
            independent_continuation,
            scheduler_continuation,
            coverage_continuation,
        })
    }

    // --- Six Real Consumer Entry Points ---

    pub fn op_http_artifacts(
        &self,
        source: &[Value],
        source_bytes: &[u8],
        inventory: &mut BTreeMap<String, String>,
    ) -> Result<Value> {
        saved_imports::test_http_artifacts(&self.final_drain_state, source, source_bytes, inventory)
    }

    pub fn op_recovery_reconcile(&self) -> Result<Value> {
        scheduler::test_recovery_http_artifacts(&self.lineage_continuation)
    }

    pub fn op_independent_reconcile(&self) -> Result<Value> {
        scheduler::test_independent_artifacts(&self.poison_continuation)
    }

    pub fn op_scheduler_wave_reconcile(
        &self,
        suffix: &[u8],
        first_forward: u64,
        requests: &BTreeMap<u64, CompletedRequest>,
    ) -> Result<Value> {
        let r = scheduler::reconcile_wave(suffix, first_forward, requests, &self.loaded.bundle)?;
        Ok(json!({
            "next_forward": r.next_forward,
            "forwards": r.forwards,
            "witnesses": r.witnesses
        }))
    }

    pub fn op_scheduler_coalescing(
        &self,
        records: &[Value],
        inventory: &mut BTreeMap<String, String>,
    ) -> Result<Value> {
        saved_initial::saved_scheduler::test_coalescing(
            &self.final_drain_state.recovery.ready.poison_exit.old,
            records,
            inventory,
        )
    }

    pub fn op_scheduler_full_reconcile(&self) -> Result<Value> {
        scheduler::test_scheduler_artifacts(&self.independent_continuation)
    }

    // --- Mutation Modes ---

    pub fn mutate_http_stale_commitment(&self) -> Result<()> {
        let req_path = self
            .core_out
            .join("http")
            .join("base64-singleton-0.request.bin");
        fs::write(&req_path, b"{\"mutated\":true}")?;
        Ok(())
    }

    pub fn mutate_http_recommitted_numerical(&self) -> Result<(Vec<Value>, Vec<u8>)> {
        let mut source_records = core::jsonl(&fs::read(&self.http_source_records_path)?)?;
        let rec = &mut source_records[0];

        // Mutate numerical value while leaving expectations unchanged
        rec["details"]["execution"]["rows"][0]["singleton_comparison"]["cosine"] = json!(0.9995);

        let mut source_bytes = Vec::new();
        for r in &source_records {
            serde_json::to_writer(&mut source_bytes, r)?;
            source_bytes.push(b'\n');
        }
        let new_sha = sha(&source_bytes);
        fs::write(&self.http_source_records_path, &source_bytes)?;

        // Recommit dependencies consistently across ledger rows
        let mut ledger_bytes = fs::read(self.core_out.join("accept_records.jsonl"))?;
        let mut records = core::jsonl(&ledger_bytes)?;
        for r in &mut records {
            if r["acceptance_phase"] == policy::HTTP {
                r["details"]["source_records_sha256"] = json!(new_sha);
            }
        }
        ledger_bytes.clear();
        for r in &records {
            serde_json::to_writer(&mut ledger_bytes, r)?;
            ledger_bytes.push(b'\n');
        }
        fs::write(self.core_out.join("accept_records.jsonl"), &ledger_bytes)?;

        Ok((source_records, source_bytes))
    }
}

// Test clones for continuation progression
impl Loaded {
    pub fn clone_for_test(&self) -> Self {
        Self::from_parts_for_test(
            self.bytes.clone(),
            self.policy.clone(),
            self.policy_sha256.clone(),
            self.policy_path.clone(),
            self.paths.clone(),
            self.artifacts.clone(),
            Bundle {
                model_dir: self.bundle.model_dir.clone(),
                input_sha256: self.bundle.input_sha256.clone(),
                artifacts: self.bundle.artifacts.clone(),
                paths: self.bundle.paths.clone(),
                fixtures: self.bundle.fixtures.clone(),
                singleton: self.bundle.singleton.clone(),
                reference: self.bundle.reference.clone(),
                shapes: Shapes {
                    schema: self.bundle.shapes.schema.clone(),
                    batching: self.bundle.shapes.batching.clone(),
                    cases: self.bundle.shapes.cases.clone(),
                },
                candidates: self.bundle.candidates.clone(),
                audit_identity: self.bundle.audit_identity.clone(),
                engine: self.bundle.engine.clone(),
            },
            self.mappings.clone(),
            self.prepass_records.clone(),
            self.required.clone(),
            BTreeMap::new(),
            self.policy_path.clone(),
            sha(b"test"),
        )
    }
}

impl Launch {
    pub fn clone_for_test(&self) -> Self {
        Self {
            instance: self.instance.clone(),
            pid: self.pid,
            manifest: self.manifest.clone(),
            attestation: self.attestation.clone(),
            start_utc: self.start_utc.clone(),
            process: self.process.clone(),
            initial_manifest: self.initial_manifest.clone(),
            initial_observation: self.initial_observation.clone(),
            startup: self.startup.clone(),
            binding_sha256: self.binding_sha256.clone(),
        }
    }
}

impl FinalDrainContinuation {
    pub fn clone_for_test(&self) -> Self {
        Self {
            runtime: tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap(),
            state: self.state.clone_for_test(),
        }
    }
}

impl LocalArtifactsContinuation {
    pub fn clone_for_test(&self) -> Self {
        Self {
            final_drain: self.final_drain.clone_for_test(),
            local_reconciliation: self.local_reconciliation.clone(),
        }
    }
}

impl ImportedArtifactsContinuation {
    pub fn clone_for_test(&self) -> Self {
        Self {
            local_artifacts: self.local_artifacts.clone_for_test(),
            import_reconciliation: self.import_reconciliation.clone(),
        }
    }
}

impl InitialLaunchArtifactsContinuation {
    pub fn clone_for_test(&self) -> Self {
        Self {
            imported_artifacts: self.imported_artifacts.clone_for_test(),
            initial_launch_reconciliation: self.initial_launch_reconciliation.clone(),
        }
    }
}

impl RecoveryLaunchLineageContinuation {
    pub fn clone_for_test(&self) -> Self {
        Self {
            initial_artifacts: self.initial_artifacts.clone_for_test(),
            recovery_lineage_reconciliation: self.recovery_lineage_reconciliation.clone(),
        }
    }
}

impl RecoveryHttpArtifactsContinuation {
    pub fn clone_for_test(&self) -> Self {
        Self {
            recovery_lineage: self.recovery_lineage.clone_for_test(),
            recovery_http_reconciliation: self.recovery_http_reconciliation.clone(),
        }
    }
}

impl DestructiveOwnersArtifactsContinuation {
    pub fn clone_for_test(&self) -> Self {
        Self {
            recovery_http: self.recovery_http.clone_for_test(),
            destructive_owners_reconciliation: self.destructive_owners_reconciliation.clone(),
        }
    }
}

impl PoisonedLaunchArtifactsContinuation {
    pub fn clone_for_test(&self) -> Self {
        Self {
            destructive_owners: self.destructive_owners.clone_for_test(),
            poisoned_launch_reconciliation: self.poisoned_launch_reconciliation.clone(),
        }
    }
}

impl IndependentArtifactsContinuation {
    pub fn clone_for_test(&self) -> Self {
        Self {
            poisoned_launch: self.poisoned_launch.clone_for_test(),
            independent_reconciliation: self.independent_reconciliation.clone(),
        }
    }
}

impl SchedulerArtifactsContinuation {
    pub fn clone_for_test(&self) -> Self {
        Self {
            independent_artifacts: self.independent_artifacts.clone_for_test(),
            scheduler_reconciliation: self.scheduler_reconciliation.clone(),
        }
    }
}

impl OutputCoverageContinuation {
    pub fn clone_for_test(&self) -> Self {
        Self {
            scheduler_artifacts: self.scheduler_artifacts.clone_for_test(),
            output_coverage_reconciliation: self.output_coverage_reconciliation.clone(),
        }
    }
}

impl scheduler::FinalDrainState {
    pub fn clone_for_test(&self) -> Self {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let stream = make_test_stream(&rt).unwrap();

        Self {
            recovery: scheduler::ExactRecoveryState {
                ready: scheduler::RecoveryReadyState {
                    poison_exit: scheduler::PoisonExitState {
                        old: SchedulerState {
                            core: CoreState {
                                loaded: self
                                    .recovery
                                    .ready
                                    .poison_exit
                                    .old
                                    .core
                                    .loaded
                                    .clone_for_test(),
                                ledger: {
                                    let cloned_dir =
                                        self.recovery.ready.poison_exit.old.core.out.join(format!(
                                            "cloned_ledger_{}",
                                            core::random_label().unwrap()
                                        ));
                                    mkdir(&cloned_dir).unwrap();
                                    Ledger::create(
                                        &cloned_dir,
                                        &self.recovery.ready.poison_exit.old.core.loaded,
                                    )
                                    .unwrap()
                                },
                                orchestration: Orchestration::from_test_stream(
                                    stream,
                                    &[0x31u8; 32],
                                    &[0x72u8; 32],
                                    Duration::from_secs(5),
                                    &self.recovery.ready.poison_exit.old.core.out.join(format!(
                                        "cloned_orch_{}.jsonl",
                                        core::random_label().unwrap()
                                    )),
                                )
                                .unwrap(),
                                control: core::Control::from_parts_for_test(
                                    "127.0.0.1:9700".parse().unwrap(),
                                    "secret".to_owned(),
                                    Duration::from_secs(5),
                                    Duration::from_secs(2),
                                ),
                                initial_launch: self
                                    .recovery
                                    .ready
                                    .poison_exit
                                    .old
                                    .core
                                    .initial_launch
                                    .clone_for_test(),
                                initial_exit: self
                                    .recovery
                                    .ready
                                    .poison_exit
                                    .old
                                    .core
                                    .initial_exit
                                    .clone(),
                                independent_join: self
                                    .recovery
                                    .ready
                                    .poison_exit
                                    .old
                                    .core
                                    .independent_join
                                    .clone(),
                                out: self.recovery.ready.poison_exit.old.core.out.clone(),
                                base_url: self.recovery.ready.poison_exit.old.core.base_url.clone(),
                            },
                            launch: self.recovery.ready.poison_exit.old.launch.clone_for_test(),
                            directory: self.recovery.ready.poison_exit.old.directory.clone(),
                            manifest_prefix: self
                                .recovery
                                .ready
                                .poison_exit
                                .old
                                .manifest_prefix
                                .clone(),
                            observation: self.recovery.ready.poison_exit.old.observation.clone(),
                            next_forward: self.recovery.ready.poison_exit.old.next_forward,
                            seen_request_ids: self
                                .recovery
                                .ready
                                .poison_exit
                                .old
                                .seen_request_ids
                                .clone(),
                            coalescing_evidence_sha256: self
                                .recovery
                                .ready
                                .poison_exit
                                .old
                                .coalescing_evidence_sha256
                                .clone(),
                        },
                        restart_request: self.recovery.ready.poison_exit.restart_request.clone(),
                        restart_accepted: self.recovery.ready.poison_exit.restart_accepted.clone(),
                        restart_exit: self.recovery.ready.poison_exit.restart_exit.clone(),
                        old_absence: self.recovery.ready.poison_exit.old_absence.clone(),
                        restore_evidence_sha256: self
                            .recovery
                            .ready
                            .poison_exit
                            .restore_evidence_sha256
                            .clone(),
                        restart_evidence_sha256: self
                            .recovery
                            .ready
                            .poison_exit
                            .restart_evidence_sha256
                            .clone(),
                        exit_evidence_sha256: self
                            .recovery
                            .ready
                            .poison_exit
                            .exit_evidence_sha256
                            .clone(),
                        ledger_prefix: self.recovery.ready.poison_exit.ledger_prefix.clone(),
                        orchestration_prefix: self
                            .recovery
                            .ready
                            .poison_exit
                            .orchestration_prefix
                            .clone(),
                    },
                    replacement: self.recovery.ready.replacement.clone_for_test(),
                    reattestation_evidence_sha256: self
                        .recovery
                        .ready
                        .reattestation_evidence_sha256
                        .clone(),
                    ledger_prefix: self.recovery.ready.ledger_prefix.clone(),
                    orchestration_prefix: self.recovery.ready.orchestration_prefix.clone(),
                },
                manifest_prefix: self.recovery.manifest_prefix.clone(),
                observation: self.recovery.observation.clone(),
                next_forward: self.recovery.next_forward,
                seen_request_ids: self.recovery.seen_request_ids.clone(),
                recovery_evidence_sha256: self.recovery.recovery_evidence_sha256.clone(),
                recovery_evidence: self.recovery.recovery_evidence.clone(),
                ledger_prefix: self.recovery.ledger_prefix.clone(),
                orchestration_prefix: self.recovery.orchestration_prefix.clone(),
            },
            quiesced_observation: self.quiesced_observation.clone(),
            drain_request: self.drain_request.clone(),
            authenticated_exit: self.authenticated_exit.clone(),
            process_absence: self.process_absence.clone(),
            drain_evidence_sha256: self.drain_evidence_sha256.clone(),
            ledger_prefix: self.ledger_prefix.clone(),
            orchestration_prefix: self.orchestration_prefix.clone(),
        }
    }
}
