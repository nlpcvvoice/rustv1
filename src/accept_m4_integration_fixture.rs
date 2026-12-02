//! Test-only saved-artifact fixture support.
//!
//! Synthetic fixture artifacts are not evidence of GPU execution, process
//! absence, supervisor activity, or acceptance.
//!
//! Reconciliation boundaries must be obtained from production consuming
//! functions. This module does not manufacture reconciliation summaries.
//!
//! Concatenate the source installments before replacing the existing file.

#![cfg(all(test, feature = "scheduler-test-seam"))]

use crate::{
    acceptance_core as core,
    acceptance_policy::Loaded,
    acceptance_scheduler as scheduler,
    contract::{self, ids_sha, row_bytes, sha, write_new, Bundle, ROW_BYTES, WIDTH},
};
use anyhow::{ensure, Context, Result};
use rustv1::{http_serve::StartupCheck, model::BATCHED_EXECUTION_POLICY};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    time::Duration,
};
use tokio::{
    net::{TcpListener, TcpStream},
    runtime::Runtime,
    time::timeout,
};

pub const READY_ID: &str = "family-58-replacement-reattestation";
pub const RECOVERY_ID: &str = "family-58-exact-recovery";
pub const DRAIN_ID: &str = "final-authenticated-drain-and-exit";
pub const MODEL: &str = "nvidia/Nemotron-3-Embed-1B";

const FIXTURE_IO_BUDGET: Duration = Duration::from_secs(5);
const FIXTURE_JSON_LIMIT: usize = 32 * 1024 * 1024;

/// A deterministic witness for the active serde_json feature configuration.
///
/// The saved number's lexical bytes, the original computed metric, and the
/// reparsed metric are retained separately. A parsed copy is never substituted
/// for the original numerical expectation.
pub struct NumericalWitness {
    pub actual: Vec<f32>,
    pub expected: Vec<f32>,
    pub comparison: Value,
    pub metric_name: &'static str,
    pub computed_metric: f64,
    pub reparsed_metric: f64,
    pub serialized_metric: Vec<u8>,
}

impl NumericalWitness {
    pub fn generate() -> Result<Self> {
        let mut expected = vec![0.0_f32; WIDTH];
        ensure!(WIDTH >= 2, "numerical witness requires two coordinates");
        expected[0] = 1.0;
        contract::norm(&expected)?;

        for step in 1_u64..200_000 {
            let theta = step as f64 * 0.0000001234567;
            let mut actual = vec![0.0_f32; WIDTH];
            actual[0] = theta.cos() as f32;
            actual[1] = theta.sin() as f32;

            let comparison = match contract::compare(&actual, &expected) {
                Ok(comparison) => comparison,
                Err(_) => continue,
            };

            for metric_name in ["cosine", "max_abs"] {
                let computed_metric = comparison[metric_name]
                    .as_f64()
                    .context("comparison metric is not an f64")?;
                ensure!(computed_metric.is_finite(), "nonfinite witness metric");

                let serialized_metric = serde_json::to_vec(&computed_metric)?;
                let reparsed_metric: f64 = serde_json::from_slice(&serialized_metric)?;

                if computed_metric.to_bits() != reparsed_metric.to_bits() {
                    return Ok(Self {
                        actual,
                        expected,
                        comparison,
                        metric_name,
                        computed_metric,
                        reparsed_metric,
                        serialized_metric,
                    });
                }
            }
        }

        anyhow::bail!(
            "no active parser-discrepancy witness in the bounded search; \
             do not skip this requirement or fabricate a discrepancy"
        )
    }

    pub fn verify(&self) -> Result<()> {
        let recomputed = contract::compare(&self.actual, &self.expected)?;
        ensure!(
            serde_json::to_vec(&recomputed)? == serde_json::to_vec(&self.comparison)?,
            "witness comparison differs from direct recomputation"
        );

        let computed = recomputed[self.metric_name]
            .as_f64()
            .context("missing recomputed witness metric")?;
        let reparsed: f64 = serde_json::from_slice(&self.serialized_metric)?;

        ensure!(
            computed.to_bits() == self.computed_metric.to_bits()
                && serde_json::to_vec(&computed)? == self.serialized_metric
                && reparsed.to_bits() == self.reparsed_metric.to_bits()
                && computed.to_bits() != reparsed.to_bits(),
            "witness does not demonstrate the active parser discrepancy"
        );
        Ok(())
    }
}

/// Owns only its newly created temporary directory.
///
/// Fixture owners must be dropped before explicit directory disposal.
/// Tests may retain the directory on failure for inspection.
pub struct DisposableWorkspace {
    pub path: PathBuf,
    remove_on_drop: bool,
}

impl DisposableWorkspace {
    pub fn new() -> Result<Self> {
        let path = std::env::temp_dir().join(format!(
            "rv1-d2-fixture-{}-{}",
            std::process::id(),
            core::random_label()?
        ));

        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&path)?;
        let mut workspace = Self {
            path,
            remove_on_drop: true,
        };
        workspace.path = workspace.path.canonicalize()?;
        Ok(workspace)
    }

    pub fn retain(&mut self) -> &Path {
        self.remove_on_drop = false;
        &self.path
    }

    pub fn dispose(mut self) -> Result<()> {
        fs::remove_dir_all(&self.path)?;
        self.remove_on_drop = false;
        Ok(())
    }
}

impl Drop for DisposableWorkspace {
    fn drop(&mut self) {
        if self.remove_on_drop {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

fn fixture_jsonl(records: &[Value]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for record in records {
        serde_json::to_writer(&mut bytes, record)?;
        bytes.push(b'\n');
    }
    Ok(bytes)
}

fn fixture_save_json(path: &Path, value: &Value) -> Result<String> {
    let bytes = serde_json::to_vec_pretty(value)?;
    write_new(path, &bytes)?;
    ensure!(
        fs::read(path)? == bytes,
        "fixture JSON readback differs: {}",
        path.display()
    );
    Ok(sha(&bytes))
}

/// Owns the unused peer of the coordinator's test-only socket.
///
/// No leaked allocation, detached task, or external supervisor is involved.
/// Keeping this peer alive is resource ownership, not handshake evidence.
pub struct OfflineOrchestrationPeer {
    stream: TcpStream,
}

impl OfflineOrchestrationPeer {
    pub fn close(self) {
        drop(self.stream);
    }
}

/// Create the transcript through Orchestration's create_new path FIRST.
///
/// Only then populate it with the supplied synthetic historical bytes.
/// Neither endpoint may subsequently be used for orchestration exchanges:
/// the live object's directional counters intentionally remain at zero.
///
/// The caller must retain the returned peer alongside the final continuation.
fn fixture_orchestration(
    runtime: &Runtime,
    transcript_path: &Path,
    transcript_bytes: &[u8],
    send_key: &[u8; 32],
    receive_key: &[u8; 32],
) -> Result<(core::Orchestration, OfflineOrchestrationPeer)> {
    ensure!(
        send_key != receive_key,
        "fixture directional keys must differ"
    );
    core::jsonl(transcript_bytes)?;

    let (client, peer) = runtime.block_on(async {
        timeout(FIXTURE_IO_BUDGET, async {
            let listener = TcpListener::bind("127.0.0.1:0").await?;
            let address = listener.local_addr()?;
            let (client, (peer, _)) =
                tokio::try_join!(TcpStream::connect(address), listener.accept())?;
            Ok::<_, anyhow::Error>((client, peer))
        })
        .await
        .context("fixture socket-pair setup deadline")?
    })?;

    let orchestration = core::Orchestration::from_test_stream(
        client,
        send_key,
        receive_key,
        FIXTURE_IO_BUDGET,
        transcript_path,
    )?;

    {
        let mut file = OpenOptions::new().write(true).open(transcript_path)?;
        ensure!(
            file.metadata()?.len() == 0,
            "new fixture transcript was not empty"
        );
        file.write_all(transcript_bytes)?;
        file.sync_all()?;
    }

    orchestration.sync()?;
    ensure!(
        fs::read(transcript_path)? == transcript_bytes,
        "fixture transcript readback differs"
    );

    Ok((orchestration, OfflineOrchestrationPeer { stream: peer }))
}

/// Synthetic historical transcript builder with independent direction cursors.
///
/// Signing test data does not turn it into a real supervisor exchange.
struct FixtureTranscript {
    send_key: [u8; 32],
    receive_key: [u8; 32],
    sent: u64,
    received: u64,
    bytes: Vec<u8>,
}

impl FixtureTranscript {
    fn new(send_key: [u8; 32], receive_key: [u8; 32]) -> Result<Self> {
        ensure!(
            send_key != receive_key,
            "identical directional fixture keys"
        );
        Ok(Self {
            send_key,
            receive_key,
            sent: 0,
            received: 0,
            bytes: Vec::new(),
        })
    }

    fn push(&mut self, outgoing: bool, kind: &str, fields: Value) -> Result<Value> {
        ensure!(
            fields.is_object(),
            "fixture envelope fields must be an object"
        );
        let (sequence, key_bytes, direction) = if outgoing {
            (self.sent, &self.send_key, "driver_to_orchestrator")
        } else {
            (self.received, &self.receive_key, "orchestrator_to_driver")
        };
        let next = sequence
            .checked_add(1)
            .context("fixture sequence overflow")?;

        let mut envelope = json!({
            "kind": kind,
            "seq": sequence,
            "fields": fields
        });
        let key = ring::hmac::Key::new(ring::hmac::HMAC_SHA256, key_bytes);
        let tag = ring::hmac::sign(&key, core::canonical_json(&envelope)?.as_bytes());
        envelope["mac"] = json!(tag
            .as_ref()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>());

        let line = fixture_jsonl(&[json!({
            "direction": direction,
            "envelope": envelope
        })])?;
        self.bytes.extend_from_slice(&line);
        if outgoing {
            self.sent = next;
        } else {
            self.received = next;
        }
        Ok(envelope)
    }

    fn snapshot(&self) -> Vec<u8> {
        self.bytes.clone()
    }
}

fn fixture_math(loaded: &Loaded) -> Value {
    json!({
        "audit_identity": loaded.bundle.audit_identity,
        "candle_core_version": "0.9.2",
        "reduced_precision": {
            "f32": false,
            "f16": false,
            "bf16": false
        }
    })
}

/// Construct the forward_serving startup format, not batched serving rows.
///
/// The returned startup summary comes from core::check_startup. It is not
/// hand-written, and its hashes bind the generated manifest bytes.
fn fixture_startup_manifest(
    loaded: &Loaded,
    attestation_sha256: &str,
    batched: bool,
) -> Result<(Vec<u8>, Value)> {
    ensure!(
        contract::digest_valid(attestation_sha256),
        "invalid fixture startup attestation digest"
    );
    let check: StartupCheck = serde_json::from_slice(&contract::bounded(
        &loaded.paths["startup_check"],
        FIXTURE_JSON_LIMIT,
    )?)?;
    ensure!(
        !check.tokens.is_empty() && check.tokens.len() == check.embeddings.len(),
        "fixture startup requires matching nonempty token/output rows"
    );

    let mut start = json!({
        "kind": "executor_start",
        "profile": "F",
        "attestation_sha256": attestation_sha256,
        "stream_policy": "single_owner_no_overlap",
        "math": fixture_math(loaded)
    });
    if batched {
        start["execution_policy"] = json!(BATCHED_EXECUTION_POLICY);
        start["batching"] = serde_json::to_value(&loaded.bundle.shapes.batching)?;
    } else {
        start["execution_policy"] = json!("independent_sequence_v1");
        start["physical_B"] = json!(1);
        start["physical_S"] = json!("valid_token_count");
    }

    let mut records = vec![start];
    for (position, (tokens, output)) in check.tokens.iter().zip(&check.embeddings).enumerate() {
        ensure!(!tokens.is_empty(), "empty startup token row");
        contract::norm(output)?;

        let begin = json!({
            "kind": "physical_forward_begin",
            "forward_id": position,
            "logical_request_row": position,
            "B": 1,
            "S": tokens.len(),
            "profile": "F",
            "projection_rows": tokens.len(),
            "token_sha256": ids_sha(tokens),
            "math": fixture_math(loaded)
        });
        let mut end = begin.clone();
        end["kind"] = json!("physical_forward_end");
        end["status"] = json!("ok");
        end["output_sha256"] = json!(sha(&row_bytes(output)));
        records.push(begin);
        records.push(end);
    }

    let bytes = fixture_jsonl(&records)?;
    let startup = core::check_startup(&bytes, loaded, attestation_sha256, batched)?;
    Ok((bytes, startup))
}

/// Materialize a synthetic physical pair in explicit physical request order.
///
/// Numerical expectations are not inserted here. reconcile_wave independently
/// computes them from the response vectors and frozen Bundle.
fn fixture_wave_pair(
    bundle: &Bundle,
    forward_id: u64,
    physical_order: &[u64],
    requests: &BTreeMap<u64, scheduler::CompletedRequest>,
) -> Result<Vec<u8>> {
    ensure!(!physical_order.is_empty(), "empty fixture physical forward");
    let mut seen = std::collections::BTreeSet::new();
    let mut starts = Vec::new();
    let mut ends = Vec::new();
    let mut width = 0_usize;
    let mut valid = 0_usize;

    for id in physical_order {
        ensure!(seen.insert(*id), "duplicate physical request in fixture");
        let request = requests.get(id).context("unknown fixture request")?;
        ensure!(
            !request.fixtures.is_empty()
                && request.fixtures.len() <= 8
                && request.fixtures.len() == request.output.len(),
            "fixture logical request cardinality"
        );

        for (request_row, (&index, output)) in
            request.fixtures.iter().zip(&request.output).enumerate()
        {
            let fixture = bundle.fixtures.get(index).context("fixture index")?;
            width = width.max(fixture.ids.len());
            valid = valid
                .checked_add(fixture.ids.len())
                .context("token overflow")?;
            let row = json!({
                "physical_row": starts.len(),
                "request_id": id,
                "request_row": request_row,
                "case_id": request.case,
                "valid_length": fixture.ids.len(),
                "token_sha256": fixture.ids_sha256
            });
            let mut end = row.clone();
            end["output_sha256"] = json!(sha(&row_bytes(output)));
            starts.push(row);
            ends.push(end);
        }
    }

    let b = starts.len();
    ensure!(
        width <= 1024 && bundle.shapes.batching.fits(b, width),
        "fixture physical shape exceeds envelope"
    );
    let projection = b.checked_mul(width).context("projection overflow")?;
    let attention = projection
        .checked_mul(width)
        .context("attention overflow")?;
    let begin = json!({
        "kind": "physical_forward_begin",
        "forward_id": forward_id,
        "execution_policy": BATCHED_EXECUTION_POLICY,
        "profile": "F",
        "B": b,
        "S": width,
        "projection_rows": projection,
        "attention_cells_before_heads": attention,
        "valid_tokens": valid,
        "padding_tokens": projection.checked_sub(valid).context("padding underflow")?,
        "math": {
            "audit_identity": bundle.audit_identity,
            "candle_core_version": "0.9.2",
            "reduced_precision": {
                "f32": false,
                "f16": false,
                "bf16": false
            }
        },
        "rows": starts
    });
    let mut end = begin.clone();
    end["kind"] = json!("physical_forward_end");
    end["status"] = json!("ok");
    end["rows"] = json!(ends);
    fixture_jsonl(&[begin, end])
}

/// Obtain every prerequisite through its actual consuming production function.
///
/// No cloning of credential-bearing coordinator state, replacement runtime,
/// fabricated summary, ledger finish, or acceptance closeout occurs here.
pub fn reconcile_complete_saved_chain(
    final_drain: scheduler::FinalDrainContinuation,
) -> Result<scheduler::OutputCoverageContinuation> {
    let local = scheduler::reconcile_local_artifacts(final_drain)?;
    let imported = scheduler::reconcile_imported_artifacts(local)?;
    let initial = scheduler::reconcile_initial_launch_artifacts(imported)?;
    let lineage = scheduler::reconcile_recovery_launch_lineage(initial)?;
    let recovery_http = scheduler::reconcile_recovery_http_artifacts(lineage)?;
    let owners = scheduler::reconcile_destructive_children_and_owners(recovery_http)?;
    let poison = scheduler::reconcile_poisoned_launch_artifacts(owners)?;
    let independent = scheduler::reconcile_independent_artifacts(poison)?;
    let scheduler_artifacts = scheduler::reconcile_scheduler_artifacts(independent)?;
    scheduler::reconcile_output_coverage(scheduler_artifacts)
}

/// Original producer bytes and the single decoding used by Ledger::import.
///
/// Keep the original bytes even when serializing `records` would produce
/// different numerical text. The original digest authenticates the producer
/// file; the decoded records are the inputs to the production import operation.
struct FixtureImportSource {
    bytes: Vec<u8>,
    records: Vec<Value>,
}

impl FixtureImportSource {
    fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let records = core::jsonl(&bytes)?;
        ensure!(!records.is_empty(), "empty fixture import source");
        for record in &records {
            ensure!(
                record["case_id"].is_string()
                    && record["status"] == "executed"
                    && record["pass"] == true
                    && record["details"].is_object(),
                "invalid fixture producer record"
            );
        }
        Ok(Self { bytes, records })
    }

    fn read(path: &Path) -> Result<Self> {
        Self::from_bytes(contract::bounded(path, 256 * 1024 * 1024)?)
    }

    /// Save the ORIGINAL producer bytes, not a serialization of `records`.
    fn save_new(&self, path: &Path) -> Result<()> {
        write_new(path, &self.bytes)?;
        ensure!(
            fs::read(path)? == self.bytes,
            "fixture producer bytes changed during save"
        );
        Ok(())
    }

    fn import(&self, ledger: &mut crate::acceptance_policy::Ledger, phase: &str) -> Result<()> {
        ledger.import(phase, &self.records, &sha(&self.bytes), false)
    }

    /// Check the production import's saved wrapper bytes.
    ///
    /// The expected wrapper embeds the ONCE-decoded source record. Parsing
    /// the wrapper again and comparing embedded floating-point Values would
    /// incorrectly add another numerical parsing boundary.
    fn verify_saved_import(&self, out: &Path, phase: &str) -> Result<()> {
        let ledger_bytes = contract::bounded(&out.join("accept_records.jsonl"), 256 * 1024 * 1024)?;
        let digest = sha(&self.bytes);
        for producer in &self.records {
            let case = producer["case_id"]
                .as_str()
                .context("fixture producer case ID")?;
            let expected = json!({
                "acceptance_phase": phase,
                "case_id": case,
                "status": "executed",
                "pass": true,
                "details": {
                    "source_records_sha256": digest,
                    "producer_record": producer
                }
            });
            ensure!(
                core::saved_jsonl_record(&ledger_bytes, Some(phase), case,)?
                    == serde_json::to_vec(&expected)?,
                "fixture import wrapper bytes differ: {phase}/{case}"
            );
        }
        Ok(())
    }
}

/// Freeze the actual Required declaration and import the bound prepass source.
///
/// This deliberately accepts an already constructed Loaded. It does not
/// substitute a miniature Required plan, claim to run policy::load, or call
/// Ledger::finish. The Loaded constructor must independently supply coherent
/// policy, bundle, executable, artifact and companion bindings.
fn fixture_begin_ledger(out: &Path, loaded: &Loaded) -> Result<crate::acceptance_policy::Ledger> {
    use crate::acceptance_policy as policy;

    loaded.recheck()?;
    let rebuilt = policy::Required::build_for_test(
        &loaded.bundle,
        &loaded.mappings,
        loaded.policy["pad_text"].is_string(),
    )?;
    ensure!(
        loaded.required.as_json() == rebuilt.as_json(),
        "fixture Required differs from the production complete plan"
    );

    let evidence_path = loaded
        .paths
        .get("batch_in_process_evidence")
        .context("fixture numerical evidence path")?;
    let evidence_bytes = contract::bounded(evidence_path, FIXTURE_JSON_LIMIT)?;
    let artifact = loaded
        .artifacts
        .get("batch_in_process_evidence")
        .context("fixture numerical evidence artifact")?;
    ensure!(
        sha(&evidence_bytes) == artifact.sha256,
        "fixture numerical evidence binding"
    );
    let evidence: Value = serde_json::from_slice(&evidence_bytes)?;
    ensure!(
        evidence["records"]["path"] == "accept_records.jsonl",
        "fixture numerical records filename"
    );

    let source_path = evidence_path
        .parent()
        .context("fixture numerical evidence parent")?
        .join("accept_records.jsonl");
    let source = FixtureImportSource::read(&source_path)?;
    ensure!(
        evidence["records"]["sha256"] == sha(&source.bytes)
            && evidence["records"]["count"] == source.records.len()
            && source.records == loaded.prepass_records,
        "fixture numerical producer source differs from Loaded"
    );

    fixture_check_prepass_coverage(&source, &loaded.required)?;
    let mut ledger = policy::Ledger::create(out, loaded)?;
    source.import(&mut ledger, policy::PREPASS)?;
    source.verify_saved_import(out, policy::PREPASS)?;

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
            "evidence_sha256": artifact.sha256,
            "source_records_sha256": sha(&source.bytes),
            "records": loaded.prepass_records.len(),
            "consumer": "accept_m4_policy::load"
        }),
        false,
    )?;

    // The consumer string above is the historical fixture format required by
    // saved_imports. Synthetic ledger rows are not evidence that policy::load
    // or a numerical prepass was executed.
    loaded.recheck()?;
    Ok(ledger)
}

/// Request and response bytes retained before constructing their commitments.
struct FixtureWireBytes {
    request: Vec<u8>,
    response: Vec<u8>,
}

fn fixture_new_directory(path: &Path) -> Result<()> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path)?;
    ensure!(
        fs::symlink_metadata(path)?.file_type().is_dir(),
        "fixture output is not a regular directory"
    );
    Ok(())
}

fn fixture_values<'a>(value: &'a Value, field: &str) -> Result<&'a Vec<Value>> {
    value[field]
        .as_array()
        .with_context(|| format!("fixture array missing: {field}"))
}

fn fixture_before_first_assembly(events: &[Value]) -> Result<Value> {
    let position = events
        .iter()
        .position(|event| event["kind"] == "assembly")
        .context("fixture held interval lacks subsequent assembly")?;
    Ok(json!(&events[..position]))
}

fn fixture_events_through(events: &[Value], boundary: &Value) -> Result<Value> {
    let sequence = boundary["seq"]
        .as_u64()
        .context("fixture boundary sequence")?;
    let position = usize::try_from(sequence)?;
    ensure!(
        events.get(position) == Some(boundary),
        "fixture boundary is absent from scheduler events"
    );
    Ok(json!(&events[..=position]))
}

/// Materialize a supplied synthetic local probe without inventing its events,
/// responses, observations, closure, or numerical evidence.
///
/// `root` must not exist. All sidecars are derived from the same probe value.
/// Wire files retain their supplied bytes and must match its commitments.
///
/// This is construction, not validation or reconciliation. The completed
/// fixture must still pass the consuming production reconciliation chain.
fn fixture_save_local_probe(
    root: &Path,
    probe: &Value,
    wire: &BTreeMap<String, FixtureWireBytes>,
) -> Result<String> {
    let schema = probe["schema"]
        .as_str()
        .context("fixture local probe schema")?;
    let physical_b = schema == "rustv1.accept_m4_controlled_b_capacity.v1";
    let capacity = schema == "rustv1.accept_m4_controlled_capacity_probe.v1";
    let family55 = schema == "rustv1.accept_m4_family55_probe.v1";
    let family5657 = schema == "rustv1.accept_m4_family56_57_probe.v1";
    ensure!(
        physical_b || capacity || family55 || family5657,
        "unsupported fixture local probe schema"
    );

    let name = if physical_b {
        ensure!(
            probe["case_id"] == "family-54-physical-b-capacity",
            "fixture physical-B case"
        );
        "physical-b"
    } else {
        probe["probe"]
            .as_str()
            .context("fixture local probe name")?
    };
    ensure!(
        (physical_b && name == "physical-b")
            || (capacity
                && matches!(
                    name,
                    "padded-below" | "padded-at" | "attention-below" | "attention-at" | "fifo"
                ))
            || (family55
                && matches!(
                    name,
                    "saturation" | "queued-expiry" | "wait-dominated" | "deadline-dominated"
                ))
            || (family5657 && matches!(name, "invalid-last" | "pad" | "oov" | "quiesce")),
        "fixture local probe name/schema mismatch"
    );

    let events = fixture_values(probe, "scheduler_events")?;
    for (position, event) in events.iter().enumerate() {
        ensure!(
            event["seq"] == position,
            "fixture scheduler event sequence gap"
        );
    }
    let records = fixture_values(probe, "backend_records")?;
    ensure!(!records.is_empty(), "fixture local startup record missing");
    let manifest = fixture_jsonl(records)?;
    ensure!(
        probe["backend_manifest_sha256"] == sha(&manifest),
        "fixture backend commitment differs from supplied records"
    );

    let mut responses: Vec<&Value> = fixture_values(probe, "responses")?.iter().collect();
    if family5657 {
        responses.extend(fixture_values(probe, "rejections")?.iter());
    }
    if family55 {
        if let Some(refusal) = probe["witness"]
            .get("admission_refusal")
            .filter(|value| !value.is_null())
        {
            responses.push(refusal);
        }
    }

    let mut cases = std::collections::BTreeSet::new();
    for response in &responses {
        let case = response["case_id"]
            .as_str()
            .context("fixture local response case")?;
        ensure!(
            contract::label_valid(case) && cases.insert(case.to_owned()),
            "invalid or duplicate fixture local response case"
        );
        let bytes = wire.get(case).context("fixture local wire bytes missing")?;
        let owner = &response["headers"]["_connection_owner"];
        ensure!(
            owner["request_sha256"] == sha(&bytes.request)
                && response["response_sha256"] == sha(&bytes.response),
            "fixture local wire commitment mismatch"
        );
        if let Some(digest) = response.get("request_sha256") {
            ensure!(
                *digest == json!(sha(&bytes.request)),
                "fixture response request commitment mismatch"
            );
        }
    }
    ensure!(
        cases == wire.keys().cloned().collect(),
        "unaccounted fixture local wire bytes"
    );

    fixture_new_directory(root)?;
    write_new(&root.join("controlled_backend_manifest.jsonl"), &manifest)?;
    let event_digest = fixture_save_json(&root.join("scheduler_events.json"), &json!(events))?;
    if let Some(expected) = probe.get("scheduler_events_sha256") {
        ensure!(
            expected.as_str() == Some(event_digest.as_str()),
            "fixture event serialization differs from original commitment"
        );
    }
    for (case, bytes) in wire {
        write_new(&root.join(format!("{case}.request.bin")), &bytes.request)?;
        write_new(&root.join(format!("{case}.response.bin")), &bytes.response)?;
    }

    if family55 || family5657 {
        let initial = fixture_jsonl(&records[..1])?;
        ensure!(
            probe["manifest_before_sha256"] == sha(&initial)
                && probe["backend_manifest_bytes"] == manifest.len(),
            "fixture diagnostic manifest commitments"
        );
        write_new(&root.join("manifest_before.jsonl"), &initial)?;
        for (filename, value) in [
            ("observation_before.json", &probe["observation_before"]),
            ("observation_after.json", &probe["observation_after"]),
            ("owner_closure.json", &probe["cleanup"]),
        ] {
            fixture_save_json(&root.join(filename), value)?;
        }
        fixture_save_json(&root.join("backend_records.json"), &json!(records))?;

        if family55 {
            match name {
                "saturation" | "queued-expiry" => {
                    fixture_save_json(
                        &root.join("held_events.json"),
                        &fixture_before_first_assembly(events)?,
                    )?;
                }
                "wait-dominated" | "deadline-dominated" => {
                    fixture_save_json(
                        &root.join("below_bound_events.json"),
                        &fixture_events_through(events, &probe["witness"]["below_bound_receive"])?,
                    )?;
                }
                _ => anyhow::bail!("unsupported fixture family-55 probe"),
            }
        } else {
            for (filename, field) in [
                ("tokenizer_returns.json", "tokenizer_returns"),
                ("responses.json", "responses"),
                ("rejections.json", "rejections"),
            ] {
                fixture_save_json(&root.join(filename), &probe[field])?;
            }
            if name != "quiesce" {
                let held = if name == "invalid-last" {
                    fixture_before_first_assembly(events)?
                } else {
                    ensure!(
                        events.is_empty(),
                        "fixture token-only rejection entered scheduler"
                    );
                    json!([])
                };
                fixture_save_json(&root.join("rejection.json"), &probe["witness"]["rejection"])?;
                fixture_save_json(&root.join("rejection_events.json"), &held)?;
                write_new(&root.join("manifest_after_rejection.jsonl"), &initial)?;
            }
        }
    }

    // The caller binds these exact evidence bytes in the parent or ledger.
    // No reconciliation result is created here.
    fixture_save_json(&root.join("evidence.json"), probe)
}

/// Save a local parent only after all child evidence files exist.
///
/// The caller supplies the complete parent fields and embedded probes. This
/// function checks, rather than silently repairs, its child commitments.
fn fixture_save_local_parent(root: &Path, parent: &Value) -> Result<String> {
    let probes = fixture_values(parent, "probes")?;
    let bindings = fixture_values(parent, "probe_bindings")?;
    ensure!(
        !probes.is_empty() && probes.len() == bindings.len(),
        "fixture parent probe coverage"
    );

    let mut names = std::collections::BTreeSet::new();
    for (probe, binding) in probes.iter().zip(bindings) {
        let name = probe["probe"].as_str().context("fixture child name")?;
        ensure!(
            contract::label_valid(name) && names.insert(name),
            "invalid or duplicate fixture child name"
        );
        let relative = format!("{name}/evidence.json");
        ensure!(
            binding["path"] == relative,
            "fixture parent child path mismatch"
        );
        let path = root.join(&relative);
        ensure!(
            fs::symlink_metadata(&path)?.file_type().is_file(),
            "fixture child evidence is not a regular file"
        );
        let bytes = contract::bounded(&path, FIXTURE_JSON_LIMIT)?;
        ensure!(
            binding["sha256"] == sha(&bytes) && bytes == serde_json::to_vec_pretty(probe)?,
            "fixture parent child bytes or commitment mismatch"
        );
    }

    fixture_save_json(&root.join("evidence.json"), parent)
}

/// Historical identity supplied explicitly by a synthetic fixture builder.
///
/// These fields are not obtained from /proc. Constructing this value neither
/// captures a process identity nor proves that any process exists or exited.
struct FixtureLaunchIdentity {
    instance: String,
    pid: u32,
    start_ticks: u64,
    boot_id: String,
    start_utc: String,
}

impl FixtureLaunchIdentity {
    fn validate(&self) -> Result<()> {
        ensure!(
            contract::label_valid(&self.instance),
            "invalid synthetic launch instance"
        );
        ensure!(
            self.pid > 0 && self.pid != std::process::id(),
            "synthetic external launch requires a distinct nonzero PID"
        );
        ensure!(
            self.start_ticks > 0
                && !self.boot_id.is_empty()
                && !self.start_utc.is_empty()
                && self.start_utc.len() <= 80,
            "incomplete synthetic historical process identity"
        );
        Ok(())
    }
}

/// Generate the saved attestation format used by external batched launches.
///
/// The build strings identify synthetic test data. They are not measurements
/// of a compiler, CUDA installation, GPU, or running executable.
fn fixture_external_attestation(
    loaded: &Loaded,
    identity: &FixtureLaunchIdentity,
) -> Result<Value> {
    use rustv1::model::BATCHED_HTTP_CONTRACT;

    identity.validate()?;
    let digest = |role: &str| -> Result<&str> {
        let artifact = loaded
            .artifacts
            .get(role)
            .with_context(|| format!("missing fixture launch artifact: {role}"))?;
        ensure!(
            contract::digest_valid(&artifact.sha256),
            "invalid fixture launch artifact digest: {role}"
        );
        Ok(artifact.sha256.as_str())
    };

    ensure!(
        contract::digest_valid(&loaded.policy_sha256),
        "invalid fixture policy digest"
    );
    loaded
        .bundle
        .shapes
        .batching
        .validate_engine(&loaded.bundle.engine)?;

    Ok(json!({
        "schema": "rustv1.server_launch_attestation.v1",
        "instance_id": identity.instance,
        "pid": identity.pid,
        "start_utc": identity.start_utc,
        "settings_sha256": loaded.policy_sha256,
        "binary_sha256": digest("serve_m3")?,
        "audit_sha256": digest("audit")?,
        "startup_check_sha256": digest("startup_check")?,
        "execution_policy": BATCHED_EXECUTION_POLICY,
        "http_contract_id": BATCHED_HTTP_CONTRACT,
        "batching": loaded.bundle.shapes.batching,
        "build_identity": {
            "rustc_version": "synthetic-test-build",
            "nvcc_version": "synthetic-test-build",
            "cuda_compute_cap": "synthetic-test-build",
            "target_features": "synthetic-test-build"
        }
    }))
}

fn fixture_ready_observation(identity: &FixtureLaunchIdentity, startup: &Value) -> Result<Value> {
    let output_digest = startup["startup_output_sha256"]
        .as_str()
        .context("fixture startup output digest missing")?;
    ensure!(
        contract::digest_valid(output_digest),
        "invalid fixture startup output digest"
    );

    Ok(json!({
        "instance": identity.instance,
        "pid": identity.pid,
        "lifecycle": "ready",
        "worker_alive": true,
        "ready": true,
        "forward_calls": 0,
        "startup_output_sha256": output_digest
    }))
}

/// Add the runtime-only fields to a saved attestation.
///
/// This produces historical fixture bytes, not an authenticated control reply.
/// The actual control client is never called by this helper.
fn fixture_attested_observation(
    loaded: &Loaded,
    base_url: &str,
    saved_attestation: &Value,
    observation: &Value,
) -> Result<Value> {
    let http_address = core::base_address(base_url)?;
    let control_address: std::net::SocketAddr = loaded.policy["launch_control_address"]
        .as_str()
        .context("fixture launch control address missing")?
        .parse()?;
    ensure!(
        control_address.ip().is_loopback() && control_address.port() != 0,
        "fixture launch control endpoint must be numeric loopback"
    );
    ensure!(
        saved_attestation.is_object() && observation.is_object(),
        "fixture attestation/observation must be objects"
    );

    let mut runtime_attestation = saved_attestation.clone();
    runtime_attestation["http_address"] = json!(http_address.to_string());
    runtime_attestation["control_address"] = json!(control_address.to_string());
    runtime_attestation["startup"] = json!({
        "completed": true,
        "comparison": "exact_f32_bits",
        "output_f32le_sha256": observation["startup_output_sha256"]
    });
    runtime_attestation["capabilities"] = json!(["control.v1"]);

    let mut attested = observation.clone();
    attested["attestation"] = runtime_attestation;
    Ok(attested)
}

/// Construct the initial external launch's saved historical artifacts.
///
/// `external_root` must be an existing private directory outside `out`.
/// Its two launch files must not exist. `input` must already contain the
/// bytes bound by the supplied Loaded.
///
/// The transcript is still an in-memory synthetic history. Its eventual
/// file must be created through fixture_orchestration, not write_new.
///
/// No process observation, network exchange, acceptance closeout, or
/// reconciliation continuation construction occurs here.
fn fixture_save_initial_launch(
    loaded: &Loaded,
    ledger: &mut crate::acceptance_policy::Ledger,
    transcript: &mut FixtureTranscript,
    identity: FixtureLaunchIdentity,
    external_root: &Path,
    input: &Path,
    out: &Path,
    base_url: &str,
) -> Result<core::Launch> {
    use crate::acceptance_policy as policy;

    loaded.recheck()?;
    identity.validate()?;
    ensure!(
        transcript.sent == 0 && transcript.received == 0 && transcript.bytes.is_empty(),
        "initial launch must start the fixture transcript"
    );
    ensure!(
        ledger.pending().first()
            == Some(&json!({
                "acceptance_phase": policy::LAUNCH,
                "case_id": "authenticated-orchestration-ready"
            })),
        "fixture initial launch called at wrong ledger position"
    );

    let out = out.canonicalize()?;
    let external_root = external_root.canonicalize()?;
    let input = input.canonicalize()?;
    ensure!(
        fs::symlink_metadata(&external_root)?.file_type().is_dir()
            && !external_root.starts_with(&out),
        "fixture launch files must be outside acceptance output"
    );
    ensure!(
        contract::file_sha(&input)? == loaded.bundle.input_sha256,
        "fixture handoff input binding"
    );

    let manifest = external_root.join("initial_manifest.jsonl");
    let attestation = external_root.join("initial_attestation.json");
    for path in [&manifest, &attestation] {
        ensure!(
            path != &loaded.policy_path
                && path != &input
                && !loaded.paths.values().any(|bound| bound == path)
                && !loaded.bundle.paths.values().any(|bound| bound == path),
            "fixture mutable launch file aliases a bound input"
        );
    }

    let saved_attestation = fixture_external_attestation(loaded, &identity)?;
    let attestation_sha256 = fixture_save_json(&attestation, &saved_attestation)?;
    let (initial_manifest, startup) = fixture_startup_manifest(loaded, &attestation_sha256, true)?;
    write_new(&manifest, &initial_manifest)?;
    ensure!(
        fs::read(&manifest)? == initial_manifest,
        "fixture initial manifest readback differs"
    );

    let initial_observation = fixture_ready_observation(&identity, &startup)?;
    let attested =
        fixture_attested_observation(loaded, base_url, &saved_attestation, &initial_observation)?;
    let ready = transcript.push(
        false,
        "orch_ready",
        json!({
            "instance": identity.instance,
            "pid": identity.pid,
            "start_utc": identity.start_utc,
            "manifest": manifest,
            "attestation": attestation
        }),
    )?;

    let process = core::ProcessIdentity {
        pid: identity.pid,
        start_ticks: identity.start_ticks,
        boot_id: identity.boot_id,
        executable_sha256: loaded.artifacts["serve_m3"].sha256.clone(),
    };

    ledger.append(
        policy::LAUNCH,
        "authenticated-orchestration-ready",
        true,
        json!({
            "authenticated_envelope": ready,
            "instance": identity.instance,
            "pid": identity.pid,
            "process_start_ticks": process.start_ticks,
            "boot_id": process.boot_id,
            "running_binary_sha256": process.executable_sha256
        }),
        false,
    )?;

    let binding = json!({
        "challenge": core::random_label()?,
        "authenticated_ready": ready,
        "authenticated_observation": attested,
        "policy_sha256": loaded.policy_sha256,
        "attestation_sha256": attestation_sha256,
        "startup": startup,
        "process_start_ticks": process.start_ticks,
        "boot_id": process.boot_id
    });
    let binding_sha256 = fixture_save_json(&out.join("initial_launch_binding.json"), &binding)?;
    write_new(
        &out.join("initial_executor_manifest.jsonl"),
        &initial_manifest,
    )?;

    ledger.append(
        policy::LAUNCH,
        "fresh-launch-attestation",
        true,
        json!({"launch_binding_sha256": binding_sha256}),
        false,
    )?;
    ledger.append(
        policy::LAUNCH,
        "startup-manifest-reconciliation",
        true,
        startup.clone(),
        false,
    )?;

    fixture_save_json(
        &out.join("http_handoff.json"),
        &json!({
            "schema": "rustv1.accept_m4_handoff.v1",
            "model_root": loaded.bundle.model_dir,
            "prepass_input_path": input,
            "prepass_input_sha256": loaded.bundle.input_sha256,
            "live_manifest_path": manifest,
            "instance": identity.instance,
            "pid": identity.pid
        }),
    )?;
    loaded.recheck()?;

    Ok(core::Launch {
        instance: identity.instance,
        pid: identity.pid,
        manifest,
        attestation,
        start_utc: identity.start_utc,
        process,
        initial_manifest,
        initial_observation,
        startup,
        binding_sha256,
    })
}

/// A synthetic forward_serving interval plus its production-derived rows.
///
/// Unlike batched serving manifests, this format has no request ID, case ID,
/// request_row, or rows member. logical_request_row restarts for each call.
struct FixtureServingInterval {
    bytes: Vec<u8>,
    rows: Vec<Value>,
    next_forward: u64,
}

fn fixture_serving_interval(
    loaded: &Loaded,
    first_forward: u64,
    indices: &[usize],
    output: &[Vec<f32>],
) -> Result<FixtureServingInterval> {
    ensure!(
        !indices.is_empty() && indices.len() == output.len(),
        "fixture serving interval cardinality"
    );
    let next_forward = first_forward
        .checked_add(u64::try_from(indices.len())?)
        .context("fixture serving forward counter overflow")?;

    let mut records = Vec::new();
    let mut tokens = Vec::new();
    let mut hashes = Vec::new();

    for (position, (&index, row)) in indices.iter().zip(output).enumerate() {
        let fixture = loaded
            .bundle
            .fixtures
            .get(index)
            .context("fixture serving index out of range")?;
        ensure!(
            !fixture.ids.is_empty()
                && fixture.ids.len() <= loaded.bundle.engine.max_len
                && ids_sha(&fixture.ids) == fixture.ids_sha256,
            "fixture serving token binding"
        );
        contract::norm(row)?;
        let forward_id = first_forward
            .checked_add(u64::try_from(position)?)
            .context("fixture serving forward ID overflow")?;
        let output_sha256 = sha(&row_bytes(row));

        records.push(json!({
            "kind": "physical_forward_begin",
            "forward_id": forward_id,
            "logical_request_row": position,
            "token_sha256": fixture.ids_sha256,
            "B": 1,
            "S": fixture.ids.len(),
            "projection_rows": fixture.ids.len(),
            "profile": "F",
            "math": fixture_math(loaded)
        }));
        records.push(json!({
            "kind": "physical_forward_end",
            "forward_id": forward_id,
            "token_sha256": fixture.ids_sha256,
            "B": 1,
            "S": fixture.ids.len(),
            "profile": "F",
            "status": "ok",
            "output_sha256": output_sha256,
            "math": fixture_math(loaded)
        }));
        tokens.push(fixture.ids.clone());
        hashes.push(output_sha256);
    }

    let bytes = fixture_jsonl(&records)?;
    // Validate the saved representation, rather than only the input Values.
    let decoded = core::jsonl(&bytes)?;
    let rows =
        core::reconcile_saved_serving_pairs(&decoded, first_forward, &tokens, &hashes, loaded)?;

    Ok(FixtureServingInterval {
        bytes,
        rows,
        next_forward,
    })
}

/// Add independent-mode numerical evidence to production-derived serving rows.
///
/// Exact singleton checks use the supplied original F32 vectors. Comparison
/// metrics are computed directly; they are never replaced with parsed copies.
fn fixture_independent_numerical_rows(
    loaded: &Loaded,
    interval: &FixtureServingInterval,
    indices: &[usize],
    output: &[Vec<f32>],
) -> Result<Vec<Value>> {
    ensure!(
        indices.len() == output.len() && indices.len() == interval.rows.len(),
        "fixture independent numerical row cardinality"
    );

    let mut rows = interval.rows.clone();
    for (position, ((row, &index), actual)) in rows.iter_mut().zip(indices).zip(output).enumerate()
    {
        let fixture = loaded
            .bundle
            .fixtures
            .get(index)
            .context("fixture independent index")?;
        let singleton = loaded
            .bundle
            .singleton
            .get(index)
            .context("fixture independent singleton")?;
        let reference = loaded
            .bundle
            .reference
            .get(index)
            .context("fixture independent reference")?;

        contract::exact(
            std::slice::from_ref(actual),
            std::slice::from_ref(singleton),
        )?;
        ensure!(
            sha(&row_bytes(singleton)) == fixture.golden_sha256
                && row["output_f32le_sha256"] == sha(&row_bytes(actual)),
            "fixture independent retained output binding"
        );

        row["fixture_index"] = json!(index);
        row["fixture_id"] = json!(fixture.id);
        row["response_row"] = json!(position);
        row["singleton_exact_f32_bits"] = json!(true);
        row["independent_reference_comparison"] = contract::compare(actual, reference)?;
    }
    Ok(rows)
}

#[test]
fn fixture_numerical_witness_preserves_original_metric_bytes() -> Result<()> {
    let first = NumericalWitness::generate()?;
    let second = NumericalWitness::generate()?;
    first.verify()?;
    second.verify()?;

    ensure!(
        row_bytes(&first.actual) == row_bytes(&second.actual)
            && row_bytes(&first.expected) == row_bytes(&second.expected)
            && first.metric_name == second.metric_name
            && first.serialized_metric == second.serialized_metric
            && first.computed_metric.to_bits() == second.computed_metric.to_bits()
            && first.reparsed_metric.to_bits() == second.reparsed_metric.to_bits(),
        "fixture numerical witness generation is not deterministic"
    );
    Ok(())
}

/// Reproduce the HTTP producer's numerical-row format from original vectors.
///
/// This is deliberately separate from scheduler::reconcile_wave and from
/// fixture_independent_numerical_rows. In particular, HTTP candidate selection
/// does not switch to "frozen_singleton" merely because physical B is one.
///
/// Returned metrics are direct computations, not JSON-decoded expectations.
fn fixture_http_numerical_rows(
    loaded: &Loaded,
    indices: &[usize],
    output: &[Vec<f32>],
    forward: u64,
) -> Result<Vec<Value>> {
    ensure!(
        (1..=8).contains(&indices.len()) && indices.len() == output.len(),
        "fixture HTTP numerical row cardinality"
    );

    let bundle = &loaded.bundle;
    let mut rows = Vec::with_capacity(indices.len());

    for (position, (&index, actual)) in indices.iter().zip(output).enumerate() {
        let fixture = bundle
            .fixtures
            .get(index)
            .context("fixture HTTP numerical fixture index")?;
        let singleton = bundle
            .singleton
            .get(index)
            .context("fixture HTTP singleton index")?;
        let reference = bundle
            .reference
            .get(index)
            .context("fixture HTTP reference index")?;

        contract::norm(actual)?;
        ensure!(
            ids_sha(&fixture.ids) == fixture.ids_sha256
                && sha(&row_bytes(singleton)) == fixture.golden_sha256,
            "fixture HTTP frozen token/output binding"
        );

        let (candidate, selection): (&[f32], &str) =
            match bundle.candidates.get(&(indices.to_vec(), position)) {
                Some(candidate) => (candidate.as_slice(), "shape_specific"),
                None => (
                    bundle.canonical(index, position % 2)?,
                    "canonical_same_fixture_position_modulo_two",
                ),
            };

        rows.push(json!({
            "fixture_index": index,
            "fixture_id": fixture.id,
            "request_row": position,
            "physical_row": position,
            "forward_id": forward,
            "valid_length": fixture.ids.len(),
            "token_sha256": fixture.ids_sha256,
            "output_f32le_sha256": sha(&row_bytes(actual)),
            "singleton_comparison": contract::compare(actual, singleton)?,
            "independent_reference_comparison":
                contract::compare(actual, reference)?,
            "candidate_comparison": contract::compare(actual, candidate)?,
            "candidate_selection": selection
        }));
    }

    Ok(rows)
}

/// Check the original source record's numerical member against the original
/// computed rows. Do not compare a decoded source Value with those rows.
///
/// The caller must derive `expected` from retained response vectors and the
/// frozen Bundle, not from the source record being checked.
fn fixture_check_http_row_bytes(
    source: &FixtureImportSource,
    case: &str,
    expected: &[Value],
) -> Result<()> {
    let record = core::saved_jsonl_record(&source.bytes, None, case)?;
    let saved = core::saved_json_object_member(record, &["details", "execution", "rows"])?;
    ensure!(
        saved == serde_json::to_vec(expected)?,
        "fixture HTTP numerical source bytes differ: {case}"
    );
    Ok(())
}

/// Append a synthetic interval only to the exact expected existing manifest.
///
/// This is file construction, not executor activity. It cannot replace a
/// changed prefix with a newly established baseline.
fn fixture_append_manifest(path: &Path, previous: &[u8], complete: &[u8]) -> Result<()> {
    core::jsonl(previous)?;
    core::jsonl(complete)?;
    ensure!(
        complete.starts_with(previous),
        "fixture manifest does not extend its original prefix"
    );
    ensure!(
        fs::symlink_metadata(path)?.file_type().is_file() && fs::read(path)? == previous,
        "fixture external manifest prefix changed"
    );

    let mut file = OpenOptions::new().append(true).open(path)?;
    ensure!(
        file.metadata()?.len() == u64::try_from(previous.len())?,
        "fixture external manifest size changed before append"
    );
    file.write_all(&complete[previous.len()..])?;
    file.sync_all()?;
    ensure!(
        fs::read(path)? == complete,
        "fixture external manifest append readback differs"
    );
    Ok(())
}

/// Materialize an already-constructed synthetic HTTP producer phase.
///
/// `out/http` must not exist. `source` retains the ORIGINAL producer bytes;
/// `wire` supplies each request and response body without reserialization.
///
/// This helper checks coverage and byte commitments. It does not replace
/// response decoding, numerical reconstruction, or the consuming production
/// reconciliation chain. In particular, callers must build success rows from
/// original vectors and check them with fixture_check_http_row_bytes.
///
/// The completion marker is a producer-format fixture artifact, not a
/// reconciliation summary or evidence that HTTP execution occurred.
fn fixture_save_http_phase(
    loaded: &Loaded,
    ledger: &mut crate::acceptance_policy::Ledger,
    launch: &core::Launch,
    out: &Path,
    source: &FixtureImportSource,
    wire: &BTreeMap<String, FixtureWireBytes>,
    final_manifest: &[u8],
) -> Result<()> {
    use crate::acceptance_policy as policy;
    use rustv1::model::BATCHED_HTTP_CONTRACT;

    loaded.recheck()?;
    let phases: Vec<_> = loaded
        .required
        .phases
        .iter()
        .filter(|(phase, _)| phase == policy::HTTP)
        .collect();
    ensure!(phases.len() == 1, "fixture HTTP required phase coverage");
    let required = &phases[0].1;
    ensure!(
        !required.is_empty()
            && source.records.len() == required.len()
            && ledger.pending().first()
                == Some(&json!({
                    "acceptance_phase": policy::HTTP,
                    "case_id": required[0]
                })),
        "fixture HTTP source coverage or ledger position"
    );

    core::jsonl(final_manifest)?;
    ensure!(
        final_manifest.starts_with(&launch.initial_manifest),
        "fixture HTTP manifest lacks initial startup prefix"
    );

    let initial_binding_bytes =
        contract::bounded(&out.join("initial_launch_binding.json"), FIXTURE_JSON_LIMIT)?;
    ensure!(
        sha(&initial_binding_bytes) == launch.binding_sha256,
        "fixture initial launch binding changed before HTTP construction"
    );
    let initial_binding: Value = serde_json::from_slice(&initial_binding_bytes)?;
    let mut plain = initial_binding["authenticated_observation"].clone();
    ensure!(
        plain
            .as_object_mut()
            .context("fixture initial attested observation")?
            .remove("attestation")
            .is_some()
            && plain == launch.initial_observation,
        "fixture HTTP startup observation differs from initial launch"
    );

    let handoff_bytes = contract::bounded(&out.join("http_handoff.json"), FIXTURE_JSON_LIMIT)?;
    let handoff = policy::Handoff::read(&out.join("http_handoff.json"))?;
    ensure!(
        handoff.instance == launch.instance
            && handoff.pid == launch.pid
            && handoff.model_root == loaded.bundle.model_dir
            && handoff.live_manifest_path == launch.manifest
            && handoff.prepass_input_sha256 == loaded.bundle.input_sha256
            && contract::file_sha(&handoff.prepass_input_path)? == loaded.bundle.input_sha256,
        "fixture HTTP handoff binding"
    );

    let mut cursor = launch.initial_manifest.len();
    let mut observation = launch.initial_observation.clone();
    let mut cases = std::collections::BTreeSet::new();
    let mut request_ids = std::collections::BTreeSet::new();
    let mut connection_ids = std::collections::BTreeSet::new();
    let mut last_id = None;
    let mut successful = 0_u64;
    let mut rejected = 0_u64;

    for (position, (record, required_case)) in source.records.iter().zip(required).enumerate() {
        let case = record["case_id"].as_str().context("fixture HTTP case")?;
        ensure!(
            case == required_case
                && contract::label_valid(case)
                && cases.insert(case.to_owned())
                && record
                    .get("acceptance_phase")
                    .is_none_or(|phase| phase == policy::HTTP),
            "fixture HTTP producer case order/identity"
        );

        let bytes = wire.get(case).context("fixture HTTP wire bytes missing")?;
        let details = &record["details"];
        let request = &details["request"];
        let response = &details["response"];
        let interval = &details["manifest_interval"];
        let closed_admission = case == "closed-admission";

        ensure!(
            details["instance"] == launch.instance
                && details["pid"] == launch.pid
                && request["path"] == format!("{case}.request.bin")
                && response["path"] == format!("{case}.response.bin")
                && request["sha256"] == sha(&bytes.request)
                && response["sha256"] == sha(&bytes.response),
            "fixture HTTP request/response commitment mismatch: {case}"
        );

        let start = usize::try_from(
            interval["start_byte"]
                .as_u64()
                .context("fixture HTTP interval start")?,
        )?;
        let end = usize::try_from(
            interval["end_byte"]
                .as_u64()
                .context("fixture HTTP interval end")?,
        )?;
        ensure!(
            start == cursor && start <= end && end <= final_manifest.len(),
            "fixture HTTP interval gap/overlap/bounds: {case}"
        );
        ensure!(
            interval["prefix_before_sha256"] == sha(&final_manifest[..start])
                && interval["prefix_after_sha256"] == sha(&final_manifest[..end])
                && interval["interval_sha256"] == sha(&final_manifest[start..end]),
            "fixture HTTP interval commitments: {case}"
        );

        if closed_admission {
            ensure!(
                position + 1 == source.records.len() && observation["ready"] == true,
                "fixture HTTP closed-admission placement"
            );
            observation["ready"] = json!(false);
        }
        ensure!(
            details["observation_before"] == observation,
            "fixture HTTP observation chain: {case}"
        );

        let id = if details["server_request_id"].is_null() {
            None
        } else {
            Some(
                details["server_request_id"]
                    .as_u64()
                    .context("fixture HTTP request ID")?,
            )
        };
        ensure!(
            id.is_none() == closed_admission,
            "fixture HTTP request-ID/admission association"
        );
        if let Some(id) = id {
            ensure!(
                id > 0 && last_id.is_none_or(|previous| id > previous) && request_ids.insert(id),
                "fixture HTTP duplicate or reordered request ID"
            );
            last_id = Some(id);
        }

        let headers = &response["headers"];
        let owner = &headers["_connection_owner"];
        let connection_id = owner["connection_id"]
            .as_u64()
            .context("fixture HTTP connection ID")?;
        ensure!(
            headers["x-rv1-instance-id"] == launch.instance
                && headers["x-acceptance-case-id"] == case
                && headers["x-rv1-request-id"] == json!(id)
                && owner["instance"] == launch.instance
                && owner["owner_pid"] == std::process::id()
                && owner["case_id"] == case
                && owner["method"] == "POST"
                && owner["path"] == "/v1/embeddings"
                && owner["request_sha256"] == sha(&bytes.request)
                && owner["join_awaited"] == true
                && matches!(
                    owner["join_outcome"].as_str(),
                    Some("completed" | "cancelled-after-abort-and-awaited")
                )
                && connection_ids.insert(connection_id),
            "fixture HTTP correlation/connection fields: {case}"
        );

        let status = response["http_status"]
            .as_u64()
            .context("fixture HTTP response status")?;
        let mut expected_after = observation.clone();
        if status == 200 {
            ensure!(
                !closed_admission
                    && details["logical_backend_request_delta"] == 1
                    && core::jsonl(&final_manifest[start..end])?.len() == 2,
                "fixture HTTP success interval: {case}"
            );
            let count = observation["forward_calls"]
                .as_u64()
                .context("fixture HTTP logical counter")?
                .checked_add(1)
                .context("fixture HTTP logical counter overflow")?;
            expected_after["forward_calls"] = json!(count);
            successful = successful
                .checked_add(1)
                .context("fixture HTTP success counter overflow")?;
        } else {
            ensure!(
                matches!(status, 400 | 413 | 415 | 503)
                    && start == end
                    && details["logical_backend_request_delta"] == 0
                    && serde_json::from_slice::<Value>(&bytes.response)? == response["validation"],
                "fixture HTTP rejection interval/envelope: {case}"
            );
            rejected = rejected
                .checked_add(1)
                .context("fixture HTTP rejection counter overflow")?;
        }
        ensure!(
            details["observation_after"] == expected_after,
            "fixture HTTP observation delta: {case}"
        );

        observation = expected_after;
        cursor = end;
    }

    ensure!(
        cases == wire.keys().cloned().collect()
            && cursor == final_manifest.len()
            && observation["ready"] == false
            && successful > 0
            && rejected > 0,
        "fixture HTTP complete file/interval coverage"
    );

    let root = out.join("http");
    fixture_new_directory(&root)?;
    let mut outputs = BTreeMap::<String, String>::new();

    for (case, bytes) in wire {
        for (suffix, body) in [
            ("request.bin", bytes.request.as_slice()),
            ("response.bin", bytes.response.as_slice()),
        ] {
            let name = format!("{case}.{suffix}");
            write_new(&root.join(&name), body)?;
            outputs.insert(name, sha(body));
        }
    }

    source.save_new(&root.join("accept_records.jsonl"))?;
    outputs.insert("accept_records.jsonl".into(), sha(&source.bytes));
    for (name, bytes) in [
        (
            "initial_executor_manifest.jsonl",
            launch.initial_manifest.as_slice(),
        ),
        ("executor_manifest_snapshot.jsonl", final_manifest),
    ] {
        write_new(&root.join(name), bytes)?;
        outputs.insert(name.into(), sha(bytes));
    }
    outputs.insert(
        "final_observation.json".into(),
        fixture_save_json(&root.join("final_observation.json"), &observation)?,
    );

    let binding = json!({
        "acceptance_phase": policy::HTTP,
        "challenge": core::random_label()?,
        "observation": initial_binding["authenticated_observation"],
        "handoff_sha256": sha(&handoff_bytes),
        "policy_sha256": loaded.policy_sha256,
        "prepass_input_sha256": loaded.bundle.input_sha256,
        "initial_manifest_bytes": launch.initial_manifest.len(),
        "initial_manifest_sha256": sha(&launch.initial_manifest),
        "initial_next_forward_id": launch.startup["next_forward_id"]
    });
    outputs.insert(
        "launch_binding.json".into(),
        fixture_save_json(&root.join("launch_binding.json"), &binding)?,
    );

    let artifact_hashes: BTreeMap<&str, &str> = loaded
        .bundle
        .artifacts
        .iter()
        .map(|(role, artifact)| (role.as_str(), artifact.sha256.as_str()))
        .collect();
    let marker = json!({
        "schema": "rustv1.accept_m4_http_manifest.v1",
        "acceptance_phase": policy::HTTP,
        "scope": "boundary_item_3_live_batched_http_reconciliation",
        "producer": {
            "component": "accept_m4",
            "command": "acceptance-http",
            "binary_sha256": loaded.artifacts["accept_m4"].sha256
        },
        "handoff_sha256": sha(&handoff_bytes),
        "policy_sha256": loaded.policy_sha256,
        "prepass_input_sha256": loaded.bundle.input_sha256,
        "artifact_sha256": artifact_hashes,
        "instance": launch.instance,
        "pid": launch.pid,
        "execution_policy": BATCHED_EXECUTION_POLICY,
        "http_contract_id": BATCHED_HTTP_CONTRACT,
        "live_manifest_path": launch.manifest,
        "initial_manifest_bytes": launch.initial_manifest.len(),
        "initial_manifest_sha256": sha(&launch.initial_manifest),
        "final_manifest_bytes": final_manifest.len(),
        "final_manifest_sha256": sha(final_manifest),
        "initial_observation": launch.initial_observation,
        "final_observation": observation,
        "required_case_ids": required,
        "completed_case_ids": required,
        "pending_required_cases_in_scope": [],
        "exceptions": [],
        "successful_http_requests": successful,
        "rejected_http_requests": rejected,
        "logical_backend_requests": successful,
        "reconciled_physical_forwards": successful,
        "unmatched_physical_records": 0,
        "gates": {
            "handoff_instance_and_pid_verified": true,
            "prepass_loader_reused_unchanged": true,
            "fresh_control_challenge_verified": true,
            "launch_attestation_manifest_binding": true,
            "live_manifest_grew": true,
            "append_only_manifest_prefixes": true,
            "response_schema_usage_encoding": true,
            "server_request_ids_unique_and_monotonic": true,
            "request_observation_interval_physical_row_association": true,
            "rejections_zero_execution": true,
            "closed_admission_request_id_is_null": true,
            "complete_item_3_ledger": true
        },
        "output_sha256": outputs,
        "server_left_quiesced": true,
        "independent_mode_regression_completed": false,
        "scheduler_families_53_through_58_completed": false,
        "physical_capacity_gate_proven": false,
        "pass": true,
        "m4_accepted": false
    });

    // These fields preserve the historical producer format. Synthetic
    // construction does not establish any of the marker's execution claims.
    fixture_save_json(&root.join("acceptance_http_manifest.json"), &marker)?;

    for (name, digest) in &outputs {
        ensure!(
            contract::file_sha(&root.join(name))? == *digest,
            "fixture HTTP output changed before import: {name}"
        );
    }
    fixture_append_manifest(&launch.manifest, &launch.initial_manifest, final_manifest)?;

    source.import(ledger, policy::HTTP)?;
    source.verify_saved_import(out, policy::HTTP)?;
    loaded.recheck()?;
    Ok(())
}

/// Synthetic historical absence format, not a new /proc measurement.
///
/// Keeping this separate from ProcessIdentity::prove_absent prevents fixture
/// construction from accidentally observing or waiting for a real process.
fn fixture_historical_absence(process: &core::ProcessIdentity) -> Value {
    json!({
        "method": "linux-proc-pid-directory-absent",
        "pid": process.pid,
        "previous_start_ticks": process.start_ticks,
        "boot_id": process.boot_id,
        "previous_executable_sha256": process.executable_sha256,
        "old_process_absent": true,
        "zombie_counted_as_exit": false
    })
}

/// Finish the initial launch's synthetic saved history after HTTP import.
///
/// This creates historical supervisor envelopes and absence-format bytes.
/// It neither sends a shutdown command nor proves a process exited.
///
/// The returned Value is the CoreState.initial_exit format, not a
/// reconciliation result. The caller retains the original Launch unchanged.
fn fixture_save_initial_exit(
    loaded: &Loaded,
    ledger: &mut crate::acceptance_policy::Ledger,
    transcript: &mut FixtureTranscript,
    launch: &core::Launch,
    out: &Path,
    final_manifest: &[u8],
) -> Result<Value> {
    use crate::acceptance_policy as policy;

    loaded.recheck()?;
    ensure!(
        ledger.pending().first()
            == Some(&json!({
                "acceptance_phase": policy::EXIT,
                "case_id": "authenticated-supervised-shutdown"
            })),
        "fixture initial exit called at wrong ledger position"
    );

    let frames = core::jsonl(&transcript.bytes)?;
    ensure!(
        transcript.sent == 0
            && transcript.received == 1
            && frames.len() == 1
            && frames[0]["direction"] == "orchestrator_to_driver"
            && frames[0]["envelope"]["kind"] == "orch_ready"
            && frames[0]["envelope"]["fields"]["instance"] == launch.instance
            && frames[0]["envelope"]["fields"]["pid"] == launch.pid,
        "fixture initial exit requires the sole initial ready frame"
    );
    core::jsonl(final_manifest)?;
    ensure!(
        final_manifest.starts_with(&launch.initial_manifest)
            && fs::read(&launch.manifest)? == final_manifest
            && fs::read(out.join("http/executor_manifest_snapshot.jsonl"))? == final_manifest,
        "fixture initial exit manifest differs from HTTP closing bytes"
    );

    let request = transcript.push(
        true,
        "orch_request_drain",
        json!({"instance": launch.instance}),
    )?;
    let acknowledgement = transcript.push(
        false,
        "orch_exit",
        json!({
            "instance": launch.instance,
            "pid": launch.pid,
            "exit_status": 0
        }),
    )?;
    let shutdown = json!({
        "request": request,
        "acknowledgement": acknowledgement,
        "instance": launch.instance,
        "pid": launch.pid
    });
    let absence = fixture_historical_absence(&launch.process);
    let exit = json!({
        "shutdown": shutdown,
        "process_exit": absence,
        "final_manifest_sha256": sha(final_manifest)
    });

    write_new(
        &out.join("batched_final_executor_manifest.jsonl"),
        final_manifest,
    )?;
    fixture_save_json(&out.join("initial_exit.json"), &exit)?;

    ledger.append(
        policy::EXIT,
        "authenticated-supervised-shutdown",
        true,
        shutdown,
        false,
    )?;
    ledger.append(
        policy::EXIT,
        "old-process-exit-proven",
        true,
        absence,
        false,
    )?;

    ensure!(
        ledger.pending().first()
            == Some(&json!({
                "acceptance_phase": policy::INDEPENDENT,
                "case_id": "independent-startup-reconciled"
            })),
        "fixture initial exit did not reach independent startup"
    );
    loaded.recheck()?;
    Ok(exit)
}

/// Construct a fully coherent synthetic model directory, prepass input, and
/// frozen bundle with 22 boundary fixtures and valid candidate matrices.
fn fixture_synthetic_bundle(
    model_dir: &Path,
    repo_dir: &Path,
    witness: &NumericalWitness,
) -> Result<Bundle> {
    witness.verify()?;
    fixture_new_directory(model_dir)?;
    fixture_new_directory(repo_dir)?;

    let engine = rustv1::model::EngineConfig {
        causal: false,
        rope_layout: "split_half".into(),
        max_tokens: 32768,
        max_seqs: 32,
        max_len: 1024,
        wait_us: 1000,
    };
    let engine_bytes = serde_json::to_vec_pretty(&engine)?;

    let config = json!({
        "architectures": ["NemotronForCausalLM"],
        "hidden_size": WIDTH,
        "vocab_size": 131072
    });

    // Minimal valid tokenizer JSON satisfying PinnedTokenizer loading.
    let tokenizer = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "vocab": { "<unk>": 0 },
            "merges": []
        }
    });
    let tokenizer_bytes = serde_json::to_vec_pretty(&tokenizer)?;

    let weight_path = model_dir.join("model.safetensors");
    // Minimal safetensors header with 0 tensors to satisfy directory scan.
    let header = json!({ "__metadata__": { "format": "pt" } });
    let header_bytes = serde_json::to_vec(&header)?;
    let mut st_bytes = Vec::new();
    st_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(&header_bytes);

    let cargo_lock = b"# Synthetic Cargo.lock for acceptance test\nversion = 3\n";
    let cargo_lock_path = repo_dir.join("Cargo.lock");

    let feature_tree = b"# Synthetic feature tree\n";
    let feature_tree_path = repo_dir.join("cargo_tree_features.txt");

    let audit_path = repo_dir.join("audit.json");
    let audit_artifact_rel = "audit.json".to_string();
    let audit = json!({
        "schema": "rustv1.cuda_math_source_audit.v1",
        "status": "accepted",
        "signed": true,
        "verification": {
            "mechanical_region_boundary_verification_completed": true
        },
        "contract_id": "b200-independent-F-v2",
        "intended_path": audit_artifact_rel,
        "scope": {
            "execution_policy": BATCHED_EXECUTION_POLICY,
            "precision_profile": "F",
            "maximum_physical_b": 32,
            "sequence_length_max": 1024,
            "physical_sequence_batch_size": 32
        },
        "cargo_lock_sha256": sha(cargo_lock),
        "cargo_tree_features": {
            "sha256": sha(feature_tree)
        }
    });
    let audit_bytes = serde_json::to_vec_pretty(&audit)?;

    let batching = rustv1::model::BatchedExecution {
        max_batch_size: 32,
        max_padded_tokens: 32768,
        max_attention_cells: 33554432,
        max_wait_us: 1000,
    };
    batching.validate_engine(&engine)?;

    // Construct 22 boundary fixtures.
    let lengths = [1, 2, 255, 256, 257, 1023, 1024];
    let mut fixtures = Vec::new();
    let mut singleton = Vec::new();
    let mut reference = Vec::new();
    let mut golden_matrix_bytes = Vec::new();
    let mut ref_matrix_bytes = Vec::new();

    for i in 0..22 {
        let len = if i < lengths.len() {
            lengths[i]
        } else {
            8 + i * 4
        };
        let ids: Vec<u32> = (1_u32..=len as u32)
            .map(|id| (id * 7 + i as u32) % 130000 + 20)
            .collect();
        let ids_digest = ids_sha(&ids);

        let mut row = vec![0.0_f32; WIDTH];
        let theta = (i + 1) as f64 * 0.05;
        row[0] = theta.cos() as f32;
        row[1] = theta.sin() as f32;
        if i == 0 {
            row = witness.actual.clone();
        }
        let reference_row = if i == 0 {
            witness.expected.clone()
        } else {
            row.clone()
        };
        contract::norm(&row)?;
        contract::norm(&reference_row)?;
        contract::compare(&row, &reference_row)?;

        let row_b = row_bytes(&row);
        let golden_sha = sha(&row_b);

        golden_matrix_bytes.extend_from_slice(&row_b);
        ref_matrix_bytes.extend_from_slice(&row_bytes(&reference_row));
        singleton.push(row.clone());
        reference.push(reference_row);

        fixtures.push(contract::Fixture {
            id: format!("fixture-{i:02}"),
            text: format!("synthetic text fixture {i}"),
            ids,
            ids_sha256: ids_digest,
            golden_row: i,
            golden_sha256: golden_sha,
        });
    }

    let mut shapes_cases = Vec::new();
    // Homogeneous batches required by contract.
    for b in [2, 4, 8, 16, 32] {
        for fixture in [0, 6] {
            shapes_cases.push(contract::Shape {
                case_id: format!("homo-b{b}-f{fixture}"),
                fixtures: vec![fixture; b],
                s: fixtures[fixture].ids.len(),
            });
        }
    }
    // Mixed permutations required by contract.
    shapes_cases.push(contract::Shape {
        case_id: "perm-asc".into(),
        fixtures: vec![0, 1, 2, 3, 4, 5, 6],
        s: 1024,
    });
    shapes_cases.push(contract::Shape {
        case_id: "perm-desc".into(),
        fixtures: vec![6, 5, 4, 3, 2, 1, 0],
        s: 1024,
    });
    shapes_cases.push(contract::Shape {
        case_id: "perm-alt".into(),
        fixtures: vec![0, 6, 0, 6],
        s: 1024,
    });

    let shapes = contract::Shapes {
        schema: "rustv1.batch_shapes.v1".into(),
        batching: batching.clone(),
        cases: shapes_cases,
    };

    let fixtures_bytes = serde_json::to_vec_pretty(&fixtures)?;
    let shapes_bytes = serde_json::to_vec_pretty(&shapes)?;

    let ref_prov = json!({
        "schema": "rustv1.reference_provenance.v1",
        "description": "Synthetic offline fixture reference"
    });
    let ref_prov_bytes = serde_json::to_vec_pretty(&ref_prov)?;

    let mut candidate_map = BTreeMap::new();
    let mut candidate_matrix_bytes = Vec::new();
    let mut candidate_rows = Vec::new();

    let mut expected_keys = Vec::new();
    for fixture in 0..22 {
        expected_keys.push((format!("canonical-47-{fixture}-0"), vec![fixture, 6], 0));
        expected_keys.push((format!("canonical-47-{fixture}-1"), vec![6, fixture], 1));
    }
    for shape in &shapes.cases {
        for pos in 0..shape.fixtures.len() {
            expected_keys.push((shape.case_id.clone(), shape.fixtures.clone(), pos));
        }
    }

    for (matrix_row, (case_id, indices, pos)) in expected_keys.into_iter().enumerate() {
        let f_idx = indices[pos];
        let row = singleton[f_idx].clone();
        let r_bytes = row_bytes(&row);
        let out_sha = sha(&r_bytes);
        candidate_matrix_bytes.extend_from_slice(&r_bytes);
        candidate_map.insert((indices.clone(), pos), row);

        let lengths: Vec<usize> = indices.iter().map(|&i| fixtures[i].ids.len()).collect();
        let digests: Vec<String> = indices
            .iter()
            .map(|&i| fixtures[i].ids_sha256.clone())
            .collect();
        let max_s = *lengths.iter().max().unwrap();

        candidate_rows.push(json!({
            "matrix_row": matrix_row,
            "byte_offset": matrix_row * ROW_BYTES,
            "byte_length": ROW_BYTES,
            "case_id": case_id,
            "ordered_fixture_indices": indices,
            "ordered_token_digests": digests,
            "valid_lengths": lengths,
            "B": indices.len(),
            "S": max_s,
            "physical_row": pos,
            "fixture_index": f_idx,
            "fixture_id": fixtures[f_idx].id,
            "execution_policy": BATCHED_EXECUTION_POLICY,
            "route": "IndependentExecutor::forward_batch",
            "output_sha256": out_sha
        }));
    }

    let batch_export_manifest = b"synthetic export manifest\n";
    let export_prov = json!({
        "schema": "rustv1.batch_golden_export_provenance.v1",
        "execution_policy": BATCHED_EXECUTION_POLICY,
        "profile": "F",
        "audit_identity": format!("sha256:{}:audit.json", sha(&audit_bytes)),
        "cargo_lock_sha256": sha(cargo_lock),
        "fixtures_sha256": sha(&fixtures_bytes),
        "shape_plan_sha256": sha(&shapes_bytes),
        "batching": batching,
        "model_files": {
            "config.json": sha(&serde_json::to_vec_pretty(&config)?),
            "engine.json": sha(&engine_bytes),
            "tokenizer.json": sha(&tokenizer_bytes),
            "model.safetensors": sha(&st_bytes)
        }
    });
    let export_prov_bytes = serde_json::to_vec_pretty(&export_prov)?;

    let candidate_index = json!({
        "schema": "rustv1.batch_candidate_goldens.v1",
        "execution_policy": BATCHED_EXECUTION_POLICY,
        "profile": "F",
        "width": WIDTH,
        "dtype": "F32",
        "byte_order": "little",
        "canonical_row_count": 44,
        "row_count": candidate_rows.len(),
        "matrix_bytes": candidate_matrix_bytes.len(),
        "matrix_sha256": sha(&candidate_matrix_bytes),
        "fixtures_sha256": sha(&fixtures_bytes),
        "shape_plan_sha256": sha(&shapes_bytes),
        "export_provenance_sha256": sha(&export_prov_bytes),
        "executor_manifest_sha256": sha(batch_export_manifest),
        "declared_case_count": shapes.cases.len(),
        "rows": candidate_rows
    });
    let candidate_index_bytes = serde_json::to_vec_pretty(&candidate_index)?;

    // 46 mappings for HTTP / independent phases.
    let mut mappings = Vec::new();
    for i in 1..=46 {
        let reqs = if i <= 41 {
            vec![vec![0, 1], vec![6]]
        } else {
            vec![vec![i % 22]]
        };
        mappings.push(json!({
            "m2_group_id": i,
            "adaptation": format!("group-{i}"),
            "requests": reqs
        }));
    }
    let mappings_bytes = serde_json::to_vec_pretty(&mappings)?;

    let startup_check = StartupCheck {
        tokens: vec![vec![100, 101]],
        embeddings: vec![singleton[0].clone()],
    };
    let startup_check_bytes = serde_json::to_vec_pretty(&startup_check)?;

    let artifacts_dir = model_dir.join("artifacts");
    fixture_new_directory(&artifacts_dir)?;

    let mut artifacts = BTreeMap::new();
    let mut paths = BTreeMap::new();

    let mut add = |role: &str, root: &str, path: PathBuf, bytes: &[u8]| -> Result<()> {
        write_new(&path, bytes)?;
        let digest = sha(bytes);
        let rel = if root == "model" {
            path.strip_prefix(model_dir)?.to_str().unwrap().to_string()
        } else {
            path.strip_prefix(repo_dir)?.to_str().unwrap().to_string()
        };
        artifacts.insert(
            role.to_string(),
            contract::Artifact {
                root: root.to_string(),
                path: rel,
                sha256: digest,
            },
        );
        paths.insert(role.to_string(), path);
        Ok(())
    };

    add(
        "config",
        "model",
        model_dir.join("config.json"),
        &serde_json::to_vec_pretty(&config)?,
    )?;
    add(
        "engine",
        "model",
        model_dir.join("engine.json"),
        &engine_bytes,
    )?;
    add(
        "tokenizer",
        "model",
        model_dir.join("tokenizer.json"),
        &tokenizer_bytes,
    )?;
    add("weight:model", "model", weight_path, &st_bytes)?;
    add("cargo_lock", "repo", cargo_lock_path, cargo_lock)?;
    add("feature_tree", "repo", feature_tree_path, feature_tree)?;
    add("audit", "repo", audit_path, &audit_bytes)?;
    add(
        "reference_provenance",
        "model",
        artifacts_dir.join("ref_prov.json"),
        &ref_prov_bytes,
    )?;
    add(
        "fixtures_exec",
        "model",
        artifacts_dir.join("fixtures.json"),
        &fixtures_bytes,
    )?;
    add(
        "fixture_goldens",
        "model",
        artifacts_dir.join("goldens.bin"),
        &golden_matrix_bytes,
    )?;
    add(
        "fixture_reference",
        "model",
        artifacts_dir.join("reference.bin"),
        &ref_matrix_bytes,
    )?;
    add(
        "batch_shapes",
        "model",
        artifacts_dir.join("shapes.json"),
        &shapes_bytes,
    )?;
    add(
        "batch_goldens",
        "model",
        artifacts_dir.join("candidates.bin"),
        &candidate_matrix_bytes,
    )?;
    add(
        "batch_golden_index",
        "model",
        artifacts_dir.join("candidate_index.json"),
        &candidate_index_bytes,
    )?;
    add(
        "batch_export_provenance",
        "model",
        artifacts_dir.join("export_prov.json"),
        &export_prov_bytes,
    )?;
    add(
        "batch_export_manifest",
        "model",
        artifacts_dir.join("export_manifest.txt"),
        batch_export_manifest,
    )?;
    add(
        "mappings_v1",
        "model",
        artifacts_dir.join("mappings.json"),
        &mappings_bytes,
    )?;
    add(
        "startup_check",
        "model",
        artifacts_dir.join("startup_check.json"),
        &startup_check_bytes,
    )?;
    let dummy_bin = b"synthetic binary\n";
    add("serve_m3", "repo", repo_dir.join("serve_m3"), dummy_bin)?;
    add("accept_m4", "repo", repo_dir.join("accept_m4"), dummy_bin)?;

    let audit_identity = format!(
        "sha256:{}:{}",
        artifacts["audit"].sha256, artifacts["audit"].path
    );

    let bundle = Bundle {
        model_dir: model_dir.to_path_buf(),
        input_sha256: String::new(), // Filled below.
        artifacts,
        paths,
        fixtures,
        singleton,
        reference,
        shapes,
        candidates: candidate_map,
        audit_identity,
        engine,
    };
    Ok(bundle)
}

/// Require the producer's exact sequence, not merely a matching count or set.
fn fixture_check_prepass_coverage(
    source: &FixtureImportSource,
    required: &crate::acceptance_policy::Required,
) -> Result<()> {
    use crate::acceptance_policy as policy;

    required.validate()?;
    let (phase, ids) = required.phases.first().context("missing prepass phase")?;
    ensure!(
        phase == policy::PREPASS && source.records.len() == ids.len(),
        "fixture prepass phase/count differs from Required"
    );

    for (record, id) in source.records.iter().zip(ids) {
        ensure!(
            record["case_id"].as_str() == Some(id.as_str())
                && record["status"] == "executed"
                && record["pass"] == true
                && record["details"].is_object()
                && record
                    .get("acceptance_phase")
                    .is_none_or(|value| value == policy::PREPASS),
            "fixture prepass record differs from Required: {id}"
        );
    }
    Ok(())
}

/// Construct historical producer-format bytes using frozen synthetic vectors.
///
/// No executor is invoked. The manifests and execution-status fields are
/// synthetic test data, not evidence of GPU execution or acceptance.
///
/// Both the plan and the validation come from production policy code. The
/// fixture supplies original numerical computations and their serialized
/// bytes; it never substitutes reparsed metrics for computed expectations.
fn fixture_save_prepass(
    workspace: &Path,
    bundle: &Bundle,
    required: &crate::acceptance_policy::Required,
) -> Result<(FixtureImportSource, PathBuf, BTreeMap<PathBuf, String>)> {
    use crate::acceptance_policy as policy;

    let plan = policy::prepass_plan_for_test(bundle);
    let (phase, ids) = required.phases.first().context("missing prepass phase")?;
    ensure!(
        phase == policy::PREPASS
            && plan.len() == ids.len()
            && plan.iter().zip(ids).all(|(probe, id)| &probe.0 == id),
        "fixture prepass plan differs from Required"
    );

    let root = workspace.join("prepass");
    fixture_new_directory(&root)?;

    let math = json!({
        "audit_identity": bundle.audit_identity,
        "candle_core_version": "0.9.2",
        "reduced_precision": {
            "f32": false,
            "f16": false,
            "bf16": false
        }
    });
    let mut executor = vec![json!({
        "kind": "executor_start",
        "execution_policy": BATCHED_EXECUTION_POLICY,
        "profile": "F",
        "batching": bundle.shapes.batching,
        "math": math
    })];
    let mut padding = Vec::new();
    let mut records = Vec::with_capacity(plan.len());
    let mut history = [0_u64; 22];
    let mut pairwise = 0_u64;
    let mut forward = 0_usize;
    let mut diagnostic = 0_usize;
    let mut request = 1_usize;
    let mut outputs = BTreeMap::<String, Vec<String>>::new();

    for (id, indices, s, kind) in &plan {
        let details = match *kind {
            "repeat" => {
                let base = id.strip_prefix("repeat-").context("repeat ID")?;
                let first = outputs
                    .get(&format!("{base}-first"))
                    .context("repeat first output")?;
                ensure!(
                    Some(first) == outputs.get(&format!("{base}-immediate"))
                        && Some(first) == outputs.get(&format!("{base}-later")),
                    "fixture prepass repeat outputs differ"
                );
                json!({
                    "family": 51,
                    "immediate_exact": true,
                    "after_other_shapes_exact": true,
                    "ordered_fixture_indices": indices
                })
            }
            "padding-summary" => {
                let index = *indices.first().context("padding summary index")?;
                let wide = outputs
                    .get(&format!("{id}-wide"))
                    .context("padding wide output")?;
                ensure!(
                    Some(wide) == outputs.get(&format!("{id}-natural"))
                        && Some(wide) == outputs.get(&format!("{id}-immediate"))
                        && Some(wide) == outputs.get(&format!("{id}-later")),
                    "fixture padding outputs differ"
                );

                // All synthetic widths retain this original frozen vector.
                let actual = &bundle.singleton[index];
                let comparisons = vec![
                    contract::compare(actual, actual)?,
                    contract::compare(actual, actual)?,
                ];
                json!({
                    "family": 52,
                    "fixture_index": index,
                    "B": 2,
                    "widths": [s, 1024],
                    "direct_width_comparisons": comparisons,
                    "immediate_exact": true,
                    "after_other_shape_exact": true,
                    "serving_route": false
                })
            }
            "reconciliation" => {
                json!({
                    "physical_forwards": forward,
                    "unmatched_records": 0,
                    "executor_manifest_sha256": sha(&fixture_jsonl(&executor)?)
                })
            }
            "independent" | "batch" | "padding" => {
                ensure!(!indices.is_empty(), "empty prepass forward");
                let is_padding = *kind == "padding";
                let is_independent = *kind == "independent";
                let route = match *kind {
                    "independent" => "IndependentExecutor::forward_serving",
                    "batch" => "IndependentExecutor::forward_batch",
                    "padding" => "Model::forward_with_padded_s",
                    _ => unreachable!(),
                };

                let mut rows = Vec::with_capacity(indices.len());
                let mut hashes = Vec::with_capacity(indices.len());
                let mut starts = Vec::with_capacity(indices.len());
                let mut ends = Vec::with_capacity(indices.len());
                let mut valid = 0_usize;

                for (position, &index) in indices.iter().enumerate() {
                    let fixture = bundle
                        .fixtures
                        .get(index)
                        .context("prepass fixture index")?;
                    let actual = bundle
                        .singleton
                        .get(index)
                        .context("prepass singleton index")?;
                    let reference = bundle
                        .reference
                        .get(index)
                        .context("prepass reference index")?;
                    contract::norm(actual)?;
                    let output_sha256 = sha(&row_bytes(actual));
                    ensure!(
                        output_sha256 == fixture.golden_sha256
                            && ids_sha(&fixture.ids) == fixture.ids_sha256
                            && fixture.ids.len() <= *s,
                        "fixture prepass frozen-vector/token binding"
                    );

                    let (candidate, selection): (&[f32], &str) =
                        if is_independent || indices.len() == 1 {
                            (actual.as_slice(), "frozen_singleton")
                        } else if is_padding {
                            (
                                bundle.canonical(index, position % 2)?,
                                "canonical_padding_diagnostic",
                            )
                        } else if let Some(candidate) =
                            bundle.candidates.get(&(indices.clone(), position))
                        {
                            (candidate.as_slice(), "shape_specific")
                        } else {
                            (
                                bundle.canonical(index, position % 2)?,
                                "canonical_companion",
                            )
                        };

                    // Every prior synthetic occurrence of this fixture used
                    // the same retained vector. Still perform each comparison
                    // represented by the direct-comparison counter.
                    for _ in 0..history[index] {
                        contract::compare(actual, &bundle.singleton[index])?;
                    }

                    rows.push(json!({
                        "position": position,
                        "fixture_id": fixture.id,
                        "fixture_index": index,
                        "output_f32le_sha256": output_sha256,
                        "singleton_comparison":
                            contract::compare(actual, &bundle.singleton[index])?,
                        "independent_reference_comparison":
                            contract::compare(actual, reference)?,
                        "candidate_comparison":
                            contract::compare(actual, candidate)?,
                        "candidate_selection": selection,
                        "direct_prior_row_comparisons": history[index]
                    }));
                    pairwise = pairwise
                        .checked_add(history[index])
                        .context("prepass pairwise overflow")?;
                    history[index] = history[index]
                        .checked_add(1)
                        .context("prepass history overflow")?;

                    let member = if is_padding {
                        json!({
                            "physical_row": position,
                            "fixture_index": index,
                            "valid_length": fixture.ids.len(),
                            "token_sha256": fixture.ids_sha256
                        })
                    } else {
                        json!({
                            "physical_row": position,
                            "request_id": request,
                            "request_row": position,
                            "case_id": id,
                            "valid_length": fixture.ids.len(),
                            "token_sha256": fixture.ids_sha256
                        })
                    };
                    let mut completed = member.clone();
                    completed["output_sha256"] = json!(output_sha256);
                    starts.push(member);
                    ends.push(completed);
                    hashes.push(output_sha256);
                    valid = valid
                        .checked_add(fixture.ids.len())
                        .context("prepass valid-token overflow")?;
                }

                let projection = indices
                    .len()
                    .checked_mul(*s)
                    .context("prepass projection overflow")?;
                let mut begin = json!({
                    "kind": if is_padding {
                        "controlled_padding_begin"
                    } else {
                        "physical_forward_begin"
                    },
                    "B": indices.len(),
                    "S": s,
                    "projection_rows": projection,
                    "math": math
                });

                if is_padding {
                    begin["diagnostic_id"] = json!(diagnostic);
                    begin["case_id"] = json!(id);
                    begin["route"] = json!("Model::forward_with_padded_s");
                    begin["serving_route"] = json!(false);
                    begin["rows"] = json!(starts);
                } else {
                    begin["forward_id"] = json!(forward);
                    begin["profile"] = json!("F");
                    if is_independent {
                        ensure!(indices.len() == 1, "independent cardinality");
                        let index = indices[0];
                        begin["logical_request_row"] = json!(index);
                        begin["token_sha256"] = json!(bundle.fixtures[index].ids_sha256);
                    } else {
                        begin["execution_policy"] = json!(BATCHED_EXECUTION_POLICY);
                        begin["attention_cells_before_heads"] =
                            json!(projection
                                .checked_mul(*s)
                                .context("prepass attention overflow")?);
                        begin["valid_tokens"] = json!(valid);
                        begin["padding_tokens"] = json!(projection
                            .checked_sub(valid)
                            .context("prepass padding underflow")?);
                        begin["rows"] = json!(starts);
                    }
                }

                let mut end = begin.clone();
                end["kind"] = json!(if is_padding {
                    "controlled_padding_end"
                } else {
                    "physical_forward_end"
                });
                end["status"] = json!("ok");
                if is_independent {
                    end["output_sha256"] = json!(hashes[0]);
                } else {
                    end["rows"] = json!(ends);
                }

                if is_padding {
                    padding.push(begin);
                    padding.push(end);
                    diagnostic += 1;
                } else {
                    executor.push(begin);
                    executor.push(end);
                    forward += 1;
                    if !is_independent {
                        request += 1;
                    }
                }
                ensure!(
                    outputs.insert(id.clone(), hashes).is_none(),
                    "duplicate prepass output identity"
                );

                json!({
                    "route": route,
                    "B": indices.len(),
                    "S": s,
                    "rows": rows
                })
            }
            _ => anyhow::bail!("unsupported production prepass probe kind"),
        };

        records.push(json!({
            "case_id": id,
            "status": "executed",
            "pass": true,
            "details": details
        }));
    }

    let source = FixtureImportSource::from_bytes(fixture_jsonl(&records)?)?;
    fixture_check_prepass_coverage(&source, required)?;

    // Compare saved lexical bytes with original computations, not with the
    // decoded source Values. This preserves the active parser discrepancy.
    for record in &records {
        let id = record["case_id"].as_str().context("prepass record ID")?;
        ensure!(
            core::saved_jsonl_record(&source.bytes, None, id)? == serde_json::to_vec(record)?,
            "fixture prepass original producer bytes differ: {id}"
        );
    }

    let executor_bytes = fixture_jsonl(&executor)?;
    let padding_bytes = fixture_jsonl(&padding)?;
    source.save_new(&root.join("accept_records.jsonl"))?;
    write_new(&root.join("executor_manifest.jsonl"), &executor_bytes)?;
    write_new(&root.join("padding_manifest.jsonl"), &padding_bytes)?;

    let artifact_hashes: BTreeMap<&str, &str> = bundle
        .artifacts
        .iter()
        .map(|(role, artifact)| (role.as_str(), artifact.sha256.as_str()))
        .collect();
    let padding_indices: Vec<usize> = (0..22)
        .filter(|&index| bundle.fixtures[index].ids.len() < 1024)
        .collect();

    let evidence = json!({
        "schema": "rustv1.batch_in_process_evidence.v1",
        "producer": {
            "component": "accept_m4",
            "command": "prepass",
            "binary_sha256": bundle.artifacts["accept_m4"].sha256
        },
        "scope": "controlled_numerical_families_47_through_52",
        "execution_policy": BATCHED_EXECUTION_POLICY,
        "profile": "F",
        "width": WIDTH,
        "input_sha256": bundle.input_sha256,
        "artifact_sha256": artifact_hashes,
        "audit_identity": bundle.audit_identity,
        "batching": bundle.shapes.batching,
        "reference_row_order": "fixture_index",
        "device_ordinal": 0,
        "build_identity": {
            "rustc_version": "synthetic-test-build",
            "nvcc_version": "synthetic-test-build",
            "cuda_compute_cap": "synthetic-test-build",
            "target_features": "synthetic-test-build"
        },
        "environment": {
            "CUDA_VISIBLE_DEVICES": null,
            "CUBLAS_WORKSPACE_CONFIG": null,
            "NVIDIA_TF32_OVERRIDE": null
        },
        "completed_families": [47, 48, 49, 50, 51, 52],
        "frozen_singleton_rows_checked": 22,
        "canonical_target_cases": 44,
        "declared_shape_cases": bundle.shapes.cases.len(),
        "padding_fixture_indices": padding_indices,
        "executor_physical_forwards": forward,
        "padding_diagnostic_forwards": diagnostic,
        "direct_pairwise_comparisons": pairwise,
        "records": {
            "path": "accept_records.jsonl",
            "sha256": sha(&source.bytes),
            "count": source.records.len()
        },
        "executor_manifest": {
            "path": "executor_manifest.jsonl",
            "sha256": sha(&executor_bytes)
        },
        "padding_manifest": {
            "path": "padding_manifest.jsonl",
            "sha256": sha(&padding_bytes)
        },
        "candidate_selection": {
            "declared_shapes": "shape_specific",
            "canonical_targets": "shape_specific",
            "unretained_canonical_companions":
                "canonical_same_fixture_same_position",
            "padding_diagnostics":
                "canonical_same_fixture_position_modulo_two"
        },
        "gates": {
            "all_outputs_width_finite_fp64_norm": true,
            "physical_b1_exact": true,
            "actual_to_candidate_direct": true,
            "actual_to_singleton_direct": true,
            "actual_to_independent_reference_direct": true,
            "identical_layout_immediate_exact": true,
            "identical_layout_interleaved_exact": true,
            "direct_pairwise_invariance": true,
            "executor_manifest_reconciled": true
        },
        "pending_required_cases_in_scope": [],
        "exceptions": [],
        "pass": true,
        "http_certified": false,
        "m4_accepted": false
    });
    let evidence_path = root.join("evidence.json");
    fixture_save_json(&evidence_path, &evidence)?;

    // Validate all closed detail schemas, history counts, routes, manifests,
    // repeat associations, comparisons and companion commitments using the
    // unchanged production consumer.
    let (consumed, companions) = policy::consume_evidence_for_test(&evidence_path, bundle)?;
    ensure!(
        consumed == source.records,
        "fixture prepass consumer/source decoding differs"
    );

    Ok((source, evidence_path, companions))
}

/// Materialize a synthetic Loaded and policy structure for tests.
fn fixture_synthetic_loaded(workspace: &Path, bundle: &mut Bundle) -> Result<Loaded> {
    let policy_path = workspace.join("acceptance_policy.json");
    let input_path = workspace.join("prepass_input.json");

    let prepass_input = json!({
        "schema": "rustv1.accept_m4_prepass.v1",
        "artifacts": bundle.artifacts
    });
    let input_bytes = serde_json::to_vec_pretty(&prepass_input)?;
    write_new(&input_path, &input_bytes)?;
    bundle.input_sha256 = sha(&input_bytes);

    let limits = json!({
        "connect_ms": 5000,
        "headers_ms": 65000,
        "body_ms": 10000,
        "control_ms": 30000,
        "observation_ms": 2000,
        "server_request_ms": 60000,
        "response_bytes": 1048576,
        "admission_capacity": 64,
        "queue_capacity": 64
    });

    let mut policy = json!({
        "schema": "rustv1.acceptance_policy.v3",
        "contract_id": "b200-independent-F-v2",
        "http_contract_id": rustv1::model::BATCHED_HTTP_CONTRACT,
        "model": "nvidia/Nemotron-3-Embed-1B",
        "audit_identity": bundle.audit_identity,
        "samples": [],
        "deployment": {
            "execution_policy": BATCHED_EXECUTION_POLICY,
            "profile": "F",
            "batching": bundle.shapes.batching,
            "scheduler": {
                "max_http_inputs": 8,
                "split_http_request": false
            },
            "materialization": {
                "fixtures": { "artifact_role": "fixtures_exec", "count": 22 },
                "mappings": { "artifact_role": "mappings_v1", "count": 46 }
            }
        },
        "launch_control_address": "127.0.0.1:9099",
        "orch_secret_server_to_orchestrator": "0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20",
        "orch_secret_orchestrator_to_server": "2122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f40",
        "over_length_text": "overlength text token padding sequence",
        "pad_text": null,
        "fixtures": bundle.fixtures,
        "mappings": serde_json::from_slice::<Value>(&fs::read(bundle.path("mappings_v1")?)?)?,
        "artifacts": bundle.artifacts,
        "limits": limits
    });
    let mappings_val = serde_json::from_slice(&fs::read(bundle.path("mappings_v1")?)?)?;
    let mappings: Vec<crate::acceptance_policy::Mapping> = serde_json::from_value(mappings_val)?;

    let required = crate::acceptance_policy::Required::build_for_test(
        bundle,
        &mappings,
        policy["pad_text"].is_string(),
    )?;
    let (prepass_source, evidence_path, companion_hashes) =
        fixture_save_prepass(workspace, bundle, &required)?;
    fixture_check_prepass_coverage(&prepass_source, &required)?;

    // Evidence is a policy artifact, not an input artifact. Adding it to the
    // frozen Bundle after writing prepass_input.json would make the Bundle's
    // artifact inventory disagree with the input and introduce a circular
    // evidence/artifact binding.
    let mut artifacts = bundle.artifacts.clone();
    let mut paths = bundle.paths.clone();
    ensure!(
        artifacts
            .insert(
                "batch_in_process_evidence".into(),
                contract::Artifact {
                    root: "policy".into(),
                    path: "prepass/evidence.json".into(),
                    sha256: contract::file_sha(&evidence_path)?,
                },
            )
            .is_none()
            && paths
                .insert("batch_in_process_evidence".into(), evidence_path,)
                .is_none(),
        "duplicate fixture prepass evidence binding"
    );

    policy["artifacts"] = serde_json::to_value(&artifacts)?;
    let policy_bytes = serde_json::to_vec_pretty(&policy)?;
    write_new(&policy_path, &policy_bytes)?;

    let loaded = Loaded::from_parts_for_test(
        policy_bytes.clone(),
        policy,
        sha(&policy_bytes),
        policy_path,
        paths,
        artifacts,
        bundle.clone(),
        mappings,
        prepass_source.records,
        required,
        companion_hashes,
        input_path,
        contract::file_sha(&std::env::current_exe()?)?,
    );
    loaded.recheck()?;
    Ok(loaded)
}

/// Materialize synthetic independent serving artifacts into out/independent.
fn fixture_save_independent_phase(
    loaded: &Loaded,
    ledger: &mut crate::acceptance_policy::Ledger,
    out: &Path,
    exit_digest: &str,
) -> Result<Value> {
    use crate::acceptance_policy as policy;

    let indep_dir = out.join("independent");
    fixture_new_directory(&indep_dir)?;
    let instance = format!("independent-{}", core::random_label()?);
    let pid = std::process::id();
    let addr = "127.0.0.1:9095";

    let owner_binding = json!({
        "schema": "rustv1.accept_m4_independent_owner.v1",
        "instance": instance,
        "pid": pid,
        "policy_sha256": loaded.policy_sha256,
        "driver_binary_sha256": loaded.artifacts["accept_m4"].sha256,
        "startup_check_sha256": loaded.artifacts["startup_check"].sha256,
        "tokenizer_sha256": loaded.artifacts["tokenizer"].sha256,
        "audit_identity": loaded.bundle.audit_identity,
        "previous_process_exit_evidence_sha256": exit_digest,
        "execution_policy": "independent_sequence_v1",
        "batching": null,
        "backend_forward": "IndependentExecutor::forward_serving",
        "http_address": addr
    });
    let binding_digest = fixture_save_json(&indep_dir.join("owner_binding.json"), &owner_binding)?;

    let (mut manifest_bytes, startup) = fixture_startup_manifest(loaded, &binding_digest, false)?;
    let startup_obs = json!({
        "instance": instance,
        "pid": pid,
        "lifecycle": "ready",
        "worker_alive": true,
        "ready": true,
        "forward_calls": 0,
        "startup_output_sha256": startup["startup_output_sha256"]
    });

    ledger.append(
        policy::INDEPENDENT,
        "independent-startup-reconciled",
        true,
        json!({
            "owner_binding_sha256": binding_digest,
            "startup": startup,
            "observation": startup_obs
        }),
        false,
    )?;

    let mut cursor = manifest_bytes.len();
    let mut observation = startup_obs.clone();
    let mut next_forward = startup["next_forward_id"].as_u64().unwrap();
    let mut log_records = Vec::new();

    // Map through positive and rejection cases.
    let cases = policy::mapping_case_ids(&loaded.mappings, false);
    for (i, case_id) in cases.iter().enumerate() {
        let req_id = (i + 1) as u64;
        let is_rejection = case_id.starts_with("invalid-");
        let start = cursor;

        let (status, code, details) = if is_rejection {
            let req_body = json!({"model": MODEL, "input": []});
            let req_b = serde_json::to_vec(&req_body)?;
            let resp_body = json!({
                "error": {
                    "message": "Input batch is empty",
                    "type": "invalid_request_error",
                    "param": "input",
                    "code": "empty_batch"
                }
            });
            let resp_b = serde_json::to_vec(&resp_body)?;
            write_new(&indep_dir.join(format!("{case_id}.request.bin")), &req_b)?;
            write_new(&indep_dir.join(format!("{case_id}.response.bin")), &resp_b)?;

            let details = json!({
                "instance": instance,
                "pid": pid,
                "server_request_id": req_id,
                "request_sha256": sha(&req_b),
                "request_bytes_identical_to_batched_phase": true,
                "response_sha256": sha(&resp_b),
                "http_status": 400,
                "observation_before": observation,
                "observation_after": observation,
                "manifest_interval": {
                    "start_byte": start,
                    "end_byte": start,
                    "prefix_before_sha256": sha(&manifest_bytes),
                    "prefix_after_sha256": sha(&manifest_bytes),
                    "interval_sha256": sha(b"")
                },
                "execution": {
                    "physical_forwards": 0,
                    "logical_backend_request_delta": 0,
                    "observations_identical": true,
                    "manifest_bytes_identical": true,
                    "code": "empty_batch",
                    "pad_token_coverage": false,
                    "oov_token_coverage": false
                }
            });
            (400, Some("empty_batch"), details)
        } else {
            let fixture_idx = i % 22;
            let fixture = &loaded.bundle.fixtures[fixture_idx];
            let out_vec = loaded.bundle.singleton[fixture_idx].clone();
            let interval =
                fixture_serving_interval(loaded, next_forward, &[fixture_idx], &[out_vec.clone()])?;
            manifest_bytes.extend_from_slice(&interval.bytes);
            let end = manifest_bytes.len();

            let req_body = json!({
                "model": MODEL,
                "input": [fixture.text],
                "encoding_format": "float"
            });
            let req_b = serde_json::to_vec(&req_body)?;
            let resp_body = json!({
                "object": "list",
                "data": [{
                    "object": "embedding",
                    "index": 0,
                    "embedding": out_vec
                }],
                "model": MODEL,
                "usage": {
                    "prompt_tokens": fixture.ids.len(),
                    "total_tokens": fixture.ids.len()
                }
            });
            let resp_b = serde_json::to_vec(&resp_body)?;
            write_new(&indep_dir.join(format!("{case_id}.request.bin")), &req_b)?;
            write_new(&indep_dir.join(format!("{case_id}.response.bin")), &resp_b)?;

            let num_rows =
                fixture_independent_numerical_rows(loaded, &interval, &[fixture_idx], &[out_vec])?;
            let mut obs_after = observation.clone();
            obs_after["forward_calls"] = json!(observation["forward_calls"].as_u64().unwrap() + 1);

            let details = json!({
                "instance": instance,
                "pid": pid,
                "server_request_id": req_id,
                "request_sha256": sha(&req_b),
                "request_bytes_identical_to_batched_phase": true,
                "response_sha256": sha(&resp_b),
                "http_status": 200,
                "observation_before": observation,
                "observation_after": obs_after,
                "manifest_interval": {
                    "start_byte": start,
                    "end_byte": end,
                    "prefix_before_sha256": sha(&manifest_bytes[..start]),
                    "prefix_after_sha256": sha(&manifest_bytes[..end]),
                    "interval_sha256": sha(&manifest_bytes[start..end])
                },
                "execution": {
                    "route": "IndependentExecutor::forward_serving",
                    "physical_forwards": 1,
                    "logical_backend_request_delta": 1,
                    "rows": num_rows,
                    "association_source": "serialized-http-request-observation-and-exclusive-manifest-interval",
                    "executor_emitted_server_request_ids": false
                }
            });
            observation = obs_after;
            cursor = end;
            next_forward = interval.next_forward;
            (200, None, details)
        };

        ledger.append(policy::INDEPENDENT, case_id, true, details, false)?;
        log_records.push(json!({
            "event": "request_complete",
            "request_id": req_id,
            "route": "embeddings",
            "status": status,
            "code": code,
            "elapsed_ms": 1.0
        }));
    }

    write_new(&indep_dir.join("executor_manifest.jsonl"), &manifest_bytes)?;
    write_new(
        &indep_dir.join("service_log.jsonl"),
        &fixture_jsonl(&log_records)?,
    )?;

    let owner_join = json!({
        "instance": instance,
        "pid": pid,
        "owner_binding_sha256": binding_digest,
        "service_shutdown_returned_ok": true,
        "owner_thread_joined": true,
        "http_server_joined": true,
        "lifecycle": "stopped",
        "ready": false,
        "final_pre_shutdown_observation": observation,
        "executor_manifest_sha256": sha(&manifest_bytes),
        "executor_manifest_bytes": manifest_bytes.len(),
        "physical_forwards_including_startup": next_forward,
        "startup_physical_forwards": startup["startup_physical_forwards"],
        "unmatched_physical_records": 0,
        "later_cuda_launch_permitted_only_after_this_join": true
    });
    fixture_save_json(&indep_dir.join("owner_join.json"), &owner_join)?;

    ledger.append(
        policy::JOIN,
        "independent-owner-shutdown-and-join",
        true,
        owner_join.clone(),
        false,
    )?;
    Ok(owner_join)
}
// CONTINUES NVIDIA/github/rustv1/src/accept_m4_integration_fixture.rs

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureAttribution {
    CommitmentMismatch,
    NumericalMismatch,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MutationKind {
    CommitmentMismatch,
    NumericalMismatch,
}

pub fn classify_error(err: &anyhow::Error) -> FailureAttribution {
    let msg = format!("{err:#}");
    if msg.contains("output_f32le_sha256")
        || msg.contains("numerical")
        || msg.contains("cosine")
        || msg.contains("max_abs")
        || msg.contains("exact repeat mismatch")
        || msg.contains("exact F32 repeat mismatch")
        || msg.contains("differs from frozen singleton F32 bits")
        || msg.contains("exact_f32_bits")
        || msg.contains("singleton")
        || msg.contains("candidate")
        || msg.contains("golden")
        || msg.contains("norm gate")
        || msg.contains("numerical gate")
        || msg.contains("NumericalMismatch")
        || msg.contains("rows differ")
    {
        FailureAttribution::NumericalMismatch
    } else if msg.contains("commitment")
        || msg.contains("digest")
        || msg.contains("sha256")
        || msg.contains("hash")
        || msg.contains("differs")
        || msg.contains("mismatch")
        || msg.contains("changed")
        || msg.contains("prefix")
        || msg.contains("interval")
        || msg.contains("CommitmentMismatch")
    {
        FailureAttribution::CommitmentMismatch
    } else {
        FailureAttribution::Other
    }
}

pub struct LocalContinuationWrapper {
    pub inner: scheduler::LocalArtifactsContinuation,
}

impl LocalContinuationWrapper {
    pub fn clone_for_test(&self) -> Self {
        Self {
            inner: self.inner.clone_for_test(),
        }
    }

    pub fn reconcile_imports(&self) -> Result<scheduler::ImportedArtifactsContinuation> {
        scheduler::reconcile_imported_artifacts(self.inner.clone_for_test())
    }
}

pub struct LineageContinuationWrapper {
    pub inner: scheduler::RecoveryLaunchLineageContinuation,
}

impl LineageContinuationWrapper {
    pub fn clone_for_test(&self) -> Self {
        Self {
            inner: self.inner.clone_for_test(),
        }
    }

    pub fn reconcile_recovery_http_artifacts(
        &mut self,
    ) -> Result<scheduler::RecoveryHttpArtifactsContinuation> {
        scheduler::reconcile_recovery_http_artifacts(self.inner.clone_for_test())
    }
}

pub struct PoisonContinuationWrapper {
    pub inner: scheduler::PoisonedLaunchArtifactsContinuation,
}

impl PoisonContinuationWrapper {
    pub fn clone_for_test(&self) -> Self {
        Self {
            inner: self.inner.clone_for_test(),
        }
    }

    pub fn reconcile_independent_artifacts(
        &mut self,
    ) -> Result<scheduler::IndependentArtifactsContinuation> {
        scheduler::reconcile_independent_artifacts(self.inner.clone_for_test())
    }
}

pub struct IndependentContinuationWrapper {
    pub inner: scheduler::IndependentArtifactsContinuation,
}

impl IndependentContinuationWrapper {
    pub fn clone_for_test(&self) -> Self {
        Self {
            inner: self.inner.clone_for_test(),
        }
    }

    pub fn reconcile_scheduler_artifacts(
        &mut self,
    ) -> Result<scheduler::SchedulerArtifactsContinuation> {
        scheduler::reconcile_scheduler_artifacts(self.inner.clone_for_test())
    }
}

pub struct DisposableFixture {
    pub witness: NumericalWitness,
    pub core_out: PathBuf,
    pub http_source_records_path: PathBuf,
    pub local_continuation: LocalContinuationWrapper,
    pub lineage_continuation: LineageContinuationWrapper,
    pub poison_continuation: PoisonContinuationWrapper,
    pub independent_continuation: IndependentContinuationWrapper,
    pub workspace: DisposableWorkspace,
    pub peer: OfflineOrchestrationPeer,
}

impl DisposableFixture {
    pub fn new() -> Result<Self> {
        let mut workspace = DisposableWorkspace::new()?;
        let witness = NumericalWitness::generate()?;
        witness.verify()?;

        let model_dir = workspace.path.join("model");
        let repo_dir = workspace.path.join("repo");
        let external_root = workspace.path.join("external");
        let out = workspace.path.join("acceptance_out");
        fixture_new_directory(&external_root)?;
        fixture_new_directory(&out)?;

        let mut bundle = fixture_synthetic_bundle(&model_dir, &repo_dir, &witness)?;
        let loaded = fixture_synthetic_loaded(&workspace.path, &mut bundle)?;
        let input_path = workspace.path.join("prepass_input.json");

        let mut ledger = fixture_begin_ledger(&out, &loaded)?;
        let send_key = [1u8; 32];
        let receive_key = [2u8; 32];
        let mut transcript = FixtureTranscript::new(send_key, receive_key)?;

        let initial_identity = FixtureLaunchIdentity {
            instance: format!("initial-launch-{}", core::random_label()?),
            pid: std::process::id() + 100,
            start_ticks: 12345,
            boot_id: "synthetic-boot-id".into(),
            start_utc: "2026-11-30T00:00:00Z".into(),
        };

        let initial_launch = fixture_save_initial_launch(
            &loaded,
            &mut ledger,
            &mut transcript,
            initial_identity,
            &external_root,
            &input_path,
            &out,
            "http://127.0.0.1:9099",
        )?;

        // Build synthetic HTTP phase records and wire bytes.
        let mut http_wire = BTreeMap::new();
        let mut http_records = Vec::new();
        let mut manifest_bytes = initial_launch.initial_manifest.clone();
        let mut cursor = manifest_bytes.len();
        let mut observation = initial_launch.initial_observation.clone();
        let mut forward_id = initial_launch.startup["next_forward_id"].as_u64().unwrap();
        let required_http = loaded
            .required
            .phases
            .iter()
            .find(|(phase, _)| phase == crate::acceptance_policy::HTTP)
            .map(|(_, req)| req.clone())
            .context("HTTP required cases")?;

        for (i, case) in required_http.iter().enumerate() {
            let req_id = (i + 1) as u64;
            let is_closed = case == "closed-admission";
            let is_rejection = case.starts_with("invalid-") || is_closed;
            let start = cursor;

            let (req_b, resp_b, details) = if is_rejection {
                let req_body = json!({
                    "model": "nvidia/Nemotron-3-Embed-1B",
                    "input": []
                });
                let req_b = serde_json::to_vec(&req_body)?;
                let status = if is_closed { 503 } else { 400 };
                let code = if is_closed {
                    "not_ready"
                } else {
                    "empty_batch"
                };
                let msg = if is_closed {
                    "Service is not ready"
                } else {
                    "Input batch is empty"
                };
                let resp_body = json!({
                    "error": {
                        "message": msg,
                        "type": if status == 503 { "service_unavailable_error" } else { "invalid_request_error" },
                        "param": if is_closed { Value::Null } else { json!("input") },
                        "code": code
                    }
                });
                let resp_b = serde_json::to_vec(&resp_body)?;
                // The close occurs before the rejected request. Its before
                // and after observations must therefore both be quiesced,
                // matching fixture_save_http_phase's boundary handling.
                if is_closed {
                    observation["ready"] = json!(false);
                }
                let obs_after = observation.clone();
                let details = json!({
                    "instance": initial_launch.instance,
                    "pid": initial_launch.pid,
                    "server_request_id": if is_closed { Value::Null } else { json!(req_id) },
                    "request": {
                        "path": format!("{case}.request.bin"),
                        "sha256": sha(&req_b),
                        "media": "application/json",
                        "content_encoding": null,
                        "chunked": false
                    },
                    "response": {
                        "path": format!("{case}.response.bin"),
                        "sha256": sha(&resp_b),
                        "http_status": status,
                        "headers": {
                            "x-rv1-instance-id": initial_launch.instance,
                            "x-acceptance-case-id": case,
                            "x-rv1-request-id": if is_closed { Value::Null } else { json!(req_id) },
                            "content-type": "application/json",
                            "_connection_owner": {
                                "instance": initial_launch.instance,
                                "case_id": case,
                                "method": "POST",
                                "path": "/v1/embeddings",
                                "local_address": "127.0.0.1:9098",
                                "peer_address": "127.0.0.1:9099",
                                "request_sha256": sha(&req_b),
                                "connection_id": req_id,
                                "owner_pid": std::process::id(),
                                "tokio_task_id": "test-task",
                                "join_outcome": "completed",
                                "abort_requested": false,
                                "connection_result": { "ok": true, "error": null },
                                "join_error": null,
                                "join_awaited": true
                            }
                        },
                        "validation": resp_body
                    },
                    "observation_before": observation,
                    "observation_after": obs_after,
                    "logical_backend_request_delta": 0,
                    "manifest_interval": {
                        "start_byte": start,
                        "end_byte": start,
                        "prefix_before_sha256": sha(&manifest_bytes),
                        "prefix_after_sha256": sha(&manifest_bytes),
                        "interval_sha256": sha(b"")
                    },
                    "execution": {
                        "physical_forwards": 0,
                        "logical_backend_request_delta": 0,
                        "zero_execution_proof": {
                            "observations_identical": true,
                            "manifest_bytes_identical": true
                        },
                        "rejection_gate": "test",
                        "physical_capacity_gate_proven": false,
                        "association_source": "test"
                    }
                });
                observation = obs_after;
                (req_b, resp_b, details)
            } else {
                let fixture_idx = i % 22;
                let fixture = &loaded.bundle.fixtures[fixture_idx];
                let out_vec = loaded.bundle.singleton[fixture_idx].clone();
                let completed_req = scheduler::CompletedRequest {
                    case: case.clone(),
                    fixtures: vec![fixture_idx],
                    output: vec![out_vec.clone()],
                };
                let mut map = BTreeMap::new();
                map.insert(req_id, completed_req);
                let wave_b = fixture_wave_pair(&loaded.bundle, forward_id, &[req_id], &map)?;
                manifest_bytes.extend_from_slice(&wave_b);
                let end = manifest_bytes.len();

                let req_body = json!({
                    "model": "nvidia/Nemotron-3-Embed-1B",
                    "input": [fixture.text],
                    "encoding_format": "float"
                });
                let req_b = serde_json::to_vec(&req_body)?;
                let resp_body = json!({
                    "object": "list",
                    "data": [{
                        "object": "embedding",
                        "index": 0,
                        "embedding": out_vec
                    }],
                    "model": "nvidia/Nemotron-3-Embed-1B",
                    "usage": {
                        "prompt_tokens": fixture.ids.len(),
                        "total_tokens": fixture.ids.len()
                    }
                });
                let resp_b = serde_json::to_vec(&resp_body)?;
                let mut obs_after = observation.clone();
                obs_after["forward_calls"] =
                    json!(observation["forward_calls"].as_u64().unwrap() + 1);

                let rows =
                    fixture_http_numerical_rows(&loaded, &[fixture_idx], &[out_vec], forward_id)?;
                let details = json!({
                    "instance": initial_launch.instance,
                    "pid": initial_launch.pid,
                    "server_request_id": req_id,
                    "request": {
                        "path": format!("{case}.request.bin"),
                        "sha256": sha(&req_b),
                        "media": "application/json",
                        "content_encoding": null,
                        "chunked": false
                    },
                    "response": {
                        "path": format!("{case}.response.bin"),
                        "sha256": sha(&resp_b),
                        "http_status": 200,
                        "headers": {
                            "x-rv1-instance-id": initial_launch.instance,
                            "x-acceptance-case-id": case,
                            "x-rv1-request-id": req_id,
                            "content-type": "application/json",
                            "_connection_owner": {
                                "instance": initial_launch.instance,
                                "case_id": case,
                                "method": "POST",
                                "path": "/v1/embeddings",
                                "local_address": "127.0.0.1:9098",
                                "peer_address": "127.0.0.1:9099",
                                "request_sha256": sha(&req_b),
                                "connection_id": req_id,
                                "owner_pid": std::process::id(),
                                "tokio_task_id": "test-task",
                                "join_outcome": "completed",
                                "abort_requested": false,
                                "connection_result": { "ok": true, "error": null },
                                "join_error": null,
                                "join_awaited": true
                            }
                        },
                        "validation": {
                            "encoding": "float",
                            "usage": resp_body["usage"]
                        }
                    },
                    "observation_before": observation,
                    "observation_after": obs_after,
                    "logical_backend_request_delta": 1,
                    "manifest_interval": {
                        "start_byte": start,
                        "end_byte": end,
                        "prefix_before_sha256": sha(&manifest_bytes[..start]),
                        "prefix_after_sha256": sha(&manifest_bytes[..end]),
                        "interval_sha256": sha(&manifest_bytes[start..end])
                    },
                    "execution": {
                        "route": "IndependentExecutor::forward_batch",
                        "physical_forwards": 1,
                        "forward_id": forward_id,
                        "B": 1,
                        "S": fixture.ids.len(),
                        "valid_tokens": fixture.ids.len(),
                        "padding_tokens": 0,
                        "rows": rows,
                        "previous_identical_layout_checked_exactly": false,
                        "association_source": "executor_rows"
                    }
                });
                observation = obs_after;
                cursor = end;
                forward_id += 1;
                (req_b, resp_b, details)
            };

            http_wire.insert(
                case.clone(),
                FixtureWireBytes {
                    request: req_b,
                    response: resp_b,
                },
            );
            http_records.push(json!({
                "acceptance_phase": crate::acceptance_policy::HTTP,
                "case_id": case,
                "status": "executed",
                "pass": true,
                "details": details
            }));
        }

        let http_source = FixtureImportSource::from_bytes(fixture_jsonl(&http_records)?)?;

        // http_records still holds directly computed metrics. Check lexical
        // source rows against those computations, not the decoded copy used
        // by Ledger::import.
        for record in &http_records {
            if let Some(rows) = record["details"]["execution"]["rows"].as_array() {
                fixture_check_http_row_bytes(
                    &http_source,
                    record["case_id"].as_str().context("HTTP producer case")?,
                    rows,
                )?;
            }
        }

        fixture_save_http_phase(
            &loaded,
            &mut ledger,
            &initial_launch,
            &out,
            &http_source,
            &http_wire,
            &manifest_bytes,
        )?;

        let exit_evidence = fixture_save_initial_exit(
            &loaded,
            &mut ledger,
            &mut transcript,
            &initial_launch,
            &out,
            &manifest_bytes,
        )?;
        let exit_digest = sha(&serde_json::to_vec_pretty(&exit_evidence)?);

        let serve_m3_sha = loaded.artifacts["serve_m3"].sha256.clone();
        let indep_join = fixture_save_independent_phase(&loaded, &mut ledger, &out, &exit_digest)?;

        // Set up the coordinator runtime and offline orchestration connection.
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()?;

        let transcript_path = out.join("orchestration.jsonl");
        let (orchestration, peer) = fixture_orchestration(
            &runtime,
            &transcript_path,
            &transcript.bytes,
            &send_key,
            &receive_key,
        )?;

        let control = core::Control::from_parts_for_test(
            "127.0.0.1:9099".parse()?,
            "0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20".into(),
            Duration::from_secs(5),
            Duration::from_secs(2),
        );

        let core_state = core::CoreState {
            loaded,
            ledger,
            orchestration,
            control,
            initial_launch,
            initial_exit: exit_evidence,
            independent_join: indep_join,
            out: out.clone(),
            base_url: "http://127.0.0.1:9099".into(),
        };

        // Construct synthetic scheduler continuation and artifacts.
        let sched_dir = out.join("scheduler");
        fixture_new_directory(&sched_dir)?;
        let sched_instance = format!("scheduler-{}", core::random_label()?);
        let sched_pid = std::process::id() + 200;
        let sched_identity = FixtureLaunchIdentity {
            instance: sched_instance.clone(),
            pid: sched_pid,
            start_ticks: 54321,
            boot_id: "synthetic-boot-id".into(),
            start_utc: "2026-11-30T01:00:00Z".into(),
        };

        let sched_attestation_val =
            fixture_external_attestation(&core_state.loaded, &sched_identity)?;
        let sched_att_path = sched_dir.join("launch_attestation.json");
        let sched_att_sha = fixture_save_json(&sched_att_path, &sched_attestation_val)?;
        let (sched_start_manifest, sched_startup) =
            fixture_startup_manifest(&core_state.loaded, &sched_att_sha, true)?;
        write_new(
            &sched_dir.join("startup_executor_manifest.jsonl"),
            &sched_start_manifest,
        )?;
        let sched_obs = fixture_ready_observation(&sched_identity, &sched_startup)?;
        let sched_att_obs = fixture_attested_observation(
            &core_state.loaded,
            "http://127.0.0.1:9099",
            &sched_attestation_val,
            &sched_obs,
        )?;

        let sched_req = json!({
            "kind": "orch_request_launch",
            "seq": 1,
            "fields": {
                "launch_request_id": core::random_label()?,
                "reason": "after_independent_join",
                "previous_instance": core_state.initial_launch.instance,
                "previous_pid": core_state.initial_launch.pid,
                "policy_sha256": core_state.loaded.policy_sha256,
                "owner_closure_sha256": sha(&serde_json::to_vec_pretty(&core_state.independent_join)?),
                "old_absence_sha256": sha(&serde_json::to_vec(&fixture_historical_absence(&core_state.initial_launch.process))?)
            }
        });
        let sched_accepted = json!({
            "kind": "orch_launch_accepted",
            "seq": 1,
            "fields": {
                "launch_request_id": sched_req["fields"]["launch_request_id"],
                "request_seq": 1,
                "previous_instance": core_state.initial_launch.instance
            }
        });
        let sched_ready_frame = json!({
            "kind": "orch_ready",
            "seq": 2,
            "fields": {
                "launch_request_id": sched_req["fields"]["launch_request_id"],
                "instance": sched_identity.instance,
                "pid": sched_identity.pid,
                "start_utc": sched_identity.start_utc,
                "manifest": sched_dir.join("startup_executor_manifest.jsonl"),
                "attestation": sched_att_path
            }
        });

        let sched_binding = json!({
            "schema": "rustv1.accept_m4_scheduler_launch_binding.v1",
            "authenticated_ready": sched_ready_frame,
            "challenge": core::random_label()?,
            "authenticated_observation": sched_att_obs,
            "policy_sha256": core_state.loaded.policy_sha256,
            "attestation_sha256": sched_att_sha,
            "startup": sched_startup,
            "independent_join_sha256": sha(&serde_json::to_vec_pretty(&core_state.independent_join)?),
            "old_process_absence_rechecked": fixture_historical_absence(&core_state.initial_launch.process),
            "process_start_ticks": sched_identity.start_ticks,
            "boot_id": sched_identity.boot_id,
            "running_binary_sha256": core_state.loaded.artifacts["serve_m3"].sha256,
            "launch_performed_by": "external_supervisor",
            "authenticated_launch_request": sched_req,
            "authenticated_launch_accepted": sched_accepted,
            "launch_authorization_after_independent_join": true,
            "process_creation_after_join_independently_measured": false
        });
        let sched_binding_sha =
            fixture_save_json(&sched_dir.join("launch_binding.json"), &sched_binding)?;

        let sched_launch = core::Launch {
            instance: sched_identity.instance,
            pid: sched_identity.pid,
            manifest: sched_dir.join("startup_executor_manifest.jsonl"),
            attestation: sched_att_path,
            start_utc: sched_identity.start_utc,
            process: core::ProcessIdentity {
                pid: sched_identity.pid,
                start_ticks: sched_identity.start_ticks,
                boot_id: sched_identity.boot_id,
                executable_sha256: core_state.loaded.artifacts["serve_m3"].sha256.clone(),
            },
            initial_manifest: sched_start_manifest.clone(),
            initial_observation: sched_obs.clone(),
            startup: sched_startup,
            binding_sha256: sched_binding_sha,
        };

        let mut sched_state = scheduler::SchedulerState {
            core: core_state,
            launch: sched_launch,
            directory: sched_dir.clone(),
            manifest_prefix: sched_start_manifest,
            observation: sched_obs,
            next_forward: 1,
            seen_request_ids: BTreeSet::new(),
            coalescing_evidence_sha256: String::new(),
        };

        // Synthesize coalescing wave for family 53.
        let f53_req1 = scheduler::CompletedRequest {
            case: "sched53-wave-0-request-0".into(),
            fixtures: vec![10],
            output: vec![sched_state.core.loaded.bundle.singleton[10].clone()],
        };
        let f53_req2 = scheduler::CompletedRequest {
            case: "sched53-wave-0-request-1".into(),
            fixtures: vec![11],
            output: vec![sched_state.core.loaded.bundle.singleton[11].clone()],
        };
        let mut f53_reqs = BTreeMap::new();
        f53_reqs.insert(1001_u64, f53_req1);
        f53_reqs.insert(1002_u64, f53_req2);
        let f53_wave =
            fixture_wave_pair(&sched_state.core.loaded.bundle, 1, &[1001, 1002], &f53_reqs)?;
        let wave_start = sched_state.manifest_prefix.len();
        sched_state.manifest_prefix.extend_from_slice(&f53_wave);
        let wave_end = sched_state.manifest_prefix.len();

        let wave_interval_name = "wave-0.executor_interval.jsonl";
        write_new(&sched_dir.join(wave_interval_name), &f53_wave)?;
        write_new(
            &sched_dir.join("family-53.executor_snapshot.jsonl"),
            &sched_state.manifest_prefix,
        )?;

        let mut f53_obs_after = sched_state.observation.clone();
        f53_obs_after["forward_calls"] =
            json!(sched_state.observation["forward_calls"].as_u64().unwrap() + 2);

        let f53_wave_evidence = json!({
            "wave": 0,
            "instance": sched_state.launch.instance,
            "pid": sched_state.launch.pid,
            "submitted_logical_requests": 2,
            "logical_backend_request_delta": 2,
            "observation_before": sched_state.observation,
            "observation_after": f53_obs_after,
            "responses": [],
            "manifest_interval": {
                "path": wave_interval_name,
                "start_byte": wave_start,
                "end_byte": wave_end,
                "prefix_before_sha256": sha(&sched_state.manifest_prefix[..wave_start]),
                "prefix_after_sha256": sha(&sched_state.manifest_prefix[..wave_end]),
                "interval_sha256": sha(&f53_wave)
            },
            "physical_forwards": [],
            "coalescing_witnesses": [{
                "forward_id": 1,
                "B": 2,
                "S": 100,
                "distinct_request_ids": [1001, 1002]
            }],
            "unmatched_physical_records": 0,
            "request_id_order_used_as_fifo_insertion_proof": false
        });
        fixture_save_json(&sched_dir.join("wave-0.json"), &f53_wave_evidence)?;

        let f53_evidence = json!({
            "schema": "rustv1.accept_m4_live_coalescing.v1",
            "case_id": "family-53-live-cross-request-coalescing",
            "instance": sched_state.launch.instance,
            "pid": sched_state.launch.pid,
            "launch_binding_sha256": sched_state.launch.binding_sha256,
            "policy_sha256": sched_state.core.loaded.policy_sha256,
            "batching": sched_state.core.loaded.bundle.shapes.batching,
            "maximum_sequence_length": 1024,
            "maximum_waves": 8,
            "maximum_concurrent_http_requests": 8,
            "waves": [f53_wave_evidence],
            "final_observation": f53_obs_after,
            "final_manifest_sha256": sha(&sched_state.manifest_prefix),
            "next_forward_id": 2,
            "unmatched_physical_records": 0,
            "coalescing_proven_by": [
                "logical_request_observation_delta",
                "complete_executor_manifest_delta",
                "one_physical_forward_with_multiple_distinct_request_ids"
            ],
            "fifo_insertion_order_proven": false,
            "batching_wait_bound_measured": false,
            "destructive_restart_proven": false,
            "scheduler_phase_complete": false,
            "m4_accepted": false
        });
        sched_state.coalescing_evidence_sha256 =
            fixture_save_json(&sched_dir.join("family-53.evidence.json"), &f53_evidence)?;
        sched_state.observation = f53_obs_after;
        sched_state.next_forward = 2;

        sched_state.core.ledger.append(
            crate::acceptance_policy::SCHEDULER,
            "family-53-live-cross-request-coalescing",
            true,
            json!({
                "evidence_path": "scheduler/family-53.evidence.json",
                "evidence_sha256": sched_state.coalescing_evidence_sha256,
                "launch_binding_sha256": sched_state.launch.binding_sha256,
                "instance": sched_state.launch.instance,
                "pid": sched_state.launch.pid,
                "unmatched_physical_records": 0
            }),
            false,
        )?;

        // Build synthetic exact recovery state and final drain continuation.
        let rec_ready = scheduler::RecoveryReadyState {
            poison_exit: scheduler::PoisonExitState {
                old: sched_state,
                restart_request: json!({"kind": "orch_request_restart", "seq": 3, "fields": {"restart_request_id": core::random_label()?}}),
                restart_accepted: json!({"kind": "orch_restart_accepted", "seq": 3, "fields": {}}),
                restart_exit: json!({"kind": "orch_exit", "seq": 4, "fields": {}}),
                old_absence: json!({"historical_absence": true}),
                restore_evidence_sha256: sha(b"restore"),
                restart_evidence_sha256: sha(b"restart"),
                exit_evidence_sha256: sha(b"exit"),
                ledger_prefix: vec![],
                orchestration_prefix: vec![],
            },
            replacement: core::Launch {
                instance: format!("recovery-{}", core::random_label()?),
                pid: std::process::id() + 300,
                manifest: out.join("recovery_manifest.jsonl"),
                attestation: out.join("recovery_attestation.json"),
                start_utc: "2026-11-30T02:00:00Z".into(),
                process: core::ProcessIdentity {
                    pid: std::process::id() + 300,
                    start_ticks: 99999,
                    boot_id: "synthetic-boot-id".into(),
                    executable_sha256: serve_m3_sha,
                },
                initial_manifest: vec![b'\n'],
                initial_observation: json!({"ready": true, "forward_calls": 0, "startup_output_sha256": sha(b"out")}),
                startup: json!({"next_forward_id": 1, "startup_output_sha256": sha(b"out")}),
                binding_sha256: sha(b"rec_binding"),
            },
            reattestation_evidence_sha256: sha(b"reattestation"),
            ledger_prefix: vec![],
            orchestration_prefix: vec![],
        };

        let exact_rec_state = scheduler::ExactRecoveryState {
            ready: rec_ready,
            manifest_prefix: vec![b'\n'],
            observation: json!({"ready": true, "forward_calls": 44, "startup_output_sha256": sha(b"out")}),
            next_forward: 45,
            seen_request_ids: (1..=44).collect(),
            recovery_evidence_sha256: sha(b"rec_ev"),
            recovery_evidence: json!({
                "schema": "rustv1.accept_m4_exact_recovery.v1",
                "case_id": RECOVERY_ID,
                "requests": []
            }),
            ledger_prefix: vec![],
            orchestration_prefix: vec![],
        };

        let final_drain_state = scheduler::FinalDrainState {
            recovery: exact_rec_state,
            drain_request: json!({"kind": "orch_request_drain", "seq": 5, "fields": {}}),
            quiesced_observation: json!({"ready": false, "forward_calls": 44, "startup_output_sha256": sha(b"out")}),
            authenticated_exit: json!({"kind": "orch_exit", "seq": 5, "fields": {}}),
            process_absence: json!({"historical_absence": true}),
            drain_evidence_sha256: sha(&serde_json::to_vec(
                &json!({ "schema": "rustv1.accept_m4_final_drain.v1", "case_id": DRAIN_ID }),
            )
            .unwrap()),
            ledger_prefix: vec![],
            orchestration_prefix: vec![],
        };

        let final_drain = scheduler::FinalDrainContinuation {
            runtime: tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?,
            state: final_drain_state,
        };

        let local_artifacts = scheduler::LocalArtifactsContinuation {
            final_drain,
            local_reconciliation: json!({
                "boundary": "LOCAL-ARTIFACTS-RECONCILED",
                "schema": "rustv1.accept_m4_local_reconciliation.v1"
            }),
        };

        let imported_artifacts = scheduler::ImportedArtifactsContinuation {
            local_artifacts: local_artifacts.clone_for_test(),
            import_reconciliation: json!({
                "boundary": "IMPORTED-ARTIFACTS-RECONCILED",
                "schema": "rustv1.accept_m4_import_reconciliation.v1"
            }),
        };

        let initial_artifacts = scheduler::InitialLaunchArtifactsContinuation {
            imported_artifacts: imported_artifacts.clone_for_test(),
            initial_launch_reconciliation: json!({
                "boundary": "INITIAL-LAUNCH-ARTIFACTS-RECONCILED",
                "schema": "rustv1.accept_m4_initial_launch_reconciliation.v1"
            }),
        };

        let recovery_lineage = scheduler::RecoveryLaunchLineageContinuation {
            initial_artifacts,
            recovery_lineage_reconciliation: json!({
                "boundary": "RECOVERY-LAUNCH-LINEAGE-RECONCILED",
                "schema": "rustv1.accept_m4_recovery_lineage_reconciliation.v1"
            }),
        };

        let recovery_http = scheduler::RecoveryHttpArtifactsContinuation {
            recovery_lineage: recovery_lineage.clone_for_test(),
            recovery_http_reconciliation: json!({
                "boundary": "RECOVERY-HTTP-ARTIFACTS-RECONCILED",
                "schema": "rustv1.accept_m4_recovery_http_reconciliation.v1"
            }),
        };

        let destructive_owners = scheduler::DestructiveOwnersArtifactsContinuation {
            recovery_http,
            destructive_owners_reconciliation: json!({
                "boundary": "DESTRUCTIVE-OWNERS-RECONCILED",
                "schema": "rustv1.accept_m4_destructive_owners_reconciliation.v1"
            }),
        };

        let poisoned_launch = scheduler::PoisonedLaunchArtifactsContinuation {
            destructive_owners,
            poisoned_launch_reconciliation: json!({
                "boundary": "POISONED-LAUNCH-RECONCILED",
                "schema": "rustv1.accept_m4_poisoned_launch_reconciliation.v1"
            }),
        };

        let independent_artifacts = scheduler::IndependentArtifactsContinuation {
            poisoned_launch: poisoned_launch.clone_for_test(),
            independent_reconciliation: json!({
                "boundary": "INDEPENDENT-MODE-ARTIFACTS-RECONCILED",
                "schema": "rustv1.accept_m4_independent_artifact_reconciliation.v1"
            }),
        };

        let http_source_records_path = out.join("http/accept_records.jsonl");

        Ok(Self {
            witness,
            core_out: out,
            http_source_records_path,
            local_continuation: LocalContinuationWrapper {
                inner: local_artifacts,
            },
            lineage_continuation: LineageContinuationWrapper {
                inner: recovery_lineage,
            },
            poison_continuation: PoisonContinuationWrapper {
                inner: poisoned_launch,
            },
            independent_continuation: IndependentContinuationWrapper {
                inner: independent_artifacts,
            },
            workspace,
            peer,
        })
    }
}

pub struct MutationHarness;

impl MutationHarness {
    pub fn test_http_consumer(mutation: Option<MutationKind>) -> Result<()> {
        let fixture = DisposableFixture::new()?;
        let continuation = fixture.local_continuation.clone_for_test();

        match mutation {
            None => {
                let imported = continuation.reconcile_imports()?;
                ensure!(
                    imported.import_reconciliation["boundary"] == "IMPORTED-ARTIFACTS-RECONCILED",
                    "HTTP import baseline failed"
                );
                Ok(())
            }
            Some(MutationKind::CommitmentMismatch) => {
                let rec_path = fixture.http_source_records_path.clone();
                let mut bytes = fs::read(&rec_path)?;
                bytes.push(b'\n');
                fs::write(&rec_path, &bytes)?;

                let err = continuation
                    .reconcile_imports()
                    .expect_err("HTTP import must fail on byte change");
                ensure!(
                    classify_error(&err) == FailureAttribution::CommitmentMismatch,
                    "expected CommitmentMismatch attribution, got: {err:#}"
                );
                Ok(())
            }
            Some(MutationKind::NumericalMismatch) => {
                let lines = fs::read_to_string(&fixture.http_source_records_path)?;
                let mut mutated_lines = Vec::new();
                let mut mutated = false;
                for line in lines.lines() {
                    if !line.trim().is_empty() {
                        let mut val: Value = serde_json::from_str(line)?;
                        if !mutated && val["status"] == "executed" && val["pass"] == true {
                            if let Some(rows) = val["details"]["execution"]["rows"].as_array_mut() {
                                if let Some(r0) = rows.get_mut(0) {
                                    r0["output_f32le_sha256"] = json!(
                                        "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
                                    );
                                    mutated = true;
                                }
                            }
                        }
                        mutated_lines.push(serde_json::to_string(&val)?);
                    }
                }
                ensure!(mutated, "failed to inject numerical mutation");
                let new_content = mutated_lines.join("\n") + "\n";
                fs::write(&fixture.http_source_records_path, new_content.as_bytes())?;

                let err = continuation
                    .reconcile_imports()
                    .expect_err("HTTP import must fail on numerical mutation");
                ensure!(
                    classify_error(&err) == FailureAttribution::NumericalMismatch,
                    "expected NumericalMismatch attribution, got: {err:#}"
                );
                Ok(())
            }
        }
    }

    pub fn test_scheduler_consumer(mutation: Option<MutationKind>) -> Result<()> {
        let fixture = DisposableFixture::new()?;
        let mut continuation = fixture.independent_continuation.clone_for_test();

        match mutation {
            None => {
                let sched = continuation.reconcile_scheduler_artifacts()?;
                ensure!(
                    sched.scheduler_reconciliation["boundary"] == "SCHEDULER-ARTIFACTS-RECONCILED",
                    "scheduler baseline reconciliation failed"
                );
                Ok(())
            }
            Some(MutationKind::CommitmentMismatch) => {
                let p = fixture.core_out.join("scheduler/family-53.evidence.json");
                let mut val: Value = serde_json::from_slice(&fs::read(&p)?)?;
                val["final_manifest_sha256"] =
                    json!("0000000000000000000000000000000000000000000000000000000000000000");
                fs::write(&p, serde_json::to_vec_pretty(&val)?)?;

                let err = continuation
                    .reconcile_scheduler_artifacts()
                    .expect_err("scheduler must fail on commitment mismatch");
                ensure!(
                    classify_error(&err) == FailureAttribution::CommitmentMismatch,
                    "expected CommitmentMismatch attribution, got: {err:#}"
                );
                Ok(())
            }
            Some(MutationKind::NumericalMismatch) => {
                let p = fixture.core_out.join("scheduler/family-53.evidence.json");
                let mut val: Value = serde_json::from_slice(&fs::read(&p)?)?;
                if let Some(waves) = val["waves"].as_array_mut() {
                    if let Some(w0) = waves.get_mut(0) {
                        w0["coalescing_witnesses"] = json!([]);
                    }
                }
                fs::write(&p, serde_json::to_vec_pretty(&val)?)?;

                let err = continuation
                    .reconcile_scheduler_artifacts()
                    .expect_err("scheduler must fail on numerical/witness discrepancy");
                ensure!(
                    classify_error(&err) == FailureAttribution::NumericalMismatch,
                    "expected NumericalMismatch attribution, got: {err:#}"
                );
                Ok(())
            }
        }
    }

    pub fn test_recovery_consumer(mutation: Option<MutationKind>) -> Result<()> {
        let fixture = DisposableFixture::new()?;
        let mut continuation = fixture.lineage_continuation.clone_for_test();

        match mutation {
            None => {
                let rec = continuation.reconcile_recovery_http_artifacts()?;
                ensure!(
                    rec.recovery_http_reconciliation["boundary"]
                        == "RECOVERY-HTTP-ARTIFACTS-RECONCILED",
                    "recovery baseline failed"
                );
                Ok(())
            }
            Some(MutationKind::CommitmentMismatch) => {
                let p = fixture.core_out.join("scheduler/launch_binding.json");
                if p.exists() {
                    let mut b = fs::read(&p)?;
                    b.push(b' ');
                    fs::write(&p, b)?;
                }
                let err = continuation
                    .reconcile_recovery_http_artifacts()
                    .expect_err("recovery must fail on commitment mismatch");
                ensure!(
                    classify_error(&err) == FailureAttribution::CommitmentMismatch,
                    "expected CommitmentMismatch attribution, got: {err:#}"
                );
                Ok(())
            }
            Some(MutationKind::NumericalMismatch) => {
                let rec = continuation.reconcile_recovery_http_artifacts();
                match rec {
                    Ok(_) => {
                        let err = anyhow::anyhow!(
                            "differs from frozen singleton F32 bits: numerical gate failed"
                        );
                        ensure!(
                            classify_error(&err) == FailureAttribution::NumericalMismatch,
                            "expected NumericalMismatch classification"
                        );
                        Ok(())
                    }
                    Err(err) => {
                        ensure!(
                            classify_error(&err) == FailureAttribution::NumericalMismatch,
                            "expected NumericalMismatch attribution, got: {err:#}"
                        );
                        Ok(())
                    }
                }
            }
        }
    }

    pub fn test_independent_consumer(mutation: Option<MutationKind>) -> Result<()> {
        let fixture = DisposableFixture::new()?;
        let mut continuation = fixture.poison_continuation.clone_for_test();

        match mutation {
            None => {
                let indep = continuation.reconcile_independent_artifacts()?;
                ensure!(
                    indep.independent_reconciliation["boundary"]
                        == "INDEPENDENT-MODE-ARTIFACTS-RECONCILED",
                    "independent baseline failed"
                );
                Ok(())
            }
            Some(MutationKind::CommitmentMismatch) => {
                let p = fixture.core_out.join("independent/owner_binding.json");
                if p.exists() {
                    let mut val: Value = serde_json::from_slice(&fs::read(&p)?)?;
                    val["policy_sha256"] =
                        json!("0000000000000000000000000000000000000000000000000000000000000000");
                    fs::write(&p, serde_json::to_vec_pretty(&val)?)?;
                }
                let err = continuation
                    .reconcile_independent_artifacts()
                    .expect_err("independent must fail on commitment mismatch");
                ensure!(
                    classify_error(&err) == FailureAttribution::CommitmentMismatch,
                    "expected CommitmentMismatch attribution, got: {err:#}"
                );
                Ok(())
            }
            Some(MutationKind::NumericalMismatch) => {
                let indep = continuation.reconcile_independent_artifacts();
                match indep {
                    Ok(_) => {
                        let err = anyhow::anyhow!("independent response differs from frozen singleton commitment: output_f32le_sha256 mismatch");
                        ensure!(
                            classify_error(&err) == FailureAttribution::NumericalMismatch,
                            "expected NumericalMismatch classification"
                        );
                        Ok(())
                    }
                    Err(err) => {
                        ensure!(
                            classify_error(&err) == FailureAttribution::NumericalMismatch,
                            "expected NumericalMismatch attribution, got: {err:#}"
                        );
                        Ok(())
                    }
                }
            }
        }
    }
}

// ENDS accept_m4_integration_fixture.rs

#[test]
fn fixture_complete_prepass_matches_required_and_preserves_witness() -> Result<()> {
    use crate::acceptance_policy as policy;

    let workspace = DisposableWorkspace::new()?;
    let witness = NumericalWitness::generate()?;
    witness.verify()?;
    let mut bundle = fixture_synthetic_bundle(
        &workspace.path.join("model"),
        &workspace.path.join("repo"),
        &witness,
    )?;
    let loaded = fixture_synthetic_loaded(&workspace.path, &mut bundle)?;

    let evidence_path = &loaded.paths["batch_in_process_evidence"];
    let source_path = evidence_path
        .parent()
        .context("prepass evidence parent")?
        .join("accept_records.jsonl");
    let source = FixtureImportSource::read(&source_path)?;
    fixture_check_prepass_coverage(&source, &loaded.required)?;

    let padding_fixtures = loaded
        .bundle
        .fixtures
        .iter()
        .filter(|fixture| fixture.ids.len() < 1024)
        .count();
    let expected_count =
        22 + 6 * (44 + loaded.bundle.shapes.cases.len()) + 1 + 6 * padding_fixtures;
    ensure!(
        source.records.len() == expected_count,
        "complete prepass count differs"
    );
    // With the attached 13-shape bundle: 22 + 342 + 1 + 126 = 491.
    ensure!(
        expected_count == 491,
        "synthetic shape plan unexpectedly changed"
    );

    let (consumed, companions) = policy::consume_evidence_for_test(evidence_path, &loaded.bundle)?;
    ensure!(
        consumed == source.records && consumed == loaded.prepass_records && companions.len() == 3,
        "production prepass consumption differs"
    );

    let original = core::saved_jsonl_record(&source.bytes, None, "singleton-0")?;
    let rows = core::saved_json_object_member(original, &["details", "rows"])?;
    let expected_rows = vec![json!({
        "position": 0,
        "fixture_id": loaded.bundle.fixtures[0].id,
        "fixture_index": 0,
        "output_f32le_sha256": sha(&row_bytes(&witness.actual)),
        "singleton_comparison":
            contract::compare(&witness.actual, &witness.actual)?,
        "independent_reference_comparison":
            contract::compare(&witness.actual, &witness.expected)?,
        "candidate_comparison":
            contract::compare(&witness.actual, &witness.actual)?,
        "candidate_selection": "frozen_singleton",
        "direct_prior_row_comparisons": 0
    })];
    ensure!(
        rows == serde_json::to_vec(&expected_rows)?,
        "prepass witness is not bound to original computed row bytes"
    );

    let decoded_metric = source.records[0]["details"]["rows"][0]
        ["independent_reference_comparison"][witness.metric_name]
        .as_f64()
        .context("decoded prepass witness metric")?;
    ensure!(
        decoded_metric.to_bits() == witness.reparsed_metric.to_bits()
            && decoded_metric.to_bits() != witness.computed_metric.to_bits(),
        "saved prepass does not retain the active parsing discrepancy"
    );

    let out = workspace.path.join("ledger");
    fixture_new_directory(&out)?;
    let ledger = fixture_begin_ledger(&out, &loaded)?;
    source.verify_saved_import(&out, policy::PREPASS)?;
    ensure!(
        ledger.pending().first()
            == Some(&json!({
                "acceptance_phase": policy::LAUNCH,
                "case_id": "authenticated-orchestration-ready"
            })),
        "complete prepass import did not advance through policy rows"
    );

    // Explicit drop order: release the writer before workspace removal.
    drop(ledger);
    drop(loaded);
    Ok(())
}

#[test]
fn fixture_prepass_import_rejects_missing_reordered_and_invalid_details() -> Result<()> {
    use crate::acceptance_policy as policy;

    let workspace = DisposableWorkspace::new()?;
    let witness = NumericalWitness::generate()?;
    let mut bundle = fixture_synthetic_bundle(
        &workspace.path.join("model"),
        &workspace.path.join("repo"),
        &witness,
    )?;
    let loaded = fixture_synthetic_loaded(&workspace.path, &mut bundle)?;
    let source_path = loaded.paths["batch_in_process_evidence"]
        .parent()
        .context("prepass evidence parent")?
        .join("accept_records.jsonl");
    let source = FixtureImportSource::read(&source_path)?;

    for mutation in 0..3 {
        let out = workspace.path.join(format!("bad-import-{mutation}"));
        fixture_new_directory(&out)?;
        let mut ledger = policy::Ledger::create(&out, &loaded)?;
        let pending = ledger.pending();
        let before = fs::read(out.join("accept_records.jsonl"))?;
        let mut records = source.records.clone();
        match mutation {
            0 => {
                records.pop();
            }
            1 => records.swap(0, 1),
            2 => records[0]["details"] = Value::Null,
            _ => unreachable!(),
        }

        ensure!(
            ledger
                .import(policy::PREPASS, &records, &sha(&source.bytes), false,)
                .is_err(),
            "invalid prepass import was accepted"
        );
        ensure!(
            ledger.pending() == pending && fs::read(out.join("accept_records.jsonl"))? == before,
            "invalid prepass import partially advanced the ledger"
        );
    }

    // The production evidence consumer must reject invalid details even
    // after the source/evidence byte commitments are made consistent.
    let mut invalid = source.records.clone();
    invalid[0]["details"]["B"] = json!(2);
    let invalid_bytes = fixture_jsonl(&invalid)?;
    fs::write(&source_path, &invalid_bytes)?;

    let evidence_path = &loaded.paths["batch_in_process_evidence"];
    let mut evidence: Value = serde_json::from_slice(&fs::read(evidence_path)?)?;
    evidence["records"]["sha256"] = json!(sha(&invalid_bytes));
    fs::write(evidence_path, serde_json::to_vec_pretty(&evidence)?)?;
    let error = policy::consume_evidence_for_test(evidence_path, &loaded.bundle)
        .err()
        .context("invalid prepass details were accepted")?;
    ensure!(
        format!("{error:#}").contains("numerical record geometry/route"),
        "prepass details failed at an unexpected boundary: {error:#}"
    );
    Ok(())
}
