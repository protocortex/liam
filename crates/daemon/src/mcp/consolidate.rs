// SPDX-License-Identifier: Apache-2.0
//! The `consolidate` tool: one consolidation run now, instead of waiting for
//! the schedule, reported as the run's manifest.

use std::fmt::Write;

use liam_daemon::consolidation::manifest::{RunManifest, RunOutcome};

use super::reply::ToolReply;
use super::MemoryServer;
use crate::consolidation_job::RunNowError;

const NOT_AVAILABLE: &str = "this server has no consolidation job";
const BUSY: &str = "a consolidation run is already in progress";

pub(super) async fn run(server: &MemoryServer) -> ToolReply {
    if let Err(refusal) = server.require_admin("consolidate") {
        return ToolReply::failed(refusal.to_string());
    }
    let Some(job) = &server.consolidator else {
        return ToolReply::failed(format!("consolidate failed: {NOT_AVAILABLE}"));
    };
    match job.run_now().await {
        Ok(manifest) => ToolReply::ok(render(&manifest)),
        Err(RunNowError::Busy) => ToolReply::failed(format!("consolidate refused: {BUSY}")),
        Err(RunNowError::Failed(error)) => {
            ToolReply::failed(format!("consolidate failed: {error:#}"))
        }
    }
}

fn render(manifest: &RunManifest) -> String {
    let outcome = match manifest.outcome {
        Some(RunOutcome::Committed) => "committed",
        Some(RunOutcome::RolledBack) => "rolled back; the store is as it was",
        Some(RunOutcome::RestoreFailed) => "could not restore the store; it needs inspection",
        None => "ended with no outcome",
    };
    let mut text = format!("consolidation run {}: {outcome}", manifest.run_id);
    let _ = write!(
        text,
        "\nsteps completed: {}",
        manifest.completed_steps.join(", ")
    );
    text
}

#[cfg(test)]
mod tests {
    use liam_daemon::embedder_fingerprint::EmbedderFingerprint;
    use liam_store::Millis;

    use super::*;

    fn manifest(outcome: Option<RunOutcome>) -> RunManifest {
        let embedder = EmbedderFingerprint {
            provider: "mock".into(),
            model: "mock-model".into(),
            dims: 8,
            prompt_scheme: 1,
        };
        let mut manifest = RunManifest::new("run-7".into(), 1, embedder, Millis(1));
        manifest.completed_steps = vec!["dedup".into(), "tier".into()];
        manifest.outcome = outcome;
        manifest
    }

    #[test]
    fn a_run_report_names_the_run_how_it_ended_and_the_steps_it_finished() {
        // Arrange
        let cases = [
            (Some(RunOutcome::Committed), "run-7: committed"),
            (
                Some(RunOutcome::RolledBack),
                "run-7: rolled back; the store is as it was",
            ),
            (
                Some(RunOutcome::RestoreFailed),
                "run-7: could not restore the store; it needs inspection",
            ),
            (None, "run-7: ended with no outcome"),
        ];

        for (outcome, expected) in cases {
            // Act
            let text = render(&manifest(outcome));

            // Assert
            assert!(text.contains(expected), "{text}");
            assert!(text.ends_with("steps completed: dedup, tier"), "{text}");
        }
    }
}
