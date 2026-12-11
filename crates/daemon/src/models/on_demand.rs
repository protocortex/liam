// SPDX-License-Identifier: Apache-2.0
//! The embedder slot of the adaptive profile: the model loads on the first
//! request that needs it and unloads after it has sat idle.
//!
//! A request path calls `acquire`, which loads. A maintenance path calls
//! `try_acquire`, which never does, so consolidation cannot wake the model.

use std::ops::Deref;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Duration;

use async_trait::async_trait;
use liam_model::{Embedder, ModelError};
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use super::{EmbedderLoader, EmbedderSlot, SlotState};
use crate::memory_relief::FreedMemory;

/// How long the first request after a quiet spell waits for the model before
/// it degrades to keyword search. Below `recall_timeout_secs`, which the
/// config load enforces.
pub const FIRST_USE_LOAD_WAIT: Duration = Duration::from_secs(3);

/// How long a failed load leaves the slot dormant before another request may
/// try again, so a model that cannot fit in memory is not retried per request.
pub const LOAD_RETRY_COOLDOWN: Duration = Duration::from_secs(30);

/// Runs after each load, once the model is serving.
#[async_trait]
pub trait AfterLoad: Send + Sync + 'static {
    async fn loaded(&self);
}

/// The loaded model for the length of one call. While a guard lives the model
/// is not unloaded.
pub struct EmbedGuard {
    embedder: Arc<dyn Embedder>,
    counted: Option<Arc<OnDemand>>,
}

impl Deref for EmbedGuard {
    type Target = dyn Embedder;

    fn deref(&self) -> &Self::Target {
        &*self.embedder
    }
}

impl Drop for EmbedGuard {
    fn drop(&mut self) {
        if let Some(on_demand) = &self.counted {
            on_demand.touch();
            on_demand.in_flight.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

#[derive(Clone)]
enum LoadStatus {
    Pending,
    Done(Result<(), ModelError>),
}

enum LoadPhase {
    Idle,
    Loading(watch::Receiver<LoadStatus>),
    Cooling { until: Instant, error: ModelError },
}

/// What a request finds when it asks for a load.
enum Begun {
    AlreadyLoaded,
    Waiting(watch::Receiver<LoadStatus>),
    Refused(ModelError),
}

/// The state the adaptive slot adds to the slot's own: the loader, the idle
/// clock and the background tasks.
pub(super) struct OnDemand {
    state: Arc<RwLock<SlotState>>,
    loader: Arc<dyn EmbedderLoader>,
    idle: Duration,
    relief: Arc<dyn FreedMemory>,
    shutdown: CancellationToken,
    in_flight: AtomicUsize,
    last_used: Mutex<Instant>,
    phase: Mutex<LoadPhase>,
    after_load: OnceLock<Arc<dyn AfterLoad>>,
    loads: Mutex<Vec<JoinHandle<()>>>,
    reapers: Mutex<Vec<JoinHandle<()>>>,
}

impl OnDemand {
    fn touch(&self) {
        *self.last_used.lock().expect("idle clock lock poisoned") = Instant::now();
    }

    /// Starts a load unless one is running or just failed. The model is set
    /// under the same lock this takes, so two requests cannot both load.
    fn begin_load(self: &Arc<Self>) -> Begun {
        let mut phase = self.phase.lock().expect("load phase lock poisoned");
        if matches!(
            *self.state.read().expect("embedder slot lock poisoned"),
            SlotState::Filled(_)
        ) {
            return Begun::AlreadyLoaded;
        }
        match &*phase {
            LoadPhase::Loading(status) => return Begun::Waiting(status.clone()),
            LoadPhase::Cooling { until, error } if Instant::now() < *until => {
                return Begun::Refused(error.clone());
            }
            LoadPhase::Idle | LoadPhase::Cooling { .. } => {}
        }
        let (sender, status) = watch::channel(LoadStatus::Pending);
        *phase = LoadPhase::Loading(status.clone());
        track(&self.loads, tokio::spawn(Arc::clone(self).run_load(sender)));
        Begun::Waiting(status)
    }

    async fn run_load(self: Arc<Self>, sender: watch::Sender<LoadStatus>) {
        tracing::info!("loading the embedder on demand");
        let loader = Arc::clone(&self.loader);
        let loaded = match tokio::task::spawn_blocking(move || loader.load()).await {
            Ok(Ok(model)) => Ok(model),
            Ok(Err(error)) => Err(format!("{error:#}")),
            Err(error) => Err(error.to_string()),
        };
        let outcome = {
            let mut phase = self.phase.lock().expect("load phase lock poisoned");
            match loaded {
                Ok(model) => {
                    *self.state.write().expect("embedder slot lock poisoned") =
                        SlotState::Filled(model);
                    self.touch();
                    *phase = LoadPhase::Idle;
                    track(&self.reapers, tokio::spawn(Arc::clone(&self).reap()));
                    Ok(())
                }
                Err(reason) => {
                    tracing::warn!(%reason, "the embedder could not be loaded on demand");
                    let error =
                        ModelError::Embed(format!("the model could not be loaded: {reason}"));
                    *phase = LoadPhase::Cooling {
                        until: Instant::now() + LOAD_RETRY_COOLDOWN,
                        error: error.clone(),
                    };
                    Err(error)
                }
            }
        };
        let succeeded = outcome.is_ok();
        sender.send_replace(LoadStatus::Done(outcome));
        if succeeded {
            tracing::info!("the embedder is loaded");
            self.relief.release();
            if let Some(hook) = self.after_load.get() {
                hook.loaded().await;
            }
        }
    }

    /// Unloads the model once it has sat idle for `idle` with no call in
    /// flight, then ends: the next load starts its own reaper.
    async fn reap(self: Arc<Self>) {
        loop {
            tokio::select! {
                () = self.shutdown.cancelled() => return,
                () = tokio::time::sleep(self.until_idle()) => {}
            }
            if let Some(model) = self.take_if_idle() {
                self.unload(model).await;
                return;
            }
        }
    }

    fn until_idle(&self) -> Duration {
        if self.in_flight.load(Ordering::SeqCst) > 0 {
            return self.idle;
        }
        let last_used = *self.last_used.lock().expect("idle clock lock poisoned");
        (last_used + self.idle).saturating_duration_since(Instant::now())
    }

    /// Takes the model out of the slot when nothing is using it. The write
    /// lock excludes `try_acquire`, which counts a call under the read lock,
    /// so a call cannot slip in between this check and the swap.
    fn take_if_idle(&self) -> Option<Arc<dyn Embedder>> {
        let mut state = self.state.write().expect("embedder slot lock poisoned");
        if self.in_flight.load(Ordering::SeqCst) > 0 || !self.until_idle().is_zero() {
            return None;
        }
        match std::mem::replace(&mut *state, SlotState::Dormant) {
            SlotState::Filled(model) => Some(model),
            other => {
                *state = other;
                None
            }
        }
    }

    /// Drops the model on a blocking thread, since freeing its weights takes
    /// long enough to stall a request thread.
    async fn unload(&self, model: Arc<dyn Embedder>) {
        tracing::info!("unloading the idle embedder");
        if let Err(error) = tokio::task::spawn_blocking(move || drop(model)).await {
            tracing::warn!(%error, "the embedder drop ended abnormally");
        }
        self.relief.release();
        tracing::info!("the idle embedder is unloaded");
    }
}

/// Keeps `task` so a test can wait for it, forgetting the ones already done.
fn track(tasks: &Mutex<Vec<JoinHandle<()>>>, task: JoinHandle<()>) {
    let mut tasks = tasks.lock().expect("task list lock poisoned");
    tasks.retain(|task| !task.is_finished());
    tasks.push(task);
}

impl EmbedderSlot {
    /// A slot with no model, which a request loads and the reaper unloads
    /// after `idle` of disuse. `relief` runs after each load and each unload.
    pub fn on_demand(
        loader: Arc<dyn EmbedderLoader>,
        idle: Duration,
        relief: Arc<dyn FreedMemory>,
        shutdown: CancellationToken,
    ) -> Self {
        let state = Arc::new(RwLock::new(SlotState::Dormant));
        let on_demand = Arc::new(OnDemand {
            state: Arc::clone(&state),
            loader,
            idle,
            relief,
            shutdown,
            in_flight: AtomicUsize::new(0),
            last_used: Mutex::new(Instant::now()),
            phase: Mutex::new(LoadPhase::Idle),
            after_load: OnceLock::new(),
            loads: Mutex::default(),
            reapers: Mutex::default(),
        });
        Self {
            state,
            on_demand: Some(on_demand),
        }
    }

    /// The loaded model for one call, loading it first when the slot is
    /// dormant. Waits at most `FIRST_USE_LOAD_WAIT` for the load, which goes
    /// on in the background past that. An absent slot answers at once and
    /// never loads.
    pub async fn acquire(&self) -> Result<EmbedGuard, ModelError> {
        match self.try_acquire() {
            Err(ModelError::Dormant) => {}
            ready_or_refused => return ready_or_refused,
        }
        let Some(on_demand) = &self.on_demand else {
            return Err(ModelError::Dormant);
        };
        let mut status = match on_demand.begin_load() {
            Begun::AlreadyLoaded => return self.try_acquire(),
            Begun::Refused(error) => return Err(error),
            Begun::Waiting(status) => status,
        };
        let finished = tokio::time::timeout(
            FIRST_USE_LOAD_WAIT,
            status.wait_for(|status| !matches!(status, LoadStatus::Pending)),
        )
        .await;
        let outcome = match finished {
            Err(_) => {
                return Err(ModelError::Embed(format!(
                    "the model is still loading after {} s",
                    FIRST_USE_LOAD_WAIT.as_secs()
                )));
            }
            Ok(Err(_)) => {
                return Err(ModelError::Embed(
                    "the model load ended without a result".to_string(),
                ));
            }
            Ok(Ok(status)) => status.clone(),
        };
        match outcome {
            LoadStatus::Done(Ok(())) => self.try_acquire().map_err(|_| {
                ModelError::Embed("the model unloaded again before it could be used".to_string())
            }),
            LoadStatus::Done(Err(error)) => Err(error),
            LoadStatus::Pending => unreachable!("wait_for returned before the load finished"),
        }
    }

    /// The loaded model for one call, or why there is none. Never loads, so a
    /// maintenance path uses it and skips while the slot is dormant.
    pub fn try_acquire(&self) -> Result<EmbedGuard, ModelError> {
        let state = self.state.read().expect("embedder slot lock poisoned");
        match &*state {
            SlotState::Filled(embedder) => {
                let counted = self.on_demand.clone();
                if let Some(on_demand) = &counted {
                    on_demand.in_flight.fetch_add(1, Ordering::SeqCst);
                    on_demand.touch();
                }
                Ok(EmbedGuard {
                    embedder: Arc::clone(embedder),
                    counted,
                })
            }
            other => Err(super::unavailable(other)),
        }
    }

    /// Starts a load without waiting for it, for a request that can go on
    /// without the model. Does nothing for a slot that is not adaptive.
    pub fn wake(&self) {
        if let Some(on_demand) = &self.on_demand {
            drop(on_demand.begin_load());
        }
    }

    /// Sets what runs after each load. Only the first call takes effect.
    pub fn set_after_load(&self, hook: Arc<dyn AfterLoad>) {
        if let Some(on_demand) = &self.on_demand {
            let _ = on_demand.after_load.set(hook);
        }
    }

    /// The load tasks started so far.
    // Exists for tests to wait on the background work.
    #[doc(hidden)]
    pub fn take_loads(&self) -> Vec<JoinHandle<()>> {
        self.on_demand
            .as_ref()
            .map(|on_demand| std::mem::take(&mut *on_demand.loads.lock().expect("lock poisoned")))
            .unwrap_or_default()
    }

    /// The reaper tasks started so far. A reaper ends when it has unloaded
    /// its model.
    // Exists for tests to wait on the background work.
    #[doc(hidden)]
    pub fn take_reapers(&self) -> Vec<JoinHandle<()>> {
        self.on_demand
            .as_ref()
            .map(|on_demand| std::mem::take(&mut *on_demand.reapers.lock().expect("lock poisoned")))
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests;
