//! Minimal SIGINT/SIGTERM handling for training progress.
//!
//! Ctrl+C sets an atomic flag; the training loop finishes the current step
//! (so gradients/optimizer state are consistent), saves a checkpoint and exits.
//! `--IAcceptNoAutoSave` skips installing the handler, leaving the default
//! immediate-termination behaviour.

use std::sync::atomic::{AtomicBool, Ordering};

static REQUESTED: AtomicBool = AtomicBool::new(false);

/// True once Ctrl+C/SIGTERM was received.
pub fn requested() -> bool {
    REQUESTED.load(Ordering::SeqCst)
}

/// Install the handler. Call once before training starts (non-Unix is a no-op).
pub fn install() {
    REQUESTED.store(false, Ordering::SeqCst);
    #[cfg(unix)]
    unsafe {
        install_signal(2); // SIGINT  (Ctrl+C)
        install_signal(15); // SIGTERM (kill / container stop)
    }
}

#[cfg(unix)]
extern "C" fn on_signal(_sig: i32) {
    REQUESTED.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
unsafe fn install_signal(sig: i32) {
    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
    }
    let handler: extern "C" fn(i32) = on_signal;
    let _ = signal(sig, handler as usize);
}
