//! Core types, model configuration, telemetry, and the backend-agnostic `ComputeBackend` trait.
//!
//! Invariant: ZERO ROCm/HIP, CUDA, or Vulkan symbols may appear in this crate.

pub mod arch;
pub mod backend;
pub mod config;
pub mod error;
pub mod linear;
pub mod model_spec;
pub mod telemetry;
pub mod types;

pub use arch::ModelArch;
pub use linear::{matmul_multi_rows, LinearWeight};
pub use model_spec::{
    AttnKind, FfnKind, HeadSpec, ModelSpec, NormKind, QkNormSpec, ResidualKind, RopeSpec,
};

pub use backend::{
    ComputeBackend, DeviceBuf, DeviceInfo, Event, Graph, PinnedBuf, QueueKind, Stream,
};
pub use config::{EngineConfig, Inkling2Config, KvDType, RescuePolicy, TideConfig};
pub use error::{Result, ArcFallError};
pub use telemetry::TideTelemetry;
pub use types::{DType, ExpertId, LogicalLayerId, PhysicalLayerId, SlotIndex};
