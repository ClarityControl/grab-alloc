#![no_std]

#[cfg(not(target_arch = "x86_64"))]
compile_error!("Platforms other than x86_64 are not supported!");

pub mod core {
    pub mod allocator;
    pub(crate) mod region;
    pub mod types;
}

pub use crate::core::allocator::{
    GrabAlloc,
    GrabConfig,
    GrabMetadata,
    Handle,
    PaddedAtomicU64,
};

pub use crate::core::region::{
    Region2Mb,
};

pub use crate::core::types::{
    Order,
    AllocationId
};