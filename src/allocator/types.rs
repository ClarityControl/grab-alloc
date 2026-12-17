//! types.rs
//! 
//! This module defines and implements the internal types
//! used by this allocator.

use core::ops::BitOrAssign;

/// The order of an allocation.
/// 
/// Numerically, order ranges from 0-9, where order 0 represents an
/// allocation of size 4 KiB, order 1 represents 8 KiB, all the way
/// to order 9 representing 2 MiB.
/// 
/// Internally, the order is represented as a `u8`. `Order` effectively
/// encodes the number of contiguous frames of a numeric order into the `u8`,
/// minus one.
/// For example:
/// - Order 0 has 1 frame, and is thus translated into `Order(0)`.
/// - Order 1 has 2 frames, and is thus translated into `Order(1)`.
/// - Order 2 has 4 frames, and is thus translated into `Order(3)`.
/// 
/// This continues till order 6, which is translated into `Order(63)`,
/// or `0b11_1111`
/// 
/// Internally, the order is represented as a `u8`. Each bit in the `u8`
/// represents availability of the order at that bit. So, bit 0 represents
/// availability of order 0, bit 1 represents availability of order 1, and so on.
/// 
/// This continues naturally till bit 6. However, bit 7 represents availability of
/// order 9. This representation was chosen because allocations of order 7 and 8
/// are considered extremely rare, besides, there is no natural way to fit 10 bits
/// in a single word without wasting bits and slowing down searches.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Order(u8);


/// The ID of an allocation.
/// 
/// `AllocationID` is divided into three parts that together give the full
/// information about an allocation.
/// 
/// - Bits 0-8 identify the frame ID in a region from which the allocation starts.
/// - Bits 9-16 identify the order of the allocation.
/// - Bits greater than 16 identify the [region](crate::allocator::region::Region2Mb)
///   that the allocation originates from.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct AllocationId(usize);

impl Order {
    /// Translate a numeric order to [`Order`]. Note that the numeric
    /// order must be between 0-9.
    #[inline(always)]
    pub fn translate(order: usize) -> Self {
        Self(((1u64 << (order + 1).min(8)) - 1) as u8)
    }

    /// Get the order as raw bits.
    #[inline(always)]
    pub fn raw(&self) -> u8 { self.0 }

    /// Get the order as a number. Note that this will either return
    /// a number between 0-6 or 9, in accordance with the internal
    /// representation of order.
    #[inline(always)]
    pub fn as_num(&self) -> usize {
        if self.0 == 0xFF { return 9; }
        (self.0.trailing_ones() as usize).saturating_sub(1)
    }

    /// Set the order to `val`.
    #[inline(always)]
    pub fn set_bits(&mut self, val: u8) { self.0 = val; }
}

impl From<u8> for Order {
    fn from(value: u8) -> Self {
        Order(value)
    }
}

impl PartialEq for Order {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl PartialEq<usize> for Order {
    fn eq(&self, other: &usize) -> bool {
        self.as_num() == *other
    }
}

impl PartialOrd for Order {
    fn ge(&self, other: &Self) -> bool {
        self.0 >= other.0
    }

    fn gt(&self, other: &Self) -> bool {
        self.0 > other.0
    }

    fn le(&self, other: &Self) -> bool {
        self.0 <= other.0
    }

    fn lt(&self, other: &Self) -> bool {
        self.0 < other.0
    }

    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        self.0.partial_cmp(&other.0)
    }
}
impl PartialOrd<usize> for Order {
    fn ge(&self, other: &usize) -> bool {
        self.as_num() >= *other
    }

    fn gt(&self, other: &usize) -> bool {
        self.as_num() > *other
    }

    fn le(&self, other: &usize) -> bool {
        self.as_num() <= *other
    }

    fn lt(&self, other: &usize) -> bool {
        self.as_num() < *other
    }

    fn partial_cmp(&self, other: &usize) -> Option<core::cmp::Ordering> {
        self.as_num().partial_cmp(other)
    }
}

impl BitOrAssign for Order {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

const FRAME_IDX_SIZE: usize = 9;
const ORDER_SIZE: usize = 8;

impl AllocationId {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        AllocationId(0)
    }

    #[inline(always)]
    pub fn encode(
        frame_idx: usize,
        region_idx: usize,
        order: Order,
    ) -> Self {
        let idx = (frame_idx) 
            | ((order.raw() as usize) << FRAME_IDX_SIZE)
            | (region_idx << (ORDER_SIZE + FRAME_IDX_SIZE));
        Self(idx)
    }

    #[inline(always)]
    pub fn set_frame_id(&mut self, frame_idx: usize) { self.0 |= frame_idx; }
    #[inline(always)]
    pub fn get_frame_id(&self) -> usize { self.0 & 0x1FF }

    #[inline(always)]
    pub fn set_order(&mut self, order: Order) { self.0 |= (order.raw() as usize) << FRAME_IDX_SIZE; }
    #[inline(always)]
    pub fn get_order(&self) -> Order { 
        let order = (self.0 >> FRAME_IDX_SIZE) & 0xFF;
        Order::from(order as u8)
    }

    #[inline(always)]
    pub fn set_region_id(&mut self, region_idx: usize) {
        self.0 |= region_idx << (FRAME_IDX_SIZE + ORDER_SIZE);
    }

    #[inline(always)]
    pub fn get_region_idx(&self) -> usize {
        self.0 >> (FRAME_IDX_SIZE + ORDER_SIZE)
    }
}

impl From<usize> for AllocationId {
    fn from(value: usize) -> Self {
        Self(value)
    }
}