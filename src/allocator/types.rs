use std::ops::BitOrAssign;

#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Order(u8);

#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct AllocationId(usize);

impl Order {
    #[inline(always)]
    pub fn translate(order: usize) -> Self {
        Self((1 << order.min(7)) as u8 - 1)
    }

    #[inline(always)]
    pub fn raw(&self) -> u8 { self.0 }

    #[inline(always)]
    pub fn as_num(&self) -> usize {
        if self.0 == 0xFF { return 9; }
        self.0.trailing_ones() as usize
    }

    #[inline(always)]
    pub fn set_bits(&mut self, val: u8) { self.0 = val; }
    pub fn set_numeric(&mut self, val: u8) { self.0 = (1 << val) - 1; }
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

    // fn ne(&self, other: &Self) -> bool {
    //     self.0 != other.0
    // }
}
impl PartialEq<usize> for Order {
    fn eq(&self, other: &usize) -> bool {
        self.as_num() == *other
    }

    // fn ne(&self, other: &usize) -> bool {
    //     self.as_num() != *other
    // }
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

    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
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

    fn partial_cmp(&self, other: &usize) -> Option<std::cmp::Ordering> {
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
    pub fn set_order(&mut self, order: Order) { self.0 |= (order.raw() as usize) << 9; }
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