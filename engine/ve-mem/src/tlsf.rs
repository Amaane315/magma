const MIN_SHIFT: u32 = 6; // 64 bytes minimum block
const MIN_BLOCK: u32 = 1 << MIN_SHIFT;
const SL_BITS: u32 = 4;
const SL_COUNT: usize = 1 << SL_BITS;
const FL_COUNT: usize = 18; // Up to 8 MiB
const MAX_NODES: usize = 4096;
const NONE: u16 = u16::MAX;

#[derive(Clone, Copy)]
struct BlockNode {
    offset: u32,
    size: u32,
    prev_phys: u16,
    next_phys: u16,
    prev_free: u16,
    next_free: u16,
    is_free: bool,
    in_use: bool,
}

impl Default for BlockNode {
    fn default() -> Self {
        Self {
            offset: 0,
            size: 0,
            prev_phys: NONE,
            next_phys: NONE,
            prev_free: NONE,
            next_free: NONE,
            is_free: false,
            in_use: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TlsfHandle {
    pub node: u16,
    pub offset: u32,
    pub size: u32,
}

pub struct TlsfArena {
    storage: Box<[u8]>,
    nodes: Box<[BlockNode]>,
    free_node_stack: Vec<u16>,
    fl_bitmap: u32,
    sl_bitmap: [u32; FL_COUNT],
    heads: [[u16; SL_COUNT]; FL_COUNT],
    used_bytes: u32,
    active_allocs: u32,
}

impl TlsfArena {
    pub fn new(capacity_bytes: u32) -> Self {
        let cap = (capacity_bytes.max(MIN_BLOCK) & !(MIN_BLOCK - 1)).min(4 * 1024 * 1024);
        let storage = vec![0u8; cap as usize].into_boxed_slice();
        let mut nodes = vec![BlockNode::default(); MAX_NODES].into_boxed_slice();
        let mut free_node_stack = Vec::with_capacity(MAX_NODES);
        for i in (1..MAX_NODES).rev() {
            free_node_stack.push(i as u16);
        }

        nodes[0] = BlockNode {
            offset: 0,
            size: cap,
            prev_phys: NONE,
            next_phys: NONE,
            prev_free: NONE,
            next_free: NONE,
            is_free: true,
            in_use: true,
        };

        let mut arena = Self {
            storage,
            nodes,
            free_node_stack,
            fl_bitmap: 0,
            sl_bitmap: [0; FL_COUNT],
            heads: [[NONE; SL_COUNT]; FL_COUNT],
            used_bytes: 0,
            active_allocs: 0,
        };
        arena.insert_free(0);
        arena
    }

    #[inline(always)]
    fn mapping_insert(size: u32) -> (usize, usize) {
        let s = size.max(MIN_BLOCK);
        let fl_raw = 31 - s.leading_zeros();
        let fl = (fl_raw.saturating_sub(MIN_SHIFT) as usize).min(FL_COUNT - 1);
        let shift = fl_raw - SL_BITS;
        let sl = (((s >> shift) ^ (1 << SL_BITS)) as usize) & (SL_COUNT - 1);
        (fl, sl)
    }

    #[inline(always)]
    fn mapping_search(size: u32) -> (usize, usize) {
        let s = size.max(MIN_BLOCK);
        let fl_raw = 31 - s.leading_zeros();
        let round = (1u32 << (fl_raw - SL_BITS)) - 1;
        Self::mapping_insert(s.saturating_add(round))
    }

    #[inline(always)]
    fn insert_free(&mut self, idx: u16) {
        let size = self.nodes[idx as usize].size;
        let (fl, sl) = Self::mapping_insert(size);
        let head = self.heads[fl][sl];
        self.nodes[idx as usize].prev_free = NONE;
        self.nodes[idx as usize].next_free = head;
        self.nodes[idx as usize].is_free = true;
        if head != NONE {
            self.nodes[head as usize].prev_free = idx;
        }
        self.heads[fl][sl] = idx;
        self.fl_bitmap |= 1u32 << fl;
        self.sl_bitmap[fl] |= 1u32 << sl;
    }

    #[inline(always)]
    fn remove_free(&mut self, idx: u16) {
        let n = self.nodes[idx as usize];
        let (fl, sl) = Self::mapping_insert(n.size);
        if n.prev_free != NONE {
            self.nodes[n.prev_free as usize].next_free = n.next_free;
        } else {
            self.heads[fl][sl] = n.next_free;
        }
        if n.next_free != NONE {
            self.nodes[n.next_free as usize].prev_free = n.prev_free;
        }
        if self.heads[fl][sl] == NONE {
            self.sl_bitmap[fl] &= !(1u32 << sl);
            if self.sl_bitmap[fl] == 0 {
                self.fl_bitmap &= !(1u32 << fl);
            }
        }
        self.nodes[idx as usize].prev_free = NONE;
        self.nodes[idx as usize].next_free = NONE;
        self.nodes[idx as usize].is_free = false;
    }

    #[inline(always)]
    fn find_suitable(&self, size: u32) -> Option<u16> {
        let (mut fl, sl) = Self::mapping_search(size);
        let sl_map = self.sl_bitmap[fl] & (!0u32 << sl);
        if sl_map != 0 {
            let found_sl = sl_map.trailing_zeros() as usize;
            return Some(self.heads[fl][found_sl]);
        }
        let fl_map = self.fl_bitmap & (!0u32 << (fl + 1));
        if fl_map == 0 {
            return None;
        }
        fl = fl_map.trailing_zeros() as usize;
        let found_sl = self.sl_bitmap[fl].trailing_zeros() as usize;
        Some(self.heads[fl][found_sl])
    }

    pub fn alloc(&mut self, req_bytes: u32) -> Option<TlsfHandle> {
        let aligned = ((req_bytes.max(1) + (MIN_BLOCK - 1)) & !(MIN_BLOCK - 1)).max(MIN_BLOCK);
        let idx = self.find_suitable(aligned)?;
        self.remove_free(idx);

        let block_size = self.nodes[idx as usize].size;
        let rem = block_size - aligned;
        if rem >= MIN_BLOCK {
            if let Some(split_idx) = self.free_node_stack.pop() {
                let offset = self.nodes[idx as usize].offset;
                let old_next = self.nodes[idx as usize].next_phys;

                self.nodes[idx as usize].size = aligned;
                self.nodes[idx as usize].next_phys = split_idx;

                self.nodes[split_idx as usize] = BlockNode {
                    offset: offset + aligned,
                    size: rem,
                    prev_phys: idx,
                    next_phys: old_next,
                    prev_free: NONE,
                    next_free: NONE,
                    is_free: true,
                    in_use: true,
                };
                if old_next != NONE {
                    self.nodes[old_next as usize].prev_phys = split_idx;
                }
                self.insert_free(split_idx);
            }
        }

        let final_size = self.nodes[idx as usize].size;
        self.used_bytes += final_size;
        self.active_allocs += 1;

        Some(TlsfHandle {
            node: idx,
            offset: self.nodes[idx as usize].offset,
            size: final_size,
        })
    }

    pub fn free(&mut self, handle: TlsfHandle) {
        let mut idx = handle.node;
        if (idx as usize) >= MAX_NODES || !self.nodes[idx as usize].in_use || self.nodes[idx as usize].is_free {
            return;
        }
        self.used_bytes = self.used_bytes.saturating_sub(self.nodes[idx as usize].size);
        self.active_allocs = self.active_allocs.saturating_sub(1);

        // Coalesce with previous physical block
        let prev = self.nodes[idx as usize].prev_phys;
        if prev != NONE && self.nodes[prev as usize].is_free {
            self.remove_free(prev);
            let cur_size = self.nodes[idx as usize].size;
            let cur_next = self.nodes[idx as usize].next_phys;
            self.nodes[prev as usize].size += cur_size;
            self.nodes[prev as usize].next_phys = cur_next;
            if cur_next != NONE {
                self.nodes[cur_next as usize].prev_phys = prev;
            }
            self.nodes[idx as usize].in_use = false;
            self.free_node_stack.push(idx);
            idx = prev;
        }

        // Coalesce with next physical block
        let next = self.nodes[idx as usize].next_phys;
        if next != NONE && self.nodes[next as usize].is_free {
            self.remove_free(next);
            let next_size = self.nodes[next as usize].size;
            let next_next = self.nodes[next as usize].next_phys;
            self.nodes[idx as usize].size += next_size;
            self.nodes[idx as usize].next_phys = next_next;
            if next_next != NONE {
                self.nodes[next_next as usize].prev_phys = idx;
            }
            self.nodes[next as usize].in_use = false;
            self.free_node_stack.push(next);
        }

        self.insert_free(idx);
    }

    pub fn slice_mut(&mut self, h: TlsfHandle) -> &mut [u8] {
        let start = h.offset as usize;
        let end = start + h.size as usize;
        &mut self.storage[start..end]
    }

    pub fn used_bytes(&self) -> u32 {
        self.used_bytes
    }

    pub fn active_allocs(&self) -> u32 {
        self.active_allocs
    }

    pub fn capacity_bytes(&self) -> u32 {
        self.storage.len() as u32
    }
}
