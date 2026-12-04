use super::node::Node;

#[derive(Copy, Clone, Default)]
struct Entry {
    key: u64,
    q: f32,
    d: u16,
    visits: u16,
}

pub struct TranspositionTable {
    entries: Vec<Entry>,
}

impl TranspositionTable {
    pub fn new(size_bytes: usize) -> Self {
        assert!(size_bytes >= size_of::<Entry>());
        Self {
            entries: vec![Entry::default(); size_bytes / size_of::<Entry>()],
        }
    }

    pub fn resize(&mut self, size_bytes: usize) {
        self.entries = Vec::new();
        *self = Self::new(size_bytes);
    }

    pub fn clear(&mut self) {
        self.entries.fill(Entry::default());
    }

    #[must_use]
    pub fn probe(&self, key: u64) -> Option<(f32, f32)> {
        let entry = &self.entries[self.calc_index(key)];
        (entry.visits != 0 && entry.key == key).then(|| (entry.q, entry.d as f32 / u16::MAX as f32))
    }

    pub fn store(&mut self, key: u64, node: &Node) {
        let idx = self.calc_index(key);
        let entry = &mut self.entries[idx];
        if entry.key != key || node.visits >= u32::from(entry.visits) {
            *entry = Entry {
                key,
                q: node.q(),
                d: (node.d() * u16::MAX as f32).round() as u16,
                visits: node.visits.min(u16::MAX as u32) as u16,
            };
        }
    }

    fn calc_index(&self, key: u64) -> usize {
        ((key as u128 * self.entries.len() as u128) >> 64) as usize
    }
}
