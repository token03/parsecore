pub struct Random {
    state: [u32; 4],
    bits: u32,
    bits_left: u32,
}

impl Random {
    pub fn new(seed: u32) -> Self {
        Self {
            state: [seed, 842_502_087, 3_579_807_591, 273_326_509],
            bits: 0,
            bits_left: 0,
        }
    }

    pub fn next(&mut self) -> u32 {
        let [x, y, z, w] = self.state;
        let t = x ^ (x << 11);
        let next = w ^ (w >> 19) ^ t ^ (t >> 8);
        self.state = [y, z, w, next];
        next
    }

    pub fn next_bool(&mut self) -> bool {
        if self.bits_left == 0 {
            self.bits = self.next();
            self.bits_left = u32::BITS;
        }
        let bit = self.bits & 1 == 1;
        self.bits >>= 1;
        self.bits_left -= 1;
        bit
    }

    pub fn next_below(&mut self, limit: f64) -> i32 {
        let fraction = f64::from(self.next() & i32::MAX as u32) / (f64::from(i32::MAX) + 1.0);
        (fraction * limit) as i32
    }
}
