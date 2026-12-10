//! CRC-32 (IEEE, reflected, polynomial 0xEDB88320) used by the wire protocol,
//! the dataset format and the checkpoint format.  Implemented from scratch so
//! that a corrupt frame / file is rejected *before* it can poison the model.

use std::sync::OnceLock;

fn table() -> &'static [u32; 256] {
    static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
            *slot = c;
        }
        t
    })
}

/// Continue a CRC computation.  Start with `crc == 0`.
pub fn crc32_update(crc: u32, bytes: &[u8]) -> u32 {
    let table = table();
    let mut c = crc ^ 0xFFFF_FFFF;
    for &b in bytes {
        c = table[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

pub fn crc32(bytes: &[u8]) -> u32 {
    crc32_update(0, bytes)
}

/// CRC of a little-endian f32 slice (digest of model weights).
pub fn crc_f32s(values: &[f32]) -> u32 {
    let mut crc = 0u32;
    for &v in values {
        crc = crc32_update(crc, &v.to_le_bytes());
    }
    crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_vector() {
        // The classic CRC-32 check value.
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn incremental_matches_whole() {
        let data = b"distributed training over a custom protocol";
        let a = crc32(data);
        let b = crc32_update(crc32_update(0, &data[..10]), &data[10..]);
        assert_eq!(a, b);
    }
}
