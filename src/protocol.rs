//! Wire protocol shared by master and workers.
//!
//! Frame layout (little endian, 20 bytes of framing + payload):
//!
//! ```text
//! offset  size  field
//! 0       4     magic  b"MFCP"
//! 4       2     protocol version (u16, currently 1)
//! 6       2     message type (u16)
//! 8       4     flags (u32, reserved, must be 0)
//! 12      4     payload length (u32)
//! 16      4     CRC-32 over header[0..16] ++ payload
//! 20      N     payload
//! ```
//!
//! Every multi-byte field is little endian.  Strings are `u32 len ++ UTF-8`,
//! arrays are `u32 count ++ elements`.  All lengths are validated against the
//! remaining payload before any allocation, so a malicious/corrupt frame can
//! not trigger a giant allocation.
//!
//! Messages are stateless from the worker's point of view: a `Work` message
//! carries the full weights, the sample shard and a `weights_version`.  A
//! `Grad` answers exactly one `work_id`.  The master can therefore drop a
//! worker at any moment without corrupting the model: an unanswered shard is
//! recomputed locally or simply excluded from that round.

use std::io::{self, Read, Write};

use crate::crc::{crc32_update, crc_f32s};
use crate::error::Error;

pub const MAGIC: [u8; 4] = *b"MFCP";
pub const PROTO_VERSION: u16 = 2;
/// 64 MiB payload cap.  A sample shard of e.g. 4096 x 784 f32 is ~12 MiB, so
/// this is comfortably above normal batches while still bounding memory.
pub const MAX_PAYLOAD: usize = 64 * 1024 * 1024;
pub const MAX_STRING: usize = 1024;
const HEADER_LEN: usize = 16;
const CRC_LEN: usize = 4;

pub const T_HELLO: u16 = 1;
pub const T_WELCOME: u16 = 2;
pub const T_REJECT: u16 = 3;
pub const T_WORK: u16 = 4;
pub const T_GRAD: u16 = 5;
pub const T_PING: u16 = 6;
pub const T_PONG: u16 = 7;
pub const T_BYE: u16 = 8;
pub const T_SHUTDOWN: u16 = 9;
pub const T_ERROR: u16 = 10;
pub const T_GRAD_Q: u16 = 11;
pub const T_WORK_Q: u16 = 12;
pub const T_WORK_IDX: u16 = 13;

#[derive(Clone, Debug)]
pub enum Msg {
    /// Worker -> master, first frame.
    Hello {
        proto: u16,
        worker: String,
        lanes: u16,
        token: String,
        version: String,
    },
    /// Master -> worker, handshake accepted.
    Welcome {
        worker_key: u64,
        master: String,
        round_samples: u32,
        peers: u32,
    },
    /// Master -> worker, handshake refused (code 1 = version, 2 = token, 3 = busy).
    Reject {
        code: u16,
        msg: String,
    },
    /// Master -> worker: compute gradients for `count` samples.
    Work {
        round: u64,
        work_id: u64,
        weights_version: u32,
        digest: u32,
        sizes: Vec<u32>,
        weights: Vec<f32>,
        count: u32,
        feat_dim: u32,
        target_dim: u32,
        /// `count * (feat_dim + target_dim)` f32, row-major per sample:
        /// features then targets.
        samples: Vec<f32>,
    },
    /// Worker -> master: gradient sum (not yet divided by count).
    Grad {
        round: u64,
        work_id: u64,
        weights_version: u32,
        count: u32,
        loss_sum: f64,
        grads: Vec<f32>,
    },
    /// Full weights plus dataset indices; the worker packs samples from its
    /// local copy of the dataset (shared file / network filesystem).
    WorkIdx {
        round: u64,
        work_id: u64,
        weights_version: u32,
        digest: u32,
        sizes: Vec<u32>,
        weights: Vec<f32>,
        scale: f32,
        delta: Vec<i8>,
        indices: Vec<u32>,
    },
    /// Quantized weight delta (int8, one global scale), applied to the
    /// worker's persistent copy of the weights.
    WorkQ {
        round: u64,
        work_id: u64,
        weights_version: u32,
        sizes: Vec<u32>,
        scale: f32,
        delta: Vec<i8>,
        count: u32,
        feat_dim: u32,
        target_dim: u32,
        samples: Vec<f32>,
    },
    /// Quantized gradient sum (int8, one global scale).
    GradQ {
        round: u64,
        work_id: u64,
        weights_version: u32,
        count: u32,
        loss_sum: f64,
        scale: f32,
        grads: Vec<i8>,
    },
    Ping {
        nonce: u64,
    },
    Pong {
        nonce: u64,
    },
    Bye {
        reason: String,
    },
    Shutdown,
    Error {
        code: u16,
        msg: String,
    },
}

impl Msg {
    pub fn type_id(&self) -> u16 {
        match self {
            Msg::Hello { .. } => T_HELLO,
            Msg::Welcome { .. } => T_WELCOME,
            Msg::Reject { .. } => T_REJECT,
            Msg::Work { .. } => T_WORK,
            Msg::Grad { .. } => T_GRAD,
            Msg::GradQ { .. } => T_GRAD_Q,
            Msg::WorkQ { .. } => T_WORK_Q,
            Msg::WorkIdx { .. } => T_WORK_IDX,
            Msg::Ping { .. } => T_PING,
            Msg::Pong { .. } => T_PONG,
            Msg::Bye { .. } => T_BYE,
            Msg::Shutdown => T_SHUTDOWN,
            Msg::Error { .. } => T_ERROR,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Msg::Hello { .. } => "Hello",
            Msg::Welcome { .. } => "Welcome",
            Msg::Reject { .. } => "Reject",
            Msg::Work { .. } => "Work",
            Msg::Grad { .. } => "Grad",
            Msg::GradQ { .. } => "GradQ",
            Msg::WorkQ { .. } => "WorkQ",
            Msg::WorkIdx { .. } => "WorkIdx",
            Msg::Ping { .. } => "Ping",
            Msg::Pong { .. } => "Pong",
            Msg::Bye { .. } => "Bye",
            Msg::Shutdown => "Shutdown",
            Msg::Error { .. } => "Error",
        }
    }
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub enum FrameError {
    Io(io::Error),
    Protocol(String),
}

impl FrameError {
    pub fn is_timeout(&self) -> bool {
        match self {
            FrameError::Io(e) => matches!(
                e.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
            ),
            _ => false,
        }
    }
}

impl std::fmt::Display for FrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FrameError::Io(e) => write!(f, "io {}: {e}", e.kind()),
            FrameError::Protocol(s) => write!(f, "protocol: {s}"),
        }
    }
}

impl From<io::Error> for FrameError {
    fn from(e: io::Error) -> Self {
        FrameError::Io(e)
    }
}

impl From<FrameError> for Error {
    fn from(e: FrameError) -> Self {
        Error(format!("{e}"))
    }
}

// ---------------------------------------------------------------------------
// Framing
// ---------------------------------------------------------------------------

pub fn write_frame<W: Write>(w: &mut W, msg: &Msg) -> std::result::Result<(), FrameError> {
    let payload = encode(msg);
    if payload.len() > MAX_PAYLOAD {
        return Err(FrameError::Protocol(format!(
            "payload {} exceeds cap {}",
            payload.len(),
            MAX_PAYLOAD
        )));
    }
    let mut header = [0u8; HEADER_LEN];
    header[0..4].copy_from_slice(&MAGIC);
    header[4..6].copy_from_slice(&PROTO_VERSION.to_le_bytes());
    header[6..8].copy_from_slice(&msg.type_id().to_le_bytes());
    header[8..12].copy_from_slice(&0u32.to_le_bytes());
    header[12..16].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    let mut crc = crc32_update(0, &header);
    crc = crc32_update(crc, &payload);
    w.write_all(&header)?;
    w.write_all(&crc.to_le_bytes())?;
    w.write_all(&payload)?;
    w.flush()?;
    Ok(())
}

#[cfg(test)]
pub fn read_frame<R: Read>(r: &mut R) -> std::result::Result<Msg, FrameError> {
    FrameReader::new(r).read_msg()
}

/// Buffered frame reader.  Crucially, it keeps a partial frame across a
/// `WouldBlock`/`TimedOut` read, so a socket read timeout never desynchronises
/// the stream (the old stateless `read_exact` approach would lose bytes).
pub struct FrameReader<R: Read> {
    inner: R,
    buf: Vec<u8>,
}

impl<R: Read> FrameReader<R> {
    pub fn new(inner: R) -> Self {
        FrameReader {
            inner,
            buf: Vec::with_capacity(8 * 1024),
        }
    }

    pub fn get_ref(&self) -> &R {
        &self.inner
    }

    pub fn read_msg(&mut self) -> std::result::Result<Msg, FrameError> {
        loop {
            if let Some(total) = frame_len(&self.buf)? {
                if self.buf.len() >= total {
                    let msg = parse_complete(&self.buf[..total])?;
                    self.buf.drain(..total);
                    return Ok(msg);
                }
            }
            let mut chunk = [0u8; 8192];
            match self.inner.read(&mut chunk) {
                Ok(0) => {
                    return Err(FrameError::Io(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "peer closed the connection",
                    )))
                }
                Ok(n) => self.buf.extend_from_slice(&chunk[..n]),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(FrameError::Io(e)),
            }
        }
    }
}

/// Return the total frame length once the 16-byte header is available, while
/// validating magic/version/flags and the payload cap.
fn frame_len(buf: &[u8]) -> std::result::Result<Option<usize>, FrameError> {
    if buf.len() < HEADER_LEN {
        return Ok(None);
    }
    if buf[0..4] != MAGIC {
        return Err(FrameError::Protocol(
            "bad magic (not a microforge peer)".into(),
        ));
    }
    let version = u16::from_le_bytes([buf[4], buf[5]]);
    if version != PROTO_VERSION {
        return Err(FrameError::Protocol(format!(
            "protocol version {version} != {PROTO_VERSION}"
        )));
    }
    let flags = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
    if flags != 0 {
        return Err(FrameError::Protocol(format!(
            "unsupported flags {flags:#x}"
        )));
    }
    let len = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]) as usize;
    if len > MAX_PAYLOAD {
        return Err(FrameError::Protocol(format!(
            "payload {len} exceeds cap {MAX_PAYLOAD}"
        )));
    }
    Ok(Some(HEADER_LEN + CRC_LEN + len))
}

fn parse_complete(frame: &[u8]) -> std::result::Result<Msg, FrameError> {
    debug_assert!(frame.len() >= HEADER_LEN + CRC_LEN);
    let type_id = u16::from_le_bytes([frame[6], frame[7]]);
    let len = u32::from_le_bytes([frame[12], frame[13], frame[14], frame[15]]) as usize;
    if frame.len() != HEADER_LEN + CRC_LEN + len {
        return Err(FrameError::Protocol("frame length mismatch".into()));
    }
    let want_crc = u32::from_le_bytes([frame[16], frame[17], frame[18], frame[19]]);
    let mut crc = crc32_update(0, &frame[..HEADER_LEN]);
    crc = crc32_update(crc, &frame[HEADER_LEN + CRC_LEN..]);
    if crc != want_crc {
        return Err(FrameError::Protocol(format!(
            "crc mismatch (got {want_crc:#010x}, want {crc:#010x})"
        )));
    }
    decode(type_id, &frame[HEADER_LEN + CRC_LEN..]).map_err(FrameError::Protocol)
}

// ---------------------------------------------------------------------------
// Payload encoding
// ---------------------------------------------------------------------------

struct Enc {
    buf: Vec<u8>,
}

impl Enc {
    fn new() -> Self {
        Enc {
            buf: Vec::with_capacity(256),
        }
    }
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn str(&mut self, s: &str) {
        let b = s.as_bytes();
        let n = b.len().min(MAX_STRING);
        self.u32(n as u32);
        self.buf.extend_from_slice(&b[..n]);
    }
    fn u32s(&mut self, v: &[u32]) {
        self.u32(v.len() as u32);
        for &x in v {
            self.u32(x);
        }
    }
    fn i8s(&mut self, v: &[i8]) {
        self.u32(v.len() as u32);
        self.buf.extend(v.iter().map(|&x| x as u8));
    }

    fn f32s(&mut self, v: &[f32]) {
        self.u32(v.len() as u32);
        for &x in v {
            self.f32(x);
        }
    }
    fn finish(self) -> Vec<u8> {
        self.buf
    }
}

struct Dec<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Dec<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Dec { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> std::result::Result<&'a [u8], String> {
        if self.buf.len() - self.pos < n {
            return Err(format!(
                "truncated payload at {} (need {n}, have {})",
                self.pos,
                self.buf.len() - self.pos
            ));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u16(&mut self) -> std::result::Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> std::result::Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> std::result::Result<u64, String> {
        let b = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }
    fn f32(&mut self) -> std::result::Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> std::result::Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn str(&mut self) -> std::result::Result<String, String> {
        let n = self.u32()? as usize;
        if n > MAX_STRING {
            return Err(format!("string length {n} too large"));
        }
        let b = self.take(n)?;
        String::from_utf8(b.to_vec()).map_err(|_| "string is not valid UTF-8".to_string())
    }
    fn u32s(&mut self) -> std::result::Result<Vec<u32>, String> {
        let n = self.u32()? as usize;
        // Each element is 4 bytes; reject before allocating.
        if n > (self.buf.len() - self.pos) / 4 {
            return Err(format!("u32 array length {n} exceeds payload"));
        }
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(self.u32()?);
        }
        Ok(v)
    }
    fn i8s(&mut self) -> std::result::Result<Vec<i8>, String> {
        let n = self.u32()? as usize;
        let b = self.take(n)?;
        Ok(b.iter().map(|&x| x as i8).collect())
    }

    fn f32s(&mut self) -> std::result::Result<Vec<f32>, String> {
        let n = self.u32()? as usize;
        if n > (self.buf.len() - self.pos) / 4 {
            return Err(format!("f32 array length {n} exceeds payload"));
        }
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(self.f32()?);
        }
        Ok(v)
    }
    fn end(&self) -> std::result::Result<(), String> {
        if self.pos != self.buf.len() {
            return Err(format!(
                "trailing payload bytes: {} of {} unconsumed",
                self.buf.len() - self.pos,
                self.buf.len()
            ));
        }
        Ok(())
    }
}

fn encode(msg: &Msg) -> Vec<u8> {
    let mut e = Enc::new();
    match msg {
        Msg::Hello {
            proto,
            worker,
            lanes,
            token,
            version,
        } => {
            e.u16(*proto);
            e.str(worker);
            e.u16(*lanes);
            e.str(token);
            e.str(version);
        }
        Msg::Welcome {
            worker_key,
            master,
            round_samples,
            peers,
        } => {
            e.u64(*worker_key);
            e.str(master);
            e.u32(*round_samples);
            e.u32(*peers);
        }
        Msg::Reject { code, msg } => {
            e.u16(*code);
            e.str(msg);
        }
        Msg::Work {
            round,
            work_id,
            weights_version,
            digest,
            sizes,
            weights,
            count,
            feat_dim,
            target_dim,
            samples,
        } => {
            e.u64(*round);
            e.u64(*work_id);
            e.u32(*weights_version);
            e.u32(*digest);
            e.u32s(sizes);
            e.f32s(weights);
            e.u32(*count);
            e.u32(*feat_dim);
            e.u32(*target_dim);
            e.f32s(samples);
        }
        Msg::Grad {
            round,
            work_id,
            weights_version,
            count,
            loss_sum,
            grads,
        } => {
            e.u64(*round);
            e.u64(*work_id);
            e.u32(*weights_version);
            e.u32(*count);
            e.f64(*loss_sum);
            e.f32s(grads);
        }
        Msg::WorkIdx {
            round,
            work_id,
            weights_version,
            digest,
            sizes,
            weights,
            scale,
            delta,
            indices,
        } => {
            e.u64(*round);
            e.u64(*work_id);
            e.u32(*weights_version);
            e.u32(*digest);
            e.u32s(sizes);
            e.f32s(weights);
            e.f32(*scale);
            e.i8s(delta);
            e.u32s(indices);
        }
        Msg::WorkQ {
            round,
            work_id,
            weights_version,
            sizes,
            scale,
            delta,
            count,
            feat_dim,
            target_dim,
            samples,
        } => {
            e.u64(*round);
            e.u64(*work_id);
            e.u32(*weights_version);
            e.u32s(sizes);
            e.f32(*scale);
            e.i8s(delta);
            e.u32(*count);
            e.u32(*feat_dim);
            e.u32(*target_dim);
            e.f32s(samples);
        }
        Msg::GradQ {
            round,
            work_id,
            weights_version,
            count,
            loss_sum,
            scale,
            grads,
        } => {
            e.u64(*round);
            e.u64(*work_id);
            e.u32(*weights_version);
            e.u32(*count);
            e.f64(*loss_sum);
            e.f32(*scale);
            e.i8s(grads);
        }
        Msg::Ping { nonce } => e.u64(*nonce),
        Msg::Pong { nonce } => e.u64(*nonce),
        Msg::Bye { reason } => e.str(reason),
        Msg::Shutdown => {}
        Msg::Error { code, msg } => {
            e.u16(*code);
            e.str(msg);
        }
    }
    e.finish()
}

fn decode(type_id: u16, buf: &[u8]) -> std::result::Result<Msg, String> {
    let mut d = Dec::new(buf);
    let msg = match type_id {
        T_HELLO => Msg::Hello {
            proto: d.u16()?,
            worker: d.str()?,
            lanes: d.u16()?,
            token: d.str()?,
            version: d.str()?,
        },
        T_WELCOME => Msg::Welcome {
            worker_key: d.u64()?,
            master: d.str()?,
            round_samples: d.u32()?,
            peers: d.u32()?,
        },
        T_REJECT => Msg::Reject {
            code: d.u16()?,
            msg: d.str()?,
        },
        T_WORK => Msg::Work {
            round: d.u64()?,
            work_id: d.u64()?,
            weights_version: d.u32()?,
            digest: d.u32()?,
            sizes: d.u32s()?,
            weights: d.f32s()?,
            count: d.u32()?,
            feat_dim: d.u32()?,
            target_dim: d.u32()?,
            samples: d.f32s()?,
        },
        T_GRAD => Msg::Grad {
            round: d.u64()?,
            work_id: d.u64()?,
            weights_version: d.u32()?,
            count: d.u32()?,
            loss_sum: d.f64()?,
            grads: d.f32s()?,
        },
        T_WORK_IDX => Msg::WorkIdx {
            round: d.u64()?,
            work_id: d.u64()?,
            weights_version: d.u32()?,
            digest: d.u32()?,
            sizes: d.u32s()?,
            weights: d.f32s()?,
            scale: d.f32()?,
            delta: d.i8s()?,
            indices: d.u32s()?,
        },
        T_WORK_Q => Msg::WorkQ {
            round: d.u64()?,
            work_id: d.u64()?,
            weights_version: d.u32()?,
            sizes: d.u32s()?,
            scale: d.f32()?,
            delta: d.i8s()?,
            count: d.u32()?,
            feat_dim: d.u32()?,
            target_dim: d.u32()?,
            samples: d.f32s()?,
        },
        T_GRAD_Q => Msg::GradQ {
            round: d.u64()?,
            work_id: d.u64()?,
            weights_version: d.u32()?,
            count: d.u32()?,
            loss_sum: d.f64()?,
            scale: d.f32()?,
            grads: d.i8s()?,
        },
        T_PING => Msg::Ping { nonce: d.u64()? },
        T_PONG => Msg::Pong { nonce: d.u64()? },
        T_BYE => Msg::Bye { reason: d.str()? },
        T_SHUTDOWN => Msg::Shutdown,
        T_ERROR => Msg::Error {
            code: d.u16()?,
            msg: d.str()?,
        },
        other => return Err(format!("unknown message type {other}")),
    };
    d.end()?;
    Ok(msg)
}

/// Quantize a gradient vector to int8 with one global symmetric scale.
pub fn quantize_grads(grads: &[f32]) -> (Vec<i8>, f32) {
    let mut max = 0.0f32;
    for &g in grads {
        let a = g.abs();
        if a > max {
            max = a;
        }
    }
    if !max.is_finite() || max == 0.0 {
        return (vec![0i8; grads.len()], 0.0);
    }
    let scale = max / 127.0;
    let inv = 1.0 / scale;
    let q = grads
        .iter()
        .map(|&g| (g * inv).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (q, scale)
}

pub fn dequantize_grads(q: &[i8], scale: f32) -> Vec<f32> {
    q.iter().map(|&x| x as f32 * scale).collect()
}

/// Quantize a dense weight delta to int8 with one global scale.
pub fn quantize_delta(delta: &[f32]) -> (Vec<i8>, f32) {
    quantize_grads(delta)
}

/// Convenience for tests and logging: CRC digest of a weight vector.
pub fn weights_digest(weights: &[f32]) -> u32 {
    crc_f32s(weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn roundtrip(msg: Msg) {
        let mut buf = Vec::new();
        write_frame(&mut buf, &msg).expect("encode");
        let got = read_frame(&mut Cursor::new(buf)).expect("decode");
        // Msg has no PartialEq; compare debug representation as a structural check.
        assert_eq!(format!("{msg:?}"), format!("{got:?}"));
    }

    #[test]
    fn all_messages_roundtrip() {
        roundtrip(Msg::Hello {
            proto: PROTO_VERSION,
            worker: "node-a".into(),
            lanes: 8,
            token: "s3cret".into(),
            version: "1.0.0".into(),
        });
        roundtrip(Msg::Welcome {
            worker_key: 7,
            master: "10.0.0.1:7878".into(),
            round_samples: 64,
            peers: 3,
        });
        roundtrip(Msg::Reject {
            code: 2,
            msg: "bad token".into(),
        });
        roundtrip(Msg::Work {
            round: 12,
            work_id: 99,
            weights_version: 5,
            digest: 0xDEAD_BEEF,
            sizes: vec![4, 8, 3],
            weights: vec![0.5, -0.25, 1.0, f32::MIN, f32::MAX],
            count: 2,
            feat_dim: 2,
            target_dim: 1,
            samples: vec![0.0, 1.0, -1.0, 1.0, 0.0, 1.0],
        });
        roundtrip(Msg::Grad {
            round: 12,
            work_id: 99,
            weights_version: 5,
            count: 2,
            loss_sum: 0.125,
            grads: vec![1.0, 2.0, 3.0],
        });
        roundtrip(Msg::WorkQ {
            round: 12,
            work_id: 100,
            weights_version: 6,
            sizes: vec![4, 8, 3],
            scale: 0.25,
            delta: vec![1, -2, 3, 127, -127],
            count: 2,
            feat_dim: 2,
            target_dim: 1,
            samples: vec![0.0, 1.0, -1.0, 1.0, 0.0, 1.0],
        });
        roundtrip(Msg::GradQ {
            round: 12,
            work_id: 99,
            weights_version: 6,
            count: 2,
            loss_sum: 0.125,
            scale: 0.5,
            grads: vec![1, -2, 3],
        });
        roundtrip(Msg::WorkIdx {
            round: 13,
            work_id: 101,
            weights_version: 7,
            digest: 0x1234_5678,
            sizes: vec![4, 8, 3],
            weights: vec![0.5, -0.25, 1.0],
            scale: 0.125,
            delta: vec![1, -1, 2],
            indices: vec![0, 3, 7],
        });
        roundtrip(Msg::Ping { nonce: 42 });
        roundtrip(Msg::Pong { nonce: 42 });
        roundtrip(Msg::Bye {
            reason: "done".into(),
        });
        roundtrip(Msg::Shutdown);
        roundtrip(Msg::Error {
            code: 1,
            msg: "boom".into(),
        });
    }

    #[test]
    fn corrupt_crc_is_rejected() {
        let msg = Msg::Ping { nonce: 1 };
        let mut buf = Vec::new();
        write_frame(&mut buf, &msg).unwrap();
        buf[20] ^= 0xFF; // first payload byte (header is 16 + 4 crc)
        let err = read_frame(&mut Cursor::new(buf)).unwrap_err();
        assert!(format!("{err}").contains("crc mismatch"));
    }

    struct Stutter {
        data: Vec<u8>,
        pos: usize,
        stage: u8,
    }

    impl std::io::Read for Stutter {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            match self.stage {
                0 => {
                    let n = 10.min(self.data.len());
                    out[..n].copy_from_slice(&self.data[..n]);
                    self.pos = n;
                    self.stage = 1;
                    Ok(n)
                }
                1 => {
                    self.stage = 2;
                    Err(std::io::Error::new(
                        std::io::ErrorKind::WouldBlock,
                        "simulated read timeout",
                    ))
                }
                _ => {
                    let n = (self.data.len() - self.pos).min(out.len());
                    out[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
                    self.pos += n;
                    Ok(n)
                }
            }
        }
    }

    #[test]
    fn partial_frame_survives_read_timeout() {
        let msg = Msg::Grad {
            round: 3,
            work_id: 9,
            weights_version: 2,
            count: 1,
            loss_sum: 0.5,
            grads: vec![1.0, 2.0, 3.0],
        };
        let mut buf = Vec::new();
        write_frame(&mut buf, &msg).unwrap();
        let stutter = Stutter {
            data: buf,
            pos: 0,
            stage: 0,
        };
        let mut fr = FrameReader::new(stutter);
        let err = fr.read_msg().unwrap_err();
        assert!(err.is_timeout(), "expected timeout, got {err}");
        let got = fr.read_msg().expect("resume after timeout");
        assert_eq!(format!("{msg:?}"), format!("{got:?}"));
    }

    #[test]
    fn two_buffered_frames_are_read_independently() {
        let mut buf = Vec::new();
        write_frame(&mut buf, &Msg::Ping { nonce: 1 }).unwrap();
        write_frame(&mut buf, &Msg::Ping { nonce: 2 }).unwrap();
        let mut fr = FrameReader::new(Cursor::new(buf));
        match fr.read_msg().unwrap() {
            Msg::Ping { nonce } => assert_eq!(nonce, 1),
            other => panic!("unexpected {other:?}"),
        }
        match fr.read_msg().unwrap() {
            Msg::Ping { nonce } => assert_eq!(nonce, 2),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn truncated_frame_is_rejected() {
        let msg = Msg::Ping { nonce: 1 };
        let mut buf = Vec::new();
        write_frame(&mut buf, &msg).unwrap();
        buf.truncate(10);
        assert!(read_frame(&mut Cursor::new(buf)).is_err());
    }

    #[test]
    fn quantize_roundtrip() {
        let v = vec![0.0, 1.0, -2.0, 0.5, -0.25];
        let (q, scale) = quantize_grads(&v);
        let back = dequantize_grads(&q, scale);
        for (a, b) in v.iter().zip(back.iter()) {
            assert!((a - b).abs() <= scale.max(1e-6), "{a} vs {b}");
        }
    }
}
