//! Fast, zero-dependency Rust NVMe storage & lookup engine.
//! Supports Windows FILE_FLAG_NO_BUFFERING sector-aligned FP16 reads + bounded L1 LRU cache
//! + cosine similarity scan over real_docs_vectors.bin / knowledge_vectors.bin.
//!
//! Usage:
//!   nvme_engine bench <vectors.bin> <num_rows> <dim> [l1_cap]
//!   nvme_engine topk  <vectors.bin> <num_rows> <dim> <query_csv> <top_k>
//!   nvme_engine serve <vectors.bin> <num_rows> <dim> [l1_cap]  (persistent stdin/stdout daemon)

use std::collections::{HashMap, VecDeque};
use std::env;
#[cfg(not(windows))]
use std::fs::File;
#[cfg(not(windows))]
use std::io::{Read, Seek, SeekFrom};
use std::io::{self, BufRead, Write};
use std::time::Instant;

const SECTOR_SIZE: usize = 4096;

#[cfg(windows)]
mod win_io {
    use super::SECTOR_SIZE;
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;

    type Handle = isize;
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const OPEN_EXISTING: u32 = 3;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    const INVALID_HANDLE_VALUE: Handle = -1;
    const FILE_BEGIN: u32 = 0;
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_READWRITE: u32 = 0x04;

    extern "system" {
        fn CreateFileW(
            name: *const u16,
            access: u32,
            share: u32,
            sec: *mut core::ffi::c_void,
            disp: u32,
            flags: u32,
            tmpl: Handle,
        ) -> Handle;
        fn SetFilePointerEx(h: Handle, dist: i64, new_pos: *mut i64, method: u32) -> i32;
        fn ReadFile(
            h: Handle,
            buf: *mut core::ffi::c_void,
            len: u32,
            read: *mut u32,
            overlapped: *mut core::ffi::c_void,
        ) -> i32;
        fn CloseHandle(h: Handle) -> i32;
        fn VirtualAlloc(addr: *mut core::ffi::c_void, size: usize, typ: u32, prot: u32) -> *mut u8;
        fn VirtualFree(addr: *mut core::ffi::c_void, size: usize, typ: u32) -> i32;
    }

    pub fn read_unbuffered(path: &str, byte_offset: u64, num_bytes: usize) -> Result<Vec<u8>, String> {
        let aligned_off = (byte_offset / SECTOR_SIZE as u64) * SECTOR_SIZE as u64;
        let delta = (byte_offset - aligned_off) as usize;
        let aligned_len = ((delta + num_bytes + SECTOR_SIZE - 1) / SECTOR_SIZE) * SECTOR_SIZE;

        let wide: Vec<u16> = OsStr::new(path).encode_wide().chain(std::iter::once(0)).collect();
        unsafe {
            let h = CreateFileW(
                wide.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ,
                ptr::null_mut(),
                OPEN_EXISTING,
                FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS,
                0,
            );
            if h == INVALID_HANDLE_VALUE || h == 0 {
                return Err(format!("CreateFileW failed on {path}"));
            }
            let buf = VirtualAlloc(ptr::null_mut(), aligned_len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if buf.is_null() {
                CloseHandle(h);
                return Err(format!("VirtualAlloc({aligned_len}) failed"));
            }
            let mut pos: i64 = 0;
            let ok_seek = SetFilePointerEx(h, aligned_off as i64, &mut pos, FILE_BEGIN);
            let mut nread: u32 = 0;
            let ok_read = if ok_seek != 0 {
                ReadFile(h, buf.cast(), aligned_len as u32, &mut nread, ptr::null_mut())
            } else {
                0
            };
            let out = if ok_read != 0 && (delta + num_bytes) <= nread as usize {
                let slice = std::slice::from_raw_parts(buf.add(delta), num_bytes);
                Ok(slice.to_vec())
            } else {
                Err("Unbuffered read failed or short read".to_string())
            };
            VirtualFree(buf.cast(), 0, MEM_RELEASE);
            CloseHandle(h);
            out
        }
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x3FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = -14;
        while (f & 0x400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x3FF;
        let out_exp = ((e + 127) as u32) << 23;
        f32::from_bits(sign | out_exp | (f << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (frac << 13))
    } else {
        let out_exp = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits(sign | out_exp | (frac << 13))
    }
}

fn decode_f16_row(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(2)
        .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

struct NvmeStore {
    path: String,
    num_rows: usize,
    #[allow(dead_code)]
    dim: usize,
    row_bytes: usize,
    l1_cap: usize,
    cache: HashMap<usize, Vec<f32>>,
    order: VecDeque<usize>,
    pub l1_hits: usize,
    pub nvme_reads: usize,
    pub nvme_bytes: usize,
    pub nvme_us: f64,
}

impl NvmeStore {
    fn new(path: String, num_rows: usize, dim: usize, l1_cap: usize) -> Self {
        Self {
            path,
            num_rows,
            dim,
            row_bytes: dim * 2,
            l1_cap,
            cache: HashMap::new(),
            order: VecDeque::new(),
            l1_hits: 0,
            nvme_reads: 0,
            nvme_bytes: 0,
            nvme_us: 0.0,
        }
    }

    fn read_row_raw(&mut self, row: usize) -> Result<Vec<u8>, String> {
        let off = (row % self.num_rows) as u64 * self.row_bytes as u64;
        #[cfg(windows)]
        {
            win_io::read_unbuffered(&self.path, off, self.row_bytes)
        }
        #[cfg(not(windows))]
        {
            let mut f = File::open(&self.path).map_err(|e| e.to_string())?;
            f.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
            let mut buf = vec![0u8; self.row_bytes];
            f.read_exact(&mut buf).map_err(|e| e.to_string())?;
            Ok(buf)
        }
    }

    fn get_row(&mut self, row: usize) -> Result<Vec<f32>, String> {
        let r = row % self.num_rows;
        if let Some(v) = self.cache.get(&r) {
            self.l1_hits += 1;
            return Ok(v.clone());
        }
        let t0 = Instant::now();
        let raw = self.read_row_raw(r)?;
        self.nvme_us += t0.elapsed().as_secs_f64() * 1e6;
        self.nvme_reads += 1;
        self.nvme_bytes += ((self.row_bytes + SECTOR_SIZE - 1) / SECTOR_SIZE) * SECTOR_SIZE;
        let vec = decode_f16_row(&raw);
        if self.l1_cap > 0 {
            if self.cache.len() >= self.l1_cap {
                if let Some(old) = self.order.pop_front() {
                    self.cache.remove(&old);
                }
            }
            self.cache.insert(r, vec.clone());
            self.order.push_back(r);
        }
        Ok(vec)
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 5 {
        eprintln!("Usage:\n  nvme_engine bench <vectors.bin> <num_rows> <dim> [l1_cap]\n  nvme_engine topk  <vectors.bin> <num_rows> <dim> <query_csv> <top_k>");
        std::process::exit(2);
    }
    let cmd = &args[1];
    let path = args[2].clone();
    let num_rows: usize = args[3].parse().expect("num_rows");
    let dim: usize = args[4].parse().expect("dim");

    match cmd.as_str() {
        "bench" => {
            let l1_cap: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1024);
            let mut store = NvmeStore::new(path, num_rows, dim, l1_cap);
            let t0 = Instant::now();
            for pass in 0..2 {
                for r in 0..num_rows {
                    let _ = store.get_row(r).expect("read failed");
                }
                if pass == 0 {
                    // pass 0 populates L1 via unbuffered NVMe; pass 1 hits L1 cache
                }
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let avg_us = if store.nvme_reads > 0 { store.nvme_us / store.nvme_reads as f64 } else { 0.0 };
            println!(
                "{{\"mode\":\"bench\",\"rows\":{},\"l1_hits\":{},\"nvme_reads\":{},\"nvme_bytes\":{},\"avg_nvme_us\":{:.2},\"elapsed_ms\":{:.2}}}",
                num_rows, store.l1_hits, store.nvme_reads, store.nvme_bytes, avg_us, elapsed_ms
            );
        }
        "topk" => {
            let q: Vec<f32> = args[5].split(',').map(|s| s.trim().parse().expect("float")).collect();
            let top_k: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(3);
            let mut store = NvmeStore::new(path, num_rows, dim, num_rows);
            let mut scored: Vec<(usize, f32)> = Vec::with_capacity(num_rows);
            for r in 0..num_rows {
                let row = store.get_row(r).expect("read failed");
                scored.push((r, dot(&row, &q)));
            }
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let top: Vec<String> = scored
                .into_iter()
                .take(top_k)
                .map(|(i, s)| format!("{{\"id\":{},\"score\":{:.4}}}", i, s))
                .collect();
            println!("{{\"top\":[{}],\"nvme_reads\":{}}}", top.join(","), store.nvme_reads);
        }
        "serve" => {
            let l1_cap: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(num_rows);
            let mut store = NvmeStore::new(path, num_rows, dim, l1_cap);
            let stdin = io::stdin();
            let mut stdout = io::stdout();
            for line in stdin.lock().lines() {
                let line = match line {
                    Ok(l) => l,
                    Err(_) => break,
                };
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed == "quit" {
                    break;
                }
                let mut parts = trimmed.split('\t');
                let q_csv = parts.next().unwrap_or("");
                let top_k: usize = parts.next().and_then(|s| s.parse().ok()).unwrap_or(3);
                let q: Vec<f32> = q_csv.split(',').filter_map(|s| s.trim().parse().ok()).collect();
                if q.len() != dim {
                    writeln!(stdout, "{{\"error\":\"dim_mismatch\"}}").ok();
                    stdout.flush().ok();
                    continue;
                }
                let reads_before = store.nvme_reads;
                let hits_before = store.l1_hits;
                let t0 = Instant::now();
                let mut scored: Vec<(usize, f32)> = Vec::with_capacity(num_rows);
                for r in 0..num_rows {
                    let row = store.get_row(r).expect("read failed");
                    scored.push((r, dot(&row, &q)));
                }
                scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let top: Vec<String> = scored
                    .into_iter()
                    .take(top_k)
                    .map(|(i, s)| format!("{{\"id\":{},\"score\":{:.4}}}", i, s))
                    .collect();
                writeln!(
                    stdout,
                    "{{\"top\":[{}],\"nvme_reads\":{},\"l1_hits\":{},\"elapsed_ms\":{:.3}}}",
                    top.join(","),
                    store.nvme_reads - reads_before,
                    store.l1_hits - hits_before,
                    elapsed_ms
                )
                .ok();
                stdout.flush().ok();
            }
        }
        _ => {
            eprintln!("Unknown command: {cmd}");
            std::process::exit(2);
        }
    }
}
