//! Tests of the disk cache (`cache.rs`).

use super::*;

/// A fresh empty directory under the system's temporary directory.
fn scratch(name: &str) -> PathBuf {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!("luma-cache-unit-{name}-{}-{}", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn concurrent_writers_of_fields_lose_none() {
    let dir = scratch("fields-concurrent");
    let disk = Arc::new(DiskCache::open(Some(dir.clone()), "test-key".into()));
    disk.store_calibration(&CostModel::new(800.0, 20.0, 5.0, None), None);
    // Two caches over one directory stand for two processes: they share nothing but the files and the lock.
    let writers: Vec<_> = (0..2u16)
        .map(|w| {
            let disk = Arc::new(DiskCache::open(Some(dir.clone()), "test-key".into()));
            std::thread::spawn(move || {
                for i in 0..50u16 {
                    assert!(disk.store_field(1 + w * 100 + i, f64::from(i) + 1.0));
                }
            })
        })
        .collect();
    for writer in writers {
        writer.join().unwrap();
    }
    let mut ids: Vec<u16> = disk.load_fields().iter().map(|f| f.0).collect();
    ids.sort_unstable();
    let expected: Vec<u16> = (0..2u16).flat_map(|w| (0..50u16).map(move |i| 1 + w * 100 + i)).collect();
    assert_eq!(ids, expected, "every field of both writers is in the file");
    assert!(disk.load_cost().is_some(), "the file is whole");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn blob_loads_and_kernel_builds_are_counted_only_while_counting() {
    let base = std::env::temp_dir().join(format!("luma-disk-counts-{}", std::process::id()));
    let disk = DiskCache::open(Some(base.clone()), "k".into());
    let kernels = disk.kernels("t", 1);
    assert!(disk.store_blob("a", PTX_MAGIC, b"x"));
    assert!(disk.load_blob("a", PTX_MAGIC).is_some());
    disk.note_kernel_compiled();
    assert_eq!(disk.counts(), DiskCountsSnapshot::default(), "off by default");
    disk.set_counting(true);
    assert!(disk.load_blob("a", PTX_MAGIC).is_some());
    assert!(kernels.load_blob("missing", PTX_MAGIC).is_none());
    kernels.note_kernel_loaded();
    disk.note_kernel_compiled();
    assert_eq!(disk.counts(), DiskCountsSnapshot { blob_hits: 1, blob_misses: 1, kernels_loaded: 1, kernels_compiled: 1 });
    let _ = std::fs::remove_dir_all(base);
}

#[test]
fn a_named_blob_is_written_once_per_process_and_not_over_its_own_payload() {
    let dir = scratch("named");
    let disk = DiskCache::open(Some(dir.clone()), "k".into());
    let file = dir.join("n.bin");
    assert!(disk.store_blob_named("n", PTX_MAGIC, b"one"));
    assert_eq!(disk.load_blob("n", PTX_MAGIC).as_deref(), Some(&b"one"[..]));
    std::fs::remove_file(&file).unwrap();
    assert!(disk.store_blob_named("n", PTX_MAGIC, b"one"), "stored: this process wrote it");
    assert!(!file.exists(), "and does not write it again, whichever context asks");
    // Another process (a cache of its own) finds the payload held and leaves the file be; another payload replaces it.
    assert!(disk.store_blob("n", PTX_MAGIC, b"one"));
    let before = std::fs::metadata(&file).unwrap().modified().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(20));
    let other = DiskCache::open(Some(dir.clone()), "k".into());
    assert!(other.store_blob_named("n", PTX_MAGIC, b"one"));
    assert_eq!(std::fs::metadata(&file).unwrap().modified().unwrap(), before, "a file that holds the payload is not replaced");
    let other = DiskCache::open(Some(dir.clone()), "k".into());
    assert!(other.store_blob_named("n", PTX_MAGIC, b"two"));
    assert_eq!(other.load_blob("n", PTX_MAGIC).as_deref(), Some(&b"two"[..]));
    assert!(!DiskCache::open(None, "k".into()).store_blob_named("n", PTX_MAGIC, b"one"), "no directory, nothing stored");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn kernel_files_live_in_a_directory_per_revision_and_old_ones_go() {
    let base = scratch("kernels");
    std::fs::create_dir_all(&base).unwrap();
    let disk = DiskCache::open(Some(base.clone()), "k".into());
    // Flat files of an older version: kernels go, everything else stays.
    for name in ["cpu-0000000000000001.bin", "cubin-0000000000000002.bin", "cuptx-3.bin", "pick-4.bin", "ptx-5.bin"] {
        std::fs::write(base.join(name), b"old").unwrap();
    }
    assert!(disk.store_blob("cost-k", COST, b"calibration"));
    assert!(disk.store_blob("axm-0000000000000006", *b"LUMAAXM1", &[1]));
    // Another revision's directory, unused for long, and one used lately.
    let stale = base.join("cuda-k00000000000000aa");
    let recent = base.join("cuda-k00000000000000bb");
    let other_family = base.join("cpu-k00000000000000aa");
    for dir in [&stale, &recent, &other_family] {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("cubin-1.bin"), b"x").unwrap();
    }
    let long_ago = std::time::SystemTime::now() - Duration::from_secs(40 * 24 * 60 * 60);
    for dir in [&stale, &other_family] {
        std::fs::File::open(dir).unwrap().set_modified(long_ago).unwrap();
    }

    // Where the files of a revision go (another directory: `kernels` starts a sweep of its own in the background).
    let elsewhere = scratch("kernels-path");
    let other = DiskCache::open(Some(elsewhere.clone()), "k".into());
    let kernels = other.kernels("cuda", 0xcc);
    assert!(kernels.store_blob("cubin-7", CUBIN_MAGIC, b"cubin"));
    assert_eq!(kernels.load_blob("cubin-7", CUBIN_MAGIC).as_deref(), Some(&b"cubin"[..]));
    assert!(elsewhere.join("cuda-k00000000000000cc").join("cubin-7.bin").exists());
    assert_eq!(other.load_blob("cubin-7", CUBIN_MAGIC), None, "kernel files are not in the base directory");
    let _ = std::fs::remove_dir_all(&elsewhere);
    std::fs::create_dir_all(base.join("cuda-k00000000000000cc")).unwrap();
    std::fs::write(base.join("cuda-k00000000000000cc").join("cubin-7.bin"), b"x").unwrap();

    sweep_kernels(&base, "cuda", "cuda-k00000000000000cc", KERNEL_DIR_MAX_AGE);
    assert!(!stale.exists(), "a revision unused for long goes");
    assert!(recent.exists(), "a revision used lately stays");
    assert!(other_family.exists(), "another backend's directories are its own sweep's");
    assert!(base.join("cuda-k00000000000000cc").join("cubin-7.bin").exists());
    for name in ["cpu-0000000000000001.bin", "cubin-0000000000000002.bin", "cuptx-3.bin", "pick-4.bin", "ptx-5.bin"] {
        assert!(!base.join(name).exists(), "{name}");
    }
    assert!(disk.load_blob("cost-k", COST).is_some());
    assert!(disk.load_blob("axm-0000000000000006", *b"LUMAAXM1").is_some());
    assert!(base.join("kernels-flat-swept").exists());
    // The flat sweep runs once per directory: later flat files (an older version still in use) are left alone.
    std::fs::write(base.join("cpu-0000000000000009.bin"), b"old").unwrap();
    sweep_kernels(&base, "cuda", "cuda-k00000000000000cc", KERNEL_DIR_MAX_AGE);
    assert!(base.join("cpu-0000000000000009.bin").exists());
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn kernels_of_a_cache_that_is_off_are_off() {
    let disk = DiskCache::open(None, "k".into());
    assert!(disk.kernels("cpu", 1).dir().is_none());
}

fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<OsString> + 'a {
    move |name| pairs.iter().find(|(key, _)| *key == name).map(|(_, value)| OsString::from(value))
}

#[test]
fn the_directory_follows_the_environment() {
    assert_eq!(resolve(env(&[("HOME", "/home/u")])), Some(PathBuf::from("/home/u/.cache/luma")));
    assert_eq!(resolve(env(&[("HOME", "/home/u"), ("XDG_CACHE_HOME", "/x")])), Some(PathBuf::from("/x/luma")));
    assert_eq!(resolve(env(&[("HOME", "/home/u"), ("XDG_CACHE_HOME", "relative")])), Some(PathBuf::from("/home/u/.cache/luma")));
    assert_eq!(resolve(env(&[("HOME", "/h"), ("XDG_CACHE_HOME", "/x"), ("LUMA_CACHE_DIR", "/d")])), Some(PathBuf::from("/d")));
    assert_eq!(resolve(env(&[("HOME", "/h"), ("LUMA_CACHE_DIR", "/d"), ("LUMA_CACHE", "off")])), None);
    assert_eq!(resolve(env(&[("HOME", "/h"), ("LUMA_CACHE", "0")])), None);
    assert_eq!(resolve(env(&[("HOME", "/h"), ("LUMA_CACHE", "FALSE")])), None);
    assert_eq!(resolve(env(&[("HOME", "/h"), ("LUMA_CACHE", "on")])), Some(PathBuf::from("/h/.cache/luma")));
    assert_eq!(resolve(env(&[])), None);
}

#[test]
fn blobs_round_trip_and_damage_is_ignored() {
    let dir = scratch("blob");
    let path = dir.join("a.bin");
    assert_eq!(read_blob(&path, COST), None);
    write_blob(&path, COST, b"hello").unwrap();
    assert_eq!(read_blob(&path, COST).as_deref(), Some(&b"hello"[..]));
    assert_eq!(read_blob(&path, PIPELINES_MAGIC), None, "another magic");
    write_blob(&path, COST, b"second").unwrap();
    assert_eq!(read_blob(&path, COST).as_deref(), Some(&b"second"[..]), "replaced");
    let good = std::fs::read(&path).unwrap();
    for damaged in [good[..good.len() - 1].to_vec(), good[..HEADER - 1].to_vec(), Vec::new(), {
        let mut bytes = good.clone();
        *bytes.last_mut().unwrap() ^= 1;
        bytes
    }] {
        std::fs::write(&path, damaged).unwrap();
        assert_eq!(read_blob(&path, COST), None);
    }
    let leftovers = std::fs::read_dir(&dir).unwrap().filter(|entry| entry.as_ref().unwrap().file_name().to_string_lossy().ends_with(".tmp")).count();
    assert_eq!(leftovers, 0, "no temporary files remain");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn concurrent_writers_leave_a_valid_file() {
    let dir = scratch("race");
    let path = dir.join("race.bin");
    std::thread::scope(|scope| {
        for worker in 0..8u8 {
            let path = &path;
            scope.spawn(move || {
                for round in 0..50u8 {
                    write_blob(path, PIPELINES_MAGIC, &vec![worker ^ round; 4096 + usize::from(round)]).unwrap();
                    if let Some(payload) = read_blob(path, PIPELINES_MAGIC) {
                        assert!(payload.windows(2).all(|pair| pair[0] == pair[1]), "a torn write was visible");
                    }
                }
            });
        }
    });
    assert!(read_blob(&path, PIPELINES_MAGIC).is_some());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_contended_calibration_is_not_measured_again_for_a_day() {
    let dir = scratch("contended");
    let disk = DiskCache::open(Some(dir.clone()), "test-key".into());
    assert!(!disk.recently_contended());
    disk.note_contended();
    assert!(disk.recently_contended());
    assert!(DiskCache::open(Some(dir.clone()), "test-key".into()).recently_contended(), "another process sees it");
    let file = dir.join("contended-test-key.bin");
    let old = std::time::SystemTime::now() - CONTENDED_RETRY - Duration::from_secs(60);
    std::fs::File::options().write(true).open(&file).unwrap().set_modified(old).unwrap();
    assert!(!disk.recently_contended(), "a day later it is measured again");
    assert!(!DiskCache::open(None, "test-key".into()).recently_contended(), "no directory, no note");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_tuning_file_round_trips_per_device() {
    let dir = scratch("tune");
    let disk = DiskCache::open(Some(dir.clone()), "test-key".into());
    assert!(disk.load_tuning().is_empty());
    let win = TuneRecord { kind: 3, family: 7, strategy: 4, shape: 99, numerics: 5, caps: 3, revision: 11, variant: 0, trials: 8, median_ns: 100.5, other_ns: 140.0, ok: 1 };
    let cell = TuneRecord { kind: 1, strategy: 5, ..win };
    disk.store_tuning(&[win, cell]);
    assert_eq!(disk.load_tuning(), vec![win, cell]);
    // The same subject replaces, another is added.
    let newer = TuneRecord { revision: 12, median_ns: 90.0, ..win };
    let verdict = TuneRecord { kind: 2, variant: 77, ..win };
    disk.store_tuning(&[newer, verdict]);
    assert_eq!(disk.load_tuning(), vec![cell, newer, verdict]);
    assert_eq!(DiskCache::open(Some(dir.clone()), "test-key".into()).load_tuning().len(), 3, "a second open reads it");
    assert!(DiskCache::open(Some(dir.clone()), "other".into()).load_tuning().is_empty(), "another device");
    assert!(DiskCache::open(None, "test-key".into()).load_tuning().is_empty(), "no directory, no cache");
    let file = dir.join("tune-test-key.bin");
    write_blob(&file, *b"LUMATUN0", &[1u8; 100]).unwrap();
    assert!(disk.load_tuning().is_empty(), "another magic is ignored");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_cost_model_is_stored_per_device() {
    let dir = scratch("cost");
    let disk = DiskCache::open(Some(dir.clone()), "test-key".into());
    assert_eq!(disk.load_cost(), None);
    let model = CostModel::new(123.0, 456.0, 7.0, None);
    disk.store_cost(&model);
    assert_eq!(disk.load_cost(), Some(model));
    assert_eq!(disk.load_calibration(), Some((model, None)));
    let with_f64 = model.with(|m| m.f64_factor = Some(9.0));
    disk.store_cost(&with_f64);
    let memory = MemoryModel::new(Some(6 << 20), true, 2000.0, Some(5000.0), [1.1, 1.9, 4.0], 7.5, 3.2, 180.0);
    disk.store_calibration(&with_f64, Some(&memory));
    assert_eq!(disk.load_calibration(), Some((with_f64, Some(memory))), "memory numbers round-trip");
    assert_eq!(disk.load_cost(), Some(with_f64));
    let unsized_memory = MemoryModel::new(Some(8 << 20), false, memory.l2_gbs, None, memory.strided_factor, memory.gather_factor, memory.transpose_factor, memory.latency_ns);
    disk.store_calibration(&with_f64, Some(&unsized_memory));
    assert_eq!(disk.load_calibration(), Some((with_f64, Some(unsized_memory))), "an inexact size round-trip");
    let no_size = MemoryModel::new(None, false, memory.l2_gbs, None, memory.strided_factor, memory.gather_factor, memory.transpose_factor, memory.latency_ns);
    disk.store_calibration(&with_f64, Some(&no_size));
    assert_eq!(disk.load_calibration(), Some((with_f64, Some(no_size))), "unknown sizes round-trip");
    let lanes = memory.with_transfer(Some(TransferModel::new(24.5, 25.5, 0.125)));
    disk.store_calibration(&with_f64, Some(&lanes));
    assert_eq!(disk.load_calibration(), Some((with_f64, Some(lanes))), "transfer numbers round-trip");
    disk.store_cost(&with_f64);
    assert_eq!(DiskCache::open(Some(dir.clone()), "test-key".into()).load_cost(), Some(with_f64), "a second open reads it");
    assert_eq!(DiskCache::open(None, "test-key".into()).load_cost(), None, "no directory, no cache");
    assert_eq!(DiskCache::open(Some(dir.clone()), "other".into()).load_cost(), None, "another device");
    let file = dir.join("cost-test-key.bin");
    write_blob(&file, *b"LUMACOS2", &[1u8; 40]).unwrap();
    assert_eq!(disk.load_cost(), None, "a LUMACOS2 file is ignored");
    write_blob(&file, *b"LUMACOS3", &[1u8; 120]).unwrap();
    assert_eq!(disk.load_cost(), None, "a LUMACOS3 file is ignored: it recalibrates once");
    std::fs::write(&file, b"garbage that is not a cost file at all").unwrap();
    assert_eq!(disk.load_cost(), None, "a corrupt file is ignored");
    write_blob(&file, COST, &[0u8; 120]).unwrap();
    assert_eq!(disk.load_cost(), None, "zeros are not a cost model");
    // FORMAT 3: keyed fields after the 18 legacy numbers; a FORMAT 2 file (just the 18) loads unchanged.
    disk.store_calibration(&with_f64, Some(&lanes));
    let legacy_bytes = read_blob(&file, COST).unwrap();
    assert_eq!(legacy_bytes.len(), COST_LEGACY);
    assert_eq!(disk.load_fields(), vec![], "a FORMAT 2 file has no fields");
    assert!(disk.store_field(2, 27_000.0));
    assert!(disk.store_field(5, 4096.0));
    assert!(disk.store_field(2, 30_000.0), "a second run is accepted");
    assert_eq!(disk.load_fields(), vec![(2, 27_000.0), (5, 4096.0)], "a measured field is not replaced by a later run");
    assert!(disk.store_field(7, -1.0));
    assert!(disk.store_field(7, 55.0), "a field that was only tried is replaced");
    assert_eq!(disk.load_fields(), vec![(2, 27_000.0), (5, 4096.0), (7, 55.0)]);
    assert_eq!(disk.load_fields(), vec![(2, 27_000.0), (5, 4096.0), (7, 55.0)], "read again from what it holds");
    assert_eq!(disk.load_calibration(), Some((with_f64, Some(lanes))), "the legacy numbers are untouched by fields");
    disk.store_calibration(&with_f64, Some(&lanes));
    assert!(disk.store_field(2, 27_000.0) && disk.store_field(5, 4096.0));
    let mut future = read_blob(&file, COST).unwrap();
    future.extend_from_slice(&900u16.to_le_bytes());
    future.extend_from_slice(&1.5f64.to_le_bytes());
    write_blob(&file, COST, &future).unwrap();
    assert_eq!(DiskCache::open(Some(dir.clone()), "test-key".into()).load_fields().last(), Some(&(900, 1.5)), "unknown ids are kept in the file for their reader");
    assert_eq!(disk.load_cost(), Some(with_f64));
    write_blob(&file, COST, &[&legacy_bytes[..], &[7u8; 3]].concat()).unwrap();
    assert_eq!(disk.load_cost(), None, "a torn field is not a cost file");
    assert!(!disk.store_field(1, 1.0), "no valid file, nothing to extend");
    write_blob(&file, COST, &legacy_bytes).unwrap();
    disk.store_calibration(&with_f64, None);
    assert_eq!(disk.load_fields(), vec![], "a new calibration drops fields measured beside the old one");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pipelines_are_stored_and_oversize_is_dropped() {
    let dir = scratch("pipelines");
    let disk = DiskCache::open(Some(dir.clone()), "test-key".into());
    assert!(disk.load_pipelines().is_none());
    disk.store_pipelines(b"driver data");
    assert_eq!(DiskCache::open(Some(dir.clone()), "test-key".into()).load_pipelines().as_ref().map(PipelineBlob::data), Some(&b"driver data"[..]));
    std::fs::write(dir.join("pipelines-test-key.bin"), b"LUMAPIPE damaged").unwrap();
    assert!(disk.load_pipelines().is_none(), "a corrupt file is ignored");
    disk.store_pipelines(&vec![0u8; MAX_PIPELINES + 1]);
    assert!(!dir.join("pipelines-test-key.bin").exists(), "oversize cache removed");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_pipeline_cache_over_the_limit_is_not_loaded() {
    let dir = scratch("oversize");
    let path = dir.join("big.bin");
    write_blob(&path, PIPELINES_MAGIC, &vec![1u8; 1000]).unwrap();
    assert!(read_checked(&path, PIPELINES_MAGIC, 1000).is_some());
    assert!(read_checked(&path, PIPELINES_MAGIC, 999).is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_checksum_sees_every_byte_and_the_length() {
    let data: Vec<u8> = (0..300u32).map(|i| (i * 7 + 3) as u8).collect();
    let base = checksum(&data);
    for at in 0..data.len() {
        let mut damaged = data.clone();
        damaged[at] ^= 0x10;
        assert_ne!(checksum(&damaged), base, "byte {at}");
    }
    for len in 0..data.len() {
        assert_ne!(checksum(&data[..len]), base, "length {len}");
    }
    assert_ne!(checksum(&[0; 40]), checksum(&[0; 41]), "zeros of other lengths");
    assert_eq!(checksum(&data), base, "stable");
}

#[test]
fn ptx_blobs_and_fma_round_trip() {
    let dir = scratch("ptx");
    let disk = DiskCache::open(Some(dir.clone()), "k".into());
    assert_eq!(disk.load_blob("ptx-0000000000000001", PTX_MAGIC), None);
    assert!(disk.store_blob("ptx-0000000000000001", PTX_MAGIC, b".version 8.0"));
    assert_eq!(disk.load_blob("ptx-0000000000000001", PTX_MAGIC).as_deref(), Some(&b".version 8.0"[..]));
    assert_eq!(disk.load_blob("ptx-0000000000000001", PIPELINES_MAGIC), None, "another magic");
    disk.remove_blob("ptx-0000000000000001");
    assert_eq!(disk.load_blob("ptx-0000000000000001", PTX_MAGIC), None);
    assert_eq!(disk.load_fma(), None);
    disk.store_fma(true);
    assert_eq!(disk.load_fma(), Some(true));
    disk.store_fma(false);
    assert_eq!(disk.load_fma(), Some(false));
    assert!(!DiskCache::open(None, "k".into()).store_blob("x", PTX_MAGIC, b"y"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_blob_that_is_not_there_is_found_absent_and_no_miss_and_a_damaged_one_is_invalid_and_a_miss() {
    let dir = scratch("find");
    let disk = DiskCache::open(Some(dir.clone()), "test".into());
    disk.set_counting(true);
    assert_eq!(disk.find_blob("none", PTX_MAGIC), Blob::Absent);
    assert_eq!(disk.counts().blob_misses, 0, "a file that is not there is no miss");
    assert!(disk.store_blob("one", PTX_MAGIC, b"payload"));
    assert_eq!(disk.find_blob("one", PTX_MAGIC), Blob::Found(b"payload".to_vec()));
    assert_eq!(disk.counts().blob_hits, 1);
    assert_eq!(disk.find_blob("one", CUBIN_MAGIC), Blob::Invalid, "another magic");
    std::fs::write(dir.join("two.bin"), b"short").unwrap();
    assert_eq!(disk.find_blob("two", PTX_MAGIC), Blob::Invalid);
    assert_eq!(disk.counts().blob_misses, 2);
    assert_eq!(DiskCache::open(None, "test".into()).find_blob("one", PTX_MAGIC), Blob::Absent);
    let _ = std::fs::remove_dir_all(&dir);
}
