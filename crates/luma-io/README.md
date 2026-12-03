# luma-hal-io

The file I/O engine of [Luma](https://crates.io/crates/luma)'s file-backed arrays: a thread pool of positional
reads and writes in 4 MiB pieces (`PoolIo`, behind the `TileIo` trait; `LUMA_IO_THREADS` sets its size), and the
parsers and writers of the `.npy` header and of Luma's sidecar files. It has no GPU code and no Luma types.

## Usage

This is an internal crate of [Luma](https://crates.io/crates/luma) and is not meant to be used directly.
Depend on `luma` instead and use `Array::open` / `Array::create`:

```toml
[dependencies]
luma = "0.6"
```

- User guide (file-backed arrays): <https://flipnoteman.github.io/Luma/>
- API reference: <https://docs.rs/luma>
- Source: <https://github.com/flipnoteman/Luma>

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
