set -e
cargo build --release --example w5k6_rows 2>&1 | grep -v "^ *Compiling" || true
export W5K6_EXE=${CARGO_TARGET_DIR:-target}/release/examples/w5k6_rows
for b in cuda wgpu; do
echo "===BACKEND $b"
$W5K6_EXE --backend $b --params
python3 tools/w5k6.py job --backend $b --rounds 1 --only sum_f32_2e20,sumaxis_c_255x16384,sumaxis_s_4096x4096,cumsum_u32_c_1024x4096,cumsum_f32_s_4096x4096,scatter_u32_256b_1048576,scatter_f32_256b_1048576,fir_262144_512_b4,convfft_65536_1024,bandsolve_1024_w3_k1,bandmm_1024_w3_k16
done
