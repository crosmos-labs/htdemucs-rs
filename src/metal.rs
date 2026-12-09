//! Native Apple Silicon Metal GPU backend (`--features metal`) for RoFormer's transformer stack.
//! Uses `MPSMatrixMultiplication` (FP16 with FP32 accumulation) and custom Metal FlashAttention +
//! FP32-accumulated RMSNorm + exact-erf GELU compute shaders (`fp16n` precision).

#[cfg(all(feature = "metal", target_os = "macos"))]
mod imp {
    use std::ffi::c_void;
    use std::sync::Mutex;

    unsafe extern "C" {
        fn metal_roformer_create(
            depth: u32,
            dim: u32,
            heads: u32,
            dim_head: u32,
            hidden: u32,
            nb: u32,
            has_out_norm: u32,
            has_final_norm: u32,
            final_norm_ptr: *const f32,
        ) -> *mut c_void;

        fn metal_roformer_set_block(
            handle: *mut c_void,
            layer: u32,
            is_freq: u32,
            attn_norm: *const f32,
            w_qkvg: *const f32,
            b_gates: *const f32,
            w_out: *const f32,
            ff_norm: *const f32,
            w1: *const f32,
            b1: *const f32,
            w2: *const f32,
            b2: *const f32,
            out_norm: *const f32,
        );

        fn metal_roformer_run_stack(
            handle: *mut c_void,
            x_io: *mut f32,
            frames: u32,
            cos_t: *const f32,
            sin_t: *const f32,
            cos_f: *const f32,
            sin_f: *const f32,
            time_window: u32,
        ) -> i32;

        fn metal_roformer_destroy(handle: *mut c_void);
    }

    pub struct MetalStack {
        handle: Mutex<*mut c_void>,
    }

    unsafe impl Send for MetalStack {}
    unsafe impl Sync for MetalStack {}

    impl MetalStack {
        pub fn new(
            depth: usize,
            dim: usize,
            heads: usize,
            dim_head: usize,
            hidden: usize,
            nb: usize,
            has_out_norm: bool,
            final_norm: Option<&[f32]>,
        ) -> Option<Self> {
            if std::env::var("HTDEMUCS_NO_METAL").as_deref() == Ok("1") {
                return None;
            }
            let ptr = unsafe {
                metal_roformer_create(
                    depth as u32,
                    dim as u32,
                    heads as u32,
                    dim_head as u32,
                    hidden as u32,
                    nb as u32,
                    has_out_norm as u32,
                    final_norm.is_some() as u32,
                    final_norm.map_or(std::ptr::null(), |s| s.as_ptr()),
                )
            };
            if ptr.is_null() { None } else { Some(MetalStack { handle: Mutex::new(ptr) }) }
        }

        #[allow(clippy::too_many_arguments)]
        pub fn set_block(
            &self,
            layer: usize,
            is_freq: bool,
            attn_norm: &[f32],
            w_qkvg: &[f32],
            b_gates: &[f32],
            w_out: &[f32],
            ff_norm: &[f32],
            w1: &[f32],
            b1: &[f32],
            w2: &[f32],
            b2: &[f32],
            out_norm: Option<&[f32]>,
        ) {
            let h = *self.handle.lock().unwrap();
            unsafe {
                metal_roformer_set_block(
                    h,
                    layer as u32,
                    is_freq as u32,
                    attn_norm.as_ptr(),
                    w_qkvg.as_ptr(),
                    b_gates.as_ptr(),
                    w_out.as_ptr(),
                    ff_norm.as_ptr(),
                    w1.as_ptr(),
                    b1.as_ptr(),
                    w2.as_ptr(),
                    b2.as_ptr(),
                    out_norm.map_or(std::ptr::null(), |s| s.as_ptr()),
                );
            }
        }

        pub fn run_stack(&self, x: &mut [f32], frames: usize, cos_t: &[f32], sin_t: &[f32], cos_f: &[f32], sin_f: &[f32], time_window: usize) -> bool {
            let h = *self.handle.lock().unwrap();
            unsafe {
                metal_roformer_run_stack(
                    h,
                    x.as_mut_ptr(),
                    frames as u32,
                    cos_t.as_ptr(),
                    sin_t.as_ptr(),
                    cos_f.as_ptr(),
                    sin_f.as_ptr(),
                    time_window as u32,
                ) == 0
            }
        }
    }

    impl Drop for MetalStack {
        fn drop(&mut self) {
            let h = *self.handle.lock().unwrap();
            unsafe { metal_roformer_destroy(h) };
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub use imp::MetalStack;
