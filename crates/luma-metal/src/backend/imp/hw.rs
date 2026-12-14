//! Hardware facts Metal does not report: the GPU core count and the CPU cache size.

use std::ffi::{CStr, c_char, c_void};
use std::ptr;

type CfRef = *const c_void;

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IORegistryEntryIDMatching(entry_id: u64) -> CfRef;
    fn IOServiceGetMatchingService(main_port: u32, matching: CfRef) -> u32;
    fn IORegistryEntrySearchCFProperty(entry: u32, plane: *const c_char, key: CfRef, allocator: CfRef, options: u32) -> CfRef;
    fn IOObjectRelease(object: u32) -> i32;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFStringCreateWithCString(allocator: CfRef, text: *const c_char, encoding: u32) -> CfRef;
    fn CFNumberGetValue(number: CfRef, kind: isize, out: *mut c_void) -> u8;
    fn CFRelease(object: CfRef);
}

unsafe extern "C" {
    fn sysctlbyname(name: *const c_char, old: *mut c_void, old_len: *mut usize, new: *mut c_void, new_len: usize) -> i32;
}

const CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
const CF_NUMBER_SINT64_TYPE: isize = 4;
const REGISTRY_ITERATE_RECURSIVELY: u32 = 1;
const REGISTRY_ITERATE_PARENTS: u32 = 2;

/// The number of GPU cores of the device with this registry id, if the I/O registry says.
pub(super) fn gpu_core_count(registry_id: u64) -> Option<u32> {
    // SAFETY: every object created below is released on every path; the matching dictionary is
    // consumed by `IOServiceGetMatchingService`, and the property is only read as a `CFNumber`
    // after the registry returned it for a key that holds one.
    unsafe {
        let service = IOServiceGetMatchingService(0, IORegistryEntryIDMatching(registry_id));
        if service == 0 {
            return None;
        }
        let key = CFStringCreateWithCString(ptr::null(), c"gpu-core-count".as_ptr(), CF_STRING_ENCODING_UTF8);
        let mut count = None;
        if !key.is_null() {
            let property = IORegistryEntrySearchCFProperty(
                service,
                c"IOService".as_ptr(),
                key,
                ptr::null(),
                REGISTRY_ITERATE_RECURSIVELY | REGISTRY_ITERATE_PARENTS,
            );
            if !property.is_null() {
                let mut value = 0i64;
                if CFNumberGetValue(property, CF_NUMBER_SINT64_TYPE, ptr::from_mut(&mut value).cast()) != 0 {
                    count = u32::try_from(value).ok().filter(|&n| n > 0);
                }
                CFRelease(property);
            }
            CFRelease(key);
        }
        IOObjectRelease(service);
        count
    }
}

fn sysctl_u64(name: &CStr) -> Option<u64> {
    let mut value = 0u64;
    let mut len = size_of::<u64>();
    // SAFETY: `value` has room for `len` bytes and `name` is NUL-terminated.
    let status = unsafe { sysctlbyname(name.as_ptr(), ptr::from_mut(&mut value).cast(), &mut len, ptr::null_mut(), 0) };
    // A 32-bit answer fills only the low bytes of the zeroed word, which is its value on little-endian.
    (status == 0 && (len == 4 || len == 8)).then_some(value).filter(|&v| v > 0)
}

/// The bytes of the performance cores' L2 cache, if the system says.
pub(super) fn cache_bytes() -> Option<u64> {
    sysctl_u64(c"hw.perflevel0.l2cachesize").or_else(|| sysctl_u64(c"hw.l2cachesize"))
}
