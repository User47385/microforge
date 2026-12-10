use std::sync::atomic::{AtomicBool, Ordering};

static WATCHDOG: AtomicBool = AtomicBool::new(false);

pub fn raise() {
    if std::env::var_os("MFO_NO_PRIORITY").is_some() {
        return;
    }
    apply_all();
    if !WATCHDOG.swap(true, Ordering::SeqCst) {
        let _ = std::thread::Builder::new()
            .name("mf-priority".into())
            .spawn(|| loop {
                std::thread::sleep(std::time::Duration::from_secs(2));
                apply_all();
            });
    }
}

fn apply_all() {
    #[cfg(unix)]
    unsafe {
        process_unix();
        threads_unix();
        affinity_unix();
    }
    #[cfg(windows)]
    unsafe {
        affinity_windows();
        process_windows();
        thread_windows();
    }
}

pub fn raise_thread() {
    if std::env::var_os("MFO_NO_PRIORITY").is_some() {
        return;
    }
    #[cfg(unix)]
    unsafe {
        thread_unix();
    }
    #[cfg(windows)]
    unsafe {
        thread_windows();
    }
}

#[cfg(unix)]
unsafe fn process_unix() {
    use std::os::raw::c_int;

    extern "C" {
        fn setpriority(which: c_int, who: u32, prio: c_int) -> c_int;
        fn sched_setscheduler(pid: c_int, policy: c_int, param: *const SchedParam) -> c_int;
        fn syscall(num: i64, ...) -> i64;
        fn geteuid() -> u32;
    }

    #[repr(C)]
    struct SchedParam {
        sched_priority: c_int,
    }

    let _ = setpriority(0, 0, -20);
    for policy in [1, 2] {
        let p = SchedParam { sched_priority: 99 };
        if sched_setscheduler(0, policy, &p) == 0 {
            break;
        }
    }

    #[cfg(target_arch = "x86_64")]
    const SYS_IOPRIO_SET: i64 = 251;
    #[cfg(target_arch = "aarch64")]
    const SYS_IOPRIO_SET: i64 = 30;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    const SYS_IOPRIO_SET: i64 = -1;

    if SYS_IOPRIO_SET > 0 && geteuid() == 0 {
        let _ = syscall(SYS_IOPRIO_SET, 1i64, 0i64, (1i64 << 13) | 7);
    }
}

#[cfg(unix)]
unsafe fn thread_unix() {
    use std::os::raw::c_int;

    extern "C" {
        fn setpriority(which: c_int, who: u32, prio: c_int) -> c_int;
        fn sched_setscheduler(pid: c_int, policy: c_int, param: *const SchedParam) -> c_int;
    }

    #[repr(C)]
    struct SchedParam {
        sched_priority: c_int,
    }

    let _ = setpriority(0, 0, -20);
    for policy in [1, 2] {
        let p = SchedParam { sched_priority: 99 };
        if sched_setscheduler(0, policy, &p) == 0 {
            break;
        }
    }
}

#[cfg(unix)]
unsafe fn threads_unix() {
    use std::os::raw::c_int;

    extern "C" {
        fn setpriority(which: c_int, who: u32, prio: c_int) -> c_int;
        fn sched_setscheduler(pid: c_int, policy: c_int, param: *const SchedParam) -> c_int;
    }

    #[repr(C)]
    struct SchedParam {
        sched_priority: c_int,
    }

    let p = SchedParam { sched_priority: 99 };
    if let Ok(rd) = std::fs::read_dir("/proc/self/task") {
        for e in rd.flatten() {
            if let Ok(name) = e.file_name().into_string() {
                if let Ok(tid) = name.parse::<u32>() {
                    let _ = setpriority(0, tid, -20);
                    for policy in [1, 2] {
                        if sched_setscheduler(tid as c_int, policy, &p) == 0 {
                            break;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(windows)]
unsafe fn process_windows() {
    use std::ffi::c_void;

    #[repr(C)]
    struct Luid {
        low: u32,
        high: i32,
    }
    #[repr(C)]
    struct LuidAndAttrs {
        luid: Luid,
        attr: u32,
    }
    #[repr(C)]
    struct TokenPrivileges {
        count: u32,
        privs: [LuidAndAttrs; 1],
    }

    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetCurrentThread() -> *mut c_void;
        fn OpenProcessToken(handle: *mut c_void, access: u32, out: *mut *mut c_void) -> i32;
        fn LookupPrivilegeValueA(system: *const u8, name: *const u8, luid: *mut Luid) -> i32;
        fn AdjustTokenPrivileges(
            token: *mut c_void,
            disable: i32,
            new: *const TokenPrivileges,
            len: u32,
            prev: *mut c_void,
            ret: *mut u32,
        ) -> i32;
        fn SetPriorityClass(handle: *mut c_void, class: u32) -> i32;
        fn SetThreadPriority(handle: *mut c_void, priority: i32) -> i32;
        fn SetThreadPriorityBoost(handle: *mut c_void, disable: i32) -> i32;
    }

    const TOKEN_ADJUST_PRIVILEGES: u32 = 0x20;
    const TOKEN_QUERY: u32 = 0x8;
    const SE_PRIVILEGE_ENABLED: u32 = 2;
    const REALTIME_PRIORITY_CLASS: u32 = 0x100;
    const HIGH_PRIORITY_CLASS: u32 = 0x80;
    const ABOVE_NORMAL_PRIORITY_CLASS: u32 = 0x8000;
    const PROCESS_MODE_BACKGROUND_END: u32 = 0x0001_0000;
    const THREAD_MODE_BACKGROUND_END: i32 = 0x0001_0000;
    let mut token: *mut c_void = std::ptr::null_mut();
    if OpenProcessToken(
        GetCurrentProcess(),
        TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
        &mut token,
    ) != 0
    {
        let name = b"SeIncreaseBasePriorityPrivilege\0";
        let mut luid = Luid { low: 0, high: 0 };
        if LookupPrivilegeValueA(std::ptr::null(), name.as_ptr(), &mut luid) != 0 {
            let tp = TokenPrivileges {
                count: 1,
                privs: [LuidAndAttrs {
                    luid,
                    attr: SE_PRIVILEGE_ENABLED,
                }],
            };
            AdjustTokenPrivileges(
                token,
                0,
                &tp,
                std::mem::size_of::<TokenPrivileges>() as u32,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
        }
    }

    let p = GetCurrentProcess();
    let _ = SetPriorityClass(p, PROCESS_MODE_BACKGROUND_END);
    if SetPriorityClass(p, REALTIME_PRIORITY_CLASS) == 0 {
        if SetPriorityClass(p, HIGH_PRIORITY_CLASS) == 0 {
            let _ = SetPriorityClass(p, ABOVE_NORMAL_PRIORITY_CLASS);
        }
    }

    let t = GetCurrentThread();
    let _ = SetThreadPriority(t, THREAD_MODE_BACKGROUND_END);
    let _ = SetThreadPriorityBoost(t, 0);
}

#[cfg(windows)]
unsafe fn thread_windows() {
    use std::ffi::c_void;

    extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn SetThreadPriority(handle: *mut c_void, priority: i32) -> i32;
        fn SetThreadPriorityBoost(handle: *mut c_void, disable: i32) -> i32;
    }

    const THREAD_MODE_BACKGROUND_END: i32 = 0x0001_0000;
    const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;
    const THREAD_PRIORITY_HIGHEST: i32 = 2;

    let t = GetCurrentThread();
    let _ = SetThreadPriority(t, THREAD_MODE_BACKGROUND_END);
    if SetThreadPriority(t, THREAD_PRIORITY_TIME_CRITICAL) == 0 {
        let _ = SetThreadPriority(t, THREAD_PRIORITY_HIGHEST);
    }
    let _ = SetThreadPriorityBoost(t, 0);
}

pub fn describe() -> String {
    #[cfg(unix)]
    unsafe {
        use std::os::raw::c_int;
        extern "C" {
            fn getpriority(which: c_int, who: u32) -> c_int;
            fn sched_getscheduler(pid: c_int) -> c_int;
        }
        let nice = getpriority(0, 0);
        let policy = sched_getscheduler(0);
        return format!("nice {} / sched policy {} (0=other,1=fifo,2=rr)", nice, policy);
    }
    #[cfg(windows)]
    unsafe {
        use std::ffi::c_void;
        extern "system" {
            fn GetCurrentProcess() -> *mut c_void;
            fn GetCurrentThread() -> *mut c_void;
            fn GetPriorityClass(handle: *mut c_void) -> u32;
            fn GetThreadPriority(handle: *mut c_void) -> i32;
        }
        let class = GetPriorityClass(GetCurrentProcess());
        let tp = GetThreadPriority(GetCurrentThread());
        return format!("进程优先级类 0x{class:x} / 线程优先级 {tp}");
    }
    #[cfg(not(any(unix, windows)))]
    {
        String::from("unsupported")
    }
}

pub fn is_elevated() -> bool {
    #[cfg(windows)]
    unsafe {
        #[link(name = "shell32")]
        extern "system" {
            fn IsUserAnAdmin() -> i32;
        }
        IsUserAnAdmin() != 0
    }
    #[cfg(unix)]
    unsafe {
        extern "C" {
            fn geteuid() -> u32;
        }
        geteuid() == 0
    }
    #[cfg(not(any(unix, windows)))]
    {
        false
    }
}

#[cfg(unix)]
unsafe fn affinity_unix() {
    use std::os::raw::{c_int, c_long};

    extern "C" {
        fn sched_setaffinity(pid: c_int, cpusetsize: usize, mask: *const u8) -> c_int;
        fn sysconf(name: c_int) -> c_long;
    }

    const SC_NPROCESSORS_ONLN: c_int = 84;
    let n = sysconf(SC_NPROCESSORS_ONLN);
    if n <= 0 {
        return;
    }
    let n = n as usize;
    let bytes = n.div_ceil(8).max(8);
    let mut mask = vec![0u8; bytes];
    for i in 0..n {
        mask[i / 8] |= 1u8 << (i % 8);
    }
    let _ = sched_setaffinity(0, bytes, mask.as_ptr());
}

#[cfg(windows)]
unsafe fn affinity_windows() {
    use std::ffi::c_void;

    #[repr(C)]
    struct SystemInfo {
        arch: u16,
        reserved: u16,
        page_size: u32,
        min_app: usize,
        max_app: usize,
        active_mask: usize,
        num_cpus: u32,
    }

    #[repr(C)]
    struct Throttle {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }

    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetSystemInfo(info: *mut SystemInfo);
        fn SetProcessAffinityMask(handle: *mut c_void, mask: usize) -> i32;
        fn SetThreadExecutionState(flags: u32) -> u32;
        fn SetProcessInformation(
            process: *mut c_void,
            class: i32,
            info: *mut c_void,
            size: u32,
        ) -> i32;
    }

    let mut si: SystemInfo = std::mem::zeroed();
    GetSystemInfo(&mut si);
    if si.active_mask != 0 {
        let _ = SetProcessAffinityMask(GetCurrentProcess(), si.active_mask);
    }
    // Keep the display/system awake: ES_CONTINUOUS | ES_SYSTEM_REQUIRED.
    let _ = SetThreadExecutionState(0x8000_0000 | 0x0000_0001);
    // Opt out of EcoQoS execution-speed throttling (ProcessPowerThrottling = 4).
    let mut t = Throttle {
        version: 1,
        control_mask: 0x1,
        state_mask: 0,
    };
    let _ = SetProcessInformation(
        GetCurrentProcess(),
        4,
        &mut t as *mut _ as *mut c_void,
        std::mem::size_of::<Throttle>() as u32,
    );
}

/// Windows: relaunch ourselves with the `runas` verb so the OS shows a UAC
/// prompt, preserving the original command line and working directory.
/// Returns `true` when the elevated child was launched successfully.
#[cfg(windows)]
pub fn relaunch_elevated() -> bool {
    use std::ffi::{c_void, OsStr};
    use std::os::windows::ffi::OsStrExt;

    extern "system" {
        fn ShellExecuteW(
            hwnd: *mut c_void,
            op: *const u16,
            file: *const u16,
            params: *const u16,
            dir: *const u16,
            show: i32,
        ) -> *mut c_void;
    }

    fn wide(s: &OsStr) -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect()
    }

    fn push_quoted(out: &mut Vec<u16>, arg: &OsStr) {
        let text: Vec<u16> = arg.encode_wide().collect();
        let needs_quote = text.is_empty()
            || text
                .iter()
                .any(|&c| c == b' ' as u16 || c == b'\t' as u16 || c == b'"' as u16);
        if !needs_quote {
            out.extend_from_slice(&text);
            return;
        }
        out.push(b'"' as u16);
        let mut backslashes = 0usize;
        for &c in &text {
            if c == b'\\' as u16 {
                backslashes += 1;
            } else if c == b'"' as u16 {
                for _ in 0..(backslashes * 2 + 1) {
                    out.push(b'\\' as u16);
                }
                out.push(c);
                backslashes = 0;
            } else {
                for _ in 0..backslashes {
                    out.push(b'\\' as u16);
                }
                backslashes = 0;
                out.push(c);
            }
        }
        for _ in 0..(backslashes * 2) {
            out.push(b'\\' as u16);
        }
        out.push(b'"' as u16);
    }

    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(_) => return false,
    };
    let mut params: Vec<u16> = Vec::new();
    for (i, arg) in std::env::args_os().enumerate() {
        if i == 0 {
            continue;
        }
        if i > 1 {
            params.push(b' ' as u16);
        }
        push_quoted(&mut params, &arg);
    }
    params.push(0);
    let cwd = std::env::current_dir().unwrap_or_default();
    let op = wide(OsStr::new("runas"));
    let file = wide(exe.as_os_str());
    let dir = wide(cwd.as_os_str());
    // Mark the child so a failed/cancelled UAC cannot cause an endless
    // relaunch loop (Wine and locked-down systems included).
    std::env::set_var("MFO_ELEVATED", "1");
    let r = unsafe {
        ShellExecuteW(
            std::ptr::null_mut(),
            op.as_ptr(),
            file.as_ptr(),
            params.as_ptr(),
            dir.as_ptr(),
            1,
        )
    };
    (r as isize) > 32
}

/// Prevent the OS from sleeping/suspending while training.
/// Windows: ES_CONTINUOUS | ES_SYSTEM_REQUIRED (persists for the thread).
/// Linux: handled by re-exec through `systemd-inhibit` in `main`.
pub fn keep_awake() {
    #[cfg(windows)]
    unsafe {
        use std::ffi::c_void;
        extern "system" {
            fn SetThreadExecutionState(flags: u32) -> u32;
        }
        let _ = SetThreadExecutionState(0x8000_0000 | 0x0000_0001);
        let _ = std::mem::size_of::<c_void>();
    }
}
