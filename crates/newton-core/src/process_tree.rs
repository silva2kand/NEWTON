//! Keep engine children from outliving their parent.
//!
//! A `TerminateProcess` on `newtond` cannot run cleanup code, so a
//! `llama-server` child survived with the port and the GPU memory held. A
//! Windows Job Object with `KILL_ON_JOB_CLOSE` closes that gap: every child
//! bound to the job dies when the parent process dies, no matter how the
//! parent dies. The job handle is never closed on purpose; the process exit
//! is what closes it.

/// Bind one child to a kill-on-close job object. Children the child spawns
/// later join the same job, so the whole engine tree is covered.
#[cfg(windows)]
pub fn bind_child_to_job(child: &std::process::Child) -> Result<(), String> {
    use std::os::windows::io::AsRawHandle;

    bind_raw_handle_to_job(child.as_raw_handle())
}

/// Bind a raw process handle to a kill-on-close job object. Tokio's child
/// hands out its handle through `raw_handle`, so a caller without a `Child`
/// uses this directly.
#[cfg(windows)]
pub fn bind_raw_handle_to_job(
    handle: std::os::windows::io::RawHandle,
) -> Result<(), String> {
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    let job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
    if job.is_null() {
        return Err("CreateJobObjectW failed".to_string());
    }
    let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    let set = unsafe {
        SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &limits as *const _ as *const core::ffi::c_void,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
    };
    if set == 0 {
        return Err("SetInformationJobObject failed".to_string());
    }
    let assigned = unsafe { AssignProcessToJobObject(job, handle as _) };
    if assigned == 0 {
        return Err("AssignProcessToJobObject failed".to_string());
    }
    Ok(())
}

#[cfg(not(windows))]
pub fn bind_child_to_job(_child: &std::process::Child) -> Result<(), String> {
    // A POSIX engine is already in its own process group; the parent's exit
    // does not hold it alive through a handle.
    Ok(())
}
