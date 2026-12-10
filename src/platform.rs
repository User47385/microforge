use std::path::Path;

pub fn replace_file(src: &Path, dst: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        if std::fs::rename(src, dst).is_ok() {
            return Ok(());
        }
        let _ = std::fs::remove_file(dst);
        std::fs::rename(src, dst)
    }
    #[cfg(not(windows))]
    {
        std::fs::rename(src, dst)
    }
}
