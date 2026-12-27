use std::hash::{DefaultHasher, Hasher};

#[cfg(target_os = "android")]
pub(super) struct Cache {
    pub(super) raw: wgpu::PipelineCache,
    path: std::path::PathBuf,
    loaded: Option<[u8; 8]>,
}

fn checksum(bytes: &[u8]) -> [u8; 8] {
    let mut hash = DefaultHasher::new();
    hash.write(bytes);
    hash.finish().to_le_bytes()
}

fn validated(bytes: &[u8]) -> Option<([u8; 8], &[u8])> {
    let (stored, data) = bytes.split_at_checked(8)?;
    let sum = checksum(data);
    (!data.is_empty() && stored == sum).then_some((sum, data))
}

#[cfg(target_os = "android")]
impl Cache {
    pub(super) fn open(device: &wgpu::Device) -> Option<Self> {
        use std::{fs, os::unix::fs::MetadataExt, path::PathBuf};

        if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
            return None;
        }
        let dir = PathBuf::from(std::env::var_os("TMPDIR")?);
        let meta = dir.metadata().ok()?;
        if !dir.is_absolute()
            || meta.uid() != fs::metadata("/proc/self").ok()?.uid()
            || meta.mode() & 0o002 != 0
        {
            return None;
        }
        let path = dir.join("gpui-pipelines");
        let bytes = fs::read(&path).ok();
        let valid = bytes.as_deref().and_then(validated);
        // SAFETY: Only get_data output is published in the app's private cache directory.
        // Check the payload for corruption. wgpu checks the adapter and driver version.
        let raw = unsafe {
            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: Some("GPUI pipelines"),
                data: valid.map(|(_, data)| data),
                fallback: true,
            })
        };
        Some(Self {
            raw,
            path,
            loaded: valid.map(|(sum, _)| sum),
        })
    }

    pub(super) fn save_updates(&self, updates: std::sync::mpsc::Receiver<()>) {
        use std::time::Duration;

        let mut saved = self.loaded;
        self.save(&mut saved);
        while updates.recv().is_ok() {
            while updates.recv_timeout(Duration::from_millis(250)).is_ok() {}
            self.save(&mut saved);
        }
    }

    fn save(&self, saved: &mut Option<[u8; 8]>) {
        use std::{fs, io::Write};

        let Some(data) = self.raw.get_data() else {
            return;
        };
        let sum = checksum(&data);
        if Some(sum) == *saved {
            return;
        }
        let tmp = self.path.with_extension(std::process::id().to_string());
        let Ok(mut file) = fs::File::create_new(&tmp) else {
            return;
        };
        if file
            .write_all(&sum)
            .and_then(|_| file.write_all(&data))
            .and_then(|_| fs::rename(&tmp, &self.path))
            .is_err()
        {
            let _ = fs::remove_file(tmp);
        } else {
            *saved = Some(sum);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_intact_pipeline_data_is_passed_to_the_driver() {
        let data = b"pipeline data";
        let mut file = checksum(data).to_vec();
        file.extend_from_slice(data);
        assert_eq!(validated(&file).unwrap().1, data);
        for end in 0..file.len() {
            assert!(validated(&file[..end]).is_none());
        }
        file[8] ^= 1;
        assert!(validated(&file).is_none());
        assert!(validated(&checksum(&[])).is_none());
    }
}
