use super::*;
use gpui::{CustomPass, PaintCustom};
use wgpu::util::DeviceExt;

type Source = &'static str;
type Key = (Source, Source, Source, wgpu::TextureFormat);
pub(super) type Cache = FxHashMap<Key, wgpu::RenderPipeline>;

struct Draw {
    pipeline: wgpu::RenderPipeline,
    group: wgpu::BindGroup,
    count: u32,
}

impl WgpuRenderer {
    pub fn paint_custom(
        &mut self,
        scene: &mut Scene,
        pass: CustomPass<'_>,
        input: Option<&wgpu::TextureView>,
    ) -> Result<()> {
        self.core_mut()
            .context("renderer unavailable")?
            .paint_custom(scene, pass, input)
    }
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
impl WgpuHeadlessRenderer {
    pub fn adapter_info(&self) -> wgpu::AdapterInfo {
        self.context.adapter.get_info()
    }

    pub fn take_scene_texture(&mut self) -> Option<wgpu::TextureView> {
        self.render_target.take().map(|target| target.view)
    }

    pub fn paint_custom(
        &mut self,
        scene: &mut Scene,
        pass: CustomPass<'_>,
        input: Option<&wgpu::TextureView>,
    ) -> Result<()> {
        self.core.paint_custom(scene, pass, input)
    }

    #[cfg(test)]
    pub fn group_target_frame(&self) -> Vec<(u64, u32, u32)> {
        self.core
            .group_targets
            .last_frame()
            .iter()
            .map(|target| (target.id, target.width, target.height))
            .collect()
    }

    #[cfg(test)]
    pub fn group_target_scratch_bytes(&self) -> u64 {
        self.core.group_targets.last_frame_bytes()
    }

    #[cfg(test)]
    pub fn hold_group_target_retirement(&mut self) {
        self.core.group_targets.hold_retirement();
    }

    #[cfg(test)]
    pub fn retire_group_targets(&mut self) -> anyhow::Result<()> {
        self.core
            .group_targets
            .reclaim(&self.core.resources.device, true)
    }

    #[cfg(test)]
    pub fn instance_data_capacity(&self) -> u64 {
        self.core.instance_data_capacity
    }

    #[cfg(test)]
    pub fn instance_data_reallocation_count(&self) -> u64 {
        self.core.instance_data_reallocations
    }

    #[cfg(test)]
    pub fn path_scratch_capacity_bytes(&self) -> usize {
        self.core.path_scratch.allocated_bytes()
    }

    #[cfg(test)]
    pub fn depth_texture_bytes(&self) -> u64 {
        self.core.depth_texture.as_ref().map_or(0, |depth| {
            let bytes_per_pixel = match depth.texture.format() {
                wgpu::TextureFormat::Depth16Unorm => 2,
                wgpu::TextureFormat::Depth32Float => 4,
                format => panic!("unexpected depth texture format: {format:?}"),
            };
            u64::from(depth.texture.width()) * u64::from(depth.texture.height()) * bytes_per_pixel
        })
    }

    #[cfg(test)]
    pub fn cached_group_target_count(&self) -> usize {
        self.core.group_targets.cached_target_count()
    }

    #[cfg(test)]
    pub fn release_surface_attachments(&mut self) {
        self.core.release_surface_attachments();
    }
}

impl WgpuRendererCore {
    fn paint_custom(
        &mut self,
        scene: &mut Scene,
        pass: CustomPass<'_>,
        input: Option<&wgpu::TextureView>,
    ) -> Result<()> {
        anyhow::ensure!(
            (1..1024).contains(&pass.uniforms.len()) && pass.vertices.len() < 1024,
            "invalid inline data"
        );
        // The bounds become the viewport, and wgpu fails the whole frame over a larger one.
        let max_size = self.max_texture_size as f32;
        anyhow::ensure!(
            pass.bounds.size.width.0 <= max_size && pass.bounds.size.height.0 <= max_size,
            "custom pass bounds exceed the maximum size of {max_size}"
        );
        let device = &self.resources.device;
        let format = self.target_format;
        let key = (pass.source, pass.vertex, pass.fragment, format);
        // wgpu reports a bad shader or binding later, which would fail every frame. The web
        // can't wait for the report here.
        #[cfg(not(target_family = "wasm"))]
        let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = self.custom.get(&key).cloned().unwrap_or_else(|| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(pass.fragment),
                source: wgpu::ShaderSource::Wgsl(pass.source.into()),
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(pass.fragment),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(pass.vertex),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(pass.fragment),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH32_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        });
        let buffer = |values: &[f32]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(pass.fragment),
                contents: bytemuck::cast_slice(values),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let uniforms = buffer(pass.uniforms);
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: uniforms.as_entire_binding(),
        }];
        let sampler;
        if let Some(view) = input {
            sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(view),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&sampler),
            });
        }
        let vertices;
        if !pass.vertices.is_empty() {
            vertices = buffer(pass.vertices);
            entries.push(wgpu::BindGroupEntry {
                binding: 3,
                resource: vertices.as_entire_binding(),
            });
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(pass.fragment),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        #[cfg(not(target_family = "wasm"))]
        if let Some(error) = gpui::block_on(error_scope.pop()) {
            anyhow::bail!("invalid custom pass: {error}");
        }
        self.custom.insert(key, pipeline.clone());
        let data = Rc::new(Draw {
            pipeline,
            group,
            count: pass.vertex_count,
        });
        scene.insert_primitive(PaintCustom {
            order: 0,
            bounds: pass.bounds,
            content_mask: pass.content_mask,
            reads_target: false,
            data,
        });
        Ok(())
    }
}

pub(super) fn draw(
    batch: &[PaintCustom],
    pass: &mut wgpu::RenderPass<'_>,
    size: Size<DevicePixels>,
    depth: f32,
    damage: Option<(u32, u32, u32, u32)>,
) {
    let (width, height) = (size.width.0 as u32, size.height.0 as u32);
    for item in batch {
        let Some(draw) = item.data.downcast_ref::<Draw>() else {
            continue;
        };
        let Some([x, y, w, h]) = item.scissor(width, height) else {
            continue;
        };
        let (x, y, w, h) = if let Some((damage_x, damage_y, damage_width, damage_height)) = damage {
            let left = x.max(damage_x);
            let top = y.max(damage_y);
            let right = (x + w).min(damage_x + damage_width);
            let bottom = (y + h).min(damage_y + damage_height);
            if left >= right || top >= bottom {
                continue;
            }
            (left, top, right - left, bottom - top)
        } else {
            (x, y, w, h)
        };
        let b = item.bounds;
        pass.set_scissor_rect(x, y, w, h);
        pass.set_viewport(
            b.origin.x.0,
            b.origin.y.0,
            b.size.width.0,
            b.size.height.0,
            depth,
            depth,
        );
        pass.set_pipeline(&draw.pipeline);
        pass.set_bind_group(0, &draw.group, &[]);
        pass.draw(0..draw.count, 0..1);
    }
    pass.set_scissor_rect(0, 0, width, height);
}
