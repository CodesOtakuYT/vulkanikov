#![allow(unused)]
#![deny(unused_must_use)]

use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use ash::vk;
use bytemuck::NoUninit;
use glam::UVec3;
use gpu_allocator::{
    AllocationSizes, AllocatorDebugSettings, MemoryLocation,
    vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc},
};
use slotmap::{SlotMap, new_key_type};
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    raw_window_handle::{HasDisplayHandle, HasWindowHandle},
    window::{Window, WindowId},
};

const FRAMES_IN_FLIGHT: usize = 2;

const COLOR_RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

const COLOR_LAYERS: vk::ImageSubresourceLayers = vk::ImageSubresourceLayers {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    mip_level: 0,
    base_array_layer: 0,
    layer_count: 1,
};

// ---------------------------------------------------------------- device

struct GpuCore {
    queue: vk::Queue,
    device: ash::Device,
    queue_family_index: u32,
    physical_device: vk::PhysicalDevice,
    instance: ash::Instance,
    _entry: ash::Entry,
}

impl GpuCore {
    fn new_windowed(
        window: &Window,
    ) -> Result<(Self, vk::SurfaceKHR, ash::khr::surface::Instance)> {
        unsafe {
            let entry = ash::Entry::load()?;
            let app_info = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);

            let display_handle = window.display_handle()?.as_raw();
            let window_handle = window.window_handle()?.as_raw();
            let extension_names =
                ash_window::enumerate_required_extensions(display_handle)?.to_vec();

            let instance = entry.create_instance(
                &vk::InstanceCreateInfo::default()
                    .application_info(&app_info)
                    .enabled_extension_names(&extension_names),
                None,
            )?;

            let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
            let surface =
                ash_window::create_surface(&entry, &instance, display_handle, window_handle, None)?;

            let (physical_device, queue_family_index) = instance
                .enumerate_physical_devices()?
                .into_iter()
                .find_map(|pd| {
                    let families = instance.get_physical_device_queue_family_properties(pd);
                    families.iter().enumerate().find_map(|(i, p)| {
                        let i = i as u32;
                        let has_queue = p
                            .queue_flags
                            .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE);
                        let has_present = surface_loader
                            .get_physical_device_surface_support(pd, i, surface)
                            .unwrap_or(false);
                        let has_swapchain = instance
                            .enumerate_device_extension_properties(pd)
                            .ok()?
                            .iter()
                            .any(|e| {
                                CStr::from_ptr(e.extension_name.as_ptr())
                                    == ash::khr::swapchain::NAME
                            });
                        (has_queue && has_present && has_swapchain).then_some((pd, i))
                    })
                })
                .context("No suitable physical device/queue family for graphics+compute+present")?;

            let mut vulkan12 = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(true)
                .timeline_semaphore(true)
                .shader_int8(true);
            let device_extensions = [ash::khr::swapchain::NAME.as_ptr()];

            let device = instance.create_device(
                physical_device,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&[vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(queue_family_index)
                        .queue_priorities(&[1.0])])
                    .enabled_extension_names(&device_extensions)
                    .push_next(&mut vulkan12),
                None,
            )?;

            let queue = device.get_device_queue(queue_family_index, 0);

            Ok((
                Self {
                    queue,
                    device,
                    queue_family_index,
                    physical_device,
                    instance,
                    _entry: entry,
                },
                surface,
                surface_loader,
            ))
        }
    }
}

impl Drop for GpuCore {
    fn drop(&mut self) {
        unsafe {
            _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

// ---------------------------------------------------------------- resources

new_key_type! {
    struct BufferId;
    struct PipelineId;
    struct ImageId;
}

struct Buffer {
    address: vk::DeviceAddress,
    size: u64,
    handle: vk::Buffer,
    allocation: Allocation,
    last_used: u64,
}

struct Pipeline {
    handle: vk::Pipeline,
    layout: vk::PipelineLayout,
    last_used: u64,
}

struct GpuImage {
    handle: vk::Image,
    allocation: Allocation,
    last_used: u64,
}

enum RetiredResource {
    Buffer(Buffer),
    Image(GpuImage),
    Pipeline(Pipeline),
}

struct ResourceManager {
    buffers: SlotMap<BufferId, Buffer>,
    pipelines: SlotMap<PipelineId, Pipeline>,
    images: SlotMap<ImageId, GpuImage>,
    retired: Vec<(u64, RetiredResource)>,
    allocator: Allocator,
    device: ash::Device,
}

impl ResourceManager {
    fn new(gpu: &GpuCore) -> Result<Self> {
        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: gpu.instance.clone(),
            device: gpu.device.clone(),
            physical_device: gpu.physical_device,
            debug_settings: AllocatorDebugSettings::default(),
            buffer_device_address: true,
            allocation_sizes: AllocationSizes::default(),
        })?;
        Ok(Self {
            buffers: SlotMap::default(),
            pipelines: SlotMap::default(),
            images: SlotMap::default(),
            retired: Vec::new(),
            allocator,
            device: gpu.device.clone(),
        })
    }

    fn add_buffer(&mut self, name: &str, size: u64, location: MemoryLocation) -> Result<BufferId> {
        unsafe {
            let handle = self.device.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(
                    vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                        | vk::BufferUsageFlags::TRANSFER_DST
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::STORAGE_BUFFER,
                ),
                None,
            )?;

            let allocation = self.allocator.allocate(&AllocationCreateDesc {
                name,
                requirements: self.device.get_buffer_memory_requirements(handle),
                location,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })?;

            self.device
                .bind_buffer_memory(handle, allocation.memory(), allocation.offset())?;

            let address = self
                .device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(handle));

            Ok(self.buffers.insert(Buffer {
                handle,
                allocation,
                size,
                address,
                last_used: 0,
            }))
        }
    }

    fn add_image(
        &mut self,
        name: &str,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Result<ImageId> {
        unsafe {
            let handle = self.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?;
            let allocation = self.allocator.allocate(&AllocationCreateDesc {
                name,
                requirements: self.device.get_image_memory_requirements(handle),
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })?;
            self.device
                .bind_image_memory(handle, allocation.memory(), allocation.offset())?;
            Ok(self.images.insert(GpuImage {
                handle,
                allocation,
                last_used: 0,
            }))
        }
    }

    fn add_pipeline<P>(&mut self, bytes: &[u8]) -> Result<PipelineId> {
        unsafe {
            let code = ash::util::read_spv(&mut std::io::Cursor::new(bytes))?;
            let module = self
                .device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;

            let layout = self.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&[
                    vk::PushConstantRange::default()
                        .size(std::mem::size_of::<P>() as u32)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE),
                ]),
                None,
            )?;

            let result = self.device.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .layout(layout)
                    .stage(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::COMPUTE)
                            .module(module)
                            .name(c"main"),
                    )],
                None,
            );
            self.device.destroy_shader_module(module, None);

            let handle = match result {
                Ok(pipelines) => pipelines[0],
                Err((_, error)) => {
                    self.device.destroy_pipeline_layout(layout, None);
                    return Err(error.into());
                }
            };

            Ok(self.pipelines.insert(Pipeline {
                handle,
                layout,
                last_used: 0,
            }))
        }
    }

    fn buffer(&self, id: BufferId) -> Result<&Buffer> {
        self.buffers.get(id).context("Invalid buffer ID")
    }

    fn image(&self, id: ImageId) -> Result<&GpuImage> {
        self.images.get(id).context("Invalid image ID")
    }

    /// Record that the submission signalling `value` uses this buffer.
    fn use_buffer(&mut self, id: BufferId, value: u64) -> Result<&Buffer> {
        let buffer = self.buffers.get_mut(id).context("Invalid buffer ID")?;
        buffer.last_used = buffer.last_used.max(value);
        Ok(buffer)
    }

    fn use_image(&mut self, id: ImageId, value: u64) -> Result<&GpuImage> {
        let image = self.images.get_mut(id).context("Invalid image ID")?;
        image.last_used = image.last_used.max(value);
        Ok(image)
    }

    fn use_pipeline(&mut self, id: PipelineId, value: u64) -> Result<&Pipeline> {
        let pipeline = self.pipelines.get_mut(id).context("Invalid pipeline ID")?;
        pipeline.last_used = pipeline.last_used.max(value);
        Ok(pipeline)
    }

    // Removal is always deferred until the GPU has finished with the resource.
    fn remove_buffer(&mut self, id: BufferId) {
        if let Some(b) = self.buffers.remove(id) {
            self.retired.push((b.last_used, RetiredResource::Buffer(b)));
        }
    }

    fn remove_image(&mut self, id: ImageId) {
        if let Some(i) = self.images.remove(id) {
            self.retired.push((i.last_used, RetiredResource::Image(i)));
        }
    }

    fn remove_pipeline(&mut self, id: PipelineId) {
        if let Some(p) = self.pipelines.remove(id) {
            self.retired
                .push((p.last_used, RetiredResource::Pipeline(p)));
        }
    }

    fn destroy(device: &ash::Device, allocator: &mut Allocator, resource: RetiredResource) {
        unsafe {
            let freed = match resource {
                RetiredResource::Buffer(buffer) => {
                    device.destroy_buffer(buffer.handle, None);
                    allocator.free(buffer.allocation)
                }
                RetiredResource::Image(image) => {
                    device.destroy_image(image.handle, None);
                    allocator.free(image.allocation)
                }
                RetiredResource::Pipeline(pipeline) => {
                    device.destroy_pipeline(pipeline.handle, None);
                    device.destroy_pipeline_layout(pipeline.layout, None);
                    Ok(())
                }
            };
            if let Err(e) = freed {
                eprintln!("failed to free allocation: {e}");
            }
        }
    }

    /// Destroy retired resources whose last-used timeline value has completed.
    fn collect_garbage(&mut self, completed_value: u64) {
        let mut i = 0;
        while i < self.retired.len() {
            if self.retired[i].0 <= completed_value {
                let (_, resource) = self.retired.swap_remove(i);
                Self::destroy(&self.device, &mut self.allocator, resource);
            } else {
                i += 1;
            }
        }
    }
}

impl Drop for ResourceManager {
    /// The owner must make the device idle before dropping this.
    fn drop(&mut self) {
        let retired = std::mem::take(&mut self.retired)
            .into_iter()
            .map(|(_, r)| r);
        let images = self.images.drain().map(|(_, i)| RetiredResource::Image(i));
        let buffers = self
            .buffers
            .drain()
            .map(|(_, b)| RetiredResource::Buffer(b));
        let pipelines = self
            .pipelines
            .drain()
            .map(|(_, p)| RetiredResource::Pipeline(p));
        for resource in retired.chain(images).chain(buffers).chain(pipelines) {
            Self::destroy(&self.device, &mut self.allocator, resource);
        }
    }
}

// ---------------------------------------------------------------- executor

struct Executor {
    command_pool: vk::CommandPool,
    command_buffers: Vec<vk::CommandBuffer>,
    timeline: vk::Semaphore,
    device: ash::Device,
    next_value: u64,
    values: Vec<u64>,
    index: usize,
    queue: vk::Queue,
}

impl Executor {
    fn new(gpu: &GpuCore, in_flight: usize) -> Result<Self> {
        unsafe {
            let command_pool = gpu.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(gpu.queue_family_index)
                    .flags(
                        vk::CommandPoolCreateFlags::TRANSIENT
                            | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                    ),
                None,
            )?;
            let command_buffers = gpu.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_buffer_count(in_flight as u32)
                    .command_pool(command_pool),
            )?;
            let timeline = gpu.device.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(
                    &mut vk::SemaphoreTypeCreateInfo::default()
                        .semaphore_type(vk::SemaphoreType::TIMELINE),
                ),
                None,
            )?;
            let executor = Self {
                command_pool,
                command_buffers,
                device: gpu.device.clone(),
                timeline,
                next_value: 0,
                values: vec![0; in_flight],
                index: 0,
                queue: gpu.queue,
            };
            executor.begin_current()?;
            Ok(executor)
        }
    }

    fn begin_current(&self) -> Result<()> {
        unsafe {
            self.device.begin_command_buffer(
                self.cmd(),
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }
        Ok(())
    }

    fn cmd(&self) -> vk::CommandBuffer {
        self.command_buffers[self.index]
    }

    /// Timeline value the command buffer being recorded will signal.
    fn pending_value(&self) -> u64 {
        self.next_value + 1
    }

    /// Full memory barrier: everything recorded earlier on this queue is
    /// finished and visible before anything recorded later. Deliberately blunt.
    fn barrier(&self) {
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd(),
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
    }

    /// Make earlier transfer writes visible to the CPU.
    fn host_barrier(&self) {
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd(),
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
    }

    fn copy(
        &self,
        resources: &mut ResourceManager,
        src: BufferId,
        dst: BufferId,
        region: vk::BufferCopy,
    ) -> Result<()> {
        let value = self.pending_value();
        let src = resources.use_buffer(src, value)?.handle;
        let dst = resources.use_buffer(dst, value)?.handle;
        unsafe {
            self.device.cmd_copy_buffer(self.cmd(), src, dst, &[region]);
        }
        Ok(())
    }

    /// `buffers` must list every buffer the shader reaches by device address.
    fn dispatch<P: NoUninit>(
        &self,
        resources: &mut ResourceManager,
        pipeline: PipelineId,
        buffers: &[BufferId],
        constants: &P,
        group_count: UVec3,
    ) -> Result<()> {
        let value = self.pending_value();
        for &id in buffers {
            resources.use_buffer(id, value)?;
        }
        let pipeline = resources.use_pipeline(pipeline, value)?;
        unsafe {
            self.device.cmd_bind_pipeline(
                self.cmd(),
                vk::PipelineBindPoint::COMPUTE,
                pipeline.handle,
            );
            self.device.cmd_push_constants(
                self.cmd(),
                pipeline.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(constants),
            );
            self.device
                .cmd_dispatch(self.cmd(), group_count.x, group_count.y, group_count.z);
        }
        Ok(())
    }

    fn submit(&mut self, resources: &mut ResourceManager) -> Result<u64> {
        self.submit_with_binary(&[], &[], &[], resources)
    }

    /// WSI needs binary semaphores; the timeline still paces command buffers.
    fn submit_with_binary(
        &mut self,
        wait: &[vk::Semaphore],
        wait_stages: &[vk::PipelineStageFlags],
        signal: &[vk::Semaphore],
        resources: &mut ResourceManager,
    ) -> Result<u64> {
        let value = self.pending_value();
        let wait_values = vec![0; wait.len()];
        let mut signal_semaphores = vec![self.timeline];
        signal_semaphores.extend_from_slice(signal);
        let mut signal_values = vec![value];
        signal_values.resize(signal_semaphores.len(), 0);

        unsafe {
            self.device.end_command_buffer(self.cmd())?;
            let command_buffers = [self.cmd()];
            let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&wait_values)
                .signal_semaphore_values(&signal_values);
            let submit = vk::SubmitInfo::default()
                .command_buffers(&command_buffers)
                .wait_semaphores(wait)
                .wait_dst_stage_mask(wait_stages)
                .signal_semaphores(&signal_semaphores)
                .push_next(&mut timeline_info);
            self.device
                .queue_submit(self.queue, &[submit], vk::Fence::null())?;
        }

        self.next_value = value;
        self.values[self.index] = value;
        self.index = (self.index + 1) % self.command_buffers.len();

        // Wait for the slot to be free, then collect what that completed.
        let completed = self.values[self.index];
        if completed != 0 {
            self.wait(completed)?;
            resources.collect_garbage(completed);
        }
        unsafe {
            self.device
                .reset_command_buffer(self.cmd(), vk::CommandBufferResetFlags::default())?;
        }
        self.begin_current()?;
        Ok(value)
    }

    fn wait(&self, value: u64) -> Result<()> {
        unsafe {
            self.device.wait_semaphores(
                &vk::SemaphoreWaitInfo::default()
                    .semaphores(&[self.timeline])
                    .values(&[value]),
                u64::MAX,
            )?
        }
        Ok(())
    }
}

impl Drop for Executor {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_semaphore(self.timeline, None);
            self.device.destroy_command_pool(self.command_pool, None);
        }
    }
}

// ---------------------------------------------------------------- transfers

struct PendingUpload<'data> {
    buffer: BufferId,
    data: &'data [u8],
}

#[derive(Default)]
struct Uploader<'data> {
    pending: Vec<PendingUpload<'data>>,
}

impl<'data> Uploader<'data> {
    fn add<T: bytemuck::Pod>(
        &mut self,
        resources: &mut ResourceManager,
        name: &str,
        data: &'data [T],
    ) -> Result<BufferId> {
        let data: &[u8] = bytemuck::cast_slice(data);
        let buffer = resources.add_buffer(name, data.len() as u64, MemoryLocation::GpuOnly)?;
        self.pending.push(PendingUpload { buffer, data });
        Ok(buffer)
    }

    /// Record all pending copies. They run with the executor's next submit.
    fn record(&mut self, resources: &mut ResourceManager, executor: &Executor) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let size = self.pending.iter().map(|p| p.data.len() as u64).sum();
        // CpuToGpu memory from gpu-allocator is host coherent: no flush needed.
        let staging = resources.add_buffer("staging", size, MemoryLocation::CpuToGpu)?;

        let mut offset = 0;
        for pending in self.pending.drain(..) {
            let slab = &mut resources
                .buffers
                .get_mut(staging)
                .context("Invalid staging buffer")?
                .allocation;
            let mut mapped = slab.try_as_mapped_slab().context("Couldn't map staging")?;
            let copy = presser::copy_from_slice_to_offset(pending.data, &mut mapped, offset)?;
            executor.copy(
                resources,
                staging,
                pending.buffer,
                vk::BufferCopy::default()
                    .src_offset(copy.copy_start_offset as u64)
                    .size(pending.data.len() as u64),
            )?;
            offset = copy.copy_end_offset;
        }

        // Safe before submit: it is kept until the pending value completes.
        resources.remove_buffer(staging);
        Ok(())
    }
}

struct Downloads {
    buffer: BufferId,
    ranges: HashMap<BufferId, (usize, usize)>,
}

impl Downloads {
    fn get<'a, T: bytemuck::AnyBitPattern>(
        &self,
        resources: &'a ResourceManager,
        id: BufferId,
    ) -> Result<&'a [T]> {
        let mapped = resources
            .buffer(self.buffer)?
            .allocation
            .mapped_slice()
            .context("Couldn't map download buffer")?;
        let (offset, size) = *self.ranges.get(&id).context("Invalid buffer ID")?;
        bytemuck::try_cast_slice(&mapped[offset..][..size])
            .map_err(|e| anyhow!("Bad download cast: {e:?}"))
    }

    fn release(self, resources: &mut ResourceManager) {
        resources.remove_buffer(self.buffer);
    }
}

#[derive(Default)]
struct Downloader {
    pending: Vec<BufferId>,
}

impl Downloader {
    fn add(&mut self, id: BufferId) {
        self.pending.push(id);
    }

    /// Submits and blocks until the data is readable.
    fn download(
        &mut self,
        resources: &mut ResourceManager,
        executor: &mut Executor,
    ) -> Result<Downloads> {
        let mut ranges = HashMap::new();
        let mut copies = Vec::new();
        let mut total = 0u64;
        for id in self.pending.drain(..) {
            let size = resources.buffer(id)?.size;
            ranges.insert(id, (total as usize, size as usize));
            copies.push((id, total, size));
            total = (total + size).next_multiple_of(16);
        }

        // GpuToCpu memory from gpu-allocator is host coherent: no invalidate.
        let buffer = resources.add_buffer("download", total.max(16), MemoryLocation::GpuToCpu)?;

        executor.barrier();
        for (id, offset, size) in copies {
            let region = vk::BufferCopy::default().dst_offset(offset).size(size);
            executor.copy(resources, id, buffer, region)?;
        }
        executor.host_barrier();
        let value = executor.submit(resources)?;
        executor.wait(value)?;

        Ok(Downloads { buffer, ranges })
    }
}

// ---------------------------------------------------------------- presentation

struct PresentContext {
    surface: vk::SurfaceKHR,
    surface_loader: ash::khr::surface::Instance,
    swapchain_loader: ash::khr::swapchain::Device,
}

impl PresentContext {
    fn new(
        gpu: &GpuCore,
        surface: vk::SurfaceKHR,
        surface_loader: ash::khr::surface::Instance,
    ) -> Self {
        let swapchain_loader = ash::khr::swapchain::Device::new(&gpu.instance, &gpu.device);
        Self {
            surface,
            surface_loader,
            swapchain_loader,
        }
    }
}

impl Drop for PresentContext {
    fn drop(&mut self) {
        unsafe {
            self.surface_loader.destroy_surface(self.surface, None);
        }
    }
}

struct Swapchain {
    handle: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    render_finished: Vec<vk::Semaphore>,
    extent: vk::Extent2D,
}

impl Swapchain {
    fn new(
        gpu: &GpuCore,
        present: &PresentContext,
        window: &Window,
        old: vk::SwapchainKHR,
    ) -> Result<Self> {
        unsafe {
            let caps = present
                .surface_loader
                .get_physical_device_surface_capabilities(gpu.physical_device, present.surface)?;
            let formats = present
                .surface_loader
                .get_physical_device_surface_formats(gpu.physical_device, present.surface)?;
            let present_modes = present
                .surface_loader
                .get_physical_device_surface_present_modes(gpu.physical_device, present.surface)?;

            let preferred = [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM];
            let format = preferred
                .iter()
                .find_map(|&wanted| {
                    formats.iter().copied().find(|f| {
                        f.format == wanted && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
                    })
                })
                .or_else(|| formats.first().copied())
                .context("No supported surface formats")?;

            let present_mode = present_modes
                .iter()
                .copied()
                .find(|m| *m == vk::PresentModeKHR::MAILBOX)
                .unwrap_or(vk::PresentModeKHR::FIFO);

            let size = window.inner_size();
            let extent = if caps.current_extent.width != u32::MAX {
                caps.current_extent
            } else {
                vk::Extent2D {
                    width: size
                        .width
                        .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                    height: size
                        .height
                        .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
                }
            };

            let mut min_images = caps.min_image_count + 1;
            if caps.max_image_count > 0 {
                min_images = min_images.min(caps.max_image_count);
            }

            let handle = present.swapchain_loader.create_swapchain(
                &vk::SwapchainCreateInfoKHR::default()
                    .surface(present.surface)
                    .min_image_count(min_images)
                    .image_format(format.format)
                    .image_color_space(format.color_space)
                    .image_extent(extent)
                    .image_array_layers(1)
                    .image_usage(
                        vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    )
                    .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .pre_transform(caps.current_transform)
                    .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                    .present_mode(present_mode)
                    .clipped(true)
                    .old_swapchain(old),
                None,
            )?;

            let images = present.swapchain_loader.get_swapchain_images(handle)?;
            let mut render_finished = Vec::with_capacity(images.len());
            for _ in &images {
                render_finished.push(
                    gpu.device
                        .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?,
                );
            }
            Ok(Self {
                handle,
                images,
                render_finished,
                extent,
            })
        }
    }

    unsafe fn destroy(&mut self, gpu: &GpuCore, present: &PresentContext) {
        unsafe {
            for &s in &self.render_finished {
                gpu.device.destroy_semaphore(s, None);
            }
            present
                .swapchain_loader
                .destroy_swapchain(self.handle, None);
        }
    }
}

struct FrameSync {
    image_available: Vec<vk::Semaphore>,
    frame: usize,
}

impl FrameSync {
    fn new(device: &ash::Device, count: usize) -> Result<Self> {
        let image_available = (0..count)
            .map(|_| unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            image_available,
            frame: 0,
        })
    }

    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for &s in &self.image_available {
                device.destroy_semaphore(s, None);
            }
        }
    }
}

// ---------------------------------------------------------------- renderer

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct PushConstants {
    input: vk::DeviceAddress,
    out: vk::DeviceAddress,
    width: u32,
    height: u32,
    axis: i32,
    _padding: u32,
}

// Field order is drop order: `gpu` outlives Vulkan objects, `window` goes last.
struct Renderer {
    resource_manager: ResourceManager,
    executor: Executor,
    swapchain: Swapchain,
    sync: FrameSync,
    source_image: ImageId,
    image_width: u32,
    image_height: u32,
    present: PresentContext,
    gpu: GpuCore,
    window: Arc<Window>,
}

impl Renderer {
    fn new(window: Arc<Window>) -> Result<Self> {
        let (gpu, surface, surface_loader) = GpuCore::new_windowed(&window)?;
        let present = PresentContext::new(&gpu, surface, surface_loader);
        let mut resources = ResourceManager::new(&gpu)?;
        let mut executor = Executor::new(&gpu, FRAMES_IN_FLIGHT)?;

        let image =
            image::load_from_memory(include_bytes!("../assets/The_Great_Wave_off_Kanagawa.jpg"))?
                .to_rgba8();
        let (width, height) = image.dimensions();

        let mut uploader = Uploader::default();
        let result = uploader.add(&mut resources, "image", image.as_raw())?;
        let scratch = resources.add_buffer(
            "scratch",
            u64::from(width) * u64::from(height) * 4,
            MemoryLocation::GpuOnly,
        )?;
        let pipeline =
            resources.add_pipeline::<PushConstants>(include_bytes!("../shaders/shader.spv"))?;
        let source_image = resources.add_image(
            "source image",
            width,
            height,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
        )?;

        // One command buffer: upload, blur twice, copy into the image.
        uploader.record(&mut resources, &executor)?;

        let groups = UVec3::new(width.div_ceil(16), height.div_ceil(16), 1);
        let result_ptr = resources.buffer(result)?.address;
        let scratch_ptr = resources.buffer(scratch)?.address;
        for (input, out, axis) in [(result_ptr, scratch_ptr, -1), (scratch_ptr, result_ptr, 1)] {
            executor.barrier();
            executor.dispatch(
                &mut resources,
                pipeline,
                &[result, scratch],
                &PushConstants {
                    input,
                    out,
                    width,
                    height,
                    axis,
                    _padding: 0,
                },
                groups,
            )?;
        }

        executor.barrier();
        Self::record_buffer_to_image(
            &gpu,
            &executor,
            &mut resources,
            result,
            source_image,
            vk::Extent3D {
                width,
                height,
                depth: 1,
            },
        )?;

        // Temporaries are released once this submission completes.
        resources.remove_buffer(scratch);
        resources.remove_buffer(result);
        resources.remove_pipeline(pipeline);
        let done = executor.submit(&mut resources)?;
        executor.wait(done)?;
        resources.collect_garbage(done);

        let swapchain = Swapchain::new(&gpu, &present, &window, vk::SwapchainKHR::null())?;
        let sync = FrameSync::new(&gpu.device, FRAMES_IN_FLIGHT)?;

        Ok(Self {
            resource_manager: resources,
            executor,
            swapchain,
            sync,
            source_image,
            image_width: width,
            image_height: height,
            present,
            gpu,
            window,
        })
    }

    fn recreate_swapchain(&mut self) -> Result<()> {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        unsafe {
            self.gpu.device.device_wait_idle()?;
        }
        let new = Swapchain::new(
            &self.gpu,
            &self.present,
            &self.window,
            self.swapchain.handle,
        )?;
        let mut old = std::mem::replace(&mut self.swapchain, new);
        unsafe { old.destroy(&self.gpu, &self.present) };
        Ok(())
    }

    fn record_buffer_to_image(
        gpu: &GpuCore,
        executor: &Executor,
        resources: &mut ResourceManager,
        buffer: BufferId,
        image: ImageId,
        extent: vk::Extent3D,
    ) -> Result<()> {
        let cmd = executor.cmd();
        let value = executor.pending_value();
        let buffer = resources.use_buffer(buffer, value)?.handle;
        let image = resources.use_image(image, value)?.handle;

        Self::transition(
            &gpu.device,
            cmd,
            image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            (vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE),
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(COLOR_LAYERS)
            .image_extent(extent);
        unsafe {
            gpu.device.cmd_copy_buffer_to_image(
                cmd,
                buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
        Self::transition(
            &gpu.device,
            cmd,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            (
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
            ),
        );
        Ok(())
    }

    /// Image layout transition within the transfer stage.
    fn transition(
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
        (src_access, dst_access): (vk::AccessFlags, vk::AccessFlags),
    ) {
        let barrier = vk::ImageMemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)
            .old_layout(old)
            .new_layout(new)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(COLOR_RANGE);
        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        }
    }

    fn record_present(&mut self, image_index: u32) -> Result<()> {
        let cmd = self.executor.cmd();
        let value = self.executor.pending_value();
        let source = self
            .resource_manager
            .use_image(self.source_image, value)?
            .handle;
        let device = &self.gpu.device;
        let target = self.swapchain.images[image_index as usize];
        let extent = self.swapchain.extent;

        // Letterbox: scale to fit, centred.
        let (img_w, img_h) = (self.image_width as f32, self.image_height as f32);
        let scale = (extent.width as f32 / img_w).min(extent.height as f32 / img_h);
        let dst_w = ((img_w * scale).round() as u32).clamp(1, extent.width);
        let dst_h = ((img_h * scale).round() as u32).clamp(1, extent.height);
        let off_x = ((extent.width - dst_w) / 2) as i32;
        let off_y = ((extent.height - dst_h) / 2) as i32;

        Self::transition(
            device,
            cmd,
            target,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            (vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE),
        );

        unsafe {
            device.cmd_clear_color_image(
                cmd,
                target,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
                &[COLOR_RANGE],
            );
        }
        // Order the clear before the blit.
        self.executor.barrier();

        let blit = vk::ImageBlit::default()
            .src_subresource(COLOR_LAYERS)
            .src_offsets([
                vk::Offset3D::default(),
                vk::Offset3D {
                    x: self.image_width as i32,
                    y: self.image_height as i32,
                    z: 1,
                },
            ])
            .dst_subresource(COLOR_LAYERS)
            .dst_offsets([
                vk::Offset3D {
                    x: off_x,
                    y: off_y,
                    z: 0,
                },
                vk::Offset3D {
                    x: off_x + dst_w as i32,
                    y: off_y + dst_h as i32,
                    z: 1,
                },
            ]);
        unsafe {
            device.cmd_blit_image(
                cmd,
                source,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                target,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[blit],
                vk::Filter::LINEAR,
            );
        }

        Self::transition(
            device,
            cmd,
            target,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
            (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::empty()),
        );
        Ok(())
    }

    fn draw(&mut self) -> Result<()> {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }

        let image_available = self.sync.image_available[self.sync.frame];
        let acquire = unsafe {
            self.present.swapchain_loader.acquire_next_image(
                self.swapchain.handle,
                u64::MAX,
                image_available,
                vk::Fence::null(),
            )
        };
        let (image_index, suboptimal) = match acquire {
            Ok(v) => v,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return self.recreate_swapchain(),
            Err(e) => return Err(e.into()),
        };
        let render_finished = self.swapchain.render_finished[image_index as usize];

        self.record_present(image_index)?;
        self.executor.submit_with_binary(
            &[image_available],
            &[vk::PipelineStageFlags::TRANSFER],
            &[render_finished],
            &mut self.resource_manager,
        )?;
        self.sync.frame = (self.sync.frame + 1) % FRAMES_IN_FLIGHT;

        let presented = unsafe {
            self.present.swapchain_loader.queue_present(
                self.gpu.queue,
                &vk::PresentInfoKHR::default()
                    .wait_semaphores(&[render_finished])
                    .swapchains(&[self.swapchain.handle])
                    .image_indices(&[image_index]),
            )
        };
        match presented {
            Ok(false) if !suboptimal => Ok(()),
            Ok(_) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.recreate_swapchain(),
            Err(e) => Err(e.into()),
        }
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.gpu.device.device_wait_idle();
        }
        self.sync.destroy(&self.gpu.device);
        unsafe {
            self.swapchain.destroy(&self.gpu, &self.present);
        }
        // The rest is destroyed by field Drop impls, in declaration order.
    }
}

// ---------------------------------------------------------------- app

#[derive(Default)]
struct App {
    renderer: Option<Renderer>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.renderer.is_some() {
            return;
        }
        let window = match event_loop.create_window(
            Window::default_attributes()
                .with_title("vulkanikov")
                .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0)),
        ) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                eprintln!("window error: {e}");
                event_loop.exit();
                return;
            }
        };
        match Renderer::new(window) {
            Ok(r) => {
                r.window.request_redraw();
                self.renderer = Some(r);
            }
            Err(e) => {
                eprintln!("renderer init error: {e:#}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(_) => {
                if let Err(e) = renderer.recreate_swapchain() {
                    eprintln!("resize error: {e:#}");
                    event_loop.exit();
                } else {
                    renderer.window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = renderer.draw() {
                    eprintln!("draw error: {e:#}");
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(r) = &self.renderer {
            r.window.request_redraw();
        }
    }
}

fn main() -> Result<()> {
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::default();
    event_loop.run_app(&mut app)?;
    Ok(())
}
