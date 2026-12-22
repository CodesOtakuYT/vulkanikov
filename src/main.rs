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
use image::ColorType;
use slotmap::{SlotMap, new_key_type};
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    raw_window_handle::{HasDisplayHandle, HasWindowHandle},
    window::{Window, WindowId},
};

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
                        let has_queue = p.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                            && p.queue_flags.contains(vk::QueueFlags::COMPUTE);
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
    width: u32,
    height: u32,
    format: vk::Format,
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
    fn new(gpu: &GpuCore) -> Result<ResourceManager> {
        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: gpu.instance.clone(),
            device: gpu.device.clone(),
            physical_device: gpu.physical_device,
            debug_settings: AllocatorDebugSettings::default(),
            buffer_device_address: true,
            allocation_sizes: AllocationSizes::default(),
        })?;
        let buffers = SlotMap::default();
        let pipelines = SlotMap::default();
        let images = SlotMap::default();
        Ok(Self {
            buffers,
            allocator,
            device: gpu.device.clone(),
            pipelines,
            images,
            retired: Vec::new(),
        })
    }

    fn create_buffer(&mut self, name: &str, size: u64, location: MemoryLocation) -> Result<Buffer> {
        unsafe {
            let buffer = self.device.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(
                    vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                        | vk::BufferUsageFlags::TRANSFER_DST
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::STORAGE_BUFFER,
                ),
                None,
            )?;

            let allocation = self.allocator.allocate(&AllocationCreateDesc {
                name: name,
                requirements: self.device.get_buffer_memory_requirements(buffer),
                location,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })?;

            self.device
                .bind_buffer_memory(buffer, allocation.memory(), allocation.offset())?;

            let address = self
                .device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));

            Ok(Buffer {
                handle: buffer,
                allocation,
                size,
                address,
                last_used: 0,
            })
        }
    }

    fn add_buffer(
        &mut self,
        name: &str,
        size: u64,
        location: MemoryLocation,
    ) -> Result<(vk::DeviceAddress, BufferId)> {
        let buffer = self.create_buffer(name, size, location)?;
        Ok((buffer.address, self.buffers.insert(buffer)))
    }

    fn destroy_buffer(
        device: &ash::Device,
        allocator: &mut Allocator,
        buffer: Buffer,
    ) -> Result<()> {
        let Buffer {
            handle, allocation, ..
        } = buffer;
        unsafe { device.destroy_buffer(handle, None) };
        allocator.free(allocation)?;

        Ok(())
    }

    fn remove_buffer(&mut self, id: BufferId) -> Result<()> {
        self.retire_buffer(id);
        Ok(())
    }

    fn get_buffer(&self, id: BufferId) -> Result<&Buffer> {
        self.buffers.get(id).context("Invalid buffer ID")
    }

    fn get_buffers<'a>(
        &self,
        ids: impl Iterator<Item = &'a BufferId>,
    ) -> impl Iterator<Item = Result<&Buffer>> {
        ids.map(|id| self.get_buffer(*id))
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
            let requirements = self.device.get_image_memory_requirements(handle);
            let allocation = self.allocator.allocate(&AllocationCreateDesc {
                name,
                requirements,
                location: MemoryLocation::GpuOnly,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })?;
            self.device
                .bind_image_memory(handle, allocation.memory(), allocation.offset())?;
            Ok(self.images.insert(GpuImage {
                handle,
                allocation,
                width,
                height,
                format,
                last_used: 0,
            }))
        }
    }

    fn get_image(&self, id: ImageId) -> Result<&GpuImage> {
        self.images.get(id).context("Invalid image ID")
    }

    fn destroy_image_res(
        device: &ash::Device,
        allocator: &mut Allocator,
        image: GpuImage,
    ) -> Result<()> {
        unsafe {
            device.destroy_image(image.handle, None);
        }
        allocator.free(image.allocation)?;
        Ok(())
    }

    fn mark_buffer_used(&mut self, id: BufferId, value: u64) {
        if let Some(b) = self.buffers.get_mut(id) {
            b.last_used = b.last_used.max(value);
        }
    }

    fn mark_image_used(&mut self, id: ImageId, value: u64) {
        if let Some(i) = self.images.get_mut(id) {
            i.last_used = i.last_used.max(value);
        }
    }

    fn mark_pipeline_used(&mut self, id: PipelineId, value: u64) {
        if let Some(p) = self.pipelines.get_mut(id) {
            p.last_used = p.last_used.max(value);
        }
    }

    fn retire_buffer(&mut self, id: BufferId) {
        if let Some(buffer) = self.buffers.remove(id) {
            self.retired
                .push((buffer.last_used, RetiredResource::Buffer(buffer)));
        }
    }

    fn retire_image(&mut self, id: ImageId) {
        if let Some(image) = self.images.remove(id) {
            self.retired
                .push((image.last_used, RetiredResource::Image(image)));
        }
    }

    fn retire_pipeline(&mut self, id: PipelineId) {
        if let Some(pipeline) = self.pipelines.remove(id) {
            self.retired
                .push((pipeline.last_used, RetiredResource::Pipeline(pipeline)));
        }
    }

    /// Destroy retired resources whose last-used timeline value has completed.
    /// Garbage collection is done right before waiting on a timeline value.
    fn collect_garbage(&mut self, completed_value: u64) {
        let mut i = 0;
        while i < self.retired.len() {
            if self.retired[i].0 <= completed_value {
                let (_value, res) = self.retired.swap_remove(i);
                match res {
                    RetiredResource::Buffer(buffer) => {
                        let _ = Self::destroy_buffer(&self.device, &mut self.allocator, buffer);
                    }
                    RetiredResource::Image(image) => {
                        let _ = Self::destroy_image_res(&self.device, &mut self.allocator, image);
                    }
                    RetiredResource::Pipeline(pipeline) => unsafe {
                        self.device.destroy_pipeline(pipeline.handle, None);
                        self.device.destroy_pipeline_layout(pipeline.layout, None);
                    },
                }
            } else {
                i += 1;
            }
        }
    }

    fn create_pipeline<P>(&self, bytes: &[u8]) -> Result<Pipeline> {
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

            let handle = self
                .device
                .create_compute_pipelines(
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
                )
                .map_err(|(_, r)| r)?[0];

            self.device.destroy_shader_module(module, None);

            Ok(Pipeline {
                handle,
                layout,
                last_used: 0,
            })
        }
    }

    fn add_pipeline<P>(&mut self, bytes: &[u8]) -> Result<PipelineId> {
        Ok(self.pipelines.insert(self.create_pipeline::<P>(bytes)?))
    }

    fn remove_pipeline(&mut self, id: PipelineId) {
        if let Some(pipeline) = self.pipelines.remove(id) {
            unsafe {
                self.device.destroy_pipeline(pipeline.handle, None);
                self.device.destroy_pipeline_layout(pipeline.layout, None);
            }
        };
    }

    fn get_pipeline(&self, id: PipelineId) -> &Pipeline {
        &self.pipelines[id]
    }
}

impl Drop for ResourceManager {
    fn drop(&mut self) {
        let retired = std::mem::take(&mut self.retired);
        for (_value, res) in retired {
            match res {
                RetiredResource::Buffer(buffer) => {
                    let _ = Self::destroy_buffer(&self.device, &mut self.allocator, buffer);
                }
                RetiredResource::Image(image) => {
                    let _ = Self::destroy_image_res(&self.device, &mut self.allocator, image);
                }
                RetiredResource::Pipeline(pipeline) => unsafe {
                    self.device.destroy_pipeline(pipeline.handle, None);
                    self.device.destroy_pipeline_layout(pipeline.layout, None);
                },
            }
        }
        for (_id, image) in self.images.drain() {
            let _ = Self::destroy_image_res(&self.device, &mut self.allocator, image);
        }
        for (_id, buffer) in self.buffers.drain() {
            let _ = Self::destroy_buffer(&self.device, &mut self.allocator, buffer);
        }
        for (_id, pipeline) in self.pipelines.drain() {
            unsafe {
                self.device.destroy_pipeline(pipeline.handle, None);
                self.device.destroy_pipeline_layout(pipeline.layout, None);
            }
        }
    }
}

struct PendingUpload<'data> {
    buffer: vk::Buffer,
    data: &'data [u8],
}

struct Uploader<'data> {
    pending: Vec<PendingUpload<'data>>,
}

impl<'data> Uploader<'data> {
    fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    fn add<T: bytemuck::Pod>(
        &mut self,
        resource_manager: &mut ResourceManager,
        name: &str,
        data: &'data [T],
    ) -> Result<(vk::DeviceAddress, BufferId)> {
        let buffer = resource_manager.create_buffer(
            name,
            std::mem::size_of_val(data) as u64,
            MemoryLocation::GpuOnly,
        )?;

        self.pending.push(PendingUpload {
            buffer: buffer.handle,
            data: bytemuck::cast_slice(data),
        });

        Ok((buffer.address, resource_manager.buffers.insert(buffer)))
    }

    fn upload(
        &mut self,
        resource_manager: &mut ResourceManager,
        executor: &mut Executor,
        wait: Option<u64>,
    ) -> Result<(u64, BufferId)> {
        let size = self
            .pending
            .iter()
            .map(|p| std::mem::size_of_val(p.data) as u64)
            .sum();

        let mut upload_buffer: Buffer =
            resource_manager.create_buffer("staging buffer", size, MemoryLocation::CpuToGpu)?;

        let mut mapped = upload_buffer
            .allocation
            .try_as_mapped_slab()
            .context("Couldn't map allocation")?;

        let mut offset = 0;
        for pending in &self.pending {
            let s = std::mem::size_of_val(pending.data) as u64;
            let copy = presser::copy_from_slice_to_offset(pending.data, &mut mapped, offset)?;
            executor.copy(
                upload_buffer.handle,
                pending.buffer,
                s,
                copy.copy_start_offset as u64,
                0,
            );
            offset = copy.copy_end_offset;
        }

        // let is_coherent = upload_buffer
        //     .allocation
        //     .memory_properties()
        //     .contains(vk::MemoryPropertyFlags::HOST_COHERENT);

        // if !is_coherent {
        //     // TODO: non coherent atom size alignment
        //     unsafe {
        //         resource_manager.device.flush_mapped_memory_ranges(&[
        //             vk::MappedMemoryRange::default()
        //                 .memory(upload_buffer.allocation.memory())
        //                 .size(upload_buffer.allocation.size())
        //                 .offset(upload_buffer.allocation.offset()),
        //         ])?
        //     };
        // }

        let value = executor.execute(wait, resource_manager)?;

        Ok((value, resource_manager.buffers.insert(upload_buffer)))
    }
}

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
            gpu.device.begin_command_buffer(
                command_buffers[0],
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let timeline = gpu.device.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(
                    &mut vk::SemaphoreTypeCreateInfo::default()
                        .semaphore_type(vk::SemaphoreType::TIMELINE),
                ),
                None,
            )?;
            Ok(Self {
                command_pool,
                command_buffers,
                device: gpu.device.clone(),
                timeline,
                next_value: 0,
                values: vec![0; in_flight],
                index: 0,
                queue: gpu.queue,
            })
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

    fn pending_value(&self) -> u64 {
        self.next_value + 1
    }

    fn copy(&self, src: vk::Buffer, dst: vk::Buffer, size: u64, src_offset: u64, dst_offset: u64) {
        unsafe {
            self.device.cmd_copy_buffer(
                self.cmd(),
                src,
                dst,
                &[vk::BufferCopy::default()
                    .size(size)
                    .src_offset(src_offset)
                    .dst_offset(dst_offset)],
            );
        }
    }

    fn dispatch<P: NoUninit>(
        &self,
        pipeline: &Pipeline,
        constants: &P,
        group_count: UVec3,
    ) -> Result<()> {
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

    fn execute(
        &mut self,
        wait: Option<u64>,
        resource_manager: &mut ResourceManager,
    ) -> Result<u64> {
        self.execute_with_binary(wait, &[], &[], &[], resource_manager)
    }

    /// Submit the current command buffer for presentation.
    /// WSI boundary uses binary semaphores; timeline semaphore still paces in-flight command buffers.
    fn submit_present(
        &mut self,
        image_available: vk::Semaphore,
        wait_stage: vk::PipelineStageFlags,
        render_finished: vk::Semaphore,
        resource_manager: &mut ResourceManager,
    ) -> Result<u64> {
        self.execute_with_binary(
            None,
            &[image_available],
            &[wait_stage],
            &[render_finished],
            resource_manager,
        )
    }

    fn execute_with_binary(
        &mut self,
        wait_timeline: Option<u64>,
        wait_binary: &[vk::Semaphore],
        wait_stages: &[vk::PipelineStageFlags],
        signal_binary: &[vk::Semaphore],
        resource_manager: &mut ResourceManager,
    ) -> Result<u64> {
        self.next_value += 1;
        let value = self.next_value;
        let mut wait_semaphores = Vec::new();
        let mut wait_values = Vec::new();
        let mut dst_stages = Vec::new();
        if let Some(w) = wait_timeline {
            wait_semaphores.push(self.timeline);
            wait_values.push(w);
            dst_stages.push(vk::PipelineStageFlags::ALL_COMMANDS);
        }
        for (&s, &stage) in wait_binary.iter().zip(wait_stages.iter()) {
            wait_semaphores.push(s);
            wait_values.push(0);
            dst_stages.push(stage);
        }
        let mut signal_semaphores = vec![self.timeline];
        let mut signal_values = vec![value];
        for &s in signal_binary {
            signal_semaphores.push(s);
            signal_values.push(0);
        }

        unsafe {
            self.device.end_command_buffer(self.cmd())?;
            let cmd = self.cmd();
            let command_buffers = [cmd];
            let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&wait_values)
                .signal_semaphore_values(&signal_values);
            let submit = vk::SubmitInfo::default()
                .command_buffers(&command_buffers)
                .wait_semaphores(&wait_semaphores)
                .wait_dst_stage_mask(&dst_stages)
                .signal_semaphores(&signal_semaphores)
                .push_next(&mut timeline_info);
            self.device
                .queue_submit(self.queue, &[submit], vk::Fence::null())?;
            self.values[self.index] = value;
            self.index = (self.index + 1) % self.command_buffers.len();
            let new_value = self.values[self.index];
            if new_value != 0 {
                // Garbage collection is done right before waiting, when we know this slot's value is completed.
                resource_manager.collect_garbage(new_value);
                self.wait(new_value)?;
            }
            self.device
                .reset_command_buffer(self.cmd(), vk::CommandBufferResetFlags::default())?;
            self.begin_current()?;
        }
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

struct Downloads {
    buffer: BufferId,
    ranges: HashMap<BufferId, (usize, usize)>,
}

impl Downloads {
    fn get<'a, T: bytemuck::AnyBitPattern>(
        &self,
        resource_manager: &'a ResourceManager,
        id: BufferId,
    ) -> Result<&'a [T]> {
        let buffer = resource_manager.get_buffer(self.buffer)?;
        let mapped = buffer
            .allocation
            .mapped_slice()
            .context("Couldn't map download buffer")?;
        let (offset, size) = *self.ranges.get(&id).context("Invalid Buffer ID")?;
        Ok(bytemuck::cast_slice(&mapped[offset..][..size]))
    }
}

#[derive(Default)]
struct Downloader {
    pending: Vec<BufferId>,
}

impl Downloader {
    fn new() -> Self {
        Self::default()
    }

    fn add(&mut self, id: BufferId) {
        self.pending.push(id);
    }

    fn download(
        &mut self,
        resource_manager: &mut ResourceManager,
        executor: &mut Executor,
        wait: Option<u64>,
    ) -> Result<Downloads> {
        let ids = std::mem::take(&mut self.pending);
        let buffers = resource_manager
            .get_buffers(ids.iter())
            .map(|b| b.map(|b| (b.handle, b.size)))
            .collect::<Result<Vec<(vk::Buffer, u64), _>>>()?;
        let total_size = buffers.iter().map(|(b, s)| *s).sum();
        let download_buffer = resource_manager.create_buffer(
            "download buffer",
            total_size,
            MemoryLocation::GpuToCpu,
        )?;

        let mut offset = 0;
        let mut ranges = HashMap::new();

        for ((buffer, size), id) in buffers.iter().copied().zip(ids.iter().copied()) {
            executor.copy(buffer, download_buffer.handle, size, 0, offset);
            ranges.insert(id, (offset as usize, size as usize));
            offset += size;
        }

        // Mark source buffers as used by this submission.
        let submit = executor.pending_value();
        for &id in &ids {
            resource_manager.mark_buffer_used(id, submit);
        }
        let download_id = resource_manager.buffers.insert(download_buffer);
        resource_manager.mark_buffer_used(download_id, submit);
        let value = executor.execute(wait, resource_manager)?;
        executor.wait(value)?;

        let is_coherent = resource_manager
            .get_buffer(download_id)?
            .allocation
            .memory_properties()
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT);

        if !is_coherent {
            // TODO: non coherent atom size alignment
            let buffer = resource_manager.get_buffer(download_id)?;
            unsafe {
                resource_manager.device.invalidate_mapped_memory_ranges(&[
                    vk::MappedMemoryRange::default()
                        .memory(buffer.allocation.memory())
                        .size(buffer.allocation.size())
                        .offset(buffer.allocation.offset()),
                ])?
            };
        }

        Ok(Downloads {
            buffer: download_id,
            ranges,
        })
    }
}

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

const FRAMES_IN_FLIGHT: usize = 2;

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
    format: vk::Format,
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

            let format = formats
                .iter()
                .copied()
                .find(|f| {
                    f.format == vk::Format::R8G8B8A8_UNORM
                        && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
                })
                .or_else(|| {
                    formats.iter().copied().find(|f| {
                        f.format == vk::Format::B8G8R8A8_UNORM
                            && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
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

            let min_images = if caps.max_image_count > 0 {
                (caps.min_image_count + 1).min(caps.max_image_count)
            } else {
                caps.min_image_count + 1
            };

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
                format: format.format,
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
        unsafe {
            let mut image_available = Vec::with_capacity(count);
            for _ in 0..count {
                image_available
                    .push(device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?);
            }
            Ok(Self {
                image_available,
                frame: 0,
            })
        }
    }

    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for &s in &self.image_available {
                device.destroy_semaphore(s, None);
            }
        }
    }
}

struct Renderer {
    window: Arc<Window>,
    resource_manager: ResourceManager,
    executor: Executor,
    swapchain: Swapchain,
    sync: FrameSync,
    result_buffer: BufferId,
    result_ptr: vk::DeviceAddress,
    scratch_buffer: BufferId,
    scratch_ptr: vk::DeviceAddress,
    pipeline: PipelineId,
    source_image: ImageId,
    image_width: u32,
    image_height: u32,
    present: PresentContext,
    gpu: GpuCore,
}

impl Renderer {
    fn new(window: Arc<Window>) -> Result<Self> {
        let (gpu, surface, surface_loader) = GpuCore::new_windowed(&window)?;
        let present = PresentContext::new(&gpu, surface, surface_loader);
        let mut resource_manager = ResourceManager::new(&gpu)?;
        let mut executor = Executor::new(&gpu, FRAMES_IN_FLIGHT)?;

        let image =
            image::load_from_memory(include_bytes!("../assets/The_Great_Wave_off_Kanagawa.jpg"))?
                .to_rgba8();
        let (image_width, image_height) = image.dimensions();

        let mut uploader = Uploader::new();
        let (result_ptr, result_buffer) =
            uploader.add(&mut resource_manager, "image", image.as_raw())?;
        let (scratch_ptr, scratch_buffer) = resource_manager.add_buffer(
            "scratch",
            (image_width * image_height * 4).into(),
            MemoryLocation::GpuOnly,
        )?;
        let (upload, _upload_buffer) =
            uploader.upload(&mut resource_manager, &mut executor, None)?;
        drop(image);

        let pipeline = resource_manager
            .add_pipeline::<PushConstants>(include_bytes!("../shaders/shader.spv"))?;

        executor.dispatch(
            resource_manager.get_pipeline(pipeline),
            &PushConstants {
                input: result_ptr,
                out: scratch_ptr,
                width: image_width,
                height: image_height,
                axis: -1,
                _padding: 0,
            },
            UVec3::new(image_width.div_ceil(16), image_height.div_ceil(16), 1),
        )?;
        resource_manager.mark_buffer_used(result_buffer, upload);
        resource_manager.mark_buffer_used(scratch_buffer, upload);
        resource_manager.mark_pipeline_used(pipeline, upload);
        let horizontal_blur = executor.execute(Some(upload), &mut resource_manager)?;

        executor.dispatch(
            resource_manager.get_pipeline(pipeline),
            &PushConstants {
                input: scratch_ptr,
                out: result_ptr,
                width: image_width,
                height: image_height,
                axis: 1,
                _padding: 0,
            },
            UVec3::new(image_width.div_ceil(16), image_height.div_ceil(16), 1),
        )?;
        resource_manager.mark_buffer_used(result_buffer, horizontal_blur);
        resource_manager.mark_buffer_used(scratch_buffer, horizontal_blur);
        resource_manager.mark_pipeline_used(pipeline, horizontal_blur);
        let vertical_blur = executor.execute(Some(horizontal_blur), &mut resource_manager)?;

        let source_image = resource_manager.add_image(
            "source image",
            image_width,
            image_height,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
        )?;
        Self::record_upload_to_image(
            &gpu,
            &executor,
            &resource_manager,
            result_buffer,
            source_image,
            image_width,
            image_height,
        )?;
        resource_manager.mark_buffer_used(result_buffer, vertical_blur);
        resource_manager.mark_image_used(source_image, vertical_blur);
        let upload_done = executor.execute(Some(vertical_blur), &mut resource_manager)?;
        executor.wait(upload_done)?;

        let swapchain = Swapchain::new(&gpu, &present, &window, vk::SwapchainKHR::null())?;
        let sync = FrameSync::new(&gpu.device, FRAMES_IN_FLIGHT)?;

        Ok(Self {
            window,
            resource_manager,
            executor,
            swapchain,
            sync,
            result_buffer,
            result_ptr,
            scratch_buffer,
            scratch_ptr,
            pipeline,
            source_image,
            image_width,
            image_height,
            present,
            gpu,
        })
    }

    fn recreate_swapchain(&mut self) -> Result<()> {
        unsafe {
            self.gpu.device.device_wait_idle()?;
        }
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        let old_handle = self.swapchain.handle;
        let new_swapchain = Swapchain::new(&self.gpu, &self.present, &self.window, old_handle)?;
        unsafe {
            for &s in &self.swapchain.render_finished {
                self.gpu.device.destroy_semaphore(s, None);
            }
            self.present
                .swapchain_loader
                .destroy_swapchain(old_handle, None);
        }
        self.swapchain = new_swapchain;
        Ok(())
    }

    fn record_upload_to_image(
        gpu: &GpuCore,
        executor: &Executor,
        resource_manager: &ResourceManager,
        buffer_id: BufferId,
        image_id: ImageId,
        width: u32,
        height: u32,
    ) -> Result<()> {
        let cmd = executor.cmd();
        let buffer = resource_manager.get_buffer(buffer_id)?;
        let image = resource_manager.get_image(image_id)?;
        let subresource = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        unsafe {
            let to_transfer = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(image.handle)
                .subresource_range(subresource);
            gpu.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_transfer],
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                });
            gpu.device.cmd_copy_buffer_to_image(
                cmd,
                buffer.handle,
                image.handle,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            let to_src = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(image.handle)
                .subresource_range(subresource);
            gpu.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_src],
            );
        }
        Ok(())
    }

    fn record_present(&self, image_index: u32) -> Result<()> {
        let cmd = self.executor.cmd();
        let device = &self.gpu.device;
        let image = self.swapchain.images[image_index as usize];
        let extent = self.swapchain.extent;

        let img_w = self.image_width as f32;
        let img_h = self.image_height as f32;
        let win_w = extent.width.max(1) as f32;
        let win_h = extent.height.max(1) as f32;
        let scale = (win_w / img_w).min(win_h / img_h);
        let dst_w = (img_w * scale).round().max(1.0) as u32;
        let dst_h = (img_h * scale).round().max(1.0) as u32;
        let off_x = ((extent.width.saturating_sub(dst_w)) / 2) as i32;
        let off_y = ((extent.height.saturating_sub(dst_h)) / 2) as i32;

        let subresource = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };

        unsafe {
            let to_transfer = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(image)
                .subresource_range(subresource);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_transfer],
            );

            // Clear to black (letterbox bars) then blit scaled image.
            device.cmd_clear_color_image(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
                &[subresource],
            );

            let clear_to_blit = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(image)
                .subresource_range(subresource);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[clear_to_blit],
            );

            let blit = vk::ImageBlit::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .src_offsets([
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: self.image_width as i32,
                        y: self.image_height as i32,
                        z: 1,
                    },
                ])
                .dst_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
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
            let source_image = self.resource_manager.get_image(self.source_image)?;
            device.cmd_blit_image(
                cmd,
                source_image.handle,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[blit],
                vk::Filter::LINEAR,
            );

            let to_present = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::empty())
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .image(image)
                .subresource_range(subresource);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_present],
            );
        }
        Ok(())
    }

    fn draw(&mut self) -> Result<()> {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }

        let frame = self.sync.frame % FRAMES_IN_FLIGHT;
        let image_available = self.sync.image_available[frame];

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
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.recreate_swapchain()?;
                return Ok(());
            }
            Err(e) => return Err(e.into()),
        };
        let render_finished = self.swapchain.render_finished[image_index as usize];

        self.record_present(image_index)?;
        let submit_value = self.executor.pending_value();
        self.resource_manager
            .mark_image_used(self.source_image, submit_value);
        self.executor.submit_present(
            image_available,
            vk::PipelineStageFlags::TRANSFER,
            render_finished,
            &mut self.resource_manager,
        )?;

        let present = unsafe {
            self.present.swapchain_loader.queue_present(
                self.gpu.queue,
                &vk::PresentInfoKHR::default()
                    .wait_semaphores(&[render_finished])
                    .swapchains(&[self.swapchain.handle])
                    .image_indices(&[image_index]),
            )
        };
        match present {
            Ok(false) if !suboptimal => {}
            Ok(true) | Ok(false) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                if suboptimal
                    || matches!(present, Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR))
                {
                    self.recreate_swapchain()?;
                }
            }
            Err(vk::Result::SUBOPTIMAL_KHR) => {
                self.recreate_swapchain()?;
            }
            Err(e) => return Err(e.into()),
        }

        self.sync.frame = self.sync.frame.wrapping_add(1);
        Ok(())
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
        // Remaining Vulkan objects are destroyed by field Drop impls:
        // resource_manager (images/buffers/pipelines/allocations), executor (pool+timeline),
        // present (surface), then gpu (device/instance). gpu is declared last in Renderer.
    }
}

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
