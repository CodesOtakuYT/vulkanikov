#![allow(unused)]
#![deny(unused_must_use)]

use std::collections::HashMap;

use anyhow::{Context, Result};
use ash::vk;
use bytemuck::NoUninit;
use glam::UVec3;
use gpu_allocator::{
    AllocationSizes, AllocatorDebugSettings, MemoryLocation,
    vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc},
};
use image::ColorType;
use slotmap::{SlotMap, new_key_type};

struct Gpu {
    queue: vk::Queue,
    device: ash::Device,
    queue_family_index: u32,
    physical_device: vk::PhysicalDevice,
    instance: ash::Instance,
    entry: ash::Entry,
}

impl Gpu {
    fn new() -> Result<Self> {
        unsafe {
            let entry = ash::Entry::load()?;

            let instance = entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(
                    &vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3),
                ),
                None,
            )?;

            let physical_device = instance
                .enumerate_physical_devices()?
                .into_iter()
                .next()
                .context("No suitable physical devices")?;

            let queue_family_index = 0;

            let mut vulkan12 = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(true)
                .timeline_semaphore(true)
                .shader_int8(true);

            let device = instance.create_device(
                physical_device,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&[vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(queue_family_index)
                        .queue_priorities(&[1.0])])
                    .push_next(&mut vulkan12),
                None,
            )?;

            let queue = device.get_device_queue(queue_family_index, 0);

            Ok(Self {
                queue,
                device,
                queue_family_index,
                physical_device,
                instance,
                entry,
            })
        }
    }
}

impl Drop for Gpu {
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
}

struct Buffer {
    address: vk::DeviceAddress,
    size: u64,
    handle: vk::Buffer,
    allocation: Allocation,
}

struct Pipeline {
    handle: vk::Pipeline,
    layout: vk::PipelineLayout,
}

struct ResourceManager {
    buffers: SlotMap<BufferId, Buffer>,
    pipelines: SlotMap<PipelineId, Pipeline>,
    allocator: Allocator,
    device: ash::Device,
}

impl ResourceManager {
    fn new(gpu: &Gpu) -> Result<ResourceManager> {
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
        Ok(Self {
            buffers,
            allocator,
            device: gpu.device.clone(),
            pipelines,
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
        if let Some(buffer) = self.buffers.remove(id) {
            Self::destroy_buffer(&self.device, &mut self.allocator, buffer)?;
        }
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

            Ok(Pipeline { handle, layout })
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
        for (_id, mut buffer) in self.buffers.drain() {
            _ = Self::destroy_buffer(&self.device, &mut self.allocator, buffer);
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

        let value = executor.execute(wait)?;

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
    fn new(gpu: &Gpu, in_flight: usize) -> Result<Self> {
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

    fn cmd(&self) -> vk::CommandBuffer {
        self.command_buffers[self.index]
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

    fn execute(&mut self, wait: Option<u64>) -> Result<u64> {
        self.next_value += 1;
        let value = self.next_value;
        unsafe {
            self.device.end_command_buffer(self.cmd())?;
            self.device.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default()
                    .command_buffers(&[self.cmd()])
                    .wait_semaphores(wait.map(|_| self.timeline).as_slice())
                    .signal_semaphores(&[self.timeline])
                    .wait_dst_stage_mask(
                        wait.map(|_| vk::PipelineStageFlags::ALL_COMMANDS)
                            .as_slice(),
                    )
                    .push_next(
                        &mut vk::TimelineSemaphoreSubmitInfo::default()
                            .wait_semaphore_values(wait.as_slice())
                            .signal_semaphore_values(&[value]),
                    )],
                vk::Fence::null(),
            )?;
            self.values[self.index] = value;
            self.index = (self.index + 1) % self.command_buffers.len();
            let new_value = self.values[self.index];
            if (new_value != 0) {
                self.wait(new_value)?;
            }
            self.device
                .reset_command_buffer(self.cmd(), vk::CommandBufferResetFlags::default())?;
            self.device.begin_command_buffer(
                self.cmd(),
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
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

        for ((buffer, size), id) in buffers.iter().copied().zip(ids) {
            executor.copy(buffer, download_buffer.handle, size, 0, offset);
            ranges.insert(id, (offset as usize, size as usize));
            offset += size;
        }

        let value = executor.execute(wait)?;
        executor.wait(value)?;

        let is_coherent = download_buffer
            .allocation
            .memory_properties()
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT);

        if !is_coherent {
            // TODO: non coherent atom size alignment
            unsafe {
                resource_manager.device.invalidate_mapped_memory_ranges(&[
                    vk::MappedMemoryRange::default()
                        .memory(download_buffer.allocation.memory())
                        .size(download_buffer.allocation.size())
                        .offset(download_buffer.allocation.offset()),
                ])?
            };
        }

        Ok(Downloads {
            buffer: resource_manager.buffers.insert(download_buffer),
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

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    let mut resource_manager = ResourceManager::new(&gpu)?;
    let mut executor = Executor::new(&gpu, 3)?;

    let image =
        image::load_from_memory(include_bytes!("../assets/The_Great_Wave_off_Kanagawa.jpg"))?
            .to_rgba8();
    let (width, height) = image.dimensions();

    let mut uploader = Uploader::new();
    let (img_ptr, img) = uploader.add(&mut resource_manager, "image", image.as_raw())?;
    let (out_ptr, out) =
        resource_manager.add_buffer("out", (width * height * 4).into(), MemoryLocation::GpuOnly)?;
    let (upload, upload_buffer) = uploader.upload(&mut resource_manager, &mut executor, None)?;
    drop(image);

    let pipeline =
        resource_manager.add_pipeline::<PushConstants>(include_bytes!("../shaders/shader.spv"))?;

    executor.dispatch(
        resource_manager.get_pipeline(pipeline),
        &PushConstants {
            input: img_ptr,
            out: out_ptr,
            width,
            height,
            axis: -1,
            _padding: 0,
        },
        UVec3::new(width.div_ceil(16), height.div_ceil(16), 1),
    )?;
    let horizontal_blur = executor.execute(Some(upload))?;

    executor.dispatch(
        resource_manager.get_pipeline(pipeline),
        &PushConstants {
            input: out_ptr,
            out: img_ptr,
            width,
            height,
            axis: 1,
            _padding: 0,
        },
        UVec3::new(width.div_ceil(16), height.div_ceil(16), 1),
    )?;
    let vertical_blur = executor.execute(Some(horizontal_blur))?;

    let mut downloader = Downloader::new();
    downloader.add(img);
    let downloads =
        downloader.download(&mut resource_manager, &mut executor, Some(vertical_blur))?;
    let bytes = downloads.get::<u8>(&resource_manager, img)?;

    image::save_buffer("image.png", bytes, width, height, ColorType::Rgba8)?;

    Ok(())
}
