#![allow(unused)]
#![deny(unused_must_use)]

use anyhow::{Context, Result};
use ash::vk;
use gpu_allocator::{
    AllocationSizes, AllocatorDebugSettings, MemoryLocation,
    vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc},
};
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

            let device = instance.create_device(
                physical_device,
                &vk::DeviceCreateInfo::default().queue_create_infos(&[
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(queue_family_index)
                        .queue_priorities(&[1.0]),
                ]),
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
}

struct Buffer {
    handle: vk::Buffer,
    allocation: Option<Allocation>,
}

struct ResourceManager {
    buffers: SlotMap<BufferId, Buffer>,
    allocator: Allocator,
    gpu: Gpu,
}

impl ResourceManager {
    fn new(gpu: Gpu) -> Result<ResourceManager> {
        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: gpu.instance.clone(),
            device: gpu.device.clone(),
            physical_device: gpu.physical_device,
            debug_settings: AllocatorDebugSettings::default(),
            buffer_device_address: false,
            allocation_sizes: AllocationSizes::default(),
        })?;
        let buffers = SlotMap::default();
        Ok(Self {
            buffers,
            allocator,
            gpu,
        })
    }

    fn create_buffer(
        &mut self,
        name: impl AsRef<str>,
        size: u64,
        usage: vk::BufferUsageFlags,
        location: MemoryLocation,
    ) -> Result<BufferId> {
        unsafe {
            let buffer = self.gpu.device.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(usage),
                None,
            )?;

            let allocation = self.allocator.allocate(&AllocationCreateDesc {
                name: name.as_ref(),
                requirements: self.gpu.device.get_buffer_memory_requirements(buffer),
                location,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })?;

            self.gpu
                .device
                .bind_buffer_memory(buffer, allocation.memory(), allocation.offset())?;

            Ok(self.buffers.insert(Buffer {
                handle: buffer,
                allocation: Some(allocation),
            }))
        }
    }

    fn destroy_buffer(&mut self, id: BufferId) -> Result<()> {
        if let Some(mut buffer) = self.buffers.remove(id) {
            if let Some(allocation) = buffer.allocation.take() {
                self.allocator.free(allocation)?
            }
            unsafe { self.gpu.device.destroy_buffer(buffer.handle, None) };
        }
        Ok(())
    }
}

impl Drop for ResourceManager {
    fn drop(&mut self) {
        for (_id, mut buffer) in self.buffers.drain() {
            if let Some(allocation) = buffer.allocation.take() {
                _ = self.allocator.free(allocation);
            }
            unsafe { self.gpu.device.destroy_buffer(buffer.handle, None) };
        }
    }
}

fn main() -> Result<()> {
    let gpu = Gpu::new()?;

    let mut resource_manager = ResourceManager::new(gpu)?;

    let vertex_buffer = resource_manager.create_buffer(
        "vertex buffer",
        1024,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        MemoryLocation::GpuOnly,
    )?;

    let index_buffer = resource_manager.create_buffer(
        "index buffer",
        1024,
        vk::BufferUsageFlags::INDEX_BUFFER,
        MemoryLocation::GpuOnly,
    )?;

    Ok(())
}
