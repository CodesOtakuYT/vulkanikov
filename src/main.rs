use anyhow::{Context, Result};
use ash::vk;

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

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    Ok(())
}
