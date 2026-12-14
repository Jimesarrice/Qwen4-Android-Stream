#include "ple-vulkan.hpp"
#include <vulkan/vulkan.h>
#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr uint32_t width = 2048, keys = 8192, values = 2048;
constexpr uint32_t code[] = {
#include "ple.spv.inc"
};
#ifdef Q4_SINGLE_PLE
constexpr uint32_t single_code[] = {
#include "ple-single.spv.inc"
};
#endif

void checked(VkResult result, const char *action) {
    if (result != VK_SUCCESS) throw std::runtime_error(std::string(action) + ": " + std::to_string(result));
}
struct Buffer {
    VkBuffer handle{};
    VkDeviceMemory memory{};
    void *mapped{};
};
}

struct PleVulkan::Impl {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue queue{};
    VkDescriptorSetLayout layout{};
    VkPipelineLayout pipeline_layout{};
    VkShaderModule shader{};
    VkPipeline pipeline{};
#ifdef Q4_SINGLE_PLE
    VkPipeline single_pipeline{};
    bool single_observed = false;
#endif
    VkDescriptorPool pool{};
    VkDescriptorSet descriptors{};
    VkCommandPool commands{};
    VkCommandBuffer command{};
    VkFence fence{};
    std::array<Buffer, 3> buffers{};
    std::mutex mutex;
    bool seen_decode = false, seen_prefill = false;
    std::atomic<bool> disabled{false};
    const ggml_tensor *key_weight{}, *value_weight{};
    std::string name;

    ~Impl() {
        if (device) {
            vkDeviceWaitIdle(device);
            vkDestroyFence(device, fence, nullptr);
            vkDestroyCommandPool(device, commands, nullptr);
            vkDestroyPipeline(device, pipeline, nullptr);
#ifdef Q4_SINGLE_PLE
            vkDestroyPipeline(device, single_pipeline, nullptr);
#endif
            vkDestroyShaderModule(device, shader, nullptr);
            vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
            vkDestroyDescriptorPool(device, pool, nullptr);
            vkDestroyDescriptorSetLayout(device, layout, nullptr);
            for (auto &b : buffers) {
                if (b.mapped) vkUnmapMemory(device, b.memory);
                vkDestroyBuffer(device, b.handle, nullptr);
                vkFreeMemory(device, b.memory, nullptr);
            }
            vkDestroyDevice(device, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
    }

    void allocate(Buffer &buffer, size_t bytes) {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = bytes;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        checked(vkCreateBuffer(device, &info, nullptr, &buffer.handle), "create storage buffer");
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device, buffer.handle, &req);
        VkPhysicalDeviceMemoryProperties mem;
        vkGetPhysicalDeviceMemoryProperties(physical, &mem);
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        alloc.allocationSize = req.size;
        constexpr auto flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & flags) == flags) {
                alloc.memoryTypeIndex = i;
                checked(vkAllocateMemory(device, &alloc, nullptr, &buffer.memory), "allocate coherent storage");
                checked(vkBindBufferMemory(device, buffer.handle, buffer.memory, 0), "bind storage");
                checked(vkMapMemory(device, buffer.memory, 0, bytes, 0, &buffer.mapped), "map storage");
                return;
            }
        }
        throw std::runtime_error("No coherent storage memory");
    }

    void init(const ggml_tensor *key, const ggml_tensor *value) {
        key_weight = key;
        value_weight = value;
        VkInstanceCreateInfo inst{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        checked(vkCreateInstance(&inst, nullptr, &instance), "create Vulkan instance");
        uint32_t count = 0;
        checked(vkEnumeratePhysicalDevices(instance, &count, nullptr), "count devices");
        if (!count) throw std::runtime_error("No Vulkan devices");
        std::vector<VkPhysicalDevice> devices(count);
        checked(vkEnumeratePhysicalDevices(instance, &count, devices.data()), "enumerate devices");
        uint32_t family = 0;
        for (auto candidate : devices) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(candidate, &props);
            if (props.vendorID != 0x5143 || props.limits.maxStorageBufferRange < ggml_nbytes(key)+ggml_nbytes(value)) continue;
            uint32_t families = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, nullptr);
            std::vector<VkQueueFamilyProperties> qs(families);
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, qs.data());
            for (family = 0; family < families; ++family) {
                if (qs[family].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    physical = candidate;
                    name = props.deviceName;
                    break;
                }
            }
            if (physical) break;
        }
        if (!physical) throw std::runtime_error("Adreno compute queue unavailable");
        const float priority = 1;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = family;
        q.queueCount = 1;
        q.pQueuePriorities = &priority;
        VkDeviceCreateInfo dev{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dev.queueCreateInfoCount = 1;
        dev.pQueueCreateInfos = &q;
        checked(vkCreateDevice(physical, &dev, nullptr, &device), "open Adreno");
        vkGetDeviceQueue(device, family, 0, &queue);

        VkDescriptorSetLayoutBinding bindings[3]{};
        for (uint32_t i = 0; i < 3; ++i)
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = 3;
        li.pBindings = bindings;
        checked(vkCreateDescriptorSetLayout(device, &li, nullptr, &layout), "create descriptor layout");
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &layout;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &range;
        checked(vkCreatePipelineLayout(device, &pl, nullptr, &pipeline_layout), "create pipeline layout");
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = sizeof(code);
        sm.pCode = code;
        checked(vkCreateShaderModule(device, &sm, nullptr, &shader), "load projection shader");
        VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cp.layout = pipeline_layout;
        cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp.stage.module = shader;
        cp.stage.pName = "main";
        checked(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cp, nullptr, &pipeline), "build projection pipeline");
#ifdef Q4_SINGLE_PLE
        if (std::getenv("Q4_PLE_SINGLE")) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(physical, &props);
            if (props.limits.maxComputeWorkGroupInvocations >= 256 && props.limits.maxComputeWorkGroupSize[1] >= 4) {
                VkShaderModule single{};
                sm.codeSize = sizeof(single_code);
                sm.pCode = single_code;
                if (vkCreateShaderModule(device, &sm, nullptr, &single) == VK_SUCCESS) {
                    cp.stage.module = single;
                    VkResult status = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cp, nullptr, &single_pipeline);
                    vkDestroyShaderModule(device, single, nullptr);
                    if (status != VK_SUCCESS) fprintf(stderr, "q4-ple-single: pipeline error %d\n", status);
                }
            }
        }
#endif

        allocate(buffers[0], ggml_nbytes(key) + ggml_nbytes(value));
        auto *weights = static_cast<char *>(buffers[0].mapped);
        memcpy(weights, key->data, ggml_nbytes(key));
        memcpy(weights + ggml_nbytes(key), value->data, ggml_nbytes(value));
        allocate(buffers[1], max_tokens * width * sizeof(ggml_bf16_t));
        allocate(buffers[2], max_tokens * (keys+values) * sizeof(float));
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = pi.poolSizeCount = 1;
        pi.pPoolSizes = &size;
        checked(vkCreateDescriptorPool(device, &pi, nullptr, &pool), "create descriptor pool");
        VkDescriptorSetAllocateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        si.descriptorPool = pool;
        si.descriptorSetCount = 1;
        si.pSetLayouts = &layout;
        checked(vkAllocateDescriptorSets(device, &si, &descriptors), "allocate descriptor set");
        for (uint32_t i = 0; i < 3; ++i) {
            VkDescriptorBufferInfo bi{buffers[i].handle, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wr.dstSet = descriptors;
            wr.dstBinding = i;
            wr.descriptorCount = 1;
            wr.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wr.pBufferInfo = &bi;
            vkUpdateDescriptorSets(device, 1, &wr, 0, nullptr);
        }
        VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        ci.queueFamilyIndex = family;
        ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        checked(vkCreateCommandPool(device, &ci, nullptr, &commands), "create compute command pool");
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = commands;
        ai.commandBufferCount = 1;
        checked(vkAllocateCommandBuffers(device, &ai, &command), "allocate compute command");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        checked(vkCreateFence(device, &fi, nullptr, &fence), "create compute fence");
    }

    void dispatch(uint32_t tokens) {
        checked(vkResetCommandBuffer(command, 0), "reset compute command");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        checked(vkBeginCommandBuffer(command, &begin), "begin compute command");
        VkPipeline selected = pipeline;
        uint32_t groups = keys + values;
#ifdef Q4_SINGLE_PLE
        if (tokens == 1 && single_pipeline) {
            selected = single_pipeline;
            groups /= 4;
        }
#endif
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, selected);
        vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &descriptors, 0, nullptr);
        vkCmdPushConstants(command, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tokens), &tokens);
        vkCmdDispatch(command, groups, (tokens+3)/4, 1);
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
        checked(vkEndCommandBuffer(command), "end compute command");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;
        checked(vkResetFences(device, 1, &fence), "reset compute fence");
        checked(vkQueueSubmit(queue, 1, &submit, fence), "submit PLE projections");
        checked(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX), "wait for PLE projections");
#ifdef Q4_SINGLE_PLE
        if (!single_observed && selected == single_pipeline) {
            fprintf(stderr, "q4-ple-single: completed rows=10240 groups=%u\n", groups);
            single_observed = true;
        }
#endif
    }
};

PleVulkan::PleVulkan() : impl(new Impl) {}
PleVulkan::~PleVulkan() = default;
bool PleVulkan::active() const { return !impl->disabled.load(); }

std::shared_ptr<PleVulkan> PleVulkan::create(const ggml_tensor *key, const ggml_tensor *value) {
    auto state = std::shared_ptr<PleVulkan>(new PleVulkan);
    try {
        state->impl->init(key, value);
        return state;
    } catch (const std::exception &e) {
        fprintf(stderr, "q4-gpu: original CPU projections selected: %s\n", e.what());
        return {};
    }
}

void PleVulkan::compute(ggml_tensor *out, int ith, int, void *state) {
    if (ith != 0) return;
    auto &p = *static_cast<PleVulkan *>(state)->impl;
    std::lock_guard<std::mutex> lock(p.mutex);
    const uint32_t tokens = out->src[0]->ne[1];
    auto *input = static_cast<ggml_bf16_t *>(p.buffers[1].mapped);
    const auto *activation = static_cast<const float *>(out->src[0]->data);
    auto *result = static_cast<float *>(out->data);
    bool &observed = tokens == 1 ? p.seen_decode : p.seen_prefill;
    auto reference = [&](uint32_t t, uint32_t row) {
        const auto *w = row < keys ? p.key_weight : p.value_weight;
        auto *weights = static_cast<const ggml_bf16_t *>(w->data) + (row < keys ? row : row-keys)*width;
        float sum = 0;
        for (uint32_t i = 0; i < width; ++i)
            sum += ggml_bf16_to_fp32(input[t*width+i]) * ggml_bf16_to_fp32(weights[i]);
        return sum;
    };
    auto index = [&](uint32_t t, uint32_t row) {
        return row < keys ? t*keys+row : tokens*keys + t*values+row-keys;
    };
    if (!p.disabled) {
        try {
            ggml_fp32_to_bf16_row(activation, input, tokens * width);
            p.dispatch(tokens);
            memcpy(result, p.buffers[2].mapped, ggml_nbytes(out));
            if (!observed && getenv("Q4_GPU_VERIFY")) {
                float error = 0;
                for (uint32_t t = 0; t < tokens; ++t) {
                    for (uint32_t row : {0u, 1u, keys/2, keys-1, keys, keys+values/2, keys+values-1}) {
                        float ref = reference(t, row), got = result[index(t, row)];
                        float diff = std::fabs(got-ref);
                        if (!std::isfinite(got) || !std::isfinite(ref) || diff > 0.002f*(1+std::fabs(ref)))
                            throw std::runtime_error("PLE GPU reference mismatch");
                        error = std::max(error, diff);
                    }
                }
                fprintf(stderr, "q4-gpu: verified %u sampled BF16 outputs, max absolute error %.8g\n", 7*tokens, error);
            }
            if (!observed) fprintf(stderr, "q4-gpu: %s completed PLE key+value projection, tokens=%u\n", p.name.c_str(), tokens);
            observed = true;
            return;
        } catch (const std::exception &e) {
            fprintf(stderr, "q4-gpu: switching PLE to CPU: %s\n", e.what());
            p.disabled = true;
        }
    }
    std::vector<ggml_bf16_t> host_input(tokens * width);
    input = host_input.data();
    ggml_fp32_to_bf16_row(activation, input, tokens * width);
    for (uint32_t t = 0; t < tokens; ++t)
        for (uint32_t row = 0; row < keys+values; ++row)
            result[index(t, row)] = reference(t, row);
}
