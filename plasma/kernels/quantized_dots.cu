// Original bounded CUDA dot product over GGUF Q8_0 and IQ4_XS row bytes.
// One model pair per nonblocking stream. This is not a full inference layer.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <new>

namespace {
constexpr int kMaxModels = 8;
constexpr int kMaxWidth = 4096;
constexpr int kThreads = 256;
__device__ __constant__ int kIQ4Grid[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
};

__device__ float half_scale(const unsigned char *address) {
    return __half2float(*reinterpret_cast<const __half *>(address));
}

__device__ float weight_at(const unsigned char *row, int kind, int column) {
    if (kind == 8) {  // Q8_0: 32 values, FP16 scale, 32 signed bytes.
        const unsigned char *block = row + (column / 32) * 34;
        const int raw = block[2 + column % 32];
        return half_scale(block) * (raw < 128 ? raw : raw - 256);
    }
    // IQ4_XS: 256 values, FP16 base, 16 high scale bits,
    // eight low scale nibbles, then sixteen packed values per group.
    const unsigned char *block = row + (column / 256) * 136;
    const int group = (column % 256) / 32;
    const int lane = column % 32;
    const int upper = block[2] | (static_cast<int>(block[3]) << 8);
    const int lower = (block[4 + group / 2] >> (4 * (group % 2))) & 15;
    const int scale = ((((upper >> (2 * group)) & 3) << 4) | lower) - 32;
    const int pair = block[8 + group * 16 + lane % 16];
    const int grid_index = lane < 16 ? pair & 15 : pair >> 4;
    return half_scale(block) * scale * kIQ4Grid[grid_index];
}

__global__ void dot_row(const unsigned char *row, const float *vector,
                        float *output, int width, int kind) {
    __shared__ float partial[kThreads];
    const int lane = threadIdx.x;
    float sum = 0.0f;
    for (int column = lane; column < width; column += kThreads) {
        sum += weight_at(row, kind, column) * vector[column];
    }
    partial[lane] = sum;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        __syncthreads();
    }
    if (lane == 0) output[0] = partial[0];
}

struct Slot {
    cudaStream_t stream = nullptr;
    unsigned char *device_row = nullptr;
    float *device_vector = nullptr;
    float *device_output = nullptr;
    unsigned char *host_row = nullptr;
    float *host_vector = nullptr;
    float *host_output = nullptr;
    bool drained = false;
    bool borrowed_row = false;
};

void release_slot(Slot &slot) {
    if (slot.stream) cudaStreamDestroy(slot.stream);
    if (slot.device_row && !slot.borrowed_row) cudaFree(slot.device_row);
    if (slot.device_vector) cudaFree(slot.device_vector);
    if (slot.device_output) cudaFree(slot.device_output);
    if (slot.host_row) cudaFreeHost(slot.host_row);
    if (slot.host_vector) cudaFreeHost(slot.host_vector);
    if (slot.host_output) cudaFreeHost(slot.host_output);
}

size_t row_size(int kind, int width) {
    if (kind == 8 && width % 32 == 0) return static_cast<size_t>(width / 32) * 34;
    if (kind == 23 && width % 256 == 0) return static_cast<size_t>(width / 256) * 136;
    return 0;
}

struct WeightHandle {
    unsigned char *address;
    size_t bytes;
    bool quarantined;
};
}  // namespace

extern "C" int plasma_quantized_dots(const unsigned char *weights,
                                      size_t weight_bytes, const int *types,
                                      const float *vectors, int width,
                                      int models, float *results) {
    if (!weights || !types || !vectors || !results || width < 1 ||
        width > kMaxWidth || models < 2 || models > kMaxModels) return -1;

    size_t sizes[kMaxModels] = {};
    size_t total = 0;
    for (int model = 0; model < models; ++model) {
        sizes[model] = row_size(types[model], width);
        if (sizes[model] == 0) return -1;
        total += sizes[model];
    }
    if (total != weight_bytes) return -1;

    Slot slots[kMaxModels];
    const size_t vector_bytes = static_cast<size_t>(width) * sizeof(float);
    cudaError_t error = cudaSuccess;
    size_t offset = 0;
    for (int model = 0; model < models; ++model) {
        Slot &slot = slots[model];
        const size_t bytes = sizes[model];
        if ((error = cudaStreamCreateWithFlags(&slot.stream,
                                               cudaStreamNonBlocking)) != cudaSuccess ||
            (error = cudaMalloc(reinterpret_cast<void **>(&slot.device_row), bytes)) != cudaSuccess ||
            (error = cudaMalloc(reinterpret_cast<void **>(&slot.device_vector), vector_bytes)) != cudaSuccess ||
            (error = cudaMalloc(reinterpret_cast<void **>(&slot.device_output), sizeof(float))) != cudaSuccess ||
            (error = cudaMallocHost(reinterpret_cast<void **>(&slot.host_row), bytes)) != cudaSuccess ||
            (error = cudaMallocHost(reinterpret_cast<void **>(&slot.host_vector), vector_bytes)) != cudaSuccess ||
            (error = cudaMallocHost(reinterpret_cast<void **>(&slot.host_output), sizeof(float))) != cudaSuccess)
            break;

        std::memcpy(slot.host_row, weights + offset, bytes);
        offset += bytes;
        std::memcpy(slot.host_vector, vectors + model * width, vector_bytes);
        if ((error = cudaMemcpyAsync(slot.device_row, slot.host_row, bytes,
                                     cudaMemcpyHostToDevice, slot.stream)) != cudaSuccess ||
            (error = cudaMemcpyAsync(slot.device_vector, slot.host_vector,
                                     vector_bytes, cudaMemcpyHostToDevice,
                                     slot.stream)) != cudaSuccess)
            break;
        dot_row<<<1, kThreads, 0, slot.stream>>>(
            slot.device_row, slot.device_vector, slot.device_output,
            width, types[model]);
        if ((error = cudaGetLastError()) != cudaSuccess ||
            (error = cudaMemcpyAsync(slot.host_output, slot.device_output,
                                     sizeof(float), cudaMemcpyDeviceToHost,
                                     slot.stream)) != cudaSuccess)
            break;
    }

    // A transfer can fail after its first enqueue. Drain even that stream
    // before freeing its pinned source. A failed drain quarantines memory.
    for (int model = 0; model < models; ++model) {
        Slot &slot = slots[model];
        if (slot.stream) {
            const cudaError_t drained = cudaStreamSynchronize(slot.stream);
            slot.drained = drained == cudaSuccess;
            if (error == cudaSuccess && drained != cudaSuccess) error = drained;
        }
    }
    if (error == cudaSuccess) {
        for (int model = 0; model < models; ++model) {
            if (!std::isfinite(slots[model].host_output[0])) {
                error = cudaErrorInvalidValue;
                break;
            }
        }
    }
    if (error == cudaSuccess) {
        for (int model = 0; model < models; ++model)
            results[model] = slots[model].host_output[0];
    }
    for (int model = 0; model < models; ++model) {
        if (slots[model].drained) release_slot(slots[model]);
    }
    return static_cast<int>(error);
}

// Device handles remain owned by the caller's bounded placement pool. Upload
// completion precedes publication of the handle; execution borrows it only
// while the caller holds its request lease.
extern "C" int plasma_quantized_stage(const unsigned char *bytes, size_t count,
                                       void **result) {
    if (!bytes || !result || count == 0 || count > 4352) return -1;
    *result = nullptr;
    cudaStream_t stream = nullptr;
    unsigned char *device = nullptr;
    unsigned char *host = nullptr;
    cudaError_t error = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (error == cudaSuccess)
        error = cudaMalloc(reinterpret_cast<void **>(&device), count);
    if (error == cudaSuccess)
        error = cudaMallocHost(reinterpret_cast<void **>(&host), count);
    if (error == cudaSuccess) {
        std::memcpy(host, bytes, count);
        error = cudaMemcpyAsync(device, host, count, cudaMemcpyHostToDevice, stream);
    }
    // Even a failed enqueue may have placed work on the stream. Never free
    // its source until that stream has drained. Failed drains are quarantined.
    bool drained = true;
    if (stream) {
        const cudaError_t sync = cudaStreamSynchronize(stream);
        drained = sync == cudaSuccess;
        if (error == cudaSuccess) error = sync;
    }
    if (!drained) return static_cast<int>(error);
    if (stream) cudaStreamDestroy(stream);
    if (host) cudaFreeHost(host);
    if (error != cudaSuccess) {
        if (device) cudaFree(device);
        return static_cast<int>(error);
    }
    WeightHandle *handle = new(std::nothrow) WeightHandle{device, count, false};
    if (!handle) {
        cudaFree(device);
        return static_cast<int>(cudaErrorMemoryAllocation);
    }
    *result = handle;
    return 0;
}

extern "C" int plasma_quantized_release(void *raw) {
    if (!raw) return -1;
    WeightHandle *handle = static_cast<WeightHandle *>(raw);
    if (handle->quarantined) return static_cast<int>(cudaErrorNotReady);
    const cudaError_t error = cudaFree(handle->address);
    if (error == cudaSuccess) delete handle;
    return static_cast<int>(error);
}

extern "C" int plasma_quantized_memory_info(size_t *free_bytes,
                                              size_t *total_bytes) {
    if (!free_bytes || !total_bytes) return -1;
    return static_cast<int>(cudaMemGetInfo(free_bytes, total_bytes));
}

extern "C" int plasma_quantized_resident_dots(void *const *raw_handles,
                                                const int *types,
                                                const float *vectors,
                                                int width, int models,
                                                float *results) {
    if (!raw_handles || !types || !vectors || !results || width < 1 ||
        width > kMaxWidth || models < 1 || models > kMaxModels) return -1;
    WeightHandle *handles[kMaxModels] = {};
    for (int model = 0; model < models; ++model) {
        handles[model] = static_cast<WeightHandle *>(raw_handles[model]);
        if (!handles[model] || handles[model]->quarantined ||
            handles[model]->bytes != row_size(types[model], width)) return -1;
        for (int other = 0; other < model; ++other) {
            if (handles[model] == handles[other]) return -1;
        }
    }

    Slot slots[kMaxModels];
    const size_t vector_bytes = static_cast<size_t>(width) * sizeof(float);
    cudaError_t error = cudaSuccess;
    for (int model = 0; model < models; ++model) {
        Slot &slot = slots[model];
        slot.device_row = handles[model]->address;
        slot.borrowed_row = true;
        if ((error = cudaStreamCreateWithFlags(&slot.stream,
                                               cudaStreamNonBlocking)) != cudaSuccess ||
            (error = cudaMalloc(reinterpret_cast<void **>(&slot.device_vector), vector_bytes)) != cudaSuccess ||
            (error = cudaMalloc(reinterpret_cast<void **>(&slot.device_output), sizeof(float))) != cudaSuccess ||
            (error = cudaMallocHost(reinterpret_cast<void **>(&slot.host_vector), vector_bytes)) != cudaSuccess ||
            (error = cudaMallocHost(reinterpret_cast<void **>(&slot.host_output), sizeof(float))) != cudaSuccess)
            break;
        std::memcpy(slot.host_vector, vectors + model * width, vector_bytes);
        if ((error = cudaMemcpyAsync(slot.device_vector, slot.host_vector,
                                     vector_bytes, cudaMemcpyHostToDevice,
                                     slot.stream)) != cudaSuccess) break;
        dot_row<<<1, kThreads, 0, slot.stream>>>(
            slot.device_row, slot.device_vector, slot.device_output,
            width, types[model]);
        if ((error = cudaGetLastError()) != cudaSuccess ||
            (error = cudaMemcpyAsync(slot.host_output, slot.device_output,
                                     sizeof(float), cudaMemcpyDeviceToHost,
                                     slot.stream)) != cudaSuccess) break;
    }
    for (int model = 0; model < models; ++model) {
        Slot &slot = slots[model];
        if (slot.stream) {
            const cudaError_t sync = cudaStreamSynchronize(slot.stream);
            slot.drained = sync == cudaSuccess;
            if (!slot.drained) handles[model]->quarantined = true;
            if (error == cudaSuccess && sync != cudaSuccess) error = sync;
        }
    }
    if (error == cudaSuccess) {
        for (int model = 0; model < models; ++model) {
            if (!std::isfinite(slots[model].host_output[0])) {
                error = cudaErrorInvalidValue;
                break;
            }
        }
    }
    if (error == cudaSuccess) {
        for (int model = 0; model < models; ++model)
            results[model] = slots[model].host_output[0];
    }
    for (int model = 0; model < models; ++model) {
        if (slots[model].drained) release_slot(slots[model]);
    }
    return static_cast<int>(error);
}
